"""Feature scaling, sentinel isolation, shifted-anchor variance, and padding mask service."""

import math
from typing import Sequence

from felt_dewater_align.nip_batch_loader.contracts import MicroBatchSlice, RawSensorReading
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot
from felt_dewater_align.vacuum_mask_norm.contracts import (
    FeatureWindowStats,
    MaskedBatchStats,
    MaskedFeatureRecord,
    NormalizationError,
    NormalizedMicroBatch,
)


def build_canonical_key(reading: RawSensorReading) -> str:
    """Produce a deterministic sort key invariant to batch slicing, shuffling, and sharding."""
    return (
        f"{reading.nip_id:02d}:{reading.sensor_id}:"
        f"{reading.timestamp_ms:013d}:{reading.sample_seq:06d}:{reading.sample_id}"
    )


def classify_reading_validity(
    reading: RawSensorReading,
    sentinel_floor: float,
) -> tuple[bool, str | None]:
    """Check whether a reading is valid or must be masked as padding / sentinel / non-finite."""
    if reading.is_padding or reading.sample_weight <= 0.0:
        return False, "PADDING_MASKED"
    if not math.isfinite(reading.sample_weight):
        return False, "NON_FINITE"
    values = reading.feature_tuple() + (reading.dewater_rate_pct,)
    for val in values:
        if val is None:
            return False, "MISSING_SENTINEL"
        if not math.isfinite(val):
            return False, "NON_FINITE"
        if val <= sentinel_floor:
            return False, "MISSING_SENTINEL"
    return True, None


class VacuumMaskNormService:
    """Applies version-pinned scaling while isolating padding and missing sentinels."""

    def compute_shifted_stats(
        self,
        readings: Sequence[RawSensorReading],
        sentinel_floor: float,
        min_scale_eps: float = 1e-9,
    ) -> FeatureWindowStats:
        """Compute shifted two-pass weighted mean and std over valid readings only."""
        valid_rows: list[tuple[tuple[float, ...], float]] = []
        for item in readings:
            ok, _ = classify_reading_validity(item, sentinel_floor)
            if not ok:
                continue
            feats = tuple(float(v) for v in item.feature_tuple() if v is not None)
            valid_rows.append((feats, float(item.sample_weight)))

        if not valid_rows:
            zero = (0.0,) * 5
            unit = (max(1.0, min_scale_eps),) * 5
            return FeatureWindowStats(valid_count=0, total_weight=0.0, means=zero, scales=unit, anchors=zero)

        valid_rows.sort(key=lambda row: row[0])
        dim = len(valid_rows[0][0])
        anchors = valid_rows[0][0]
        total_weight = math.fsum(w for _, w in valid_rows)
        if total_weight <= 0.0:
            zero = (0.0,) * dim
            unit = (max(1.0, min_scale_eps),) * dim
            return FeatureWindowStats(valid_count=0, total_weight=0.0, means=zero, scales=unit, anchors=anchors)

        means: list[float] = []
        scales: list[float] = []
        for idx in range(dim):
            anchor = anchors[idx]
            shifted_weighted = [w * (feats[idx] - anchor) for feats, w in valid_rows]
            mean_shift = math.fsum(shifted_weighted) / total_weight
            mean_val = anchor + mean_shift
            sq_diffs = [w * ((feats[idx] - anchor - mean_shift) ** 2) for feats, w in valid_rows]
            variance = max(0.0, math.fsum(sq_diffs) / total_weight)
            std = math.sqrt(variance)
            means.append(mean_val)
            scales.append(max(std, min_scale_eps))

        return FeatureWindowStats(
            valid_count=len(valid_rows),
            total_weight=total_weight,
            means=tuple(means),
            scales=tuple(scales),
            anchors=anchors,
        )

    def normalize_slice(
        self,
        micro_slice: MicroBatchSlice,
        snapshot: RuleVersionSnapshot,
        override_stats: FeatureWindowStats | None = None,
    ) -> NormalizedMicroBatch:
        """Normalize a micro-batch slice under a pinned rule version snapshot."""
        dim = len(snapshot.feature_names)
        if len(snapshot.feature_means) != dim or len(snapshot.feature_scales) != dim:
            raise NormalizationError("Snapshot feature_means/scales length mismatch")

        applied_means = override_stats.means if override_stats is not None else snapshot.feature_means
        raw_scales = override_stats.scales if override_stats is not None else snapshot.feature_scales
        applied_scales = tuple(max(abs(float(s)), snapshot.min_scale_eps) for s in raw_scales)

        records: list[MaskedFeatureRecord] = []
        valid_count = 0
        padding_count = 0
        sentinel_count = 0
        non_finite_count = 0
        zero_vec = (0.0,) * dim

        for reading in micro_slice.readings:
            ok, reason = classify_reading_validity(reading, snapshot.sentinel_floor)
            ckey = build_canonical_key(reading)
            if not ok:
                if reason == "PADDING_MASKED":
                    padding_count += 1
                elif reason == "NON_FINITE":
                    non_finite_count += 1
                else:
                    sentinel_count += 1
                records.append(
                    MaskedFeatureRecord(
                        canonical_key=ckey,
                        sample_id=reading.sample_id,
                        batch_id=reading.batch_id,
                        shard_id=reading.shard_id,
                        nip_id=reading.nip_id,
                        timestamp_ms=reading.timestamp_ms,
                        scaled_features=zero_vec,
                        target_dewater=0.0,
                        effective_weight=0.0,
                        is_valid=False,
                        isolation_reason=reason,
                        rule_version=snapshot.rule_version,
                        revision=snapshot.revision,
                    )
                )
                continue

            raw_feats = reading.feature_tuple()
            scaled: list[float] = []
            overflow_bad = False
            for j in range(dim):
                val = float(raw_feats[j])  # type: ignore[arg-type]
                z = (val - applied_means[j]) / applied_scales[j]
                if not math.isfinite(z):
                    overflow_bad = True
                    break
                scaled.append(z)

            target_val = float(reading.dewater_rate_pct)  # type: ignore[arg-type]
            if overflow_bad or not math.isfinite(target_val):
                non_finite_count += 1
                records.append(
                    MaskedFeatureRecord(
                        canonical_key=ckey,
                        sample_id=reading.sample_id,
                        batch_id=reading.batch_id,
                        shard_id=reading.shard_id,
                        nip_id=reading.nip_id,
                        timestamp_ms=reading.timestamp_ms,
                        scaled_features=zero_vec,
                        target_dewater=0.0,
                        effective_weight=0.0,
                        is_valid=False,
                        isolation_reason="NON_FINITE",
                        rule_version=snapshot.rule_version,
                        revision=snapshot.revision,
                    )
                )
                continue

            valid_count += 1
            records.append(
                MaskedFeatureRecord(
                    canonical_key=ckey,
                    sample_id=reading.sample_id,
                    batch_id=reading.batch_id,
                    shard_id=reading.shard_id,
                    nip_id=reading.nip_id,
                    timestamp_ms=reading.timestamp_ms,
                    scaled_features=tuple(scaled),
                    target_dewater=target_val,
                    effective_weight=float(reading.sample_weight),
                    is_valid=True,
                    isolation_reason=None,
                    rule_version=snapshot.rule_version,
                    revision=snapshot.revision,
                )
            )

        stats = MaskedBatchStats(
            batch_id=micro_slice.batch_id,
            slice_index=micro_slice.slice_index,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            total_records=len(records),
            valid_records=valid_count,
            padding_masked=padding_count,
            sentinel_isolated=sentinel_count,
            non_finite_isolated=non_finite_count,
            applied_means=tuple(applied_means),
            applied_scales=applied_scales,
        )
        return NormalizedMicroBatch(
            batch_id=micro_slice.batch_id,
            slice_index=micro_slice.slice_index,
            shard_id=micro_slice.shard_id,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            records=tuple(records),
            stats=stats,
        )

    def normalize_slices(
        self,
        slices: Sequence[MicroBatchSlice],
        snapshot: RuleVersionSnapshot,
        override_stats: FeatureWindowStats | None = None,
    ) -> list[NormalizedMicroBatch]:
        return [self.normalize_slice(sl, snapshot=snapshot, override_stats=override_stats) for sl in slices]
