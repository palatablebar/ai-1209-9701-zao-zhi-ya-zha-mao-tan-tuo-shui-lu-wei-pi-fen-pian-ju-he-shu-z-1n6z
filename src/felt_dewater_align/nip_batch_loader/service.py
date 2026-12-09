"""Ingestion, causal time-window enforcement, and micro-batch slicing service."""

from typing import Sequence

from felt_dewater_align.nip_batch_loader.contracts import (
    BatchWindowError,
    IngestionReport,
    MicroBatchSlice,
    RawSensorReading,
    TimeWindowSpec,
)


def _opt_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def make_padding_reading(
    batch_id: str,
    shard_id: str,
    window_end_ms: int,
    pad_index: int,
    fill_value: float = 0.0,
) -> RawSensorReading:
    """Construct an explicit zero-weight padding slot for fixed micro-batch alignment."""
    return RawSensorReading(
        sample_id=f"__pad_{batch_id}_{shard_id}_{pad_index}",
        batch_id=batch_id,
        shard_id=shard_id,
        nip_id=0,
        sensor_id="PAD",
        timestamp_ms=window_end_ms,
        sample_seq=900_000 + pad_index,
        vacuum_kpa=fill_value,
        machine_speed_mpm=fill_value,
        nip_load_knm=fill_value,
        moisture_in_pct=fill_value,
        felt_perm_cfm=fill_value,
        dewater_rate_pct=fill_value,
        sample_weight=0.0,
        is_padding=True,
    )


class NipBatchLoaderService:
    """Validates multi-nip sensor telemetry and emits micro-batch slices."""

    def parse_reading(self, payload: dict[str, object], default_batch_id: str = "batch-0") -> RawSensorReading:
        sample_id = str(payload.get("sample_id", "")).strip()
        if not sample_id:
            raise BatchWindowError("sample_id must be non-empty")
        batch_id = str(payload.get("batch_id") or default_batch_id).strip()
        shard_id = str(payload.get("shard_id") or f"nip-{int(payload.get('nip_id', 1))}").strip()
        nip_id = int(payload.get("nip_id", 1))
        is_padding = bool(payload.get("is_padding", False))
        if not is_padding and nip_id < 1:
            raise BatchWindowError(f"Non-padding reading {sample_id} has invalid nip_id={nip_id}")
        sensor_id = str(payload.get("sensor_id") or f"NIP-{nip_id}").strip()
        timestamp_ms = int(payload["timestamp_ms"])
        sample_seq = int(payload.get("sample_seq", 0))
        raw_weight = float(payload.get("sample_weight", 0.0 if is_padding else 1.0))
        sample_weight = 0.0 if is_padding else max(0.0, raw_weight)
        return RawSensorReading(
            sample_id=sample_id,
            batch_id=batch_id,
            shard_id=shard_id,
            nip_id=nip_id,
            sensor_id=sensor_id,
            timestamp_ms=timestamp_ms,
            sample_seq=sample_seq,
            vacuum_kpa=_opt_float(payload.get("vacuum_kpa")),
            machine_speed_mpm=_opt_float(payload.get("machine_speed_mpm")),
            nip_load_knm=_opt_float(payload.get("nip_load_knm")),
            moisture_in_pct=_opt_float(payload.get("moisture_in_pct")),
            felt_perm_cfm=_opt_float(payload.get("felt_perm_cfm")),
            dewater_rate_pct=_opt_float(payload.get("dewater_rate_pct")),
            sample_weight=sample_weight,
            is_padding=is_padding,
        )

    def parse_batch(self, payloads: Sequence[dict[str, object]], default_batch_id: str) -> list[RawSensorReading]:
        return [self.parse_reading(item, default_batch_id=default_batch_id) for item in payloads]

    def filter_by_window(
        self,
        readings: Sequence[RawSensorReading],
        window: TimeWindowSpec,
    ) -> tuple[list[RawSensorReading], list[str], list[str]]:
        """Filter readings strictly within [start_ms - allow_late_ms, end_ms] to prevent future leakage."""
        window.validate()
        kept: list[RawSensorReading] = []
        future_ids: list[str] = []
        expired_ids: list[str] = []
        lower_bound = window.start_ms - window.allow_late_ms
        for item in readings:
            if item.timestamp_ms > window.end_ms:
                future_ids.append(item.sample_id)
                continue
            if item.timestamp_ms < lower_bound:
                expired_ids.append(item.sample_id)
                continue
            kept.append(item)
        return kept, future_ids, expired_ids

    def slice_micro_batches(
        self,
        readings: Sequence[RawSensorReading],
        micro_batch_size: int,
        batch_id: str | None = None,
        window: TimeWindowSpec | None = None,
        pad_to_multiple: bool = False,
        shard_by_key: bool = False,
        pad_fill_value: float = 0.0,
    ) -> IngestionReport:
        if micro_batch_size < 1:
            raise BatchWindowError(f"micro_batch_size must be >= 1, got {micro_batch_size}")

        resolved_batch_id = batch_id or (readings[0].batch_id if readings else "empty-batch")
        if window is None:
            timestamps = [r.timestamp_ms for r in readings] or [0]
            window = TimeWindowSpec(
                window_id=f"win-{resolved_batch_id}",
                start_ms=min(timestamps),
                end_ms=max(timestamps),
                allow_late_ms=0,
            )

        kept, future_ids, expired_ids = self.filter_by_window(readings, window)
        buckets: dict[str, list[RawSensorReading]] = {}
        if shard_by_key:
            for item in kept:
                buckets.setdefault(item.shard_id, []).append(item)
        else:
            buckets["global"] = list(kept)

        slices: list[MicroBatchSlice] = []
        slice_idx = 0
        total_padding = 0
        accepted_valid = 0
        nip_dist: dict[int, int] = {}

        for shard_key in sorted(buckets.keys()):
            bucket_items = buckets[shard_key]
            for start in range(0, len(bucket_items), micro_batch_size):
                chunk = list(bucket_items[start : start + micro_batch_size])
                pad_needed = (micro_batch_size - len(chunk)) if (pad_to_multiple and len(chunk) < micro_batch_size) else 0
                for pad_i in range(pad_needed):
                    chunk.append(
                        make_padding_reading(
                            batch_id=resolved_batch_id,
                            shard_id=shard_key,
                            window_end_ms=window.end_ms,
                            pad_index=slice_idx * micro_batch_size + pad_i,
                            fill_value=pad_fill_value,
                        )
                    )
                pad_cnt = sum(1 for r in chunk if r.is_padding)
                valid_cnt = len(chunk) - pad_cnt
                for r in chunk:
                    if not r.is_padding:
                        nip_dist[r.nip_id] = nip_dist.get(r.nip_id, 0) + 1
                total_padding += pad_cnt
                accepted_valid += valid_cnt
                slices.append(
                    MicroBatchSlice(
                        batch_id=resolved_batch_id,
                        slice_index=slice_idx,
                        shard_id=shard_key,
                        window_id=window.window_id,
                        readings=tuple(chunk),
                        valid_count=valid_cnt,
                        padding_count=pad_cnt,
                        rejected_future_count=len(future_ids) if slice_idx == 0 else 0,
                    )
                )
                slice_idx += 1

        return IngestionReport(
            batch_id=resolved_batch_id,
            window_id=window.window_id,
            total_received=len(readings),
            accepted_valid=accepted_valid,
            padding_slots=total_padding,
            rejected_future=len(future_ids),
            rejected_expired=len(expired_ids),
            slices=tuple(slices),
            rejected_sample_ids=tuple(future_ids + expired_ids),
            nip_distribution=nip_dist,
        )
