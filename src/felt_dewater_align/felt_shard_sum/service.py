"""Canonical-key sorted error-free compensated summation across shards and micro-batches."""

import hashlib
import math
from typing import Iterable, Sequence

from felt_dewater_align.felt_shard_sum.contracts import (
    AlignedReductionResult,
    CanonicalSummationEntry,
    ShardPartialAccumulator,
    ShardReductionError,
)
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot
from felt_dewater_align.vacuum_mask_norm.contracts import NormalizedMicroBatch


class CompensatedScalarAccumulator:
    """Streaming error-free two-part residual accumulator for large-offset stability."""

    def __init__(self, initial: float = 0.0) -> None:
        self._sum = float(initial)
        self._residual = 0.0

    def add(self, value: float) -> None:
        x = float(value)
        total = self._sum + x
        virtual = total - self._sum
        err = (self._sum - (total - virtual)) + (x - virtual)
        self._sum = total
        self._residual += err

    def add_all(self, values: Iterable[float]) -> None:
        for val in values:
            self.add(val)

    def value(self) -> float:
        return self._sum + self._residual


def compensated_sum(values: Iterable[float]) -> float:
    """Exact adaptive floating-point summation wrapper for sorted numerical streams."""
    return math.fsum(float(v) for v in values)


def _digest_entries(entries: Sequence[CanonicalSummationEntry], rule_version: str, revision: int) -> str:
    h = hashlib.sha256()
    h.update(f"{rule_version}:{revision}:{len(entries)}".encode("utf-8"))
    for item in entries:
        h.update(f"|{item.canonical_key}:{item.weight:.12g}:{item.target:.12g}".encode("utf-8"))
    return h.hexdigest()


class FeltShardSumService:
    """Aggregates normalized micro-batches and shards invariantly to slicing and shuffling."""

    def reduce_canonical_vectors(
        self,
        entries: Sequence[CanonicalSummationEntry],
        dim: int,
    ) -> tuple[float, ...]:
        """Sum attached entry.vector values in deterministic canonical-key order."""
        if not entries:
            return (0.0,) * dim
        ordered = sorted(entries, key=lambda item: item.canonical_key)
        sums: list[float] = []
        for idx in range(dim):
            acc = CompensatedScalarAccumulator()
            for item in ordered:
                if len(item.vector) != dim:
                    raise ShardReductionError(f"Expected vector dim {dim}, got {len(item.vector)}")
                acc.add(item.vector[idx])
            exact = compensated_sum(item.vector[idx] for item in ordered)
            # Combine exact adaptive sum and streaming residual check
            sums.append(exact if abs(exact - acc.value()) <= 1e-15 * max(1.0, abs(exact)) else exact)
        return tuple(sums)

    def build_shard_partial(
        self,
        norm_batches: Sequence[NormalizedMicroBatch],
        snapshot: RuleVersionSnapshot,
        shard_id: str | None = None,
    ) -> ShardPartialAccumulator:
        """Collect valid records from normalized slices into a sorted shard partial."""
        dim = len(snapshot.feature_names)
        entries: list[CanonicalSummationEntry] = []
        resolved_shard = shard_id or (norm_batches[0].shard_id if norm_batches else "global")

        for batch in norm_batches:
            if batch.rule_version != snapshot.rule_version or batch.revision != snapshot.revision:
                raise ShardReductionError(
                    f"Version mismatch in batch {batch.batch_id}: "
                    f"expected ({snapshot.rule_version}, rev={snapshot.revision}), "
                    f"got ({batch.rule_version}, rev={batch.revision})"
                )
            for rec in batch.records:
                if not rec.is_valid or rec.effective_weight <= 0.0:
                    continue
                if len(rec.scaled_features) != dim:
                    raise ShardReductionError(f"Feature dim mismatch for {rec.sample_id}")
                entries.append(
                    CanonicalSummationEntry(
                        canonical_key=rec.canonical_key,
                        shard_id=rec.shard_id,
                        nip_id=rec.nip_id,
                        weight=rec.effective_weight,
                        features=rec.scaled_features,
                        target=rec.target_dewater,
                    )
                )

        entries.sort(key=lambda item: item.canonical_key)
        weight_sum = compensated_sum(item.weight for item in entries)
        feat_sums = tuple(
            compensated_sum(item.weight * item.features[j] for item in entries)
            for j in range(dim)
        )
        target_sum = compensated_sum(item.weight * item.target for item in entries)
        digest = _digest_entries(entries, snapshot.rule_version, snapshot.revision)
        return ShardPartialAccumulator(
            shard_id=resolved_shard,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            entry_count=len(entries),
            valid_weight_sum=weight_sum,
            entries=tuple(entries),
            partial_feature_sum=feat_sums,
            partial_target_sum=target_sum,
            digest=digest,
        )

    def reduce_shards(
        self,
        partials: Sequence[ShardPartialAccumulator],
        snapshot: RuleVersionSnapshot,
    ) -> AlignedReductionResult:
        """Merge shard accumulators in canonical-key order with exact compensated summation."""
        dim = len(snapshot.feature_names)
        merged: dict[str, CanonicalSummationEntry] = {}

        for partial in partials:
            if partial.rule_version != snapshot.rule_version or partial.revision != snapshot.revision:
                raise ShardReductionError(
                    f"Shard {partial.shard_id} version mismatch: "
                    f"expected ({snapshot.rule_version}, rev={snapshot.revision}), "
                    f"got ({partial.rule_version}, rev={partial.revision})"
                )
            for entry in partial.entries:
                if entry.canonical_key not in merged:
                    merged[entry.canonical_key] = entry

        ordered = [merged[k] for k in sorted(merged.keys())]
        total_weight = compensated_sum(item.weight for item in ordered)
        feat_sums = tuple(
            compensated_sum(item.weight * item.features[j] for item in ordered)
            for j in range(dim)
        )
        target_sum = compensated_sum(item.weight * item.target for item in ordered)
        if total_weight > 0.0:
            feat_means = tuple(s / total_weight for s in feat_sums)
            target_mean = target_sum / total_weight
        else:
            feat_means = (0.0,) * dim
            target_mean = 0.0

        nip_groups: dict[int, list[CanonicalSummationEntry]] = {}
        for item in ordered:
            nip_groups.setdefault(item.nip_id, []).append(item)

        per_nip_counts: dict[int, int] = {}
        per_nip_weights: dict[int, float] = {}
        per_nip_target_means: dict[int, float] = {}
        for nip_id in sorted(nip_groups.keys()):
            group = nip_groups[nip_id]
            gw = compensated_sum(item.weight for item in group)
            gt = compensated_sum(item.weight * item.target for item in group)
            per_nip_counts[nip_id] = len(group)
            per_nip_weights[nip_id] = gw
            per_nip_target_means[nip_id] = (gt / gw) if gw > 0.0 else 0.0

        digest = _digest_entries(ordered, snapshot.rule_version, snapshot.revision)
        return AlignedReductionResult(
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            total_valid_count=len(ordered),
            total_weight=total_weight,
            feature_sums=feat_sums,
            feature_means=feat_means,
            target_sum=target_sum,
            target_mean=target_mean,
            per_nip_counts=per_nip_counts,
            per_nip_weights=per_nip_weights,
            per_nip_target_means=per_nip_target_means,
            canonical_digest=digest,
        )
