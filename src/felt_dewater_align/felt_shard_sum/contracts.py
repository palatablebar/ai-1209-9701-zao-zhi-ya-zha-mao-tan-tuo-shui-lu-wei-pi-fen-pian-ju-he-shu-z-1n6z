"""Contracts for canonical-key sorted compensated shard summation."""

from dataclasses import dataclass


class ShardReductionError(ValueError):
    """Raised when shard partials violate rule version pinning or dimension contracts."""


@dataclass(frozen=True)
class CanonicalSummationEntry:
    """Deterministic unit entry keyed for permutation-invariant compensated aggregation."""

    canonical_key: str
    shard_id: str
    nip_id: int
    weight: float
    features: tuple[float, ...]
    target: float
    vector: tuple[float, ...] = ()


@dataclass(frozen=True)
class ShardPartialAccumulator:
    """Partial shard summary carrying sorted canonical entries and partial compensated sums."""

    shard_id: str
    rule_version: str
    revision: int
    entry_count: int
    valid_weight_sum: float
    entries: tuple[CanonicalSummationEntry, ...]
    partial_feature_sum: tuple[float, ...]
    partial_target_sum: float
    digest: str


@dataclass(frozen=True)
class AlignedReductionResult:
    """Order-invariant reduced feature sums, weighted means, and per-nip summaries."""

    rule_version: str
    revision: int
    total_valid_count: int
    total_weight: float
    feature_sums: tuple[float, ...]
    feature_means: tuple[float, ...]
    target_sum: float
    target_mean: float
    per_nip_counts: dict[int, int]
    per_nip_weights: dict[int, float]
    per_nip_target_means: dict[int, float]
    canonical_digest: str
