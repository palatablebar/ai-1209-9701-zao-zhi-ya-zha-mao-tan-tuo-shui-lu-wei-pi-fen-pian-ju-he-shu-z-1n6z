"""Contracts for vacuum feature scaling, sentinel isolation, and zero-contribution masks."""

from dataclasses import dataclass


class NormalizationError(ValueError):
    """Raised when feature dimensions or normalization inputs violate rule contracts."""


@dataclass(frozen=True)
class FeatureWindowStats:
    """Shifted-anchor feature statistics computed strictly over valid non-padded readings."""

    valid_count: int
    total_weight: float
    means: tuple[float, ...]
    scales: tuple[float, ...]
    anchors: tuple[float, ...]


@dataclass(frozen=True)
class MaskedFeatureRecord:
    """Normalized feature record with explicit validity mask and pinned rule signature."""

    canonical_key: str
    sample_id: str
    batch_id: str
    shard_id: str
    nip_id: int
    timestamp_ms: int
    scaled_features: tuple[float, ...]
    target_dewater: float
    effective_weight: float
    is_valid: bool
    isolation_reason: str | None
    rule_version: str
    revision: int


@dataclass(frozen=True)
class MaskedBatchStats:
    """Per-slice isolation and scaling telemetry."""

    batch_id: str
    slice_index: int
    rule_version: str
    revision: int
    total_records: int
    valid_records: int
    padding_masked: int
    sentinel_isolated: int
    non_finite_isolated: int
    applied_means: tuple[float, ...]
    applied_scales: tuple[float, ...]


@dataclass(frozen=True)
class NormalizedMicroBatch:
    """Normalized micro-batch slice ready for canonical-key sharded reduction."""

    batch_id: str
    slice_index: int
    shard_id: str
    rule_version: str
    revision: int
    records: tuple[MaskedFeatureRecord, ...]
    stats: MaskedBatchStats
