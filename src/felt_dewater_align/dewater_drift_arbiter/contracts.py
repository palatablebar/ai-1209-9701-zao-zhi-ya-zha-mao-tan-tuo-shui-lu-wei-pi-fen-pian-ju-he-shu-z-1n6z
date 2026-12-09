"""Contracts for cross-batch drift detection, shard quarantine, and felt-replacement alerts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardTelemetrySummary:
    """Aggregated health and residual indicators for a single press nip shard."""

    shard_id: str
    nip_id: int
    valid_count: int
    sentinel_count: int
    padding_count: int
    mean_dewater: float
    mean_residual: float
    max_abs_z: float
    rule_version: str
    revision: int


@dataclass(frozen=True)
class ShardVerdict:
    """Arbitration verdict for an individual press nip shard."""

    shard_id: str
    nip_id: int
    action: str
    assigned_weight_factor: float
    reason: str


@dataclass(frozen=True)
class ArbitrationDecision:
    """Batch-level commit gate, shard dispositions, and felt-replacement alert."""

    batch_id: str
    rule_version: str
    revision: int
    parity_ok: bool
    commit_allowed: bool
    felt_alert_level: str
    predicted_efficiency_pct: float
    max_shard_drift_z: float
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    shard_verdicts: tuple[ShardVerdict, ...]
    nip_health_scores: dict[int, float]
    reason: str
