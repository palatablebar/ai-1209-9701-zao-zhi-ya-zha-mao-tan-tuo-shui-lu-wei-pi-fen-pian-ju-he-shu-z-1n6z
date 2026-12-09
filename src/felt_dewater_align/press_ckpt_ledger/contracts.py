"""Contracts and domain exceptions for the press checkpoint and rule version ledger."""

from dataclasses import dataclass, field


class VersionConflictError(RuntimeError):
    """Raised when an optimistic revision lock or active rule version check fails."""


class LedgerValidationError(ValueError):
    """Raised when an idempotency key collides or ledger arguments are invalid."""


@dataclass(frozen=True)
class RuleVersionSnapshot:
    """Immutable rule parameters pinned across feature scaling, reduction, and updates."""

    rule_version: str
    revision: int
    feature_names: tuple[str, ...]
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    min_scale_eps: float
    sentinel_floor: float
    ridge_alpha: float
    l2_clip_norm: float
    base_lr: float
    decay_rate: float
    drift_z_limit: float
    felt_replace_threshold: float
    felt_watch_threshold: float
    max_window_skew_ms: int
    created_at_ms: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "revision": self.revision,
            "feature_names": list(self.feature_names),
            "feature_means": list(self.feature_means),
            "feature_scales": list(self.feature_scales),
            "min_scale_eps": self.min_scale_eps,
            "sentinel_floor": self.sentinel_floor,
            "ridge_alpha": self.ridge_alpha,
            "l2_clip_norm": self.l2_clip_norm,
            "base_lr": self.base_lr,
            "decay_rate": self.decay_rate,
            "drift_z_limit": self.drift_z_limit,
            "felt_replace_threshold": self.felt_replace_threshold,
            "felt_watch_threshold": self.felt_watch_threshold,
            "max_window_skew_ms": self.max_window_skew_ms,
            "created_at_ms": self.created_at_ms,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "RuleVersionSnapshot":
        return cls(
            rule_version=str(payload["rule_version"]),
            revision=int(payload["revision"]),
            feature_names=tuple(str(x) for x in payload["feature_names"]),
            feature_means=tuple(float(x) for x in payload["feature_means"]),
            feature_scales=tuple(float(x) for x in payload["feature_scales"]),
            min_scale_eps=float(payload["min_scale_eps"]),
            sentinel_floor=float(payload["sentinel_floor"]),
            ridge_alpha=float(payload["ridge_alpha"]),
            l2_clip_norm=float(payload["l2_clip_norm"]),
            base_lr=float(payload["base_lr"]),
            decay_rate=float(payload["decay_rate"]),
            drift_z_limit=float(payload["drift_z_limit"]),
            felt_replace_threshold=float(payload["felt_replace_threshold"]),
            felt_watch_threshold=float(payload["felt_watch_threshold"]),
            max_window_skew_ms=int(payload["max_window_skew_ms"]),
            created_at_ms=int(payload.get("created_at_ms", 0)),
        )


@dataclass(frozen=True)
class ModelCheckpoint:
    """Persisted model checkpoint bound to a specific rule version and revision."""

    checkpoint_id: int
    rule_version: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    accum_samples: int
    accum_digest: str
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Persisted batch commitment record with idempotency tracking."""

    batch_id: str
    idempotency_key: str
    rule_version: str
    revision: int
    status: str
    payload_digest: str
    metrics: dict[str, object] = field(default_factory=dict)
    created_at_ms: int = 0


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing a batch and updating the active checkpoint."""

    batch_entry: BatchLedgerEntry
    checkpoint: ModelCheckpoint
    new_revision: int
    deduplicated: bool


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back the active rule version and freezing stale state."""

    active_snapshot: RuleVersionSnapshot
    restored_checkpoint: ModelCheckpoint
    frozen_batch_count: int
    frozen_checkpoint_count: int
    new_revision: int
    reason: str
