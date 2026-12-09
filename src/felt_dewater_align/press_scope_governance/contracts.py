"""Contracts for press-nip sharing-scope adjudication and serving alert stabilization.

The press section runs several nips (``nip_id`` 1..4) that share one calibrated
model.  Two failure modes have to be ruled out explicitly:

* a faulty / over-limit nip must never drag the shared calibration weights of
  healthy nips (hard scope isolation);
* a sparse nip calibrated on its own is unstable, but blindly pooling it with
  every zone can hide local degradation.

``NipScopeGovernor`` therefore adjudicates a deterministic *sharing scope* per
batch: every nip is assigned a role and a compatibility cohort, and only the
admitted shards form the effective reading set that drives BOTH the weight
update and the batch alert.  ``AlertStabilizer`` then turns the sequence of
scope-consistent batch observations into a stable in-use warning with
confirmation counts and hysteresis, so sparse readings cannot make the
replacement alert oscillate.
"""

from dataclasses import dataclass, field
from typing import Any


class ScopeGovernanceError(ValueError):
    """Raised when scope configuration or adjudication inputs are invalid."""


# Severity ordering used by the alert state machine.
ALERT_LEVELS: tuple[str, ...] = ("NORMAL", "WATCH", "REPLACE_FELT")
ALERT_RANK: dict[str, int] = {level: idx for idx, level in enumerate(ALERT_LEVELS)}

# Nip disposition roles emitted by the scope governor.
ROLE_INDEPENDENT = "INDEPENDENT"          # enough own evidence; healthy anchor
ROLE_SHARED_COHORT = "SHARED_COHORT"      # sparse/healthy nip pooled in a compatible cohort
ROLE_PEER_COHORT = "PEER_COHORT"          # several sparse but mutually compatible nips share
ROLE_STANDALONE_SPARSE = "STANDALONE_SPARSE"  # sparse, no peer/anchor; kept with slow alert smoothing
ROLE_LOCAL_DRIFT = "LOCAL_DRIFT"          # moderate drift / long-tail: own cohort, retained+damped
ROLE_LOCAL_GUARD = "LOCAL_GUARD"           # sparse + divergent/degraded: excluded from shared pool
ROLE_ISOLATED_FAULT = "ISOLATED_FAULT"    # hard over-limit / quarantined shard: excluded
ROLE_STALE = "STALE"                      # rule version/revision mismatch: whole batch must freeze


@dataclass(frozen=True)
class ScopeConfig:
    """Tunable thresholds for sharing-scope adjudication and alert stabilization.

    Every knob has a safe default so an unextended ``config/defaults.json`` keeps
    working; values can be overridden per request through the ``scope`` /
    ``alert`` payload blocks.
    """

    # --- sharing scope evidence gates ---
    min_independent_samples: int = 8
    compat_mean_delta: float = 3.0
    compat_residual_limit: float = 8.0
    guard_mean_delta: float = 6.0
    scope_local_residual_limit: float = 8.0
    history_ewma_alpha: float = 0.5

    # --- alert stabilization / anti-flicker ---
    alert_confirm_batches: int = 2
    alert_recover_confirm_batches: int = 3
    alert_hysteresis: float = 0.6
    alert_ewma_alpha: float = 0.7
    alert_sparse_ewma_alpha: float = 0.35
    alert_sparse_min_samples: int = 8
    alert_sparse_min_nips: int = 2
    alert_severe_pred_margin: float = 2.0

    def __post_init__(self) -> None:
        if self.min_independent_samples < 1:
            raise ScopeGovernanceError("min_independent_samples must be >= 1")
        if not (0.0 < self.alert_ewma_alpha <= 1.0 and 0.0 < self.alert_sparse_ewma_alpha <= 1.0):
            raise ScopeGovernanceError("EWMA alphas must lie in (0, 1]")
        if self.alert_confirm_batches < 1 or self.alert_recover_confirm_batches < 1:
            raise ScopeGovernanceError("confirmation counts must be >= 1")
        if self.compat_mean_delta < 0.0 or self.compat_residual_limit < 0.0:
            raise ScopeGovernanceError("compatibility tolerances must be non-negative")

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ScopeConfig":
        if not payload:
            return cls()
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key, value in payload.items():
            if key in known and value is not None:
                kwargs[key] = value
        return cls(**kwargs)

    def with_overrides(self, *overrides: dict[str, Any] | None) -> "ScopeConfig":
        data = {
            key: getattr(self, key)
            for key in self.__dataclass_fields__  # type: ignore[attr-defined]
        }
        for block in overrides:
            if not block:
                continue
            known = set(self.__dataclass_fields__)  # type: ignore[attr-defined]
            for key, value in block.items():
                if key in known and value is not None:
                    data[key] = value
        return ScopeConfig(**data)

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}  # type: ignore[attr-defined]


@dataclass(frozen=True)
class NipScopeAssignment:
    """Adjudicated scope of a single press nip within one batch."""

    nip_id: int
    shard_ids: tuple[str, ...]
    valid_count: int
    role: str
    cohort_id: str | None
    included_in_calibration: bool
    compatible: bool
    mean_dewater: float
    mean_residual: float
    max_abs_z: float
    verdict_action: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    evidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nip_id": self.nip_id,
            "shard_ids": list(self.shard_ids),
            "valid_count": self.valid_count,
            "role": self.role,
            "cohort_id": self.cohort_id,
            "included_in_calibration": self.included_in_calibration,
            "compatible": self.compatible,
            "mean_dewater": round(self.mean_dewater, 6),
            "mean_residual": round(self.mean_residual, 6),
            "max_abs_z": round(self.max_abs_z, 6),
            "verdict_action": self.verdict_action,
            "reasons": list(self.reasons),
            "evidence": {k: round(v, 6) for k, v in self.evidence.items()},
        }


@dataclass(frozen=True)
class CohortScope:
    """A deterministic sharing cohort: nips whose evidence is statistically compatible."""

    cohort_id: str
    anchor_nip_id: int
    nip_ids: tuple[int, ...]
    role: str
    mean_dewater: float
    mean_residual: float
    valid_count: int
    shared: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "anchor_nip_id": self.anchor_nip_id,
            "nip_ids": list(self.nip_ids),
            "role": self.role,
            "mean_dewater": round(self.mean_dewater, 6),
            "mean_residual": round(self.mean_residual, 6),
            "valid_count": self.valid_count,
            "shared": self.shared,
        }


@dataclass(frozen=True)
class SharingScopePlan:
    """The adjudicated sharing scope for one batch and the authoritative filter."""

    batch_id: str
    rule_version: str
    revision: int
    assignments: tuple[NipScopeAssignment, ...]
    cohorts: tuple[CohortScope, ...]
    effective_shard_ids: tuple[str, ...]
    effective_nip_ids: tuple[int, ...]
    excluded_nip_ids: tuple[int, ...]
    sparse_nip_ids: tuple[int, ...]
    isolated_nip_ids: tuple[int, ...]
    local_guard_nip_ids: tuple[int, ...]
    effective_valid_samples: int
    adjudication_rule: str
    config: dict[str, Any]

    @property
    def effective_shard_set(self) -> frozenset[str]:
        return frozenset(self.effective_shard_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "revision": self.revision,
            "adjudication_rule": self.adjudication_rule,
            "effective_shard_ids": list(self.effective_shard_ids),
            "effective_nip_ids": list(self.effective_nip_ids),
            "excluded_nip_ids": list(self.excluded_nip_ids),
            "sparse_nip_ids": list(self.sparse_nip_ids),
            "isolated_nip_ids": list(self.isolated_nip_ids),
            "local_guard_nip_ids": list(self.local_guard_nip_ids),
            "effective_valid_samples": self.effective_valid_samples,
            "cohorts": [c.to_dict() for c in self.cohorts],
            "assignments": [a.to_dict() for a in self.assignments],
            "config": self.config,
        }


@dataclass(frozen=True)
class StableAlert:
    """The in-use (served) alert after hysteresis and confirmation."""

    level: str
    predicted_efficiency_pct: float
    raw_level: str | None
    raw_predicted_efficiency_pct: float | None
    candidate_level: str | None
    candidate_streak: int
    required_confirm: int
    changed: bool
    held: bool
    pending: bool
    sparse_evidence: bool
    smoothed_predicted_eff: float
    observations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "predicted_efficiency_pct": round(self.predicted_efficiency_pct, 6),
            "raw_felt_alert_level": self.raw_level,
            "raw_predicted_efficiency_pct": (
                round(self.raw_predicted_efficiency_pct, 6)
                if self.raw_predicted_efficiency_pct is not None else None
            ),
            "candidate_level": self.candidate_level,
            "candidate_streak": self.candidate_streak,
            "required_confirm": self.required_confirm,
            "changed": self.changed,
            "held": self.held,
            "pending": self.pending,
            "sparse_evidence": self.sparse_evidence,
            "smoothed_predicted_eff": round(self.smoothed_predicted_eff, 6),
            "observations": self.observations,
        }
