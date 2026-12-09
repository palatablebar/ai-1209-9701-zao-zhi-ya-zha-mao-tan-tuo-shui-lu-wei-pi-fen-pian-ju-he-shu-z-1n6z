"""Contracts for micro-batch ridge gradient accumulation and weight updates."""

from dataclasses import dataclass

from felt_dewater_align.felt_shard_sum.contracts import CanonicalSummationEntry


class GradientAccumError(ValueError):
    """Raised when gradient partials violate version pinning or dimension contracts."""


@dataclass(frozen=True)
class GradientStepSpec:
    """Initial model state pinned to a rule version before micro-batch accumulation."""

    step_index: int
    rule_version: str
    revision: int
    weights: tuple[float, ...]
    bias: float


@dataclass(frozen=True)
class MicroBatchGradPartial:
    """Unnormalized weighted gradient entries emitted by a single micro-batch slice."""

    slice_index: int
    shard_id: str
    rule_version: str
    revision: int
    valid_count: int
    weight_sum: float
    grad_entries: tuple[CanonicalSummationEntry, ...]
    loss_terms: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class WeightUpdateResult:
    """Result of canonical gradient reduction, ridge penalty, clipping, and LR decay."""

    rule_version: str
    revision: int
    step_index: int
    prev_weights: tuple[float, ...]
    prev_bias: float
    new_weights: tuple[float, ...]
    new_bias: float
    raw_grad_norm: float
    clipped_grad_norm: float
    effective_lr: float
    mean_squared_loss: float
    ridge_penalty: float
    valid_samples: int
    total_weight: float
    update_digest: str
