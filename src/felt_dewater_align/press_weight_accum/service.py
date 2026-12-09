"""Micro-batch ridge regression gradient accumulation with L2 clipping and LR decay."""

import hashlib
import math
from typing import Sequence

from felt_dewater_align.felt_shard_sum.contracts import CanonicalSummationEntry
from felt_dewater_align.felt_shard_sum.service import FeltShardSumService, compensated_sum
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot
from felt_dewater_align.press_weight_accum.contracts import (
    GradientAccumError,
    GradientStepSpec,
    MicroBatchGradPartial,
    WeightUpdateResult,
)
from felt_dewater_align.vacuum_mask_norm.contracts import MaskedFeatureRecord, NormalizedMicroBatch


class PressWeightAccumService:
    """Accumulates order-invariant ridge gradients across micro-batches and shards."""

    def __init__(self, shard_sum: FeltShardSumService | None = None) -> None:
        self._shard_sum = shard_sum or FeltShardSumService()

    @staticmethod
    def predict_dewatering(features: Sequence[float], weights: Sequence[float], bias: float) -> float:
        dot = compensated_sum(float(w) * float(x) for w, x in zip(weights, features))
        return dot + float(bias)

    def schedule_lr(self, step_index: int, snapshot: RuleVersionSnapshot) -> float:
        return snapshot.base_lr / (1.0 + snapshot.decay_rate * max(0, step_index))

    def compute_micro_batch_gradients(
        self,
        norm_batch: NormalizedMicroBatch,
        step_spec: GradientStepSpec,
        snapshot: RuleVersionSnapshot,
    ) -> MicroBatchGradPartial:
        """Compute unnormalized weighted gradients over valid non-padded records only."""
        if norm_batch.rule_version != snapshot.rule_version or norm_batch.revision != snapshot.revision:
            raise GradientAccumError(
                f"Normalized batch version mismatch: expected ({snapshot.rule_version}, {snapshot.revision}), "
                f"got ({norm_batch.rule_version}, {norm_batch.revision})"
            )
        if step_spec.rule_version != snapshot.rule_version or step_spec.revision != snapshot.revision:
            raise GradientAccumError(
                f"Step spec version mismatch: expected ({snapshot.rule_version}, {snapshot.revision}), "
                f"got ({step_spec.rule_version}, {step_spec.revision})"
            )
        dim = len(snapshot.feature_names)
        if len(step_spec.weights) != dim:
            raise GradientAccumError(f"Expected {dim} weights, got {len(step_spec.weights)}")

        entries: list[CanonicalSummationEntry] = []
        losses: list[tuple[str, float]] = []
        valid_weights: list[float] = []

        for rec in norm_batch.records:
            if not rec.is_valid or rec.effective_weight <= 0.0:
                continue
            pred = self.predict_dewatering(rec.scaled_features, step_spec.weights, step_spec.bias)
            err = pred - rec.target_dewater
            w = rec.effective_weight
            grad_vec = tuple(w * err * x for x in rec.scaled_features) + (w * err,)
            entries.append(
                CanonicalSummationEntry(
                    canonical_key=rec.canonical_key,
                    shard_id=rec.shard_id,
                    nip_id=rec.nip_id,
                    weight=w,
                    features=rec.scaled_features,
                    target=rec.target_dewater,
                    vector=grad_vec,
                )
            )
            losses.append((rec.canonical_key, 0.5 * w * err * err))
            valid_weights.append(w)

        return MicroBatchGradPartial(
            slice_index=norm_batch.slice_index,
            shard_id=norm_batch.shard_id,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            valid_count=len(entries),
            weight_sum=compensated_sum(valid_weights),
            grad_entries=tuple(entries),
            loss_terms=tuple(losses),
        )

    def apply_accumulated_step(
        self,
        partials: Sequence[MicroBatchGradPartial],
        step_spec: GradientStepSpec,
        snapshot: RuleVersionSnapshot,
    ) -> WeightUpdateResult:
        """Reduce micro-batch gradients in canonical order, apply ridge, clip, and decay LR."""
        dim = len(snapshot.feature_names)
        if step_spec.rule_version != snapshot.rule_version or step_spec.revision != snapshot.revision:
            raise GradientAccumError("Step spec version mismatch against active snapshot")

        dedup_entries: dict[str, CanonicalSummationEntry] = {}
        dedup_losses: dict[str, float] = {}
        for part in partials:
            if part.rule_version != snapshot.rule_version or part.revision != snapshot.revision:
                raise GradientAccumError(
                    f"Partial slice {part.slice_index} version mismatch: "
                    f"({part.rule_version}, {part.revision}) != ({snapshot.rule_version}, {snapshot.revision})"
                )
            for entry in part.grad_entries:
                dedup_entries.setdefault(entry.canonical_key, entry)
            for key, lval in part.loss_terms:
                dedup_losses.setdefault(key, lval)

        ordered_keys = sorted(dedup_entries.keys())
        ordered_entries = [dedup_entries[k] for k in ordered_keys]
        total_weight = compensated_sum(item.weight for item in ordered_entries)
        ridge_penalty = 0.5 * snapshot.ridge_alpha * compensated_sum(w * w for w in step_spec.weights)

        if total_weight <= 0.0:
            digest = self._build_digest(snapshot, step_spec.weights, step_spec.bias, 0)
            return WeightUpdateResult(
                rule_version=snapshot.rule_version,
                revision=snapshot.revision,
                step_index=step_spec.step_index,
                prev_weights=step_spec.weights,
                prev_bias=step_spec.bias,
                new_weights=step_spec.weights,
                new_bias=step_spec.bias,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                effective_lr=0.0,
                mean_squared_loss=0.0,
                ridge_penalty=ridge_penalty,
                valid_samples=0,
                total_weight=0.0,
                update_digest=digest,
            )

        grad_sums = self._shard_sum.reduce_canonical_vectors(ordered_entries, dim + 1)
        loss_sum = compensated_sum(dedup_losses[k] for k in ordered_keys)
        mean_loss = loss_sum / total_weight

        raw_grads = [grad_sums[j] / total_weight + snapshot.ridge_alpha * step_spec.weights[j] for j in range(dim)]
        bias_grad = grad_sums[dim] / total_weight
        full_grad = raw_grads + [bias_grad]

        raw_norm = math.sqrt(max(0.0, compensated_sum(g * g for g in full_grad)))
        if raw_norm > snapshot.l2_clip_norm and raw_norm > 0.0:
            clip_scale = snapshot.l2_clip_norm / raw_norm
        else:
            clip_scale = 1.0
        clipped_grad = [g * clip_scale for g in full_grad]
        clipped_norm = raw_norm * clip_scale

        lr = self.schedule_lr(step_spec.step_index, snapshot)
        new_weights = tuple(step_spec.weights[j] - lr * clipped_grad[j] for j in range(dim))
        new_bias = step_spec.bias - lr * clipped_grad[dim]

        digest = self._build_digest(snapshot, new_weights, new_bias, len(ordered_entries))
        return WeightUpdateResult(
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            step_index=step_spec.step_index,
            prev_weights=step_spec.weights,
            prev_bias=step_spec.bias,
            new_weights=new_weights,
            new_bias=new_bias,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            effective_lr=lr,
            mean_squared_loss=mean_loss,
            ridge_penalty=ridge_penalty,
            valid_samples=len(ordered_entries),
            total_weight=total_weight,
            update_digest=digest,
        )

    def accumulate_batches(
        self,
        norm_batches: Sequence[NormalizedMicroBatch],
        step_spec: GradientStepSpec,
        snapshot: RuleVersionSnapshot,
    ) -> WeightUpdateResult:
        """Convenience wrapper accumulating gradients across multiple normalized slices."""
        partials = [self.compute_micro_batch_gradients(nb, step_spec, snapshot) for nb in norm_batches]
        return self.apply_accumulated_step(partials, step_spec, snapshot)

    def compute_record_residuals(
        self,
        records: Sequence[MaskedFeatureRecord],
        weights: Sequence[float],
        bias: float,
    ) -> list[tuple[MaskedFeatureRecord, float, float]]:
        """Return (record, prediction, residual) for valid records."""
        out: list[tuple[MaskedFeatureRecord, float, float]] = []
        for rec in records:
            if not rec.is_valid or rec.effective_weight <= 0.0:
                continue
            pred = self.predict_dewatering(rec.scaled_features, weights, bias)
            out.append((rec, pred, pred - rec.target_dewater))
        return out

    @staticmethod
    def _build_digest(
        snapshot: RuleVersionSnapshot,
        weights: Sequence[float],
        bias: float,
        valid_count: int,
    ) -> str:
        payload = f"{snapshot.rule_version}:{snapshot.revision}:{valid_count}:" + ",".join(
            f"{w:.12g}" for w in list(weights) + [bias]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
