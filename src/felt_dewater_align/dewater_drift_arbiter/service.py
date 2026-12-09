"""Cross-batch drift gate, outlier shard quarantine, and felt-replacement threshold arbiter."""

import math
from typing import Sequence

from felt_dewater_align.dewater_drift_arbiter.contracts import (
    ArbitrationDecision,
    ShardTelemetrySummary,
    ShardVerdict,
)
from felt_dewater_align.felt_shard_sum.contracts import AlignedReductionResult
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot
from felt_dewater_align.press_weight_accum.contracts import WeightUpdateResult


class DewaterDriftArbiterService:
    """Evaluates shard drift, numerical parity, and press-felt replacement thresholds."""

    def build_shard_summaries(
        self,
        reduction: AlignedReductionResult | None,
        shard_diagnostics: Sequence[dict[str, object]],
    ) -> list[ShardTelemetrySummary]:
        """Build typed shard telemetry summaries from aligned reduction and per-shard diagnostics."""
        summaries: list[ShardTelemetrySummary] = []
        per_nip_means = reduction.per_nip_target_means if reduction is not None else {}
        fallback_mean = reduction.target_mean if reduction is not None else 0.0
        fallback_version = reduction.rule_version if reduction is not None else None
        fallback_revision = reduction.revision if reduction is not None else None
        for item in shard_diagnostics:
            nip_id = int(item["nip_id"])
            raw_mean = item.get("mean_dewater")
            mean_dewater = float(raw_mean) if raw_mean is not None else per_nip_means.get(nip_id, fallback_mean)
            summaries.append(
                ShardTelemetrySummary(
                    shard_id=str(item["shard_id"]),
                    nip_id=nip_id,
                    valid_count=int(item.get("valid_count", 0)),
                    sentinel_count=int(item.get("sentinel_count", 0)),
                    padding_count=int(item.get("padding_count", 0)),
                    mean_dewater=mean_dewater,
                    mean_residual=float(item.get("mean_residual", 0.0)),
                    max_abs_z=float(item.get("max_abs_z", 0.0)),
                    rule_version=str(item.get("rule_version", fallback_version or "v1.0.0")),
                    revision=int(item.get("revision", fallback_revision or 1)),
                )
            )
        return summaries

    def evaluate_shard(
        self,
        summary: ShardTelemetrySummary,
        snapshot: RuleVersionSnapshot,
    ) -> ShardVerdict:
        """Arbitrate ACCEPT / DOWNWEIGHT / QUARANTINE / FROZEN_STALE for a shard."""
        if summary.rule_version != snapshot.rule_version or summary.revision != snapshot.revision:
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="FROZEN_STALE",
                assigned_weight_factor=0.0,
                reason=f"stale version ({summary.rule_version}, rev={summary.revision}) != active ({snapshot.rule_version}, rev={snapshot.revision})",
            )

        if not (math.isfinite(summary.mean_dewater) and math.isfinite(summary.mean_residual) and math.isfinite(summary.max_abs_z)):
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="QUARANTINE",
                assigned_weight_factor=0.0,
                reason="non-finite telemetry summary",
            )

        if summary.valid_count == 0 and summary.sentinel_count > 0:
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="QUARANTINE",
                assigned_weight_factor=0.0,
                reason="shard contains only missing sentinels",
            )

        if summary.sentinel_count > summary.valid_count and summary.sentinel_count >= 2:
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="QUARANTINE",
                assigned_weight_factor=0.0,
                reason="excessive missing sentinel ratio",
            )

        hard_limit = snapshot.drift_z_limit * 1.5
        if summary.max_abs_z > hard_limit or abs(summary.mean_residual) > 15.0:
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="QUARANTINE",
                assigned_weight_factor=0.0,
                reason=f"severe outlier drift (z={summary.max_abs_z:.2f}, residual={summary.mean_residual:.2f})",
            )

        if summary.max_abs_z > snapshot.drift_z_limit:
            return ShardVerdict(
                shard_id=summary.shard_id,
                nip_id=summary.nip_id,
                action="DOWNWEIGHT",
                assigned_weight_factor=0.25,
                reason=f"moderate long-tail drift (z={summary.max_abs_z:.2f})",
            )

        return ShardVerdict(
            shard_id=summary.shard_id,
            nip_id=summary.nip_id,
            action="ACCEPT",
            assigned_weight_factor=1.0,
            reason="within nominal press window",
        )

    def score_nip_health(
        self,
        summaries: Sequence[ShardTelemetrySummary],
        verdicts: Sequence[ShardVerdict],
        snapshot: RuleVersionSnapshot,
    ) -> dict[int, float]:
        """Per-nip felt health score (0..100) for every shard/nip in the batch.

        The map is a diagnostic surface covering the FULL batch (including
        isolated zones); the aggregate alert instead uses the scope-consistent
        accepted set inside :meth:`arbitrate`.
        """
        nip_scores: dict[int, float] = {}
        for summary, verdict in zip(summaries, verdicts):
            base_score = max(
                0.0,
                min(100.0, (summary.mean_dewater / max(snapshot.felt_watch_threshold, 1.0)) * 80.0),
            )
            if verdict.action == "QUARANTINE":
                base_score = min(base_score, 25.0)
            elif verdict.action == "DOWNWEIGHT":
                base_score *= 0.85
            nip_scores[summary.nip_id] = round(base_score, 2)
        return nip_scores

    def arbitrate(
        self,
        batch_id: str,
        reduction: AlignedReductionResult,
        update_result: WeightUpdateResult,
        shard_summaries: Sequence[ShardTelemetrySummary],
        snapshot: RuleVersionSnapshot,
        observed_parity_diff: float = 0.0,
    ) -> ArbitrationDecision:
        """Produce final commit gate decision and press-felt replacement threshold alert."""
        version_ok = (
            reduction.rule_version == snapshot.rule_version
            and reduction.revision == snapshot.revision
            and update_result.rule_version == snapshot.rule_version
            and update_result.revision == snapshot.revision
        )
        finite_ok = (
            all(math.isfinite(w) for w in update_result.new_weights)
            and math.isfinite(update_result.new_bias)
            and math.isfinite(update_result.mean_squared_loss)
        )
        parity_ok = version_ok and finite_ok and math.isfinite(observed_parity_diff) and abs(observed_parity_diff) <= 1e-9

        verdicts = [self.evaluate_shard(s, snapshot) for s in shard_summaries]
        quarantined = tuple(v.shard_id for v in verdicts if v.action == "QUARANTINE")
        downweighted = tuple(v.shard_id for v in verdicts if v.action == "DOWNWEIGHT")
        stale_shards = [v for v in verdicts if v.action == "FROZEN_STALE"]

        max_z = max((s.max_abs_z for s in shard_summaries if math.isfinite(s.max_abs_z)), default=0.0)
        accepted_or_dw = [v for v in verdicts if v.action in {"ACCEPT", "DOWNWEIGHT"}]

        if stale_shards or not version_ok:
            commit_allowed = False
            reason = "stale rule version or revision mismatch detected"
        elif not parity_ok:
            commit_allowed = False
            reason = f"cross-batch parity check failed (diff={observed_parity_diff:.3e})"
        elif verdicts and not accepted_or_dw:
            commit_allowed = False
            reason = "all press shards quarantined"
        elif update_result.valid_samples == 0:
            commit_allowed = False
            reason = "no valid non-padded samples in batch"
        else:
            commit_allowed = True
            reason = "batch passed parity and drift arbitration"

        weighted_eff_num = 0.0
        weighted_eff_den = 0.0
        nip_scores = self.score_nip_health(shard_summaries, verdicts, snapshot)
        for summary, verdict in zip(shard_summaries, verdicts):
            if verdict.assigned_weight_factor > 0.0 and summary.valid_count > 0:
                w = verdict.assigned_weight_factor * summary.valid_count
                weighted_eff_num += w * summary.mean_dewater
                weighted_eff_den += w

        if weighted_eff_den > 0.0:
            predicted_eff = weighted_eff_num / weighted_eff_den
        else:
            predicted_eff = reduction.target_mean if reduction.total_valid_count > 0 else 0.0

        if not nip_scores and reduction.per_nip_target_means:
            for nip_id, mean_d in reduction.per_nip_target_means.items():
                nip_scores[nip_id] = round(max(0.0, min(100.0, (mean_d / max(snapshot.felt_watch_threshold, 1.0)) * 80.0)), 2)

        if predicted_eff <= 0.0 and update_result.valid_samples == 0:
            alert_level = "WATCH"
        elif predicted_eff < snapshot.felt_replace_threshold:
            alert_level = "REPLACE_FELT"
        elif predicted_eff < snapshot.felt_watch_threshold:
            alert_level = "WATCH"
        else:
            alert_level = "NORMAL"

        return ArbitrationDecision(
            batch_id=batch_id,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            parity_ok=parity_ok,
            commit_allowed=commit_allowed,
            felt_alert_level=alert_level,
            predicted_efficiency_pct=round(predicted_eff, 6),
            max_shard_drift_z=round(max_z, 6),
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_verdicts=tuple(verdicts),
            nip_health_scores=nip_scores,
            reason=reason,
        )
