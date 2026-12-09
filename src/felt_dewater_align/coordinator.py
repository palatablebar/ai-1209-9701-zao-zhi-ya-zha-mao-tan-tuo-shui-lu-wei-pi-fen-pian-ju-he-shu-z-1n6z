"""Top-level pipeline coordinator wiring the seven press dewatering subpackages.

The coordinator owns the *serving* model state and the cross-batch alert state.
Since the scope-governance upgrade every batch follows one consistent path:

parse/window -> mask/normalize -> full-batch shard diagnostics -> arbitration
verdicts -> :class:`SharingScopePlan` -> scope-filtered reduction + gradient
update -> scope-consistent raw alert -> :class:`AlertStabilizer` -> ledger commit.

The weight update and the raw batch alert always consume the same adjudicated
effective reading set.  Failed optimistic locks and fully-invalid batches never
touch the served prediction/alert (the stabilizer is only advanced after the
effective observation is staged and the ledger commit succeeds).
"""

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from felt_dewater_align.dewater_drift_arbiter.service import DewaterDriftArbiterService
from felt_dewater_align.felt_shard_sum.service import FeltShardSumService
from felt_dewater_align.nip_batch_loader.contracts import TimeWindowSpec
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService
from felt_dewater_align.nip_parity_bench.service import NipParityBenchService, default_snapshot
from felt_dewater_align.press_ckpt_ledger.contracts import (
    LedgerValidationError,
    RuleVersionSnapshot,
    VersionConflictError,
)
from felt_dewater_align.press_ckpt_ledger.service import PressCkptLedgerService
from felt_dewater_align.press_scope_governance import (
    AlertStabilizer,
    NipScopeGovernor,
    NipScopeHistory,
    ScopeConfig,
    SharingScopePlan,
    StableAlert,
)
from felt_dewater_align.press_weight_accum.contracts import GradientStepSpec
from felt_dewater_align.press_weight_accum.service import PressWeightAccumService
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService


def load_defaults_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default rule version parameters and initial weights from config/defaults.json."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    snap = default_snapshot()
    return {**snap.to_dict(), "initial_weights": [0.85, -0.35, 0.55, 0.42, 0.65], "initial_bias": 19.5}


class PressCoordinator:
    """Orchestrates end-to-end press felt dewatering ingestion, alignment, arbitration, and commits."""

    def __init__(self, db_path: str | Path | None = None, config_path: str | Path | None = None) -> None:
        cfg = load_defaults_config(config_path)
        resolved_db = db_path or os.environ.get("FELT_DB_PATH") or ":memory:"
        self.ledger = PressCkptLedgerService(
            db_path=resolved_db,
            initial_snapshot=RuleVersionSnapshot.from_dict(cfg),
            initial_weights=cfg["initial_weights"],
            initial_bias=float(cfg["initial_bias"]),
        )
        self.loader = NipBatchLoaderService()
        self.norm = VacuumMaskNormService()
        self.shard_sum = FeltShardSumService()
        self.accum = PressWeightAccumService(self.shard_sum)
        self.arbiter = DewaterDriftArbiterService()
        self.bench = NipParityBenchService()

        self.scope_config = ScopeConfig.from_dict(cfg)
        self.scope_governor = NipScopeGovernor()
        self.nip_scope_history = NipScopeHistory(alpha=float(cfg.get("scope_history_ewma_alpha", 0.5)))
        self.alert_stabilizer = AlertStabilizer(
            self.scope_config, initial_level="NORMAL", initial_predicted_eff=float(cfg["initial_bias"])
        )
        self._last_alert_level = "NORMAL"
        self._last_predicted_eff = float(cfg["initial_bias"])
        self._last_scope_plan: SharingScopePlan | None = None
        self._last_stable_alert: StableAlert | None = None
        # Serialize the read-compute-commit critical section so concurrent callers
        # deterministically hit the optimistic revision gate instead of racing the
        # in-memory alert state.  The CLI bench path bypasses the coordinator.
        self._process_lock = threading.RLock()

    def close(self) -> None:
        self.ledger.close()

    def get_state(self) -> dict[str, object]:
        snap = self.ledger.get_active_snapshot()
        ckpt = self.ledger.get_latest_checkpoint(snap.rule_version)
        return {
            "rule_version": snap.rule_version,
            "revision": snap.revision,
            "checkpoint_id": ckpt.checkpoint_id,
            "step_index": ckpt.step_index,
            "weights": list(ckpt.weights),
            "bias": ckpt.bias,
            "accum_samples": ckpt.accum_samples,
            "accum_digest": ckpt.accum_digest,
            "felt_alert_level": self._last_alert_level,
            "predicted_efficiency_pct": self._last_predicted_eff,
            "alert_stability": self.alert_stabilizer.snapshot(),
            "alert_state": self.alert_stabilizer.snapshot(),
            "scope": self._last_scope_plan.to_dict() if self._last_scope_plan is not None else None,
            "sharing_scope": self._last_scope_plan.to_dict() if self._last_scope_plan is not None else None,
            "nip_scope_history": self.nip_scope_history.to_dict(),
        }

    def get_scope_state(self) -> dict[str, object]:
        """Return the latest adjudicated sharing scope and stable alert state."""
        return {
            "alert": self.alert_stabilizer.snapshot(),
            "alert_state": self.alert_stabilizer.snapshot(),
            "scope": self._last_scope_plan.to_dict() if self._last_scope_plan is not None else None,
            "sharing_scope": self._last_scope_plan.to_dict() if self._last_scope_plan is not None else None,
            "nip_scope_history": self.nip_scope_history.to_dict(),
            "scope_config": self.scope_config.to_dict(),
        }

    def get_audit(self, limit: int = 50) -> dict[str, object]:
        snap = self.ledger.get_active_snapshot()
        return {
            "active_rule_version": snap.rule_version,
            "active_revision": snap.revision,
            "batches": self.ledger.list_batches(limit=limit),
            "audit_events": self.ledger.list_audit_events(limit=limit),
        }

    def process_batch(self, payload: dict[str, object]) -> dict[str, object]:
        with self._process_lock:
            return self._process_batch_locked(payload)

    def _process_batch_locked(self, payload: dict[str, object]) -> dict[str, object]:
        batch_id = str(payload.get("batch_id") or "").strip()
        if not batch_id:
            raise LedgerValidationError("batch_id is required")
        idempotency_key = str(payload.get("idempotency_key") or batch_id).strip()
        raw_readings = payload.get("readings") or []
        if not isinstance(raw_readings, list) or not raw_readings:
            raise LedgerValidationError("readings must be a non-empty list")

        snap = self.ledger.get_active_snapshot()
        ckpt = self.ledger.get_latest_checkpoint(snap.rule_version)
        pin_rev = snap.revision if payload.get("expected_revision") is None else int(payload["expected_revision"])
        pin_ver = snap.rule_version if payload.get("rule_version") is None else str(payload["rule_version"])
        # Optimistic conflict is raised BEFORE any serving state is touched.
        if pin_ver != snap.rule_version or pin_rev != snap.revision:
            raise VersionConflictError(
                f"Submitted ({pin_ver}, rev={pin_rev}) != active ({snap.rule_version}, rev={snap.revision})"
            )

        scope_overrides = payload.get("scope") if isinstance(payload.get("scope"), dict) else None
        alert_overrides = payload.get("alert") if isinstance(payload.get("alert"), dict) else None
        scope_cfg = self.scope_config.with_overrides(scope_overrides, alert_overrides)

        readings = self.loader.parse_batch(raw_readings, default_batch_id=batch_id)
        win_cfg = payload.get("window")
        window = TimeWindowSpec(
            str(win_cfg.get("window_id") or f"win-{batch_id}"), int(win_cfg["start_ms"]),
            int(win_cfg["end_ms"]), int(win_cfg.get("allow_late_ms", 0)),
        ) if isinstance(win_cfg, dict) else None

        ingestion = self.loader.slice_micro_batches(
            readings, micro_batch_size=int(payload.get("micro_batch_size", 4)),
            batch_id=batch_id, window=window, pad_to_multiple=bool(payload.get("pad_to_multiple", False)), shard_by_key=True,
        )
        norm_batches = self.norm.normalize_slices(ingestion.slices, snapshot=snap)

        # Full-batch per-shard diagnostics against the checkpoint that the update
        # will start from; these drive the safety verdicts and scope adjudication.
        diags = self._summarize_shards(norm_batches, ckpt.weights, ckpt.bias, snap)
        full_summaries = self.arbiter.build_shard_summaries(None, diags)
        full_verdicts = [self.arbiter.evaluate_shard(summary, snap) for summary in full_summaries]

        plan = self.scope_governor.resolve_plan(
            batch_id, full_summaries, full_verdicts, snap, scope_cfg, self.nip_scope_history
        )

        # The effective batch is exactly the adjudicated scope.  Slices are
        # shard-partitioned (shard_by_key=True), so filtering whole normalized
        # slices is O(slices) and shares record objects with the full pass.
        effective_shard_set = plan.effective_shard_set
        effective_batches = [nb for nb in norm_batches if nb.shard_id in effective_shard_set]

        by_shard: dict[str, list] = {}
        for nb in effective_batches:
            by_shard.setdefault(nb.shard_id, []).append(nb)
        eff_partials = [
            self.shard_sum.build_shard_partial(batches, snap, shard_id=sid)
            for sid, batches in sorted(by_shard.items())
        ]
        eff_reduction = self.shard_sum.reduce_shards(eff_partials, snap)

        step_spec = GradientStepSpec(ckpt.step_index, snap.rule_version, snap.revision, ckpt.weights, ckpt.bias)
        update = self.accum.accumulate_batches(effective_batches, step_spec, snap)

        # The raw alert is computed on the SAME effective readings as the weights.
        eff_summaries = [s for s in full_summaries if s.shard_id in effective_shard_set]
        decision = self.arbiter.arbitrate(batch_id, eff_reduction, update, eff_summaries, snap)

        full_quarantined = tuple(v.shard_id for v in full_verdicts if v.action == "QUARANTINE")
        full_downweighted = tuple(v.shard_id for v in full_verdicts if v.action == "DOWNWEIGHT")
        full_stale = [v for v in full_verdicts if v.action == "FROZEN_STALE"]
        full_nip_scores = self.arbiter.score_nip_health(full_summaries, full_verdicts, snap)

        if full_stale:
            commit_allowed = False
            block_reason = "stale rule version or revision mismatch detected"
        elif not decision.commit_allowed:
            commit_allowed = False
            block_reason = decision.reason
        else:
            commit_allowed = True
            block_reason = decision.reason
        commit_status = "COMMITTED" if commit_allowed else "QUARANTINED"

        # Advance the stabilizer only for an effective, committable batch.  The
        # state transition is staged so a ledger conflict can roll it back.
        state_backup = self.alert_stabilizer.export_state() if commit_allowed else None
        if commit_allowed:
            stable = self.alert_stabilizer.observe(
                decision.felt_alert_level,
                decision.predicted_efficiency_pct,
                snap,
                effective_samples=update.valid_samples,
                effective_nips=len(plan.effective_nip_ids),
                config=scope_cfg,
            )
        else:
            stable = self.alert_stabilizer.hold()

        served_pred = round(stable.predicted_efficiency_pct, 6)
        metrics = {
            "valid_samples": update.valid_samples,
            "mean_squared_loss": update.mean_squared_loss,
            "felt_alert_level": stable.level,
            "predicted_efficiency_pct": served_pred,
            "raw_felt_alert_level": decision.felt_alert_level,
            "raw_predicted_efficiency_pct": decision.predicted_efficiency_pct,
            "alert_held": stable.held and not stable.changed,
            "alert_pending": stable.pending,
            "rejected_future": ingestion.rejected_future,
            "effective_nip_ids": list(plan.effective_nip_ids),
            "excluded_nip_ids": list(plan.excluded_nip_ids),
            "scope_cohorts": [c.cohort_id for c in plan.cohorts],
        }

        try:
            outcome = self.ledger.commit_batch(
                batch_id=batch_id, idempotency_key=idempotency_key, rule_version=snap.rule_version,
                expected_revision=pin_rev,
                checkpoint_weights=update.new_weights, checkpoint_bias=update.new_bias,
                step_index=ckpt.step_index + (1 if commit_allowed else 0),
                accum_samples=ckpt.accum_samples + update.valid_samples,
                accum_digest=eff_reduction.canonical_digest,
                metrics=metrics,
                status=commit_status,
            )
        except Exception:
            if state_backup is not None:
                self.alert_stabilizer.restore_state(state_backup)
            raise

        # An idempotent replay is not a new observation: restore the alert state
        # so retries cannot accumulate confirmation counts.
        if outcome.deduplicated and state_backup is not None:
            self.alert_stabilizer.restore_state(state_backup)
            stable = self.alert_stabilizer.hold()
            served_pred = round(stable.predicted_efficiency_pct, 6)
        elif commit_allowed and not outcome.deduplicated:
            self._last_alert_level = stable.level
            self._last_predicted_eff = served_pred
            self._last_stable_alert = stable
            for assignment in plan.assignments:
                if assignment.included_in_calibration:
                    self.nip_scope_history.observe(
                        assignment.nip_id, assignment.mean_dewater,
                        assignment.valid_count, assignment.max_abs_z,
                    )

        self._last_scope_plan = plan
        return {
            "batch_id": batch_id, "status": outcome.batch_entry.status, "deduplicated": outcome.deduplicated,
            "rule_version": snap.rule_version, "new_revision": outcome.new_revision,
            "accepted_valid": ingestion.accepted_valid, "padding_slots": ingestion.padding_slots,
            "rejected_future": ingestion.rejected_future,
            "canonical_digest": eff_reduction.canonical_digest,
            "new_weights": list(outcome.checkpoint.weights), "new_bias": outcome.checkpoint.bias,
            "felt_alert_level": self._last_alert_level,
            "predicted_efficiency_pct": self._last_predicted_eff,
            "raw_felt_alert_level": decision.felt_alert_level,
            "raw_predicted_efficiency_pct": decision.predicted_efficiency_pct,
            "alert_stability": stable.to_dict(),
            "alert_state": stable.to_dict(),
            "quarantined_shards": full_quarantined, "downweighted_shards": full_downweighted,
            "nip_health_scores": full_nip_scores,
            "effective_nip_health_scores": decision.nip_health_scores,
            "scope": plan.to_dict(),
            "sharing_scope": plan.to_dict(),
            "reason": block_reason,
        }

    def _summarize_shards(self, norm_batches: list, weights: tuple[float, ...], bias: float, snap: RuleVersionSnapshot) -> list[dict[str, object]]:
        grouped: dict[str, list] = {}
        for nb in norm_batches:
            grouped.setdefault(nb.shard_id, []).append(nb)
        diags: list[dict[str, object]] = []
        for shard_id in sorted(grouped.keys()):
            batches = grouped[shard_id]
            valid_recs = [r for nb in batches for r in nb.records if r.is_valid]
            sentinel_cnt = sum(nb.stats.sentinel_isolated + nb.stats.non_finite_isolated for nb in batches)
            padding_cnt = sum(nb.stats.padding_masked for nb in batches)
            nip_id = valid_recs[0].nip_id if valid_recs else (batches[0].records[0].nip_id if batches[0].records else 1)
            residuals = self.accum.compute_record_residuals(valid_recs, weights, bias)
            diags.append({
                "shard_id": shard_id, "nip_id": nip_id, "valid_count": len(valid_recs),
                "sentinel_count": sentinel_cnt, "padding_count": padding_cnt,
                "mean_dewater": (math.fsum(r.target_dewater for r in valid_recs) / len(valid_recs)) if valid_recs else 0.0,
                "mean_residual": (math.fsum(res for _, _, res in residuals) / len(residuals)) if residuals else 0.0,
                "max_abs_z": max((max(abs(z) for z in r.scaled_features) for r in valid_recs), default=0.0),
                "rule_version": snap.rule_version, "revision": snap.revision,
            })
        return diags

    def rollback_policy(self, payload: dict[str, object]) -> dict[str, object]:
        target_version = str(payload.get("target_rule_version") or "").strip()
        if not target_version:
            raise LedgerValidationError("target_rule_version is required")
        snap = self.ledger.get_active_snapshot()
        expected_rev = snap.revision if payload.get("expected_revision") is None else int(payload["expected_revision"])
        outcome = self.ledger.rollback_to_version(target_version, expected_revision=expected_rev, reason=str(payload.get("reason") or "manual policy rollback"))
        # A rule switch restores a different checkpoint lineage; the serving
        # alert state is re-anchored to the restored checkpoint bias so stale
        # smoothed evidence cannot leak across rule versions.
        restored_bias = float(outcome.restored_checkpoint.bias)
        self.alert_stabilizer = AlertStabilizer(self.scope_config, initial_level="NORMAL", initial_predicted_eff=restored_bias)
        self._last_alert_level = "NORMAL"
        self._last_predicted_eff = restored_bias
        self.nip_scope_history = NipScopeHistory(alpha=self.scope_config.history_ewma_alpha)
        return {
            "active_rule_version": outcome.active_snapshot.rule_version, "new_revision": outcome.new_revision,
            "restored_checkpoint_id": outcome.restored_checkpoint.checkpoint_id,
            "frozen_batch_count": outcome.frozen_batch_count, "frozen_checkpoint_count": outcome.frozen_checkpoint_count,
            "reason": outcome.reason,
        }

    def run_demo(self) -> dict[str, object]:
        res_b1 = self.process_batch({
            "batch_id": "demo-b1", "idempotency_key": "demo-b1-key", "micro_batch_size": 4, "pad_to_multiple": True,
            "readings": [self._reading_to_dict(r) for r in self.bench.generate_synthetic_readings(24, batch_id="demo-b1")],
        })
        snap_v1 = self.ledger.get_active_snapshot()
        snap_v2 = RuleVersionSnapshot.from_dict({**snap_v1.to_dict(), "rule_version": "v1.1.0", "ridge_alpha": 0.1})
        reg_v2 = self.ledger.register_rule_version(snap_v2, expected_revision=snap_v1.revision, activate=True)
        res_b2 = self.process_batch({
            "batch_id": "demo-b2", "idempotency_key": "demo-b2-key", "micro_batch_size": 4,
            "readings": [self._reading_to_dict(r) for r in self.bench.generate_synthetic_readings(16, batch_id="demo-b2", seed=99)],
        })
        rb = self.rollback_policy({"target_rule_version": "v1.0.0", "expected_revision": reg_v2.revision + 1, "reason": "demo verification rollback"})
        return {"batch_1": res_b1, "batch_2_v2": res_b2, "rollback": rb, "final_state": self.get_state()}

    def run_bench(self, items: int = 1500, batch_size: int = 50) -> dict[str, object]:
        return self.bench.run_linear_bench(items=items, batch_size=batch_size).to_dict()

    def run_fault_replay(self) -> dict[str, object]:
        return self.bench.run_fault_replay().to_dict()

    def run_scope_replay(self) -> dict[str, object]:
        """Deterministic end-to-end probe for scope isolation, alert stability, and hold semantics."""
        from felt_dewater_align.dewater_drift_arbiter.contracts import ShardTelemetrySummary

        report: dict[str, object] = {"checks": {}}

        def healthy_readings(batch_id: str, n_per_nip: int = 10) -> list[dict[str, object]]:
            rows: list[dict[str, object]] = []
            idx = 0
            for nip in (1, 2, 3):
                for k in range(n_per_nip):
                    rows.append({
                        "sample_id": f"{batch_id}-n{nip}-s{k}", "batch_id": batch_id, "shard_id": f"nip-{nip}",
                        "nip_id": nip, "sensor_id": f"UHLE-{nip}A", "timestamp_ms": 1_700_000_000_000 + idx * 100,
                        "sample_seq": idx, "vacuum_kpa": 60.0 + (k % 3 - 1) * 0.4,
                        "machine_speed_mpm": 1250.0, "nip_load_knm": 85.0, "moisture_in_pct": 62.0,
                        "felt_perm_cfm": 48.0, "dewater_rate_pct": 19.6 + (k % 2) * 0.1,
                        "sample_weight": 1.0,
                    })
                    idx += 1
            return rows

        def extreme_readings(batch_id: str, nip: int = 4, count: int = 6) -> list[dict[str, object]]:
            return [{
                "sample_id": f"{batch_id}-bad-{k}", "batch_id": batch_id, "shard_id": f"nip-{nip}",
                "nip_id": nip, "sensor_id": f"UHLE-{nip}A", "timestamp_ms": 1_700_000_001_000 + k * 100,
                "sample_seq": 100 + k, "vacuum_kpa": 320.0, "machine_speed_mpm": 2600.0,
                "nip_load_knm": 320.0, "moisture_in_pct": 88.0, "felt_perm_cfm": 99.0,
                "dewater_rate_pct": 0.0, "sample_weight": 1.0,
            } for k in range(count)]

        # (1) Over-limit mixed batch (micro-batched) == normal-only whole batch.
        mix = PressCoordinator(db_path=":memory:")
        normal = healthy_readings("scope-normal")
        mixed_payload = {"batch_id": "scope-mixed", "micro_batch_size": 4,
                         "readings": normal + extreme_readings("scope-mixed")}
        normal_payload = {"batch_id": "scope-normal", "micro_batch_size": 100, "readings": normal}
        r_mix = mix.process_batch(mixed_payload)
        clean = PressCoordinator(db_path=":memory:")
        r_clean = clean.process_batch(normal_payload)
        w_diff = max(abs(a - b) for a, b in zip(r_mix["new_weights"], r_clean["new_weights"]))
        b_diff = abs(r_mix["new_bias"] - r_clean["new_bias"])
        eq_ok = w_diff <= 1e-12 and b_diff <= 1e-12
        alert_eq = (r_mix["raw_felt_alert_level"] == r_clean["raw_felt_alert_level"]
                    and abs(r_mix["raw_predicted_efficiency_pct"] - r_clean["raw_predicted_efficiency_pct"]) <= 1e-9
                    and r_mix["felt_alert_level"] == r_clean["felt_alert_level"])
        scope_ok = set(r_mix["scope"]["effective_nip_ids"]) == {1, 2, 3} and r_mix["scope"]["isolated_nip_ids"] == [4]
        report["checks"]["overlimit_equivalence"] = {"passed": eq_ok and alert_eq and scope_ok,
                                                     "max_weight_diff": w_diff, "bias_diff": b_diff,
                                                     "raw_alert_mixed": r_mix["raw_felt_alert_level"],
                                                     "raw_alert_clean": r_clean["raw_felt_alert_level"],
                                                     "scope": r_mix["scope"]["adjudication_rule"]}
        mix.close(); clean.close()

        # (2) Sparse alternating batches must not flip the serving alert.
        flick = PressCoordinator(db_path=":memory:")
        served_levels: list[str] = []

        def sparse_batch(batch_id: str, target: float) -> dict[str, object]:
            rows = []
            for nip in (1, 2):
                for k in range(2):
                    rows.append({
                        "sample_id": f"{batch_id}-n{nip}-{k}", "batch_id": batch_id, "shard_id": f"nip-{nip}",
                        "nip_id": nip, "sensor_id": f"UHLE-{nip}A",
                        "timestamp_ms": 1_700_000_010_000 + len(served_levels) * 1000 + nip * 10 + k,
                        "sample_seq": k, "vacuum_kpa": 60.0, "machine_speed_mpm": 1250.0,
                        "nip_load_knm": 85.0, "moisture_in_pct": 62.0, "felt_perm_cfm": 48.0,
                        "dewater_rate_pct": target, "sample_weight": 1.0,
                    })
            return {"batch_id": batch_id, "micro_batch_size": 4, "readings": rows}

        sequence = [16.0, 20.0, 16.0, 20.0, 16.0]
        for i, target in enumerate(sequence):
            res = flick.process_batch(sparse_batch(f"flick-{i}", target))
            served_levels.append(res["felt_alert_level"])
        alternating_held = all(level == "NORMAL" for level in served_levels)
        w1 = flick.process_batch(sparse_batch("flick-w1", 16.0))
        w2 = flick.process_batch(sparse_batch("flick-w2", 16.0))
        sustained_watch = w2["felt_alert_level"] == "WATCH"
        report["checks"]["sparse_flicker_stable"] = {
            "passed": alternating_held and sustained_watch, "served_levels_alternating": served_levels,
            "after_sustained_watch": w2["felt_alert_level"],
            "stability": w2["alert_stability"],
        }

        # (3) Optimistic conflict leaves serving state untouched.
        before = flick.get_state()
        conflict_raised = False
        try:
            flick.process_batch({"batch_id": "conflict-b", "expected_revision": 999,
                                 "readings": healthy_readings("conflict")[:4]})
        except VersionConflictError:
            conflict_raised = True
        after = flick.get_state()
        conflict_hold_ok = (
            conflict_raised and after["felt_alert_level"] == before["felt_alert_level"]
            and after["predicted_efficiency_pct"] == before["predicted_efficiency_pct"]
            and after["revision"] == before["revision"]
        )
        report["checks"]["conflict_holds_serving_state"] = {"passed": conflict_hold_ok,
                                                             "conflict_raised": conflict_raised}

        # (4) Whole-batch invalidation leaves prediction/alert and weights untouched.
        bad_all = PressCoordinator(db_path=":memory:")
        good = bad_all.process_batch({"batch_id": "good-before-bad", "micro_batch_size": 6,
                                      "readings": healthy_readings("good-before-bad", n_per_nip=6)})
        state_before_bad = bad_all.get_state()
        bad_res = bad_all.process_batch({"batch_id": "all-extreme", "micro_batch_size": 4,
                                         "readings": extreme_readings("all-extreme", nip=1, count=4)
                                         + extreme_readings("all-extreme", nip=2, count=4)
                                         + extreme_readings("all-extreme", nip=3, count=4)
                                         + extreme_readings("all-extreme", nip=4, count=4)})
        state_after_bad = bad_all.get_state()
        invalid_hold_ok = (
            bad_res["status"] == "QUARANTINED"
            and state_after_bad["felt_alert_level"] == state_before_bad["felt_alert_level"]
            and state_after_bad["predicted_efficiency_pct"] == state_before_bad["predicted_efficiency_pct"]
            and list(state_after_bad["weights"]) == list(state_before_bad["weights"])
            and state_after_bad["bias"] == state_before_bad["bias"]
        )
        report["checks"]["all_invalid_holds_serving_state"] = {
            "passed": invalid_hold_ok, "status": bad_res["status"], "reason": bad_res["reason"],
            "alert_before": state_before_bad["felt_alert_level"],
            "alert_after": state_after_bad["felt_alert_level"],
        }
        flick.close(); bad_all.close()

        # (5) Governor sharing-scope adjudication on typed summaries.
        gov = NipScopeGovernor()
        snap = default_snapshot()
        summaries = [
            ShardTelemetrySummary("nip-1", 1, 3, 0, 0, 20.0, 0.2, 1.0, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 12, 0, 0, 20.2, 0.1, 1.2, "v1.0.0", 1),
            ShardTelemetrySummary("nip-3", 3, 2, 0, 0, 19.9, -0.1, 0.8, "v1.0.0", 1),
            ShardTelemetrySummary("nip-4", 4, 2, 0, 0, 11.0, 9.2, 1.1, "v1.0.0", 1),
            ShardTelemetrySummary("nip-5", 5, 6, 0, 0, 48.0, 22.0, 9.5, "v1.0.0", 1),
        ]
        verdicts = [DewaterDriftArbiterService().evaluate_shard(s, snap) for s in summaries]
        plan = gov.resolve_plan("scope-adj", summaries, verdicts, snap)
        roles = {a.nip_id: a.role for a in plan.assignments}
        adj_ok = (
            roles[2] == "INDEPENDENT" and roles[1] == "SHARED_COHORT" and roles[3] == "SHARED_COHORT"
            and roles[4] == "LOCAL_GUARD" and roles[5] == "ISOLATED_FAULT"
            and set(plan.effective_nip_ids) == {1, 2, 3}
        )
        report["checks"]["sharing_scope_adjudication"] = {
            "passed": adj_ok, "roles": roles,
            "cohorts": [c.to_dict() for c in plan.cohorts],
            "rule": plan.adjudication_rule,
        }

        checks = report["checks"]
        report["all_passed"] = all(bool(c.get("passed")) for c in checks.values())
        return report

    @staticmethod
    def _reading_to_dict(r: Any) -> dict[str, object]:
        return {
            "sample_id": r.sample_id, "batch_id": r.batch_id, "shard_id": r.shard_id, "nip_id": r.nip_id,
            "sensor_id": r.sensor_id, "timestamp_ms": r.timestamp_ms, "sample_seq": r.sample_seq,
            "vacuum_kpa": r.vacuum_kpa, "machine_speed_mpm": r.machine_speed_mpm, "nip_load_knm": r.nip_load_knm,
            "moisture_in_pct": r.moisture_in_pct, "felt_perm_cfm": r.felt_perm_cfm,
            "dewater_rate_pct": r.dewater_rate_pct, "sample_weight": r.sample_weight, "is_padding": r.is_padding,
        }
