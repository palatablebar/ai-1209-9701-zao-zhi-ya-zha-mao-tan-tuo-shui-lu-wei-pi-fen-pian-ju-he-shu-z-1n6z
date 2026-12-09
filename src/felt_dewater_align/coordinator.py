"""Top-level pipeline coordinator wiring the seven press dewatering subpackages."""

import json
import math
import os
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
        self._last_alert_level = "NORMAL"
        self._last_predicted_eff = float(cfg["initial_bias"])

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
        if pin_ver != snap.rule_version or pin_rev != snap.revision:
            raise VersionConflictError(f"Submitted ({pin_ver}, rev={pin_rev}) != active ({snap.rule_version}, rev={snap.revision})")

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
        by_shard: dict[str, list] = {}
        for nb in norm_batches:
            by_shard.setdefault(nb.shard_id, []).append(nb)
        partials = [self.shard_sum.build_shard_partial(batches, snap, shard_id=sid) for sid, batches in sorted(by_shard.items())]
        reduction = self.shard_sum.reduce_shards(partials, snap)

        step_spec = GradientStepSpec(ckpt.step_index, snap.rule_version, snap.revision, ckpt.weights, ckpt.bias)
        update = self.accum.accumulate_batches(norm_batches, step_spec, snap)
        summaries = self.arbiter.build_shard_summaries(reduction, self._summarize_shards(norm_batches, ckpt.weights, ckpt.bias, snap))
        decision = self.arbiter.arbitrate(batch_id, reduction, update, summaries, snap)

        commit_status = "COMMITTED" if decision.commit_allowed else "QUARANTINED"
        outcome = self.ledger.commit_batch(
            batch_id=batch_id, idempotency_key=idempotency_key, rule_version=snap.rule_version, expected_revision=pin_rev,
            checkpoint_weights=update.new_weights, checkpoint_bias=update.new_bias,
            step_index=ckpt.step_index + (1 if decision.commit_allowed else 0),
            accum_samples=ckpt.accum_samples + update.valid_samples, accum_digest=reduction.canonical_digest,
            metrics={
                "valid_samples": update.valid_samples, "mean_squared_loss": update.mean_squared_loss,
                "felt_alert_level": decision.felt_alert_level, "predicted_efficiency_pct": decision.predicted_efficiency_pct,
                "rejected_future": ingestion.rejected_future,
            },
            status=commit_status,
        )
        self._last_alert_level, self._last_predicted_eff = decision.felt_alert_level, decision.predicted_efficiency_pct
        return {
            "batch_id": batch_id, "status": outcome.batch_entry.status, "deduplicated": outcome.deduplicated,
            "rule_version": snap.rule_version, "new_revision": outcome.new_revision,
            "accepted_valid": ingestion.accepted_valid, "padding_slots": ingestion.padding_slots,
            "rejected_future": ingestion.rejected_future, "canonical_digest": reduction.canonical_digest,
            "new_weights": list(outcome.checkpoint.weights), "new_bias": outcome.checkpoint.bias,
            "felt_alert_level": decision.felt_alert_level, "predicted_efficiency_pct": decision.predicted_efficiency_pct,
            "quarantined_shards": list(decision.quarantined_shards), "downweighted_shards": list(decision.downweighted_shards),
            "nip_health_scores": decision.nip_health_scores, "reason": decision.reason,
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

    @staticmethod
    def _reading_to_dict(r: Any) -> dict[str, object]:
        return {
            "sample_id": r.sample_id, "batch_id": r.batch_id, "shard_id": r.shard_id, "nip_id": r.nip_id,
            "sensor_id": r.sensor_id, "timestamp_ms": r.timestamp_ms, "sample_seq": r.sample_seq,
            "vacuum_kpa": r.vacuum_kpa, "machine_speed_mpm": r.machine_speed_mpm, "nip_load_knm": r.nip_load_knm,
            "moisture_in_pct": r.moisture_in_pct, "felt_perm_cfm": r.felt_perm_cfm,
            "dewater_rate_pct": r.dewater_rate_pct, "sample_weight": r.sample_weight, "is_padding": r.is_padding,
        }
