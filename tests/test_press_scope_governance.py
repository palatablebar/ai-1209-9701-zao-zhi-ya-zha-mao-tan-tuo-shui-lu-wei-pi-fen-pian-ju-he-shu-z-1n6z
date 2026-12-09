"""Tests for nip sharing-scope adjudication, alert stabilization, and the
coordinator-level guarantees requested by the press-section task:

* over-limit zones are isolated so micro-batch weights equal a normal-only whole batch;
* alert and effective weights are computed on the same adjudicated readings;
* optimistic-lock conflicts and whole-batch invalidation keep serving state;
* sparse readings cannot make the replacement alert oscillate;
* the sharing-scope rule admits/compatibles/guards nips deterministically;
* throughput/memory contracts stay within the existing bench envelope.
"""

import io
import json
import threading
import unittest
from contextlib import redirect_stdout

from felt_dewater_align.cli import main as cli_main
from felt_dewater_align.coordinator import PressCoordinator
from felt_dewater_align.dewater_drift_arbiter.contracts import ShardTelemetrySummary
from felt_dewater_align.dewater_drift_arbiter.service import DewaterDriftArbiterService
from felt_dewater_align.http_api import PressRouter
from felt_dewater_align.nip_parity_bench.service import default_snapshot
from felt_dewater_align.press_ckpt_ledger.contracts import VersionConflictError
from felt_dewater_align.press_scope_governance import (
    AlertStabilizer,
    NipScopeGovernor,
    ScopeConfig,
)


def _normal_rows(batch_id: str, n_per_nip: int = 10, nips=(1, 2, 3), target: float = 19.65):
    rows = []
    idx = 0
    for nip in nips:
        for k in range(n_per_nip):
            rows.append({
                "sample_id": f"{batch_id}-n{nip}-s{k}", "batch_id": batch_id,
                "shard_id": f"nip-{nip}", "nip_id": nip, "sensor_id": f"UHLE-{nip}A",
                "timestamp_ms": 1_700_000_000_000 + idx * 100, "sample_seq": idx,
                "vacuum_kpa": 60.0 + (k % 3 - 1) * 0.4, "machine_speed_mpm": 1250.0,
                "nip_load_knm": 85.0, "moisture_in_pct": 62.0, "felt_perm_cfm": 48.0,
                "dewater_rate_pct": target + (k % 2) * 0.1, "sample_weight": 1.0,
            })
            idx += 1
    return rows


def _extreme_rows(batch_id: str, nip: int = 4, count: int = 6):
    return [{
        "sample_id": f"{batch_id}-bad-{k}", "batch_id": batch_id, "shard_id": f"nip-{nip}",
        "nip_id": nip, "sensor_id": f"UHLE-{nip}A",
        "timestamp_ms": 1_700_000_001_000 + k * 100, "sample_seq": 100 + k,
        "vacuum_kpa": 320.0, "machine_speed_mpm": 2600.0, "nip_load_knm": 320.0,
        "moisture_in_pct": 88.0, "felt_perm_cfm": 99.0, "dewater_rate_pct": 0.0,
        "sample_weight": 1.0,
    } for k in range(count)]


def _sparse_rows(batch_id: str, target: float, nips=(1, 2), per_nip: int = 2, clock: int = 0):
    rows = []
    for ni, nip in enumerate(nips):
        for k in range(per_nip):
            rows.append({
                "sample_id": f"{batch_id}-n{nip}-{k}", "batch_id": batch_id, "shard_id": f"nip-{nip}",
                "nip_id": nip, "sensor_id": f"UHLE-{nip}A",
                "timestamp_ms": 1_700_000_010_000 + clock * 1000 + ni * 10 + k,
                "sample_seq": k, "vacuum_kpa": 60.0, "machine_speed_mpm": 1250.0,
                "nip_load_knm": 85.0, "moisture_in_pct": 62.0, "felt_perm_cfm": 48.0,
                "dewater_rate_pct": target, "sample_weight": 1.0,
            })
    return rows


class TestScopeGovernorAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.gov = NipScopeGovernor()
        self.arbiter = DewaterDriftArbiterService()
        self.snap = default_snapshot()

    def _plan(self, summaries):
        verdicts = [self.arbiter.evaluate_shard(s, self.snap) for s in summaries]
        return self.gov.resolve_plan("b", summaries, verdicts, self.snap, ScopeConfig())

    def test_faulty_overlimit_nip_is_isolated(self) -> None:
        plan = self._plan([
            ShardTelemetrySummary("nip-1", 1, 10, 0, 0, 20.0, 0.1, 1.1, "v1.0.0", 1),
            ShardTelemetrySummary("nip-4", 4, 6, 0, 0, 48.0, 22.0, 9.5, "v1.0.0", 1),
        ])
        roles = {a.nip_id: a for a in plan.assignments}
        self.assertEqual(roles[4].role, "ISOLATED_FAULT")
        self.assertFalse(roles[4].included_in_calibration)
        self.assertEqual(plan.isolated_nip_ids, (4,))
        self.assertEqual(plan.effective_nip_ids, (1,))
        self.assertNotIn("nip-4", plan.effective_shard_ids)

    def test_sparse_compatible_nip_shares_dense_cohort(self) -> None:
        plan = self._plan([
            ShardTelemetrySummary("nip-1", 1, 3, 0, 0, 20.0, 0.2, 1.0, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 12, 0, 0, 20.2, 0.1, 1.2, "v1.0.0", 1),
            ShardTelemetrySummary("nip-3", 3, 2, 0, 0, 19.9, -0.1, 0.8, "v1.0.0", 1),
        ])
        roles = {a.nip_id: a.role for a in plan.assignments}
        self.assertEqual(roles[2], "INDEPENDENT")
        self.assertEqual(roles[1], "SHARED_COHORT")
        self.assertEqual(roles[3], "SHARED_COHORT")
        cohort = next(c for c in plan.cohorts if c.cohort_id == "COHORT-N02")
        self.assertEqual(cohort.nip_ids, (2, 1, 3))
        self.assertTrue(cohort.shared)

    def test_sparse_divergent_drift_nip_is_guarded_not_shared(self) -> None:
        plan = self._plan([
            ShardTelemetrySummary("nip-2", 2, 12, 0, 0, 20.2, 0.1, 1.2, "v1.0.0", 1),
            ShardTelemetrySummary("nip-4", 4, 2, 0, 0, 11.0, 9.2, 1.1, "v1.0.0", 1),
        ])
        roles = {a.nip_id: a for a in plan.assignments}
        self.assertEqual(roles[4].role, "LOCAL_GUARD")
        self.assertFalse(roles[4].included_in_calibration)
        self.assertEqual(plan.local_guard_nip_ids, (4,))
        self.assertEqual(plan.effective_nip_ids, (2,))
        self.assertTrue(any("residual" in r for r in roles[4].reasons))

    def test_all_sparse_compatible_nips_form_peer_cohort(self) -> None:
        plan = self._plan([
            ShardTelemetrySummary("nip-1", 1, 2, 0, 0, 20.0, 0.2, 1.0, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 3, 0, 0, 20.1, 0.0, 1.1, "v1.0.0", 1),
        ])
        roles = {a.nip_id: a.role for a in plan.assignments}
        self.assertIn(roles[1], {"PEER_COHORT", "STANDALONE_SPARSE"})
        self.assertEqual(set(plan.effective_nip_ids), {1, 2})
        self.assertTrue(any(c.role == "PEER_COHORT" and c.shared for c in plan.cohorts))

    def test_moderate_drift_kept_but_own_local_cohort(self) -> None:
        plan = self._plan([
            ShardTelemetrySummary("nip-1", 1, 10, 0, 0, 20.0, 0.2, 1.0, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 10, 0, 0, 23.0, 1.8, 4.8, "v1.0.0", 1),
        ])
        roles = {a.nip_id: a for a in plan.assignments}
        self.assertEqual(roles[2].role, "LOCAL_DRIFT")
        self.assertTrue(roles[2].included_in_calibration)
        self.assertEqual(plan.effective_nip_ids, (1, 2))

    def test_plan_serializes_and_config_overrides_apply(self) -> None:
        cfg = ScopeConfig.from_dict({"alert_confirm_batches": 1, "compat_mean_delta": 1.5})
        self.assertEqual(cfg.alert_confirm_batches, 1)
        self.assertEqual(cfg.compat_mean_delta, 1.5)
        merged = cfg.with_overrides({"alert_confirm_batches": 3}, None)
        self.assertEqual(merged.alert_confirm_batches, 3)
        self.assertEqual(merged.compat_mean_delta, 1.5)
        plan = self.gov.resolve_plan("empty", [], [], self.snap, cfg)
        self.assertEqual(plan.effective_shard_ids, ())
        self.assertIn("adjudication_rule", plan.to_dict())


class TestAlertStabilizer(unittest.TestCase):
    def setUp(self) -> None:
        self.snap = default_snapshot()

    def test_alternating_sparse_observations_do_not_flip(self) -> None:
        stab = AlertStabilizer(ScopeConfig())
        levels = []
        for raw in ("WATCH", "NORMAL", "WATCH", "NORMAL", "WATCH"):
            pred = 16.0 if raw == "WATCH" else 20.0
            out = stab.observe(raw, pred, self.snap, effective_samples=4, effective_nips=2)
            levels.append(out.level)
        self.assertEqual(levels, ["NORMAL"] * 5)
        self.assertEqual(stab.level, "NORMAL")

    def test_sustained_breach_confirms_after_threshold(self) -> None:
        stab = AlertStabilizer(ScopeConfig(alert_confirm_batches=2))
        first = stab.observe("WATCH", 16.0, self.snap, 12, 3)
        self.assertEqual(first.level, "NORMAL")
        second = stab.observe("WATCH", 16.0, self.snap, 12, 3)
        self.assertEqual(second.level, "WATCH")
        self.assertTrue(second.changed)

    def test_single_batch_config_can_disable_confirmation(self) -> None:
        stab = AlertStabilizer(ScopeConfig(alert_confirm_batches=1))
        out = stab.observe("REPLACE_FELT", 12.2, self.snap, 12, 3)
        self.assertEqual(out.level, "REPLACE_FELT")

    def test_hold_does_not_consume_observation_or_move_state(self) -> None:
        stab = AlertStabilizer(ScopeConfig())
        stab.observe("WATCH", 16.0, self.snap, 4, 2)
        pred_before = stab.smoothed_pred
        held = stab.hold()
        self.assertTrue(held.held)
        self.assertEqual(stab.level, "NORMAL")
        self.assertEqual(stab.smoothed_pred, pred_before)
        self.assertEqual(stab._observations, 1)

    def test_recovery_requires_hysteresis_margin(self) -> None:
        cfg = ScopeConfig(alert_confirm_batches=1, alert_recover_confirm_batches=1, alert_hysteresis=0.6,
                          alert_ewma_alpha=1.0)
        stab = AlertStabilizer(cfg, initial_level="WATCH", initial_predicted_eff=16.0)
        # Raw NORMAL at 17.6 is below watch boundary 17.5 + margin 0.6 = 18.1 -> held.
        out = stab.observe("NORMAL", 17.6, self.snap, 12, 3)
        self.assertEqual(out.level, "WATCH")
        self.assertTrue(out.pending)
        # Clearing the band with margin recovers.
        out2 = stab.observe("NORMAL", 18.6, self.snap, 12, 3)
        self.assertEqual(out2.level, "NORMAL")


class TestCoordinatorScopeGuarantees(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = PressCoordinator(db_path=":memory:")
        self.router = PressRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_overlimit_mixed_microbatch_weights_match_normal_only_whole_batch(self) -> None:
        normal = _normal_rows("eq-normal")
        mixed = PressCoordinator(db_path=":memory:")
        try:
            r_mix = mixed.process_batch({
                "batch_id": "eq-mixed", "micro_batch_size": 4,
                "readings": normal + _extreme_rows("eq-mixed"),
            })
        finally:
            mixed.close()
        clean = PressCoordinator(db_path=":memory:")
        try:
            r_clean = clean.process_batch({
                "batch_id": "eq-clean", "micro_batch_size": 100, "readings": normal,
            })
        finally:
            clean.close()

        self.assertEqual(r_mix["status"], "COMMITTED")
        self.assertEqual(r_mix["scope"]["isolated_nip_ids"], [4])
        self.assertEqual(r_mix["scope"]["effective_nip_ids"], [1, 2, 3])
        for w_mix, w_clean in zip(r_mix["new_weights"], r_clean["new_weights"]):
            self.assertAlmostEqual(w_mix, w_clean, places=12)
        self.assertAlmostEqual(r_mix["new_bias"], r_clean["new_bias"], places=12)
        # Alert and effective weights share the same readings -> identical raw verdict.
        self.assertEqual(r_mix["raw_felt_alert_level"], r_clean["raw_felt_alert_level"])
        self.assertAlmostEqual(
            r_mix["raw_predicted_efficiency_pct"], r_clean["raw_predicted_efficiency_pct"], places=9)
        self.assertEqual(r_mix["felt_alert_level"], r_clean["felt_alert_level"])
        self.assertEqual(r_mix["canonical_digest"], r_clean["canonical_digest"])

    def test_conflict_keeps_serving_prediction_and_alert(self) -> None:
        good = self.coord.process_batch({
            "batch_id": "conf-good", "micro_batch_size": 6, "readings": _normal_rows("conf-good", n_per_nip=6),
        })
        self.assertEqual(good["status"], "COMMITTED")
        before = self.coord.get_state()
        with self.assertRaises(VersionConflictError):
            self.coord.process_batch({
                "batch_id": "conf-bad", "expected_revision": 999,
                "readings": _normal_rows("conf-bad", n_per_nip=2),
            })
        after = self.coord.get_state()
        self.assertEqual(after["revision"], before["revision"])
        self.assertEqual(after["felt_alert_level"], before["felt_alert_level"])
        self.assertEqual(after["predicted_efficiency_pct"], before["predicted_efficiency_pct"])
        self.assertEqual(list(after["weights"]), list(before["weights"]))

    def test_http_conflict_returns_409_and_state_holds(self) -> None:
        self.coord.process_batch({
            "batch_id": "http-good", "readings": _normal_rows("http-good", n_per_nip=4),
        })
        before = self.coord.get_state()
        body = json.dumps({
            "batch_id": "http-conflict", "expected_revision": 4242,
            "readings": _normal_rows("http-conflict", n_per_nip=1),
        }).encode("utf-8")
        status, payload = self.router.dispatch("POST", "/api/v1/press/batches", body)
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"], "version_conflict")
        after = self.coord.get_state()
        self.assertEqual(after["felt_alert_level"], before["felt_alert_level"])
        self.assertEqual(after["predicted_efficiency_pct"], before["predicted_efficiency_pct"])

    def test_concurrent_stale_submissions_one_wins_one_conflicts(self) -> None:
        # Fresh coordinator is at revision 1; both workers pin that same revision.
        results: list[str] = []
        errors: list[str] = []
        barrier = threading.Barrier(2)

        def worker(batch_id: str) -> None:
            barrier.wait()
            try:
                res = self.coord.process_batch({
                    "batch_id": batch_id, "idempotency_key": f"idem-{batch_id}",
                    "expected_revision": 1, "readings": _normal_rows(batch_id, n_per_nip=2),
                })
                results.append(res["status"])
            except VersionConflictError:
                errors.append("conflict")

        threads = [threading.Thread(target=worker, args=(f"race-{i}",)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(len(results) + len(errors), 2)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(errors), 1)
        # Serving state always reflects a committed effective batch, never a failed one.
        state = self.coord.get_state()
        self.assertIn(state["felt_alert_level"], {"NORMAL", "WATCH", "REPLACE_FELT"})
        self.assertEqual(state["revision"], 2)

    def test_all_batch_invalid_holds_state_and_checkpoint(self) -> None:
        good = self.coord.process_batch({
            "batch_id": "invalid-good", "micro_batch_size": 6,
            "readings": _normal_rows("invalid-good", n_per_nip=6),
        })
        self.assertEqual(good["status"], "COMMITTED")
        before = self.coord.get_state()
        bad = self.coord.process_batch({
            "batch_id": "invalid-all", "micro_batch_size": 4,
            "readings": (
                _extreme_rows("invalid-all", nip=1, count=4)
                + _extreme_rows("invalid-all", nip=2, count=4)
                + _extreme_rows("invalid-all", nip=3, count=4)
                + _extreme_rows("invalid-all", nip=4, count=4)
            ),
        })
        self.assertEqual(bad["status"], "QUARANTINED")
        self.assertEqual(bad["felt_alert_level"], before["felt_alert_level"])
        self.assertEqual(bad["predicted_efficiency_pct"], before["predicted_efficiency_pct"])
        after = self.coord.get_state()
        self.assertEqual(after["felt_alert_level"], before["felt_alert_level"])
        self.assertEqual(after["predicted_efficiency_pct"], before["predicted_efficiency_pct"])
        self.assertEqual(list(after["weights"]), list(before["weights"]))
        self.assertEqual(after["bias"], before["bias"])
        # The faulty zones remain visible in the full per-nip health diagnostic.
        bad_nip_scores = {k: v for k, v in bad["nip_health_scores"].items() if k in (1, 2, 3, 4)}
        self.assertTrue(all(v <= 25.0 for v in bad_nip_scores.values()))

    def test_sparse_alert_sequence_does_not_flicker_then_confirms(self) -> None:
        levels = []
        for i, target in enumerate((16.0, 20.0, 16.0, 20.0, 16.0)):
            res = self.coord.process_batch({
                "batch_id": f"flick-{i}", "micro_batch_size": 4,
                "readings": _sparse_rows(f"flick-{i}", target, clock=i),
            })
            levels.append(res["felt_alert_level"])
        self.assertEqual(levels, ["NORMAL"] * 5)
        w1 = self.coord.process_batch({
            "batch_id": "flick-w1", "micro_batch_size": 4,
            "readings": _sparse_rows("flick-w1", 16.0, clock=5),
        })
        w2 = self.coord.process_batch({
            "batch_id": "flick-w2", "micro_batch_size": 4,
            "readings": _sparse_rows("flick-w2", 16.0, clock=6),
        })
        self.assertEqual(w2["felt_alert_level"], "WATCH")
        state = self.coord.get_state()
        self.assertEqual(state["felt_alert_level"], "WATCH")

    def test_payload_alert_override_makes_first_batch_responsive(self) -> None:
        res = self.coord.process_batch({
            "batch_id": "override-watch", "micro_batch_size": 4,
            "alert": {"alert_confirm_batches": 1, "alert_ewma_alpha": 1.0},
            "readings": _sparse_rows("override-watch", 16.0, clock=9),
        })
        # Sparse evidence still uses the sparse EWMA alpha unless overridden too;
        # confirmation is 1 so the served level follows the raw WATCH band.
        self.assertEqual(res["raw_felt_alert_level"], "WATCH")
        self.assertEqual(res["felt_alert_level"], "WATCH")

    def test_scope_route_exposes_plan_and_stability(self) -> None:
        self.coord.process_batch({
            "batch_id": "scope-route-b", "readings": _normal_rows("scope-route-b", n_per_nip=6)
            + _extreme_rows("scope-route-b"),
        })
        status, body = self.router.dispatch("GET", "/api/v1/press/scope")
        self.assertEqual(status, 200)
        self.assertIn("scope", body)
        self.assertIn("alert", body)
        self.assertEqual(body["scope"]["isolated_nip_ids"], [4])
        routes_status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(routes_status, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/press/scope", paths)

    def test_scope_replay_cli_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["scope-replay"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["all_passed"], report)
        for name, check in report["checks"].items():
            self.assertTrue(check["passed"], f"{name}: {check}")

    def test_bench_contract_still_meets_memory_envelope(self) -> None:
        metrics = self.coord.run_bench(items=400, batch_size=25)
        self.assertTrue(metrics["linear_scaling_ok"])
        self.assertGreater(metrics["items_per_sec"], 0.0)
        self.assertLess(metrics["peak_kib"], max(4096.0, 400 * 8.0))


if __name__ == "__main__":
    unittest.main()
