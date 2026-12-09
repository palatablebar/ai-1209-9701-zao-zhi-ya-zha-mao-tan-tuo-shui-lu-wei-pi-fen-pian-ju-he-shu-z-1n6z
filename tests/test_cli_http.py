"""Unit tests for CLI subcommands and HTTP router/server endpoints."""

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from felt_dewater_align.cli import main as cli_main
from felt_dewater_align.coordinator import PressCoordinator
from felt_dewater_align.http_api import PressRouter, make_http_server
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot


class TestCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = PressCoordinator(db_path=":memory:")
        self.router = PressRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_routes_and_404(self) -> None:
        st_h, h_body = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(h_body["status"], "ok")

        st_r, r_body = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {item["path"] for item in r_body["routes"]}
        self.assertIn("/api/v1/press/batches", paths)

        st_404, _ = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_404, 404)

    def test_post_batch_state_and_audit(self) -> None:
        readings = [self.coord._reading_to_dict(r) for r in self.coord.bench.generate_synthetic_readings(8, batch_id="http-b1")]
        body = json.dumps({"batch_id": "http-b1", "idempotency_key": "idem-http-1", "readings": readings}).encode("utf-8")
        st_post, post_res = self.router.dispatch("POST", "/api/v1/press/batches", body)
        self.assertEqual(st_post, 200)
        self.assertEqual(post_res["status"], "COMMITTED")

        st_state, state_res = self.router.dispatch("GET", "/api/v1/press/state")
        self.assertEqual(st_state, 200)
        self.assertEqual(state_res["revision"], 2)

        st_audit, audit_res = self.router.dispatch("GET", "/api/v1/press/audit?limit=10")
        self.assertEqual(st_audit, 200)
        self.assertEqual(len(audit_res["batches"]), 1)

    def test_http_rollback_and_version_conflict_409(self) -> None:
        snap = self.coord.ledger.get_active_snapshot()
        v2 = RuleVersionSnapshot.from_dict({**snap.to_dict(), "rule_version": "v2.0.0"})
        self.coord.ledger.register_rule_version(v2, expected_revision=snap.revision, activate=True)

        bad_rb = json.dumps({"target_rule_version": "v1.0.0", "expected_revision": 999}).encode("utf-8")
        st_conflict, _ = self.router.dispatch("POST", "/api/v1/press/policies/rollback", bad_rb)
        self.assertEqual(st_conflict, 409)

        ok_rb = json.dumps({"target_rule_version": "v1.0.0", "expected_revision": 2, "reason": "revert"}).encode("utf-8")
        st_ok, rb_res = self.router.dispatch("POST", "/api/v1/press/policies/rollback", ok_rb)
        self.assertEqual(st_ok, 200)
        self.assertEqual(rb_res["active_rule_version"], "v1.0.0")

    def test_cli_demo_and_fault_replay(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_json["rollback"]["active_rule_version"], "v1.0.0")

        buf_fr = io.StringIO()
        with redirect_stdout(buf_fr):
            rc_fr = cli_main(["fault-replay"])
        self.assertEqual(rc_fr, 0)
        fr_json = json.loads(buf_fr.getvalue())
        self.assertTrue(fr_json["all_passed"])

    def test_cli_bench_and_fuzz_alias(self) -> None:
        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_b = cli_main(["bench", "--items", "120", "--batch-size", "30"])
        self.assertEqual(rc_b, 0)
        b_json = json.loads(buf_bench.getvalue())
        self.assertIn("items_per_sec", b_json)
        self.assertIn("p95_ms", b_json)
        self.assertIn("peak_kib", b_json)

        buf_fuzz = io.StringIO()
        with redirect_stdout(buf_fuzz):
            rc_f = cli_main(["fuzz"])
        self.assertEqual(rc_f, 0)
        self.assertTrue(json.loads(buf_fuzz.getvalue())["all_passed"])

    def test_ephemeral_http_server_smoke(self) -> None:
        server, coord = make_http_server(host="127.0.0.1", port=0, coordinator=PressCoordinator(db_path=":memory:"))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()
            thread.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
