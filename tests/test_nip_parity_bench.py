"""Unit tests for nip_parity_bench 5-way parity, fault replay, and linear bench."""

import unittest

from felt_dewater_align.nip_parity_bench.service import NipParityBenchService, default_snapshot
from felt_dewater_align.press_weight_accum.contracts import GradientStepSpec


class TestNipParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = NipParityBenchService()
        self.snap = default_snapshot()
        self.step = GradientStepSpec(0, self.snap.rule_version, self.snap.revision, (0.85, -0.35, 0.55, 0.42, 0.65), 19.5)

    def test_five_way_parity_all_modes_match(self) -> None:
        readings = self.bench.generate_synthetic_readings(36, batch_id="b-5way")
        report = self.bench.run_five_way_parity(readings, self.snap, self.step)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.digest_match)
        self.assertLessEqual(report.max_weight_diff, 1e-10)
        self.assertLessEqual(report.max_sum_diff, 1e-10)

    def test_five_way_parity_with_extreme_offset_bias(self) -> None:
        readings = self.bench.generate_synthetic_readings(24, batch_id="b-offset", offset_bias=1e8)
        report = self.bench.run_five_way_parity(readings, self.snap, self.step, tol=1e-8)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(set(report.mode_digests.values())), 1)

    def test_fault_replay_passes_all_checks(self) -> None:
        rep = self.bench.run_fault_replay()
        self.assertTrue(rep.parity_passed)
        self.assertTrue(rep.padding_zero_leak_passed)
        self.assertTrue(rep.extreme_offset_passed)
        self.assertTrue(rep.future_window_blocked)
        self.assertTrue(rep.rollback_freeze_passed)
        self.assertTrue(rep.all_passed)

    def test_linear_bench_reports_throughput_and_memory(self) -> None:
        metrics = self.bench.run_linear_bench(items=400, batch_size=25)
        self.assertEqual(metrics.items, 400)
        self.assertGreater(metrics.items_per_sec, 0.0)
        self.assertGreater(metrics.peak_kib, 0.0)
        self.assertIsInstance(metrics.linear_scaling_ok, bool)

    def test_synthetic_generator_is_deterministic(self) -> None:
        r1 = self.bench.generate_synthetic_readings(12, batch_id="det", seed=77)
        r2 = self.bench.generate_synthetic_readings(12, batch_id="det", seed=77)
        self.assertEqual(r1, r2)

    def test_report_serialization_dicts(self) -> None:
        readings = self.bench.generate_synthetic_readings(16, batch_id="b-ser")
        p_dict = self.bench.run_five_way_parity(readings, self.snap, self.step).to_dict()
        b_dict = self.bench.run_linear_bench(items=100, batch_size=20).to_dict()
        self.assertIn("mode_digests", p_dict)
        self.assertIn("items_per_sec", b_dict)


if __name__ == "__main__":
    unittest.main()
