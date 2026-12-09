"""Unit tests for press_weight_accum ridge gradients, clipping, and LR decay."""

import math
import unittest

from felt_dewater_align.nip_batch_loader.contracts import RawSensorReading
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService
from felt_dewater_align.nip_parity_bench.service import NipParityBenchService, default_snapshot
from felt_dewater_align.press_weight_accum.contracts import GradientAccumError, GradientStepSpec
from felt_dewater_align.press_weight_accum.service import PressWeightAccumService
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService


class TestPressWeightAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = NipBatchLoaderService()
        self.norm = VacuumMaskNormService()
        self.accum = PressWeightAccumService()
        self.snap = default_snapshot()
        self.step = GradientStepSpec(0, self.snap.rule_version, self.snap.revision, (0.85, -0.35, 0.55, 0.42, 0.65), 19.5)
        self.readings = NipParityBenchService().generate_synthetic_readings(20, batch_id="b-grad")

    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        ing_full = self.loader.slice_micro_batches(self.readings, micro_batch_size=20)
        norm_full = self.norm.normalize_slices(ing_full.slices, self.snap)
        upd_full = self.accum.accumulate_batches(norm_full, self.step, self.snap)

        ing_micro = self.loader.slice_micro_batches(self.readings, micro_batch_size=3, pad_to_multiple=True)
        norm_micro = self.norm.normalize_slices(ing_micro.slices, self.snap)
        upd_micro = self.accum.accumulate_batches(norm_micro, self.step, self.snap)

        self.assertEqual(upd_full.update_digest, upd_micro.update_digest)
        for w1, w2 in zip(upd_full.new_weights, upd_micro.new_weights):
            self.assertAlmostEqual(w1, w2, places=12)
        self.assertAlmostEqual(upd_full.new_bias, upd_micro.new_bias, places=12)

    def test_l2_norm_clipping_caps_gradient_norm(self) -> None:
        extreme = [
            RawSensorReading(
                sample_id=f"ext-{i}",
                batch_id="b-ext",
                shard_id="nip-1",
                nip_id=1,
                sensor_id="UHLE-1A",
                timestamp_ms=1000 + i,
                sample_seq=i,
                vacuum_kpa=300.0,
                machine_speed_mpm=2500.0,
                nip_load_knm=300.0,
                moisture_in_pct=85.0,
                felt_perm_cfm=95.0,
                dewater_rate_pct=0.0,
            )
            for i in range(4)
        ]
        ing = self.loader.slice_micro_batches(extreme, micro_batch_size=2)
        nb = self.norm.normalize_slices(ing.slices, self.snap)
        upd = self.accum.accumulate_batches(nb, self.step, self.snap)
        self.assertGreater(upd.raw_grad_norm, self.snap.l2_clip_norm)
        self.assertAlmostEqual(upd.clipped_grad_norm, self.snap.l2_clip_norm, places=9)

    def test_learning_rate_decay_schedule(self) -> None:
        lr0 = self.accum.schedule_lr(0, self.snap)
        lr10 = self.accum.schedule_lr(10, self.snap)
        self.assertAlmostEqual(lr0, self.snap.base_lr, places=12)
        self.assertAlmostEqual(lr10, self.snap.base_lr / (1.0 + self.snap.decay_rate * 10), places=12)
        self.assertLess(lr10, lr0)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        ing = self.loader.slice_micro_batches(
            [
                RawSensorReading(
                    sample_id="pad-0",
                    batch_id="b-pad",
                    shard_id="nip-1",
                    nip_id=0,
                    sensor_id="PAD",
                    timestamp_ms=1000,
                    sample_seq=0,
                    vacuum_kpa=1e5,
                    machine_speed_mpm=1e5,
                    nip_load_knm=1e5,
                    moisture_in_pct=1e5,
                    felt_perm_cfm=1e5,
                    dewater_rate_pct=1e5,
                    sample_weight=0.0,
                    is_padding=True,
                )
            ],
            micro_batch_size=1,
        )
        nb = self.norm.normalize_slices(ing.slices, self.snap)
        upd = self.accum.accumulate_batches(nb, self.step, self.snap)
        self.assertEqual(upd.valid_samples, 0)
        self.assertEqual(upd.new_weights, self.step.weights)
        self.assertEqual(upd.new_bias, self.step.bias)
        self.assertEqual(upd.effective_lr, 0.0)

    def test_version_mismatch_rejected(self) -> None:
        ing = self.loader.slice_micro_batches(self.readings[:4], micro_batch_size=2)
        nb = self.norm.normalize_slices(ing.slices, self.snap)
        bad_step = GradientStepSpec(0, "v9.9.9", 99, self.step.weights, self.step.bias)
        with self.assertRaises(GradientAccumError):
            self.accum.accumulate_batches(nb, bad_step, self.snap)

    def test_ridge_penalty_and_residuals(self) -> None:
        ing = self.loader.slice_micro_batches(self.readings[:6], micro_batch_size=6)
        nb = self.norm.normalize_slices(ing.slices, self.snap)
        upd = self.accum.accumulate_batches(nb, self.step, self.snap)
        expected_ridge = 0.5 * self.snap.ridge_alpha * math.fsum(w * w for w in self.step.weights)
        self.assertAlmostEqual(upd.ridge_penalty, expected_ridge, places=12)
        res = self.accum.compute_record_residuals(nb[0].records, upd.new_weights, upd.new_bias)
        self.assertEqual(len(res), 6)


if __name__ == "__main__":
    unittest.main()
