"""Unit tests for vacuum_mask_norm scaling, sentinel isolation, and padding masking."""

import math
import unittest

from felt_dewater_align.nip_batch_loader.contracts import RawSensorReading
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService
from felt_dewater_align.nip_parity_bench.service import default_snapshot
from felt_dewater_align.vacuum_mask_norm.contracts import NormalizationError
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService, build_canonical_key


def _make_reading(
    idx: int,
    vac: float | None = 60.0,
    dewater: float | None = 20.0,
    is_padding: bool = False,
    weight: float = 1.0,
) -> RawSensorReading:
    return RawSensorReading(
        sample_id=f"s-{idx}",
        batch_id="b-norm",
        shard_id="nip-1",
        nip_id=1,
        sensor_id="UHLE-1A",
        timestamp_ms=1000 + idx * 10,
        sample_seq=idx,
        vacuum_kpa=vac,
        machine_speed_mpm=1250.0,
        nip_load_knm=85.0,
        moisture_in_pct=62.0,
        felt_perm_cfm=48.0,
        dewater_rate_pct=dewater,
        sample_weight=weight,
        is_padding=is_padding,
    )


class TestVacuumMaskNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = NipBatchLoaderService()
        self.norm = VacuumMaskNormService()
        self.snap = default_snapshot()

    def test_padding_slots_have_zero_contribution(self) -> None:
        readings = [_make_reading(0, vac=72.0, dewater=22.0), _make_reading(1, vac=48.0, dewater=18.0)]
        ing = self.loader.slice_micro_batches(readings, micro_batch_size=4, pad_to_multiple=True, pad_fill_value=5e6)
        nb = self.norm.normalize_slice(ing.slices[0], self.snap)
        self.assertEqual(nb.stats.valid_records, 2)
        self.assertEqual(nb.stats.padding_masked, 2)
        for rec in nb.records[2:]:
            self.assertFalse(rec.is_valid)
            self.assertEqual(rec.effective_weight, 0.0)
            self.assertEqual(rec.scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertEqual(rec.target_dewater, 0.0)

    def test_missing_sentinel_and_non_finite_isolated(self) -> None:
        readings = [
            _make_reading(0, vac=60.0),
            _make_reading(1, vac=-999.0),
            _make_reading(2, vac=None),
            _make_reading(3, vac=float("nan")),
            _make_reading(4, dewater=float("inf")),
        ]
        ing = self.loader.slice_micro_batches(readings, micro_batch_size=5)
        nb = self.norm.normalize_slice(ing.slices[0], self.snap)
        self.assertEqual(nb.stats.valid_records, 1)
        self.assertEqual(nb.stats.sentinel_isolated, 2)
        self.assertEqual(nb.stats.non_finite_isolated, 2)
        self.assertEqual(nb.records[1].isolation_reason, "MISSING_SENTINEL")
        self.assertEqual(nb.records[3].isolation_reason, "NON_FINITE")

    def test_shifted_stats_resist_large_offset_cancellation(self) -> None:
        base = [_make_reading(i, vac=50.0 + i * 0.25) for i in range(16)]
        shifted = [_make_reading(i, vac=1e9 + 50.0 + i * 0.25) for i in range(16)]
        stats_base = self.norm.compute_shifted_stats(base, self.snap.sentinel_floor, self.snap.min_scale_eps)
        stats_shift = self.norm.compute_shifted_stats(shifted, self.snap.sentinel_floor, self.snap.min_scale_eps)
        self.assertAlmostEqual(stats_base.scales[0], stats_shift.scales[0], places=6)
        self.assertAlmostEqual(stats_shift.means[0] - 1e9, stats_base.means[0], places=4)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        const_readings = [_make_reading(i, vac=60.0) for i in range(6)]
        stats = self.norm.compute_shifted_stats(const_readings, self.snap.sentinel_floor, min_scale_eps=1e-7)
        self.assertEqual(stats.scales[0], 1e-7)
        ing = self.loader.slice_micro_batches(const_readings, micro_batch_size=6)
        nb = self.norm.normalize_slice(ing.slices[0], self.snap, override_stats=stats)
        for rec in nb.records:
            self.assertTrue(all(math.isfinite(x) for x in rec.scaled_features))
            self.assertEqual(rec.scaled_features[0], 0.0)

    def test_shifted_stats_ignore_padding_and_sentinels(self) -> None:
        clean = [_make_reading(0, vac=55.0), _make_reading(1, vac=65.0)]
        polluted = clean + [
            _make_reading(2, vac=1e6, is_padding=True, weight=0.0),
            _make_reading(3, vac=-9999.0),
        ]
        s_clean = self.norm.compute_shifted_stats(clean, self.snap.sentinel_floor)
        s_polluted = self.norm.compute_shifted_stats(polluted, self.snap.sentinel_floor)
        self.assertEqual(s_clean.means, s_polluted.means)
        self.assertEqual(s_clean.scales, s_polluted.scales)

    def test_canonical_key_and_dimension_guard(self) -> None:
        key = build_canonical_key(_make_reading(7))
        self.assertTrue(key.startswith("01:UHLE-1A:"))
        bad_snap = default_snapshot()
        from dataclasses import replace

        bad_snap = replace(bad_snap, feature_means=(1.0, 2.0))
        ing = self.loader.slice_micro_batches([_make_reading(0)], micro_batch_size=1)
        with self.assertRaises(NormalizationError):
            self.norm.normalize_slice(ing.slices[0], bad_snap)


if __name__ == "__main__":
    unittest.main()
