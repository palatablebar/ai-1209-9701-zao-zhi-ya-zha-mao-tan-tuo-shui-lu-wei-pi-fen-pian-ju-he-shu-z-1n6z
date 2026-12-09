"""Unit tests for felt_shard_sum canonical sorting and compensated summation."""

import random
import unittest

from felt_dewater_align.felt_shard_sum.contracts import CanonicalSummationEntry, ShardReductionError
from felt_dewater_align.felt_shard_sum.service import (
    CompensatedScalarAccumulator,
    FeltShardSumService,
    compensated_sum,
)
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService
from felt_dewater_align.nip_parity_bench.service import NipParityBenchService, default_snapshot
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService


class TestFeltShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = NipBatchLoaderService()
        self.norm = VacuumMaskNormService()
        self.shard_sum = FeltShardSumService()
        self.snap = default_snapshot()
        self.readings = NipParityBenchService().generate_synthetic_readings(24, batch_id="b-sum")

    def test_compensated_accumulator_avoids_large_offset_loss(self) -> None:
        values = [1e15, 1e-4, 2e-4, -1e15, 3e-4]
        acc = CompensatedScalarAccumulator()
        acc.add_all(values)
        self.assertAlmostEqual(compensated_sum(values), 6e-4, places=12)
        self.assertAlmostEqual(acc.value(), 6e-4, places=12)

    def test_permutation_and_batch_size_invariance(self) -> None:
        ing_a = self.loader.slice_micro_batches(self.readings, micro_batch_size=1)
        norm_a = self.norm.normalize_slices(ing_a.slices, self.snap)
        red_a = self.shard_sum.reduce_shards([self.shard_sum.build_shard_partial(norm_a, self.snap)], self.snap)

        shuffled = list(self.readings)
        random.Random(123).shuffle(shuffled)
        ing_b = self.loader.slice_micro_batches(shuffled, micro_batch_size=5, pad_to_multiple=True, shard_by_key=True)
        norm_b = self.norm.normalize_slices(ing_b.slices, self.snap)
        by_shard: dict[str, list] = {}
        for nb in norm_b:
            by_shard.setdefault(nb.shard_id, []).append(nb)
        partials_b = [self.shard_sum.build_shard_partial(v, self.snap, shard_id=k) for k, v in by_shard.items()]
        red_b = self.shard_sum.reduce_shards(partials_b, self.snap)

        self.assertEqual(red_a.canonical_digest, red_b.canonical_digest)
        self.assertEqual(red_a.total_valid_count, red_b.total_valid_count)
        for x, y in zip(red_a.feature_sums, red_b.feature_sums):
            self.assertAlmostEqual(x, y, places=12)
        self.assertAlmostEqual(red_a.target_mean, red_b.target_mean, places=12)

    def test_reduce_canonical_vectors_order_invariant(self) -> None:
        entries = [
            CanonicalSummationEntry("k-3", "s1", 1, 1.0, (0.0,) * 5, 20.0, vector=(1e12, 0.25)),
            CanonicalSummationEntry("k-1", "s1", 1, 1.0, (0.0,) * 5, 20.0, vector=(0.5, 0.75)),
            CanonicalSummationEntry("k-2", "s2", 2, 1.0, (0.0,) * 5, 20.0, vector=(-1e12, 1.0)),
        ]
        res1 = self.shard_sum.reduce_canonical_vectors(entries, dim=2)
        res2 = self.shard_sum.reduce_canonical_vectors(list(reversed(entries)), dim=2)
        self.assertEqual(res1, res2)
        self.assertAlmostEqual(res1[0], 0.5, places=12)
        self.assertAlmostEqual(res1[1], 2.0, places=12)

    def test_version_mismatch_raises_shard_reduction_error(self) -> None:
        ing = self.loader.slice_micro_batches(self.readings[:4], micro_batch_size=2)
        norm_batches = self.norm.normalize_slices(ing.slices, self.snap)
        partial = self.shard_sum.build_shard_partial(norm_batches, self.snap)
        other_snap = default_snapshot(rule_version="v2.0.0", revision=2)
        with self.assertRaises(ShardReductionError):
            self.shard_sum.reduce_shards([partial], other_snap)

    def test_empty_shards_produce_safe_zeros(self) -> None:
        res = self.shard_sum.reduce_shards([], self.snap)
        self.assertEqual(res.total_valid_count, 0)
        self.assertEqual(res.total_weight, 0.0)
        self.assertEqual(res.feature_means, (0.0,) * 5)

    def test_per_nip_summary_aggregation(self) -> None:
        ing = self.loader.slice_micro_batches(self.readings, micro_batch_size=6, shard_by_key=True)
        norm_batches = self.norm.normalize_slices(ing.slices, self.snap)
        partial = self.shard_sum.build_shard_partial(norm_batches, self.snap)
        res = self.shard_sum.reduce_shards([partial], self.snap)
        self.assertEqual(res.per_nip_counts, {1: 6, 2: 6, 3: 6, 4: 6})
        for nip_id in (1, 2, 3, 4):
            self.assertGreater(res.per_nip_target_means[nip_id], 15.0)


if __name__ == "__main__":
    unittest.main()
