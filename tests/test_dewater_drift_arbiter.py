"""Unit tests for dewater_drift_arbiter shard quarantine, downweighting, and felt alerts."""

import unittest

from felt_dewater_align.dewater_drift_arbiter.contracts import ShardTelemetrySummary
from felt_dewater_align.dewater_drift_arbiter.service import DewaterDriftArbiterService
from felt_dewater_align.felt_shard_sum.contracts import AlignedReductionResult
from felt_dewater_align.nip_parity_bench.service import default_snapshot
from felt_dewater_align.press_weight_accum.contracts import WeightUpdateResult


def _dummy_reduction(mean_dewater: float = 20.0, rev: int = 1, ver: str = "v1.0.0") -> AlignedReductionResult:
    return AlignedReductionResult(
        rule_version=ver,
        revision=rev,
        total_valid_count=12,
        total_weight=12.0,
        feature_sums=(0.0,) * 5,
        feature_means=(0.0,) * 5,
        target_sum=mean_dewater * 12.0,
        target_mean=mean_dewater,
        per_nip_counts={1: 4, 2: 4, 3: 4},
        per_nip_weights={1: 4.0, 2: 4.0, 3: 4.0},
        per_nip_target_means={1: mean_dewater, 2: mean_dewater, 3: mean_dewater},
        canonical_digest="dig-1",
    )


def _dummy_update(rev: int = 1, ver: str = "v1.0.0", valid_samples: int = 12) -> WeightUpdateResult:
    w = (0.85, -0.35, 0.55, 0.42, 0.65)
    return WeightUpdateResult(
        rule_version=ver,
        revision=rev,
        step_index=0,
        prev_weights=w,
        prev_bias=19.5,
        new_weights=w,
        new_bias=19.5,
        raw_grad_norm=0.5,
        clipped_grad_norm=0.5,
        effective_lr=0.02,
        mean_squared_loss=0.1,
        ridge_penalty=0.05,
        valid_samples=valid_samples,
        total_weight=float(valid_samples),
        update_digest="upd-1",
    )


class TestDewaterDriftArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.arbiter = DewaterDriftArbiterService()
        self.snap = default_snapshot()

    def test_nominal_shards_pass_with_normal_alert(self) -> None:
        summaries = [
            ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 20.5, 0.2, 1.2, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 6, 0, 0, 19.8, -0.1, 1.5, "v1.0.0", 1),
        ]
        dec = self.arbiter.arbitrate("b-ok", _dummy_reduction(20.1), _dummy_update(), summaries, self.snap)
        self.assertTrue(dec.commit_allowed)
        self.assertTrue(dec.parity_ok)
        self.assertEqual(dec.felt_alert_level, "NORMAL")
        self.assertEqual(dec.quarantined_shards, ())

    def test_outlier_shard_quarantined_while_long_tail_downweighted(self) -> None:
        summaries = [
            ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 20.0, 0.2, 1.1, "v1.0.0", 1),
            ShardTelemetrySummary("nip-2", 2, 6, 0, 0, 23.0, 1.8, 4.8, "v1.0.0", 1),
            ShardTelemetrySummary("nip-3", 3, 6, 0, 0, 48.0, 22.0, 9.5, "v1.0.0", 1),
        ]
        dec = self.arbiter.arbitrate("b-mixed", _dummy_reduction(20.5), _dummy_update(), summaries, self.snap)
        self.assertTrue(dec.commit_allowed)
        self.assertEqual(dec.downweighted_shards, ("nip-2",))
        self.assertEqual(dec.quarantined_shards, ("nip-3",))

    def test_felt_replacement_alert_levels(self) -> None:
        watch_sum = [ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 16.0, -0.5, 1.0, "v1.0.0", 1)]
        dec_watch = self.arbiter.arbitrate("b-watch", _dummy_reduction(16.0), _dummy_update(), watch_sum, self.snap)
        self.assertEqual(dec_watch.felt_alert_level, "WATCH")

        rep_sum = [ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 12.2, -1.0, 1.4, "v1.0.0", 1)]
        dec_rep = self.arbiter.arbitrate("b-rep", _dummy_reduction(12.2), _dummy_update(), rep_sum, self.snap)
        self.assertEqual(dec_rep.felt_alert_level, "REPLACE_FELT")

    def test_stale_version_freezes_commit(self) -> None:
        summaries = [ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 20.0, 0.1, 1.0, "v0.9.0", 1)]
        dec = self.arbiter.arbitrate("b-stale", _dummy_reduction(), _dummy_update(), summaries, self.snap)
        self.assertFalse(dec.commit_allowed)
        self.assertEqual(dec.shard_verdicts[0].action, "FROZEN_STALE")

    def test_parity_failure_blocks_commit(self) -> None:
        summaries = [ShardTelemetrySummary("nip-1", 1, 6, 0, 0, 20.0, 0.1, 1.0, "v1.0.0", 1)]
        dec = self.arbiter.arbitrate("b-par", _dummy_reduction(), _dummy_update(), summaries, self.snap, observed_parity_diff=1e-4)
        self.assertFalse(dec.parity_ok)
        self.assertFalse(dec.commit_allowed)

    def test_all_sentinel_shards_quarantined_blocks_commit(self) -> None:
        summaries = [ShardTelemetrySummary("nip-1", 1, 0, 6, 0, 0.0, 0.0, 0.0, "v1.0.0", 1)]
        dec = self.arbiter.arbitrate("b-sent", _dummy_reduction(0.0), _dummy_update(valid_samples=0), summaries, self.snap)
        self.assertFalse(dec.commit_allowed)
        self.assertEqual(dec.quarantined_shards, ("nip-1",))


if __name__ == "__main__":
    unittest.main()
