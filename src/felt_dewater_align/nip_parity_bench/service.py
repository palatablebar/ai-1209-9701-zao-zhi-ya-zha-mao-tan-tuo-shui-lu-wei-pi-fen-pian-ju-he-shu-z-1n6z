"""Five-way execution parity verifier, fault-replay harness, and linear benchmark."""

import math
import random
import time
import tracemalloc
from typing import Sequence

from felt_dewater_align.felt_shard_sum.service import FeltShardSumService
from felt_dewater_align.nip_batch_loader.contracts import RawSensorReading, TimeWindowSpec
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService
from felt_dewater_align.nip_parity_bench.contracts import BenchMetrics, FaultReplayReport, FiveWayParityReport
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot, VersionConflictError
from felt_dewater_align.press_ckpt_ledger.service import PressCkptLedgerService
from felt_dewater_align.press_weight_accum.contracts import GradientStepSpec
from felt_dewater_align.press_weight_accum.service import PressWeightAccumService
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService


def default_snapshot(rule_version: str = "v1.0.0", revision: int = 1) -> RuleVersionSnapshot:
    return RuleVersionSnapshot(
        rule_version=rule_version,
        revision=revision,
        feature_names=("vacuum_kpa", "machine_speed_mpm", "nip_load_knm", "moisture_in_pct", "felt_perm_cfm"),
        feature_means=(60.0, 1250.0, 85.0, 62.0, 48.0),
        feature_scales=(12.0, 180.0, 22.0, 3.5, 11.0),
        min_scale_eps=1e-9,
        sentinel_floor=-900.0,
        ridge_alpha=0.05,
        l2_clip_norm=5.0,
        base_lr=0.02,
        decay_rate=0.05,
        drift_z_limit=4.0,
        felt_replace_threshold=14.0,
        felt_watch_threshold=17.5,
        max_window_skew_ms=60000,
        created_at_ms=1_700_000_000_000,
    )


class NipParityBenchService:
    """Verifies 5-way numerical alignment, fault resilience, and O(N) performance."""

    def __init__(self) -> None:
        self._loader = NipBatchLoaderService()
        self._norm = VacuumMaskNormService()
        self._shard_sum = FeltShardSumService()
        self._accum = PressWeightAccumService(self._shard_sum)

    def generate_synthetic_readings(
        self, count: int, batch_id: str = "synth-batch", start_ms: int = 1_700_000_000_000,
        seed: int = 42, offset_bias: float = 0.0,
    ) -> list[RawSensorReading]:
        rng = random.Random(seed)
        readings: list[RawSensorReading] = []
        for idx in range(count):
            nip_id = (idx % 4) + 1
            vac = offset_bias + 58.0 + rng.uniform(-10.0, 12.0)
            spd = 1240.0 + rng.uniform(-90.0, 110.0)
            load = 82.0 + rng.uniform(-15.0, 18.0)
            moist = 61.5 + rng.uniform(-2.5, 2.5)
            perm = 47.0 + rng.uniform(-8.0, 9.0)
            dewater = (
                19.4 + 0.06 * ((vac - offset_bias) - 58.0) - 0.002 * (spd - 1240.0)
                + 0.03 * (load - 82.0) + 0.12 * (perm - 47.0) + rng.uniform(-0.25, 0.25)
            )
            readings.append(RawSensorReading(
                f"{batch_id}-s{idx:05d}", batch_id, f"nip-{nip_id}", nip_id, f"UHLE-{nip_id}A",
                start_ms + idx * 100, idx, vac, spd, load, moist, perm, dewater, 1.0 + 0.1 * (idx % 3), False,
            ))
        return readings

    def _run_mode(
        self, readings: Sequence[RawSensorReading], snapshot: RuleVersionSnapshot, step_spec: GradientStepSpec,
        micro_batch_size: int, pad_to_multiple: bool, shard_by_key: bool,
    ):
        report = self._loader.slice_micro_batches(
            readings, micro_batch_size=micro_batch_size,
            batch_id=readings[0].batch_id if readings else "empty",
            pad_to_multiple=pad_to_multiple, shard_by_key=shard_by_key,
            pad_fill_value=999_999.0 if pad_to_multiple else 0.0,
        )
        norm_batches = self._norm.normalize_slices(report.slices, snapshot=snapshot)
        by_shard: dict[str, list] = {}
        for nb in norm_batches:
            by_shard.setdefault(nb.shard_id, []).append(nb)
        partials = [self._shard_sum.build_shard_partial(batches, snapshot, shard_id=sid) for sid, batches in sorted(by_shard.items())]
        return self._shard_sum.reduce_shards(partials, snapshot), self._accum.accumulate_batches(norm_batches, step_spec, snapshot)

    def run_five_way_parity(
        self, readings: Sequence[RawSensorReading], snapshot: RuleVersionSnapshot,
        step_spec: GradientStepSpec, tol: float = 1e-10,
    ) -> FiveWayParityReport:
        shuffled = list(readings)
        random.Random(9701).shuffle(shuffled)
        modes = {
            "single": self._run_mode(readings, snapshot, step_spec, 1, False, False),
            "micro": self._run_mode(readings, snapshot, step_spec, 4, True, False),
            "full": self._run_mode(readings, snapshot, step_spec, max(1, len(readings)), False, False),
            "shuffled": self._run_mode(shuffled, snapshot, step_spec, 5, True, False),
            "sharded": self._run_mode(shuffled, snapshot, step_spec, 3, True, True),
        }
        ref_red, ref_upd = modes["single"]
        max_sum_diff = max_weight_diff = max_bias_diff = max_loss_diff = 0.0
        mode_digests: dict[str, str] = {}
        for name, (red, upd) in modes.items():
            mode_digests[name] = red.canonical_digest
            max_sum_diff = max(max_sum_diff, *(abs(a - b) for a, b in zip(ref_red.feature_sums, red.feature_sums)))
            max_weight_diff = max(max_weight_diff, *(abs(a - b) for a, b in zip(ref_upd.new_weights, upd.new_weights)))
            max_bias_diff = max(max_bias_diff, abs(ref_upd.new_bias - upd.new_bias))
            max_loss_diff = max(max_loss_diff, abs(ref_upd.mean_squared_loss - upd.mean_squared_loss))
        digest_match = len(set(mode_digests.values())) == 1
        all_passed = digest_match and max_sum_diff <= tol and max_weight_diff <= tol and max_bias_diff <= tol and max_loss_diff <= tol
        return FiveWayParityReport(
            len(readings), snapshot.rule_version, snapshot.revision, max_sum_diff,
            max_weight_diff, max_bias_diff, max_loss_diff, digest_match, all_passed, mode_digests,
        )

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> BenchMetrics:
        snap = default_snapshot()
        readings = self.generate_synthetic_readings(items, batch_id="bench-batch")
        step_spec = GradientStepSpec(0, snap.rule_version, snap.revision, (0.85, -0.35, 0.55, 0.42, 0.65), 19.5)
        tracemalloc.start()
        t0 = time.perf_counter()
        batch_latencies: list[float] = []
        report = self._loader.slice_micro_batches(readings, micro_batch_size=max(1, batch_size), batch_id="bench-batch")
        partials = []
        for sl in report.slices:
            bt0 = time.perf_counter()
            partials.append(self._accum.compute_micro_batch_gradients(self._norm.normalize_slice(sl, snap), step_spec, snap))
            batch_latencies.append((time.perf_counter() - bt0) * 1000.0)
        self._accum.apply_accumulated_step(partials, step_spec, snap)
        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sorted_lat = sorted(batch_latencies) or [0.0]
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
        peak_kib = peak_bytes / 1024.0
        return BenchMetrics(items, batch_size, elapsed_ms, items / (elapsed_ms / 1000.0), sorted_lat[p95_idx], peak_kib, peak_kib < max(4096.0, items * 8.0))

    def run_fault_replay(self) -> FaultReplayReport:
        snap = default_snapshot()
        step_spec = GradientStepSpec(0, snap.rule_version, snap.revision, (0.85, -0.35, 0.55, 0.42, 0.65), 19.5)
        readings = self.generate_synthetic_readings(48, batch_id="replay-parity")
        parity = self.run_five_way_parity(readings, snap, step_spec)

        padded_clean = self._run_mode(readings, snap, step_spec, 7, False, False)
        padded_dirty = self._run_mode(readings, snap, step_spec, 7, True, True)
        padding_diff = max(abs(a - b) for a, b in zip(padded_clean[1].new_weights, padded_dirty[1].new_weights))
        padding_ok = padding_diff <= 1e-12 and padded_clean[0].canonical_digest == padded_dirty[0].canonical_digest

        off_stats = self._norm.compute_shifted_stats(self.generate_synthetic_readings(32, "replay-offset", offset_bias=1e9), snap.sentinel_floor, snap.min_scale_eps)
        base_stats = self._norm.compute_shifted_stats(self.generate_synthetic_readings(32, "replay-offset", offset_bias=0.0), snap.sentinel_floor, snap.min_scale_eps)
        scale_err = abs(off_stats.scales[0] - base_stats.scales[0])
        offset_ok = scale_err <= 1e-5 and math.isfinite(off_stats.means[0])

        win = TimeWindowSpec("win-causal", 1_700_000_000_000, 1_700_000_002_000)
        mixed = list(readings[:10]) + [RawSensorReading("future-leak-1", "replay-parity", "nip-1", 1, "UHLE-1A", 1_700_000_009_999, 999, 70.0, 1200.0, 80.0, 62.0, 48.0, 21.0)]
        ing = self._loader.slice_micro_batches(mixed, micro_batch_size=5, window=win)
        future_ok = ing.rejected_future == 1 and "future-leak-1" in ing.rejected_sample_ids

        ledger = PressCkptLedgerService(":memory:", snap, step_spec.weights, step_spec.bias)
        reg_v2 = ledger.register_rule_version(default_snapshot("v2.0.0", 1), expected_revision=1, activate=True)
        ledger.commit_batch("b-v2", "idem-v2", "v2.0.0", reg_v2.revision, step_spec.weights, 19.8, 1, 16, "d-v2", {"loss": 0.1})
        rb = ledger.rollback_to_version("v1.0.0", expected_revision=reg_v2.revision + 1, reason="drift spike")
        stale_blocked = False
        try:
            ledger.commit_batch("b-v2-stale", "idem-v2-stale", "v2.0.0", reg_v2.revision + 1, step_spec.weights, 19.9, 2, 8, "d-stale", {"loss": 0.2})
        except VersionConflictError:
            stale_blocked = True
        ledger.close()
        rollback_ok = rb.frozen_batch_count == 1 and rb.active_snapshot.rule_version == "v1.0.0" and stale_blocked

        return FaultReplayReport(
            parity.all_passed, padding_ok, offset_ok, future_ok, rollback_ok,
            parity.all_passed and padding_ok and offset_ok and future_ok and rollback_ok,
            {
                "max_weight_diff": parity.max_weight_diff,
                "padding_diff": padding_diff,
                "offset_scale_error": scale_err,
                "rejected_future": ing.rejected_future,
                "frozen_batches_after_rollback": rb.frozen_batch_count,
            },
        )
