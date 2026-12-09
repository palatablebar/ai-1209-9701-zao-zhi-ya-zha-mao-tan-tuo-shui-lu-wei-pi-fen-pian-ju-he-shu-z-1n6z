"""Contracts for 5-way numerical parity checks, fault replay, and linear benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single, micro, full, shuffled, and sharded execution modes."""

    sample_count: int
    rule_version: str
    revision: int
    max_sum_diff: float
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    digest_match: bool
    all_passed: bool
    mode_digests: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "rule_version": self.rule_version,
            "revision": self.revision,
            "max_sum_diff": self.max_sum_diff,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_loss_diff": self.max_loss_diff,
            "digest_match": self.digest_match,
            "all_passed": self.all_passed,
            "mode_digests": self.mode_digests,
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_ms: float
    peak_kib: float
    linear_scaling_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_ms": round(self.p95_ms, 3),
            "peak_kib": round(self.peak_kib, 2),
            "linear_scaling_ok": self.linear_scaling_ok,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated outcome of five-way parity, masking, offset, window, and rollback replay."""

    parity_passed: bool
    padding_zero_leak_passed: bool
    extreme_offset_passed: bool
    future_window_blocked: bool
    rollback_freeze_passed: bool
    all_passed: bool
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "parity_passed": self.parity_passed,
            "padding_zero_leak_passed": self.padding_zero_leak_passed,
            "extreme_offset_passed": self.extreme_offset_passed,
            "future_window_blocked": self.future_window_blocked,
            "rollback_freeze_passed": self.rollback_freeze_passed,
            "all_passed": self.all_passed,
            "details": self.details,
        }
