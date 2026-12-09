"""Cross-batch drift arbitration, outlier shard quarantine, and felt-replacement alerts."""

from felt_dewater_align.dewater_drift_arbiter.contracts import (
    ArbitrationDecision,
    ShardTelemetrySummary,
    ShardVerdict,
)
from felt_dewater_align.dewater_drift_arbiter.service import DewaterDriftArbiterService

__all__ = [
    "ArbitrationDecision",
    "DewaterDriftArbiterService",
    "ShardTelemetrySummary",
    "ShardVerdict",
]
