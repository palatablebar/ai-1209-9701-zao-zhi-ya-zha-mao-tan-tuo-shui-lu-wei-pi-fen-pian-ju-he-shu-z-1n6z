"""Canonical-key sorted compensated summation across shards and micro-batches."""

from felt_dewater_align.felt_shard_sum.contracts import (
    AlignedReductionResult,
    CanonicalSummationEntry,
    ShardPartialAccumulator,
    ShardReductionError,
)
from felt_dewater_align.felt_shard_sum.service import (
    CompensatedScalarAccumulator,
    FeltShardSumService,
    compensated_sum,
)

__all__ = [
    "AlignedReductionResult",
    "CanonicalSummationEntry",
    "CompensatedScalarAccumulator",
    "FeltShardSumService",
    "ShardPartialAccumulator",
    "ShardReductionError",
    "compensated_sum",
]
