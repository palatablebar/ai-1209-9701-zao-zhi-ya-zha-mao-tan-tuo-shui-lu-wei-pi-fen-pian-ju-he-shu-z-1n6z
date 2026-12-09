"""Cross-batch vacuum/speed feature normalization, sentinel isolation, and padding mask."""

from felt_dewater_align.vacuum_mask_norm.contracts import (
    FeatureWindowStats,
    MaskedBatchStats,
    MaskedFeatureRecord,
    NormalizationError,
    NormalizedMicroBatch,
)
from felt_dewater_align.vacuum_mask_norm.service import VacuumMaskNormService

__all__ = [
    "FeatureWindowStats",
    "MaskedBatchStats",
    "MaskedFeatureRecord",
    "NormalizationError",
    "NormalizedMicroBatch",
    "VacuumMaskNormService",
]
