"""Paper press-section multi-nip felt dewatering numerical alignment package."""

from felt_dewater_align.coordinator import PressCoordinator
from felt_dewater_align.press_scope_governance import (
    AlertStabilizer,
    NipScopeGovernor,
    NipScopeHistory,
    ScopeConfig,
    SharingScopePlan,
    StableAlert,
)

__version__ = "0.1.0"
__all__ = [
    "PressCoordinator",
    "AlertStabilizer",
    "NipScopeGovernor",
    "NipScopeHistory",
    "ScopeConfig",
    "SharingScopePlan",
    "StableAlert",
    "__version__",
]
