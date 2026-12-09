"""Compatibility package exposing the scope governance layer under the
``nip_scope_arbiter`` name used by the press-section arbitration vocabulary."""

from felt_dewater_align.nip_scope_arbiter.service import (
    AlertStabilizer,
    FeltAlertStabilizer,
    NipScopeArbiter,
    NipScopeHistory,
    ScopeConfig,
)
from felt_dewater_align.press_scope_governance.contracts import (
    CohortScope,
    NipScopeAssignment,
    ScopeGovernanceError,
    SharingScopePlan,
    StableAlert,
)

__all__ = [
    "AlertStabilizer",
    "CohortScope",
    "FeltAlertStabilizer",
    "NipScopeArbiter",
    "NipScopeAssignment",
    "NipScopeHistory",
    "ScopeConfig",
    "ScopeGovernanceError",
    "SharingScopePlan",
    "StableAlert",
]
