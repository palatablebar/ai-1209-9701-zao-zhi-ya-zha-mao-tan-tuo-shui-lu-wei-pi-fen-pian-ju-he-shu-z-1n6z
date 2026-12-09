"""Service aliases for nip sharing-scope arbitration and alert stabilization.

The canonical implementation lives in
:mod:`felt_dewater_align.press_scope_governance`; this module only provides the
domain vocabulary names (``NipScopeArbiter`` / ``FeltAlertStabilizer``).
"""

from felt_dewater_align.press_scope_governance.service import (
    AlertStabilizer,
    NipScopeGovernor,
    NipScopeHistory,
)
from felt_dewater_align.press_scope_governance.contracts import ScopeConfig

NipScopeArbiter = NipScopeGovernor
FeltAlertStabilizer = AlertStabilizer

__all__ = [
    "AlertStabilizer",
    "FeltAlertStabilizer",
    "NipScopeArbiter",
    "NipScopeGovernor",
    "NipScopeHistory",
    "ScopeConfig",
]
