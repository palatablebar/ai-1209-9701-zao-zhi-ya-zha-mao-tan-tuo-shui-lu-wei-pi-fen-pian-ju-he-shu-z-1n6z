"""Deterministic nip sharing-scope adjudication and serving alert stabilization.

The governor answers the question *"which press nips may share one calibration
scope?"* with an explicit, evidence-based rule:

1. **Hard safety gate** -- a shard verdict of ``QUARANTINE`` (over-limit /
   severe outlier / missing-sentinel flood / non-finite) or ``FROZEN_STALE``
   removes the whole nip from the effective calibration scope.  Its readings
   never enter the weight update or the scope-consistent alert aggregate, so a
   faulty zone cannot drag healthy-zone weights.
2. **Evidence sufficiency** -- a nip with at least
   ``min_independent_samples`` valid readings is an *independent anchor*.
3. **Compatibility clustering** -- healthy nips are greedily grouped into
   cohorts by weighted mean dewater, mean residual and feature-z envelope
   against the cohort anchor.  A sparse nip joins a cohort only when the
   compatibility tolerances hold; sparse peers may form their own cohort.
4. **Local-degradation guard** -- a sparse nip that shows residual/z drift or
   diverges strongly from every reachable cohort is adjudicated
   ``LOCAL_GUARD`` and kept out of the shared pool; its degradation remains
   visible through per-nip health scores and the scope report instead of being
   averaged away.
5. **Target-level wear is not a data fault** -- a nip with normal features but
   low mean dewater stays in scope (it is the real felt-replacement signal) and
   drives the alert thresholds.

``AlertStabilizer`` keeps the *in-use* warning stable across sparse batches via
EWMA smoothing, consecutive-confirmation transitions and recovery hysteresis;
failed/invalid batches never feed it, so the served prediction and alert stay
unchanged on conflict or whole-batch failure.
"""

import math
from typing import Mapping, Sequence

from felt_dewater_align.dewater_drift_arbiter.contracts import (
    ShardTelemetrySummary,
    ShardVerdict,
)
from felt_dewater_align.press_ckpt_ledger.contracts import RuleVersionSnapshot
from felt_dewater_align.press_scope_governance.contracts import (
    ALERT_RANK,
    ROLE_INDEPENDENT,
    ROLE_ISOLATED_FAULT,
    ROLE_LOCAL_DRIFT,
    ROLE_LOCAL_GUARD,
    ROLE_PEER_COHORT,
    ROLE_SHARED_COHORT,
    ROLE_STALE,
    ROLE_STANDALONE_SPARSE,
    CohortScope,
    NipScopeAssignment,
    ScopeConfig,
    SharingScopePlan,
    StableAlert,
)

_ACTION_RANK = {"ACCEPT": 1, "DOWNWEIGHT": 2, "QUARANTINE": 3, "FROZEN_STALE": 4}


class NipScopeHistory:
    """Bounded per-nip EWMA evidence retained across batches (O(nips) memory)."""

    def __init__(self, alpha: float = 0.5) -> None:
        self._alpha = float(alpha)
        self._state: dict[int, dict[str, float]] = {}

    def observe(self, nip_id: int, mean_dewater: float, valid_count: int, max_abs_z: float) -> None:
        if not (math.isfinite(mean_dewater) and math.isfinite(max_abs_z)):
            return
        prev = self._state.get(nip_id)
        if prev is None or valid_count <= 0:
            self._state[nip_id] = {
                "ewma_mean_dewater": float(mean_dewater),
                "ewma_max_abs_z": float(max_abs_z),
                "batches": 1.0,
                "last_valid_count": float(valid_count),
            }
            return
        a = self._alpha
        prev["ewma_mean_dewater"] = a * mean_dewater + (1.0 - a) * prev["ewma_mean_dewater"]
        prev["ewma_max_abs_z"] = a * max_abs_z + (1.0 - a) * prev["ewma_max_abs_z"]
        prev["batches"] += 1.0
        prev["last_valid_count"] = float(valid_count)

    def get(self, nip_id: int) -> Mapping[str, float] | None:
        return self._state.get(nip_id)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {str(nip): dict(state) for nip, state in sorted(self._state.items())}


class _NipAggregate:
    """Per-nip roll-up of one batch's shard telemetry and verdicts."""

    __slots__ = (
        "nip_id", "shard_ids", "valid_count", "dewater_num", "residual_num",
        "max_abs_z", "worst_action", "reasons",
    )

    def __init__(self, nip_id: int) -> None:
        self.nip_id = nip_id
        self.shard_ids: list[str] = []
        self.valid_count = 0
        self.dewater_num = 0.0
        self.residual_num = 0.0
        self.max_abs_z = 0.0
        self.worst_action = "ACCEPT"
        self.reasons: list[str] = []

    @property
    def mean_dewater(self) -> float:
        return self.dewater_num / self.valid_count if self.valid_count > 0 else 0.0

    @property
    def mean_residual(self) -> float:
        return self.residual_num / self.valid_count if self.valid_count > 0 else 0.0

    def add(self, summary: ShardTelemetrySummary, verdict: ShardVerdict) -> None:
        self.shard_ids.append(summary.shard_id)
        weight = max(0, int(summary.valid_count))
        self.valid_count += weight
        self.dewater_num += float(summary.mean_dewater) * weight
        self.residual_num += float(summary.mean_residual) * weight
        if math.isfinite(summary.max_abs_z):
            self.max_abs_z = max(self.max_abs_z, float(summary.max_abs_z))
        if _ACTION_RANK.get(verdict.action, 0) > _ACTION_RANK.get(self.worst_action, 0):
            self.worst_action = verdict.action
        if verdict.action != "ACCEPT" and verdict.reason and verdict.reason not in self.reasons:
            self.reasons.append(verdict.reason)


def _compatible(a: _NipAggregate, b: _NipAggregate, cfg: ScopeConfig, snap: RuleVersionSnapshot) -> bool:
    """Statistical compatibility for sharing a calibration cohort."""
    if a.max_abs_z > snap.drift_z_limit or b.max_abs_z > snap.drift_z_limit:
        return False
    return (
        abs(a.mean_dewater - b.mean_dewater) <= cfg.compat_mean_delta
        and abs(a.mean_residual - b.mean_residual) <= cfg.compat_residual_limit
    )


def _sparse_guarded(
    agg: _NipAggregate,
    cfg: ScopeConfig,
    snap: RuleVersionSnapshot,
    reference_means: Sequence[float],
) -> tuple[bool, tuple[str, ...]]:
    """Decide whether sparse evidence is too divergent/drifted to be safely shared."""
    reasons: list[str] = []
    if agg.max_abs_z > snap.drift_z_limit:
        reasons.append(f"sparse nip drift envelope z={agg.max_abs_z:.2f}>{snap.drift_z_limit:.1f}")
    if abs(agg.mean_residual) > cfg.scope_local_residual_limit:
        reasons.append(
            f"sparse nip mean residual {agg.mean_residual:.2f} exceeds guard {cfg.scope_local_residual_limit:.1f}"
        )
    if reference_means:
        nearest = min(abs(agg.mean_dewater - m) for m in reference_means)
        if nearest > cfg.guard_mean_delta:
            reasons.append(
                f"sparse nip mean dewater {agg.mean_dewater:.2f} diverges {nearest:.2f} "
                f"from nearest cohort beyond guard {cfg.guard_mean_delta:.1f}"
            )
    return bool(reasons), tuple(reasons)


class NipScopeGovernor:
    """Adjudicates per-nip calibration scope and compatibility cohorts for a batch."""

    ADJUDICATION_RULE = (
        "hard-quarantine/stale shards excluded; dense healthy nips anchor cohorts; "
        "sparse nips join only compatible cohorts or form sparse peers; "
        "sparse divergent/drift nips are guarded out of the shared pool"
    )

    def resolve_plan(
        self,
        batch_id: str,
        summaries: Sequence[ShardTelemetrySummary],
        verdicts: Sequence[ShardVerdict] | Mapping[str, ShardVerdict],
        snapshot: RuleVersionSnapshot,
        config: ScopeConfig | None = None,
        history: NipScopeHistory | None = None,
    ) -> SharingScopePlan:
        cfg = config or ScopeConfig()
        verdict_by_shard: Mapping[str, ShardVerdict]
        if isinstance(verdicts, Mapping):
            verdict_by_shard = verdicts
        else:
            verdict_by_shard = {v.shard_id: v for v in verdicts}

        aggs: dict[int, _NipAggregate] = {}
        for summary in summaries:
            agg = aggs.setdefault(summary.nip_id, _NipAggregate(summary.nip_id))
            verdict = verdict_by_shard.get(summary.shard_id)
            if verdict is None:
                verdict = ShardVerdict(summary.shard_id, summary.nip_id, "ACCEPT", 1.0, "implicit accept")
            agg.add(summary, verdict)

        assignments: list[NipScopeAssignment] = []
        cohorts: list[CohortScope] = []
        effective_shards: list[str] = []
        effective_nips: list[int] = []
        excluded_nips: list[int] = []
        sparse_nips: list[int] = []
        isolated_nips: list[int] = []
        guard_nips: list[int] = []
        effective_samples = 0

        healthy: list[_NipAggregate] = []

        def admit(agg: _NipAggregate) -> None:
            nonlocal effective_samples
            effective_shards.extend(agg.shard_ids)
            effective_nips.append(agg.nip_id)
            effective_samples += agg.valid_count

        # ---- Hard gates and moderate-drift handling, in nip order ---------------
        for nip_id in sorted(aggs):
            agg = aggs[nip_id]
            if agg.worst_action == "FROZEN_STALE":
                assignments.append(self._assignment(
                    agg, ROLE_STALE, None, False, False,
                    tuple(agg.reasons) or ("stale rule version",), {},
                ))
                excluded_nips.append(nip_id)
            elif agg.worst_action == "QUARANTINE":
                assignments.append(self._assignment(
                    agg, ROLE_ISOLATED_FAULT, None, False, False,
                    tuple(agg.reasons) or ("over-limit / quarantined shard",),
                    {"worst_action_rank": float(_ACTION_RANK["QUARANTINE"])},
                ))
                excluded_nips.append(nip_id)
                isolated_nips.append(nip_id)
            elif agg.worst_action == "DOWNWEIGHT":
                # Valid long-tail drift is retained in calibration but placed in its
                # own local cohort so it cannot be merged into the healthy scope.
                cid = f"LOCAL-DRIFT-N{nip_id:02d}"
                cohorts.append(CohortScope(
                    cohort_id=cid, anchor_nip_id=nip_id, nip_ids=(nip_id,), role=ROLE_LOCAL_DRIFT,
                    mean_dewater=agg.mean_dewater, mean_residual=agg.mean_residual,
                    valid_count=agg.valid_count, shared=False,
                ))
                assignments.append(self._assignment(
                    agg, ROLE_LOCAL_DRIFT, cid, True, False,
                    tuple(agg.reasons) + ("moderate drift retained with verdict damping",),
                    {"drift_z": round(agg.max_abs_z, 6)},
                ))
                admit(agg)
                if agg.valid_count < cfg.min_independent_samples:
                    sparse_nips.append(nip_id)
            else:
                healthy.append(agg)
                if agg.valid_count < cfg.min_independent_samples:
                    sparse_nips.append(nip_id)

        # ---- Trusted cohorts anchored by dense healthy nips ---------------------
        dense = [a for a in healthy if a.valid_count >= cfg.min_independent_samples]
        sparse = [a for a in healthy if a.valid_count < cfg.min_independent_samples]

        builder_cohorts: list[dict[str, object]] = []
        for agg in sorted(dense, key=lambda a: a.nip_id):
            match = next(
                (c for c in builder_cohorts if _compatible(agg, c["anchor"], cfg, snapshot)),  # type: ignore[arg-type]
                None,
            )
            if match is None:
                builder_cohorts.append({"id": f"COHORT-N{agg.nip_id:02d}", "anchor": agg, "members": [agg]})
            else:
                match["members"].append(agg)  # type: ignore[union-attr]

        dense_anchor_means = [float(c["anchor"].mean_dewater) for c in builder_cohorts]  # type: ignore[attr-defined]

        # ---- Sparse healthy nips: join a dense cohort, or queue for peers ------
        peer_groups: list[dict[str, object]] = []
        cohort_membership: dict[int, tuple[str, str]] = {}
        for agg in sorted(sparse, key=lambda a: a.nip_id):
            guarded, guard_reasons = _sparse_guarded(agg, cfg, snapshot, dense_anchor_means)
            if guarded:
                hist = history.get(agg.nip_id) if history is not None else None
                assignments.append(self._assignment(
                    agg, ROLE_LOCAL_GUARD, None, False, False, guard_reasons,
                    {"history_batches": float(hist.get("batches", 0.0)) if hist is not None else 0.0},
                ))
                excluded_nips.append(agg.nip_id)
                guard_nips.append(agg.nip_id)
                continue

            match = next(
                (c for c in builder_cohorts if _compatible(agg, c["anchor"], cfg, snapshot)),  # type: ignore[arg-type]
                None,
            )
            if match is not None:
                match["members"].append(agg)  # type: ignore[union-attr]
                cohort_membership[agg.nip_id] = (str(match["id"]), ROLE_SHARED_COHORT)
            else:
                peer_match = next(
                    (g for g in peer_groups if _compatible(agg, g["anchor"], cfg, snapshot)),  # type: ignore[arg-type]
                    None,
                )
                if peer_match is None:
                    peer_groups.append({"id": f"PEER-N{agg.nip_id:02d}", "anchor": agg, "members": [agg]})
                else:
                    peer_match["members"].append(agg)  # type: ignore[union-attr]

        # ---- Emit dense-anchored cohorts and their assignments ------------------
        for c in builder_cohorts:
            members: list[_NipAggregate] = list(c["members"])  # type: ignore[arg-type]
            member_ids = tuple(a.nip_id for a in members)
            anchor = next((a for a in members if a.valid_count >= cfg.min_independent_samples), members[0])
            cid = str(c["id"])
            cohorts.append(CohortScope(
                cohort_id=cid, anchor_nip_id=anchor.nip_id, nip_ids=member_ids,
                role=ROLE_SHARED_COHORT if len(member_ids) > 1 else ROLE_INDEPENDENT,
                mean_dewater=self._weighted_mean(members, "mean_dewater"),
                mean_residual=self._weighted_mean(members, "mean_residual"),
                valid_count=sum(a.valid_count for a in members),
                shared=len(member_ids) > 1,
            ))
            for a in members:
                if a.nip_id in cohort_membership:
                    continue  # sparse joiners already tagged ROLE_SHARED_COHORT
                role = ROLE_INDEPENDENT if a.valid_count >= cfg.min_independent_samples else ROLE_STANDALONE_SPARSE
                cohort_membership[a.nip_id] = (cid, role)

        # ---- Emit sparse peer cohorts (with a final divergence guard) -----------
        for g in peer_groups:
            members: list[_NipAggregate] = list(g["members"])  # type: ignore[arg-type]
            kept: list[_NipAggregate] = []
            ref_means = list(dense_anchor_means)
            for a in members:
                guarded, reasons = _sparse_guarded(a, cfg, snapshot, ref_means + [m.mean_dewater for m in kept])
                if guarded:
                    assignments.append(self._assignment(a, ROLE_LOCAL_GUARD, None, False, False, reasons, {}))
                    excluded_nips.append(a.nip_id)
                    guard_nips.append(a.nip_id)
                else:
                    kept.append(a)
            if not kept:
                continue
            kept_ids = tuple(a.nip_id for a in kept)
            peer_cid = f"PEER-COHORT-{'-'.join(str(n) for n in kept_ids)}"
            cohorts.append(CohortScope(
                cohort_id=peer_cid, anchor_nip_id=kept[0].nip_id, nip_ids=kept_ids,
                role=ROLE_PEER_COHORT if len(kept) > 1 else ROLE_STANDALONE_SPARSE,
                mean_dewater=self._weighted_mean(kept, "mean_dewater"),
                mean_residual=self._weighted_mean(kept, "mean_residual"),
                valid_count=sum(a.valid_count for a in kept), shared=len(kept) > 1,
            ))
            for a in kept:
                role = ROLE_PEER_COHORT if len(kept) > 1 else ROLE_STANDALONE_SPARSE
                cohort_membership[a.nip_id] = (peer_cid, role)

        # ---- Finalize assignments for every cohort-admitted healthy nip --------
        cohort_by_id = {c.cohort_id: c for c in cohorts}
        for agg in healthy:
            membership = cohort_membership.get(agg.nip_id)
            if membership is None:
                # Guarded sparse nips were already emitted; anything else is defensive.
                if agg.nip_id not in excluded_nips:
                    assignments.append(self._assignment(
                        agg, ROLE_STANDALONE_SPARSE, None, True, True,
                        ("no cohort adjudicated; retained with standalone sparse handling",), {},
                    ))
                    admit(agg)
                continue
            cid, role = membership
            cohort = cohort_by_id[cid]
            hist = history.get(agg.nip_id) if history is not None else None
            evidence = {
                "valid_count": float(agg.valid_count),
                "cohort_size": float(len(cohort.nip_ids)),
            }
            if hist is not None:
                evidence["history_batches"] = float(hist.get("batches", 0.0))
                evidence["history_mean_dewater"] = float(hist.get("ewma_mean_dewater", agg.mean_dewater))
            assignments.append(self._assignment(
                agg, role, cid, True, True, (self._role_reason(agg, role, cohort),), evidence,
            ))
            admit(agg)

        assignments.sort(key=lambda a: a.nip_id)
        cohorts.sort(key=lambda c: c.cohort_id)
        return SharingScopePlan(
            batch_id=batch_id,
            rule_version=snapshot.rule_version,
            revision=snapshot.revision,
            assignments=tuple(assignments),
            cohorts=tuple(cohorts),
            effective_shard_ids=tuple(dict.fromkeys(effective_shards)),
            effective_nip_ids=tuple(sorted(set(effective_nips))),
            excluded_nip_ids=tuple(sorted(set(excluded_nips))),
            sparse_nip_ids=tuple(sorted(set(sparse_nips))),
            isolated_nip_ids=tuple(sorted(set(isolated_nips))),
            local_guard_nip_ids=tuple(sorted(set(guard_nips))),
            effective_valid_samples=effective_samples,
            adjudication_rule=self.ADJUDICATION_RULE,
            config=cfg.to_dict(),
        )

    @staticmethod
    def _weighted_mean(members: Sequence[_NipAggregate], attr: str) -> float:
        total_w = sum(a.valid_count for a in members)
        if total_w <= 0:
            return 0.0
        return sum(getattr(a, attr) * a.valid_count for a in members) / total_w

    @staticmethod
    def _assignment(
        agg: _NipAggregate, role: str, cohort_id: str | None,
        included: bool, compatible: bool, reasons: tuple[str, ...], evidence: dict[str, float],
    ) -> NipScopeAssignment:
        return NipScopeAssignment(
            nip_id=agg.nip_id,
            shard_ids=tuple(agg.shard_ids),
            valid_count=agg.valid_count,
            role=role,
            cohort_id=cohort_id,
            included_in_calibration=included,
            compatible=compatible,
            mean_dewater=agg.mean_dewater,
            mean_residual=agg.mean_residual,
            max_abs_z=agg.max_abs_z,
            verdict_action=agg.worst_action,
            reasons=tuple(r for r in reasons if r),
            evidence=evidence,
        )

    @staticmethod
    def _role_reason(agg: _NipAggregate, role: str, cohort: CohortScope) -> str:
        if role == ROLE_INDEPENDENT:
            return f"nip has {agg.valid_count} valid readings (>= evidence threshold); anchors cohort {cohort.cohort_id}"
        if role == ROLE_SHARED_COHORT:
            return (
                f"sparse nip ({agg.valid_count} readings) compatible with cohort "
                f"{cohort.cohort_id} (anchor nip {cohort.anchor_nip_id}); sharing scope admitted"
            )
        if role == ROLE_PEER_COHORT:
            return f"sparse nip pooled with mutually compatible sparse peers in {cohort.cohort_id}"
        return f"sparse nip has no compatible anchor/peer; retained standalone with smoothed alert evidence ({cohort.cohort_id})"


class AlertStabilizer:
    """Stateful hysteresis/confirmation wrapper around scope-consistent batch alerts."""

    def __init__(
        self,
        config: ScopeConfig | None = None,
        initial_level: str = "NORMAL",
        initial_predicted_eff: float = 19.5,
    ) -> None:
        self._config = config or ScopeConfig()
        if initial_level not in ALERT_RANK:
            raise ScopeGovernanceError(f"Unknown initial alert level: {initial_level}")
        self.level = initial_level
        self.smoothed_pred = float(initial_predicted_eff)
        self._candidate: str | None = None
        self._streak = 0
        self._observations = 0
        self._last_sparse = False
        self._last_required = self._config.alert_confirm_batches

    @property
    def config(self) -> ScopeConfig:
        return self._config

    def export_state(self) -> tuple[object, ...]:
        """Export the mutable state so a staged observation can be rolled back."""
        return (
            self.level, self.smoothed_pred, self._candidate, self._streak,
            self._observations, self._last_sparse, self._last_required,
        )

    def restore_state(self, state: tuple[object, ...]) -> None:
        """Restore state produced by :meth:`export_state` (e.g. after a commit conflict)."""
        (
            self.level, self.smoothed_pred, self._candidate, self._streak,
            self._observations, self._last_sparse, self._last_required,
        ) = state  # type: ignore[misc]

    def observe(
        self,
        raw_level: str,
        raw_predicted_eff: float,
        snapshot: RuleVersionSnapshot,
        effective_samples: int,
        effective_nips: int,
        config: ScopeConfig | None = None,
    ) -> StableAlert:
        cfg = config or self._config
        if raw_level not in ALERT_RANK:
            raise ScopeGovernanceError(f"Unknown raw alert level: {raw_level}")
        sparse = (
            effective_samples < cfg.alert_sparse_min_samples
            or effective_nips < cfg.alert_sparse_min_nips
        )
        self._last_sparse = sparse
        alpha = cfg.alert_sparse_ewma_alpha if sparse else cfg.alert_ewma_alpha
        if math.isfinite(raw_predicted_eff):
            self.smoothed_pred = alpha * float(raw_predicted_eff) + (1.0 - alpha) * self.smoothed_pred
        self._observations += 1

        changed = False
        pending = False
        required = cfg.alert_confirm_batches

        if raw_level == self.level:
            self._candidate = None
            self._streak = 0
        else:
            if self._candidate == raw_level:
                self._streak += 1
            else:
                self._candidate = raw_level
                self._streak = 1
            # Strong, well-evidenced severe degradation may act on the first batch;
            # sparse evidence always goes through full confirmation.
            strong_severe = (
                not sparse
                and raw_level == "REPLACE_FELT"
                and math.isfinite(raw_predicted_eff)
                and raw_predicted_eff <= snapshot.felt_replace_threshold - cfg.alert_severe_pred_margin
            )
            if strong_severe:
                required = 1
            elif ALERT_RANK[raw_level] < ALERT_RANK[self.level]:
                required = cfg.alert_recover_confirm_batches
            self._last_required = required

            if self._streak >= required:
                if ALERT_RANK[raw_level] < ALERT_RANK[self.level]:
                    boundary = (
                        snapshot.felt_replace_threshold
                        if self.level == "REPLACE_FELT"
                        else snapshot.felt_watch_threshold
                    )
                    # Recovery hysteresis: the smoothed estimate must clear the band
                    # boundary plus margin before the warning is withdrawn.
                    if self.smoothed_pred < boundary + cfg.alert_hysteresis:
                        pending = True
                    else:
                        self.level = raw_level
                        changed = True
                        self._candidate = None
                        self._streak = 0
                else:
                    self.level = raw_level
                    changed = True
                    self._candidate = None
                    self._streak = 0

        return StableAlert(
            level=self.level,
            predicted_efficiency_pct=self.smoothed_pred,
            raw_level=raw_level,
            raw_predicted_efficiency_pct=float(raw_predicted_eff)
            if math.isfinite(raw_predicted_eff) else None,
            candidate_level=self._candidate,
            candidate_streak=self._streak,
            required_confirm=self._last_required,
            changed=changed,
            held=not changed,
            pending=pending,
            sparse_evidence=sparse,
            smoothed_predicted_eff=self.smoothed_pred,
            observations=self._observations,
        )

    def hold(self) -> StableAlert:
        """Return the current serving state without consuming a batch observation."""
        return StableAlert(
            level=self.level,
            predicted_efficiency_pct=self.smoothed_pred,
            raw_level=None,
            raw_predicted_efficiency_pct=None,
            candidate_level=self._candidate,
            candidate_streak=self._streak,
            required_confirm=self._last_required,
            changed=False,
            held=True,
            pending=False,
            sparse_evidence=self._last_sparse,
            smoothed_predicted_eff=self.smoothed_pred,
            observations=self._observations,
        )

    def snapshot(self) -> dict[str, object]:
        return {
            "level": self.level,
            "predicted_efficiency_pct": round(self.smoothed_pred, 6),
            "candidate_level": self._candidate,
            "candidate_streak": self._streak,
            "observations": self._observations,
            "sparse_last": self._last_sparse,
        }
