"""Router that dual-runs incumbent and candidate sinter policies on the same furnace batch.

The router never touches production weights or the WAL ledger directly.  Every shadow
evaluation starts from independent in-memory model states, while promotion and rollback
are delegated to injected coordinator callbacks so the ledger remains the single source
of truth for the active policy.
"""

from __future__ import annotations

import threading
import time
import tracemalloc
from typing import Callable, Optional

from hip_ball_density.densify_step_ctrl import DensifyModelState, DensifyStepController
from hip_ball_density.hip_checkpoint_wal.contracts import SinterPolicyVersion
from hip_ball_density.porosity_drift_gate import PorosityDriftArbiter
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.sinter_batch_feed import HipFeedIngestor, WindowSpec
from hip_ball_density.vessel_tree_agg import VesselTreeReducer

from .contracts import (
    TERMINAL_STATES,
    TRIAL_ABANDONED,
    TRIAL_PROMOTED,
    TRIAL_ROLLED_BACK,
    TRIAL_RUNNING,
    ShadowBatchResult,
    ShadowPipelineReport,
    ShadowTrialConfig,
    ShadowTrialError,
    ShadowTrialStatus,
    UnderburnWarning,
)

# Callbacks invoked by the router when the system decides to switch back and forth.
PromoteCallback = Callable[[SinterPolicyVersion], object]
RollbackCallback = Callable[[str, str], object]


def _clone_active(policy: SinterPolicyVersion) -> SinterPolicyVersion:
    """Return an ACTIVE view of a policy so the gate/version guards accept shadow math."""
    return SinterPolicyVersion(
        policy_version=policy.policy_version,
        revision=policy.revision,
        min_scale_floor=policy.min_scale_floor,
        l2_reg=policy.l2_reg,
        clip_norm=policy.clip_norm,
        base_lr=policy.base_lr,
        lr_decay=policy.lr_decay,
        porosity_drift_limit=policy.porosity_drift_limit,
        quarantine_z_limit=policy.quarantine_z_limit,
        downweight_z_limit=policy.downweight_z_limit,
        status="ACTIVE",
        created_at_ms=policy.created_at_ms,
    )


class ShadowTrialRouter:
    """Thread-safe shadow/canary trial lifecycle and evaluation router."""

    def __init__(
        self,
        promote_callback: PromoteCallback,
        rollback_callback: RollbackCallback,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._feed = HipFeedIngestor()
        self._scaler = PowderMaskScaler()
        self._reducer = VesselTreeReducer()
        self._step_ctrl = DensifyStepController()
        self._arbiter = PorosityDriftArbiter()
        self._promote = promote_callback
        self._rollback = rollback_callback
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._lock = threading.RLock()
        self._status: Optional[ShadowTrialStatus] = None
        # Version-bound underburn warning ledger; keys are policy versions.
        self._underburn: dict[str, list[UnderburnWarning]] = {}

    # ------------------------------------------------------------------ lifecycle
    def start_trial(
        self,
        config: ShadowTrialConfig,
        incumbent_policy: SinterPolicyVersion,
        candidate_policy: SinterPolicyVersion,
        incumbent_state: DensifyModelState,
    ) -> dict[str, object]:
        """Register a new shadow trial dual-running ``candidate_policy`` next to incumbent."""
        if config.candidate_policy_version != candidate_policy.policy_version:
            raise ShadowTrialError(
                f"config candidate {config.candidate_policy_version!r} "
                f"!= policy {candidate_policy.policy_version!r}"
            )
        with self._lock:
            if self._status is not None and self._status.state == TRIAL_RUNNING:
                raise ShadowTrialError(
                    f"shadow trial {self._status.config.trial_id!r} is already RUNNING"
                )
            if incumbent_policy.policy_version == candidate_policy.policy_version:
                raise ShadowTrialError("candidate policy must differ from incumbent policy")
            self._status = ShadowTrialStatus(
                config=config,
                incumbent_policy=incumbent_policy,
                candidate_policy=candidate_policy,
                incumbent_state=DensifyModelState(
                    incumbent_state.weights, incumbent_state.bias, incumbent_state.step_index,
                    incumbent_policy.policy_version, incumbent_state.revision, False,
                ),
                candidate_state=DensifyModelState(
                    incumbent_state.weights, incumbent_state.bias, incumbent_state.step_index,
                    candidate_policy.policy_version, incumbent_state.revision, False,
                ),
            )
            return self._status.to_public_dict()

    def abort_trial(self, reason: str = "operator abort") -> dict[str, object]:
        """Terminate the current running trial without promoting or rolling back anything."""
        with self._lock:
            status = self._require_running()
            status.state = TRIAL_ABANDONED
            status.ended_at_ms = self._clock_ms()
            status.end_reason = reason
            return status.to_public_dict()

    def get_trial_status(self) -> Optional[dict[str, object]]:
        """Return the current trial lifecycle snapshot, or ``None`` when none exists."""
        with self._lock:
            return self._status.to_public_dict() if self._status is not None else None

    def list_trial_results(self, limit: int = 50) -> list[dict[str, object]]:
        """Return retained shadow batch results in evaluation order."""
        with self._lock:
            if self._status is None:
                return []
            return [self._result_to_dict(r) for r in self._status.results[-max(1, limit):]]

    def get_underburn_warnings(self, policy_version: str | None = None) -> list[dict[str, object]]:
        """Return underburn warnings, optionally scoped to one policy version."""
        with self._lock:
            if policy_version is not None:
                items = list(self._underburn.get(policy_version, ()))
            else:
                items = [w for bucket in self._underburn.values() for w in bucket]
            return [self._warning_to_dict(w) for w in items]

    # ------------------------------------------------------------------ evaluation
    def record_shadow_batch(
        self,
        records: list,
        window: WindowSpec,
        batch_digest: str,
        furnace_run_id: str,
    ) -> Optional[dict[str, object]]:
        """Dual-run one furnace batch; returns the result dict, or ``None`` for stale/replay input."""
        with self._lock:
            status = self._require_running()
            cfg = status.config
            now_ms = self._clock_ms()

            # Replayed / late results for an already observed batch must never drive a switch.
            if batch_digest in status.seen_batch_digests:
                return None
            status.seen_batch_digests.add(batch_digest)
            # A furnace re-evaluated across micro-batches counts once toward promotion depth.
            is_new_furnace = furnace_run_id not in status.observed_run_ids
            if is_new_furnace:
                status.observed_run_ids.add(furnace_run_id)

            active_incumbent = _clone_active(status.incumbent_policy)
            active_candidate = _clone_active(status.candidate_policy)

            incumbent_report = self._evaluate_pipeline(
                records, window, batch_digest, furnace_run_id, now_ms,
                active_incumbent, status.incumbent_state, sharded=False, role="INCUMBENT",
            )
            candidate_furnace = self._evaluate_pipeline(
                records, window, batch_digest, furnace_run_id, now_ms,
                active_candidate, status.candidate_state, sharded=False, role="CANDIDATE",
            )
            candidate_shard = self._evaluate_pipeline(
                records, window, batch_digest, furnace_run_id, now_ms,
                active_candidate, status.candidate_state, sharded=True, role="CANDIDATE",
            )

            parity_delta = self._parity_delta(candidate_furnace, candidate_shard)
            parity_passed = parity_delta <= cfg.parity_tolerance and (
                candidate_furnace.canonical_digest == candidate_shard.canonical_digest
            )
            disagreement = bool(
                incumbent_report.underburn_warning != candidate_furnace.underburn_warning
            )

            # Shadow math evolves only the router's private states; production weights stay intact.
            status.incumbent_state = DensifyModelState(
                incumbent_report.weights, incumbent_report.bias,
                status.incumbent_state.step_index + 1,
                active_incumbent.policy_version, status.incumbent_state.revision, False,
            )
            status.candidate_state = DensifyModelState(
                candidate_furnace.weights, candidate_furnace.bias,
                status.candidate_state.step_index + 1,
                active_candidate.policy_version, status.candidate_state.revision, False,
            )

            budget_breached = (
                not incumbent_report.within_latency_budget
                or not incumbent_report.within_memory_budget
                or not candidate_furnace.within_latency_budget
                or not candidate_furnace.within_memory_budget
                or not candidate_shard.within_latency_budget
                or not candidate_shard.within_memory_budget
            )
            if budget_breached:
                status.budget_breach_count += 1
            if disagreement:
                status.underburn_disagreement_count += 1

            result = ShadowBatchResult(
                trial_id=cfg.trial_id,
                furnace_run_id=furnace_run_id,
                batch_digest=batch_digest,
                observed_at_ms=now_ms,
                incumbent_report=incumbent_report,
                candidate_furnace_report=candidate_furnace,
                candidate_shard_report=candidate_shard,
                shard_parity_delta=parity_delta,
                shard_parity_passed=parity_passed,
                underburn_disagreement=disagreement,
                budget_breached=budget_breached,
            )
            dropped = self._retain_result(status, result)

            # Version-bound underburn warnings update with whichever policy raised them.
            if incumbent_report.underburn_warning:
                self._append_warning(incumbent_report, batch_digest, furnace_run_id, now_ms, "INCUMBENT")
            if candidate_furnace.underburn_warning:
                self._append_warning(candidate_furnace, batch_digest, furnace_run_id, now_ms, "CANDIDATE")

            decision = self._evaluate_running_decision(status)
            return {"result": self._result_to_dict(result, dropped=dropped), "decision": decision}

    def record_production_batch(
        self,
        policy_version: str,
        batch_digest: str,
        furnace_run_id: str,
        underburn_warning: bool,
        residual_porosity_drift: float,
        reason: str,
    ) -> Optional[dict[str, object]]:
        """Track a production batch after promotion; auto-rollback on guard-window rejection."""
        with self._lock:
            if self._status is None or self._status.state != TRIAL_PROMOTED:
                return None
            status = self._status
            now_ms = self._clock_ms()
            if underburn_warning:
                self._underburn.setdefault(policy_version, []).append(
                    UnderburnWarning(
                        policy_version=policy_version,
                        batch_digest=batch_digest,
                        furnace_run_id=furnace_run_id,
                        observed_at_ms=now_ms,
                        residual_porosity_drift=residual_porosity_drift,
                        reason=reason,
                        role="PRODUCTION",
                    )
                )

            status.guard_batches_seen += 1
            if underburn_warning:
                status.guard_rejections += 1
                old_version = status.incumbent_policy.policy_version
                status.state = TRIAL_ROLLED_BACK
                status.ended_at_ms = now_ms
                status.end_reason = (
                    f"production underburn on {policy_version}: {reason}; "
                    f"auto rollback to {old_version}"
                )
                # The system decides the switch back; late/replayed inputs cannot re-enter here.
                self._rollback(old_version, status.end_reason)
                return {"decision": "AUTO_ROLLED_BACK", "status": status.to_public_dict()}

            if status.guard_batches_seen >= status.config.guard_observation_batches:
                # Clean confirmation window: the promoted candidate stays the active policy.
                return {"decision": "GUARD_WINDOW_PASSED", "status": status.to_public_dict()}
            return {"decision": "GUARD_WINDOW_OBSERVING", "status": status.to_public_dict()}

    # ------------------------------------------------------------------ internals
    def _evaluate_pipeline(
        self,
        records: list,
        window: WindowSpec,
        batch_digest: str,
        furnace_run_id: str,
        now_ms: int,
        policy: SinterPolicyVersion,
        init_state: DensifyModelState,
        sharded: bool,
        role: str,
    ) -> ShadowPipelineReport:
        """Run feed -> scale -> tree reduce -> step -> drift gate under a measured budget."""
        topology = "sharded_vessels" if sharded else "furnace_whole"
        started = time.perf_counter()
        own_tracer = not tracemalloc.is_tracing()
        if own_tracer:
            tracemalloc.start()
        try:
            if sharded:
                partitioned = self._feed.partition_by_basket(records, window)
                all_accepted = [
                    rec for diag in partitioned.values() for sl in diag.slices for rec in sl.records
                ]
                stats = self._scaler.fit_stats(all_accepted, policy)
                shard_results = []
                scaled_samples = []
                for diag in partitioned.values():
                    shard_contribs = []
                    for sl in diag.slices:
                        scaled = self._scaler.transform_slice(sl, stats, policy)
                        scaled_samples.extend(scaled.samples)
                        shard_contribs.extend(
                            self._step_ctrl.compute_sample_contributions(scaled, init_state, policy)
                        )
                    shard_results.append(
                        self._reducer.reduce_contributions(
                            shard_contribs, policy, feature_dim=len(init_state.weights)
                        )
                    )
                reduced = self._reducer.merge_shard_results(
                    shard_results, policy, feature_dim=len(init_state.weights)
                )
            else:
                diag = self._feed.ingest_and_slice(records, window)
                all_accepted = [rec for sl in diag.slices for rec in sl.records]
                stats = self._scaler.fit_stats(all_accepted, policy)
                contribs = []
                scaled_samples = []
                for sl in diag.slices:
                    scaled = self._scaler.transform_slice(sl, stats, policy)
                    scaled_samples.extend(scaled.samples)
                    contribs.extend(
                        self._step_ctrl.compute_sample_contributions(scaled, init_state, policy)
                    )
                reduced = self._reducer.reduce_contributions(
                    contribs, policy, feature_dim=len(init_state.weights)
                )

            next_state, step_rep = self._step_ctrl.apply_reduced_step(reduced, init_state, policy)
            verdict = self._arbiter.evaluate_gate(
                batch_digest, scaled_samples, next_state, step_rep, policy, parity_delta=0.0
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if own_tracer:
                tracemalloc.stop()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        peak_kb = peak_bytes / 1024.0
        cfg = self._status.config  # type: ignore[union-attr]
        within_latency = elapsed_ms <= cfg.max_shadow_elapsed_ms
        within_memory = peak_kb <= cfg.max_shadow_peak_kb
        return ShadowPipelineReport(
            policy_version=policy.policy_version,
            topology=topology,
            weights=next_state.weights,
            bias=next_state.bias,
            mean_loss=step_rep.mean_loss,
            canonical_digest=reduced.canonical_digest,
            accepted=verdict.accepted,
            residual_porosity_drift=round(verdict.residual_porosity_drift, 6),
            quarantined_baskets=tuple(verdict.quarantined_baskets),
            downweighted_baskets=tuple(verdict.downweighted_baskets),
            gate_reason=verdict.reason,
            underburn_warning=not verdict.accepted,
            budget_elapsed_ms=round(elapsed_ms, 4),
            budget_peak_kb=round(peak_kb, 4),
            within_latency_budget=within_latency,
            within_memory_budget=within_memory,
            budget_breached=not (within_latency and within_memory),
        )

    def _evaluate_running_decision(self, status: ShadowTrialStatus) -> dict[str, object]:
        """Promotion/abandonment gates; the system, not the caller, decides when to switch."""
        cfg = status.config

        def abandon(reason: str) -> dict[str, object]:
            status.state = TRIAL_ABANDONED
            status.ended_at_ms = self._clock_ms()
            status.end_reason = reason
            return {"decision": "ABANDONED", "status": status.to_public_dict()}

        if status.budget_breach_count > cfg.max_budget_breaches:
            return abandon(
                f"shadow budget breaches {status.budget_breach_count} "
                f"> allowance {cfg.max_budget_breaches}"
            )
        last = status.results[-1]
        if not last.shard_parity_passed:
            return abandon(
                f"sharded/furnace parity delta {last.shard_parity_delta:.3e} "
                f"exceeds tolerance {cfg.parity_tolerance:.0e}"
            )
        if status.underburn_disagreement_count > cfg.max_underburn_disagreements:
            return abandon(
                f"underburn disagreement count {status.underburn_disagreement_count} "
                f"> allowance {cfg.max_underburn_disagreements}"
            )
        if status.evaluated_furnace_count < cfg.min_evaluated_furnaces:
            return {"decision": "COLLECTING", "status": status.to_public_dict()}
        if any(not r.shard_parity_passed for r in status.results):
            return abandon("historical shard/furnace parity breach detected")
        if any(r.budget_breached for r in status.results) and cfg.max_budget_breaches == 0:
            return abandon("shadow run exceeded latency or peak-memory budget")

        # All gates passed across enough furnaces: promote the candidate automatically.
        status.state = TRIAL_PROMOTED
        status.promoted_at_ms = self._clock_ms()
        status.ended_at_ms = status.promoted_at_ms
        status.end_reason = (
            f"promoted after {status.evaluated_furnace_count} furnaces with parity and budget intact"
        )
        status.guard_batches_seen = 0
        status.guard_rejections = 0
        self._promote(status.candidate_policy)
        return {"decision": "PROMOTED", "status": status.to_public_dict()}

    def _retain_result(self, status: ShadowTrialStatus, result: ShadowBatchResult) -> bool:
        """Bound retained result memory; oldest results are dropped but counters survive."""
        status.results.append(result)
        dropped = False
        while len(status.results) > status.config.max_retained_results:
            status.results.pop(0)
            status.dropped_result_count += 1
            dropped = True
        return dropped

    def _append_warning(
        self,
        report: ShadowPipelineReport,
        batch_digest: str,
        furnace_run_id: str,
        now_ms: int,
        role: str,
    ) -> None:
        warning = UnderburnWarning(
            policy_version=report.policy_version,
            batch_digest=batch_digest,
            furnace_run_id=furnace_run_id,
            observed_at_ms=now_ms,
            residual_porosity_drift=report.residual_porosity_drift,
            reason=report.gate_reason,
            role=role,
        )
        self._underburn.setdefault(report.policy_version, []).append(warning)

    @staticmethod
    def _parity_delta(furnace: ShadowPipelineReport, shard: ShadowPipelineReport) -> float:
        weight_diff = max(
            (abs(w1 - w2) for w1, w2 in zip(furnace.weights, shard.weights)), default=0.0
        )
        return max(weight_diff, abs(furnace.bias - shard.bias), abs(furnace.mean_loss - shard.mean_loss))

    def _require_running(self) -> ShadowTrialStatus:
        if self._status is None:
            raise ShadowTrialError("no shadow trial registered")
        if self._status.state in TERMINAL_STATES:
            raise ShadowTrialError(
                f"shadow trial {self._status.config.trial_id!r} already {self._status.state}; "
                "late or replayed trial results cannot trigger another switch"
            )
        return self._status

    @staticmethod
    def _result_to_dict(result: ShadowBatchResult, dropped: bool = False) -> dict[str, object]:
        return {
            "trial_id": result.trial_id,
            "furnace_run_id": result.furnace_run_id,
            "batch_digest": result.batch_digest,
            "observed_at_ms": result.observed_at_ms,
            "dropped_from_retention": dropped,
            "shard_parity_delta": result.shard_parity_delta,
            "shard_parity_passed": result.shard_parity_passed,
            "underburn_disagreement": result.underburn_disagreement,
            "budget_breached": result.budget_breached,
            "incumbent": ShadowTrialRouter._report_to_dict(result.incumbent_report),
            "candidate_furnace": ShadowTrialRouter._report_to_dict(result.candidate_furnace_report),
            "candidate_shard": ShadowTrialRouter._report_to_dict(result.candidate_shard_report),
        }

    @staticmethod
    def _report_to_dict(report: ShadowPipelineReport) -> dict[str, object]:
        return {
            "policy_version": report.policy_version,
            "topology": report.topology,
            "weights": list(report.weights),
            "bias": report.bias,
            "mean_loss": report.mean_loss,
            "canonical_digest": report.canonical_digest,
            "accepted": report.accepted,
            "residual_porosity_drift": report.residual_porosity_drift,
            "quarantined_baskets": list(report.quarantined_baskets),
            "downweighted_baskets": list(report.downweighted_baskets),
            "gate_reason": report.gate_reason,
            "underburn_warning": report.underburn_warning,
            "budget_elapsed_ms": report.budget_elapsed_ms,
            "budget_peak_kb": report.budget_peak_kb,
            "within_latency_budget": report.within_latency_budget,
            "within_memory_budget": report.within_memory_budget,
            "budget_breached": report.budget_breached,
        }

    @staticmethod
    def _warning_to_dict(warning: UnderburnWarning) -> dict[str, object]:
        return {
            "policy_version": warning.policy_version,
            "batch_digest": warning.batch_digest,
            "furnace_run_id": warning.furnace_run_id,
            "observed_at_ms": warning.observed_at_ms,
            "residual_porosity_drift": warning.residual_porosity_drift,
            "reason": warning.reason,
            "role": warning.role,
        }
