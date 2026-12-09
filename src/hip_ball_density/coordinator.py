"""Top-level coordinator wiring HIP ingestion, scaling, tree reduction, gate, and WAL ledger."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.densify_step_ctrl import DensifyModelState, DensifyStepController
from hip_ball_density.hip_checkpoint_wal import (
    CommitRequest,
    HipWalLedger,
    PolicyMismatchError,
    SinterPolicyVersion,
)
from hip_ball_density.porosity_drift_gate import PorosityDriftArbiter
from hip_ball_density.powder_mask_scale import PowderMaskScaler
from hip_ball_density.shadow_trial_router import (
    ShadowTrialConfig,
    ShadowTrialError,
    ShadowTrialRouter,
)
from hip_ball_density.sinter_batch_feed import HipFeedIngestor, SinterTelemetryRecord, WindowSpec
from hip_ball_density.vessel_tree_agg import VesselTreeReducer


def load_defaults_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Load default sinter policy and window configuration from config/defaults.json."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if not config_path.is_file():
        return {
            "default_policy": {
                "policy_version": "hip-sinter-v1", "min_scale_floor": 1e-6, "l2_reg": 0.001,
                "clip_norm": 5.0, "base_lr": 0.08, "lr_decay": 0.02,
                "porosity_drift_limit": 0.35, "quarantine_z_limit": 4.5, "downweight_z_limit": 2.2,
            },
            "window_defaults": {"micro_batch_size": 32, "grace_late_ms": 5000, "pad_to_multiple": True},
            "missing_sentinels": [-999.0, -9999.0, 999999.0],
            "shadow_trial_defaults": {
                "min_evaluated_furnaces": 6, "parity_tolerance": 1e-10,
                "max_underburn_disagreements": 0, "max_budget_breaches": 0,
                "max_shadow_elapsed_ms": 8000.0, "max_shadow_peak_kb": 65536.0,
                "guard_observation_batches": 3, "max_retained_results": 256,
            },
        }
    return json.loads(config_path.read_text(encoding="utf-8"))


class HipDensityCoordinator:
    """Coordinates end-to-end HIP sintering batch evaluation and policy version lifecycle."""

    def __init__(self, db_path: Optional[str] = None, config_path: Optional[Path] = None) -> None:
        cfg = load_defaults_config(config_path)
        self._cfg = cfg
        resolved_db = db_path or os.environ.get("HIP_DB_PATH") or ":memory:"
        if resolved_db != ":memory:":
            Path(resolved_db).parent.mkdir(parents=True, exist_ok=True)

        sentinels = tuple(float(v) for v in cfg.get("missing_sentinels", [-999.0, -9999.0, 999999.0]))
        self._feed = HipFeedIngestor(missing_sentinels=sentinels)
        self._scaler = PowderMaskScaler()
        self._reducer = VesselTreeReducer()
        self._step_ctrl = DensifyStepController()
        self._arbiter = PorosityDriftArbiter()
        self._verifier = BallParityVerifier()
        self._ledger = HipWalLedger(resolved_db)

        pol_cfg = cfg["default_policy"]
        init_policy = SinterPolicyVersion(
            policy_version=str(pol_cfg["policy_version"]), revision=1,
            min_scale_floor=float(pol_cfg["min_scale_floor"]), l2_reg=float(pol_cfg["l2_reg"]),
            clip_norm=float(pol_cfg["clip_norm"]), base_lr=float(pol_cfg["base_lr"]),
            lr_decay=float(pol_cfg["lr_decay"]), porosity_drift_limit=float(pol_cfg["porosity_drift_limit"]),
            quarantine_z_limit=float(pol_cfg["quarantine_z_limit"]), downweight_z_limit=float(pol_cfg["downweight_z_limit"]),
            status="ACTIVE", created_at_ms=1_700_000_000_000,
        )
        try:
            active = self._ledger.get_active_policy()
        except PolicyMismatchError:
            active = self._ledger.publish_policy(init_policy)

        latest_ckpt = self._ledger.latest_committed_checkpoint(active.policy_version)
        if latest_ckpt is not None:
            self._model_state = DensifyModelState(latest_ckpt.weights, latest_ckpt.bias, 1, active.policy_version, active.revision, False)
        else:
            self._model_state = self._verifier.default_state(active)
        self._last_verdicts: list[dict[str, Any]] = []
        self._shadow_router = ShadowTrialRouter(
            promote_callback=self._promote_candidate_from_shadow,
            rollback_callback=self._rollback_from_shadow,
        )

    def _promote_candidate_from_shadow(self, candidate_policy: SinterPolicyVersion) -> SinterPolicyVersion:
        """Ledger callback: promote a shadow-trial candidate to the active production policy."""
        active = self.publish_new_policy(candidate_policy)
        self._ledger_audit("SHADOW_PROMOTED", active.policy_version, active.revision, "", "system auto-promotion after shadow trial")
        return active

    def _rollback_from_shadow(self, target_policy_version: str, reason: str) -> dict[str, Any]:
        """Ledger callback: restore the incumbent after a post-promotion guard rejection."""
        active = self._ledger.get_active_policy()
        out = self._ledger.rollback_policy(target_policy_version, active.revision, reason=reason)
        self._reload_model_after_rollback(out.active_policy_version, out.new_revision)
        self._ledger_audit("SHADOW_AUTO_ROLLBACK", out.active_policy_version, out.new_revision, "", reason)
        return {
            "active_policy_version": out.active_policy_version,
            "new_revision": out.new_revision,
            "frozen_checkpoints": out.frozen_checkpoints,
        }

    def _ledger_audit(self, event_type: str, policy_version: str, revision: int, batch_digest: str, detail: str) -> None:
        """Best-effort WAL audit marker; the ledger owns its own event table writes too."""
        conn = getattr(self._ledger, "_conn", None)
        if conn is None:
            return
        conn.execute(
            "INSERT INTO wal_audit_events (event_type, policy_version, revision, batch_digest, detail) VALUES (?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, batch_digest, detail),
        )

    def _reload_model_after_rollback(self, active_version: str, new_revision: int) -> None:
        latest = self._ledger.latest_committed_checkpoint(active_version)
        if latest is not None:
            self._model_state = DensifyModelState(
                latest.weights, latest.bias, self._model_state.step_index,
                active_version, new_revision, False,
            )
        else:
            frozen = self._step_ctrl.freeze_for_rollback(self._model_state)
            self._model_state = DensifyModelState(
                frozen.weights, frozen.bias, frozen.step_index, active_version, new_revision, False,
            )

    def close(self) -> None:
        """Close the WAL ledger database connection."""
        self._ledger.close()

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return current active policy, revision, model parameters, and checkpoints."""
        active = self._ledger.get_active_policy()
        checkpoints = self._ledger.list_checkpoints()
        return {
            "policy_version": active.policy_version,
            "revision": active.revision,
            "policy_status": active.status,
            "weights": list(self._model_state.weights),
            "bias": self._model_state.bias,
            "step_index": self._model_state.step_index,
            "model_frozen": self._model_state.frozen,
            "committed_checkpoints": sum(1 for c in checkpoints if c.state == "COMMITTED"),
            "frozen_checkpoints": sum(1 for c in checkpoints if c.state == "FROZEN"),
            "shadow_trial": self._shadow_router.get_trial_status(),
        }

    def publish_new_policy(self, policy: SinterPolicyVersion) -> SinterPolicyVersion:
        """Publish a new sinter policy version and realign active model state."""
        active = self._ledger.publish_policy(policy)
        self._model_state = DensifyModelState(
            self._model_state.weights, self._model_state.bias, self._model_state.step_index,
            active.policy_version, active.revision, False,
        )
        return active

    @staticmethod
    def _build_batch_digest(records: list[SinterTelemetryRecord], policy_version: str) -> str:
        hasher = hashlib.sha256()
        hasher.update(policy_version.encode("utf-8"))
        for rec in sorted(records, key=lambda r: (r.sample_id, r.soak_ts_ms, r.basket_id)):
            hasher.update(
                f"{rec.sample_id}|{rec.basket_id}|{rec.soak_ts_ms}|{rec.pressure_mpa:.6f}|"
                f"{rec.temp_c:.6f}|{rec.green_density_pct:.6f}|{rec.n2_dwell_min:.6f}|"
                f"{rec.target_density_pct:.6f}|{int(rec.is_padding)}".encode("utf-8")
            )
        return hasher.hexdigest()[:20]

    def process_batch_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ingest, scale, tree-reduce, step, gate, and commit a HIP sintering batch."""
        raw_records = payload.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("records must be a non-empty list")

        records = [SinterTelemetryRecord.from_mapping(item) for item in raw_records]
        win_cfg, win_defaults = payload.get("window") or {}, self._cfg["window_defaults"]
        ts_values = [r.soak_ts_ms for r in records]
        window = WindowSpec(
            window_start_ms=int(win_cfg.get("window_start_ms", min(ts_values))),
            window_end_ms=int(win_cfg.get("window_end_ms", max(ts_values))),
            grace_late_ms=int(win_cfg.get("grace_late_ms", win_defaults["grace_late_ms"])),
            micro_batch_size=int(win_cfg.get("micro_batch_size", win_defaults["micro_batch_size"])),
            pad_to_multiple=bool(win_cfg.get("pad_to_multiple", win_defaults["pad_to_multiple"])),
        )

        active = self._ledger.get_active_policy()
        req_policy = str(payload.get("policy_version", active.policy_version))
        expected_rev = int(payload.get("expected_revision", active.revision))
        idempotency_key = str(payload.get("idempotency_key") or f"auto-{len(records)}-{window.window_end_ms}")
        if req_policy != active.policy_version:
            raise PolicyMismatchError(f"requested policy_version {req_policy!r} != active {active.policy_version!r}")

        feed_diag = self._feed.ingest_and_slice(records, window)
        accepted_recs = [rec for sl in feed_diag.slices for rec in sl.records]
        batch_digest = str(payload.get("batch_digest") or self._build_batch_digest(accepted_recs, active.policy_version))
        stats = self._scaler.fit_stats(accepted_recs, active)
        working_state = DensifyModelState(
            self._model_state.weights, self._model_state.bias, self._model_state.step_index,
            active.policy_version, active.revision, self._model_state.frozen,
        )
        scaled_samples, contribs = [], []
        for sl in feed_diag.slices:
            scaled_slice = self._scaler.transform_slice(sl, stats, active)
            scaled_samples.extend(scaled_slice.samples)
            contribs.extend(self._step_ctrl.compute_sample_contributions(scaled_slice, working_state, active))

        reduced = self._reducer.reduce_contributions(contribs, active, feature_dim=len(working_state.weights))
        next_state, step_rep = self._step_ctrl.apply_reduced_step(reduced, working_state, active)
        verdict = self._arbiter.evaluate_gate(batch_digest, scaled_samples, next_state, step_rep, active, parity_delta=0.0)
        verdict_summary = {
            "batch_digest": verdict.batch_digest, "accepted": verdict.accepted,
            "quarantined_baskets": list(verdict.quarantined_baskets),
            "downweighted_baskets": list(verdict.downweighted_baskets),
            "residual_porosity_drift": round(verdict.residual_porosity_drift, 6), "reason": verdict.reason,
        }
        self._last_verdicts.append(verdict_summary)
        feed_summary = {
            "valid_records": feed_diag.valid_records, "padding_records": feed_diag.padding_records,
            "rejected_future": feed_diag.rejected_future_count, "rejected_expired": feed_diag.rejected_expired_count,
        }
        if not verdict.accepted:
            rejected_response = {
                "status": "QUARANTINED_OR_REJECTED", "policy_version": active.policy_version,
                "revision": active.revision, "feed": feed_summary, "verdict": verdict_summary,
            }
            # Even rejected furnaces stay in the dual-run / guard-observation pipeline so that
            # a post-promotion underburn can trigger the automatic rollback to the incumbent.
            rejected_response["shadow"] = self._run_shadow_sidecar(
                records, window, batch_digest, verdict_summary,
            )
            return rejected_response

        commit_out = self._ledger.commit_checkpoint(
            CommitRequest(
                idempotency_key, batch_digest, active.policy_version, expected_rev,
                next_state.weights, next_state.bias, feed_diag.valid_records,
                verdict.residual_porosity_drift, verdict.quarantined_baskets,
            )
        )
        if commit_out.status == "COMMITTED":
            self._model_state = DensifyModelState(
                next_state.weights, next_state.bias, next_state.step_index,
                commit_out.policy_version, commit_out.revision, False,
            )
        response = {
            "status": commit_out.status, "checkpoint_id": commit_out.checkpoint_id,
            "policy_version": commit_out.policy_version, "revision": commit_out.revision,
            "batch_digest": commit_out.batch_digest, "canonical_digest": reduced.canonical_digest,
            "dead_channel_mask": list(stats.dead_channel_mask), "feed": feed_summary,
            "step": {
                "effective_lr": step_rep.effective_lr, "raw_grad_norm": round(step_rep.raw_grad_norm, 6),
                "clipped_grad_norm": round(step_rep.clipped_grad_norm, 6), "was_clipped": step_rep.was_clipped,
                "mean_loss": round(step_rep.mean_loss, 6),
            },
            "verdict": verdict_summary,
        }
        if commit_out.status == "COMMITTED":
            response["shadow"] = self._run_shadow_sidecar(
                records, window, batch_digest, verdict_summary,
            )
        return response

    def _run_shadow_sidecar(
        self,
        records: list[SinterTelemetryRecord],
        window: WindowSpec,
        batch_digest: str,
        production_verdict: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Dual-run the same furnace under the shadow trial; never mutates production weights."""
        trial_status = self._shadow_router.get_trial_status()
        if trial_status is None:
            return None
        furnace_run_id = str(records[0].furnace_run_id) if records else "HIP-RUN-UNKNOWN"

        if trial_status["state"] == "RUNNING":
            outcome = self._shadow_router.record_shadow_batch(
                records, window, batch_digest, furnace_run_id,
            )
            return {"mode": "DUAL_RUN", "outcome": outcome}

        if trial_status["state"] == "PROMOTED":
            guard = self._shadow_router.record_production_batch(
                policy_version=str(trial_status["candidate_policy_version"]),
                batch_digest=batch_digest,
                furnace_run_id=furnace_run_id,
                underburn_warning=not bool(production_verdict["accepted"]),
                residual_porosity_drift=float(production_verdict["residual_porosity_drift"]),
                reason=str(production_verdict["reason"]),
            )
            return {"mode": "GUARD_OBSERVATION", "outcome": guard}
        return {"mode": "IDLE", "outcome": None}

    def rollback_or_retract(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Roll back policy version or retract a late batch, freezing stale checkpoints."""
        reason = str(payload.get("reason", "operator action"))
        retract_digest = payload.get("retract_batch_digest")
        if retract_digest:
            out = self._ledger.retract_late_batch(str(retract_digest), reason=reason)
        else:
            active = self._ledger.get_active_policy()
            out = self._ledger.rollback_policy(
                str(payload["target_policy_version"]), int(payload.get("expected_revision", active.revision)), reason=reason
            )

        latest = self._ledger.latest_committed_checkpoint(out.active_policy_version)
        if latest is not None:
            self._model_state = DensifyModelState(
                latest.weights, latest.bias, self._model_state.step_index,
                out.active_policy_version, out.new_revision, False,
            )
        else:
            self._reload_model_after_rollback(out.active_policy_version, out.new_revision)
        return {
            "status": "ROLLED_BACK", "active_policy_version": out.active_policy_version,
            "new_revision": out.new_revision, "frozen_checkpoints": out.frozen_checkpoints,
            "retracted_batches": out.retracted_batches, "reason": out.reason,
        }

    def start_shadow_trial(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register a candidate policy for dual-run shadow evaluation beside production."""
        active = self._ledger.get_active_policy()
        defaults = self._cfg.get("shadow_trial_defaults", {})

        def pick(key: str, fallback: Any) -> Any:
            return payload[key] if key in payload else defaults.get(key, fallback)

        candidate_version = str(payload["candidate_policy_version"])
        if candidate_version == active.policy_version:
            raise ShadowTrialError("candidate policy must differ from the incumbent policy")
        trial_id = str(payload.get("trial_id") or f"shadow-{candidate_version}")
        config = ShadowTrialConfig(
            trial_id=trial_id,
            candidate_policy_version=candidate_version,
            min_evaluated_furnaces=int(pick("min_evaluated_furnaces", 6)),
            parity_tolerance=float(pick("parity_tolerance", 1e-10)),
            max_underburn_disagreements=int(pick("max_underburn_disagreements", 0)),
            max_budget_breaches=int(pick("max_budget_breaches", 0)),
            max_shadow_elapsed_ms=float(pick("max_shadow_elapsed_ms", 8000.0)),
            max_shadow_peak_kb=float(pick("max_shadow_peak_kb", 65536.0)),
            guard_observation_batches=int(pick("guard_observation_batches", 3)),
            max_retained_results=int(pick("max_retained_results", 256)),
        )
        # Candidate inherits incumbent knobs unless the payload explicitly overrides them,
        # capturing changes such as pressure scale floor or porosity threshold adjustments.
        overrides = payload.get("policy_overrides") or {}
        if not isinstance(overrides, dict):
            raise ValueError("policy_overrides must be an object")
        candidate = SinterPolicyVersion(
            policy_version=candidate_version,
            revision=active.revision,
            min_scale_floor=float(overrides.get("min_scale_floor", active.min_scale_floor)),
            l2_reg=float(overrides.get("l2_reg", active.l2_reg)),
            clip_norm=float(overrides.get("clip_norm", active.clip_norm)),
            base_lr=float(overrides.get("base_lr", active.base_lr)),
            lr_decay=float(overrides.get("lr_decay", active.lr_decay)),
            porosity_drift_limit=float(overrides.get("porosity_drift_limit", active.porosity_drift_limit)),
            quarantine_z_limit=float(overrides.get("quarantine_z_limit", active.quarantine_z_limit)),
            downweight_z_limit=float(overrides.get("downweight_z_limit", active.downweight_z_limit)),
            status="SHADOW",
            created_at_ms=int(payload.get("created_at_ms") or 0),
        )
        status = self._shadow_router.start_trial(config, active, candidate, self._model_state)
        self._ledger_audit("SHADOW_TRIAL_STARTED", candidate_version, active.revision, "", f"trial={trial_id}")
        return {"status": "TRIAL_REGISTERED", "trial": status}

    def get_shadow_trial(self) -> dict[str, Any]:
        """Return the shadow trial lifecycle snapshot and version-bound underburn warnings."""
        trial = self._shadow_router.get_trial_status()
        return {
            "trial": trial,
            "results": self._shadow_router.list_trial_results(),
            "underburn_warnings": self._shadow_router.get_underburn_warnings(),
        }

    def abort_shadow_trial(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Terminate a running shadow trial without touching the active production policy."""
        reason = str(payload.get("reason", "operator abort"))
        status = self._shadow_router.abort_trial(reason=reason)
        self._ledger_audit(
            "SHADOW_TRIAL_ABORTED", str(status["candidate_policy_version"]),
            int(self._ledger.get_active_policy().revision), "", reason,
        )
        return {"status": "TRIAL_ABANDONED", "trial": status}

    def evaluate_shadow_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run an explicit shadow-only evaluation of a furnace batch payload."""
        raw_records = payload.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("records must be a non-empty list")
        records = [SinterTelemetryRecord.from_mapping(item) for item in raw_records]
        win_cfg, win_defaults = payload.get("window") or {}, self._cfg["window_defaults"]
        ts_values = [r.soak_ts_ms for r in records]
        window = WindowSpec(
            window_start_ms=int(win_cfg.get("window_start_ms", min(ts_values))),
            window_end_ms=int(win_cfg.get("window_end_ms", max(ts_values))),
            grace_late_ms=int(win_cfg.get("grace_late_ms", win_defaults["grace_late_ms"])),
            micro_batch_size=int(win_cfg.get("micro_batch_size", win_defaults["micro_batch_size"])),
            pad_to_multiple=bool(win_cfg.get("pad_to_multiple", win_defaults["pad_to_multiple"])),
        )
        batch_digest = str(
            payload.get("batch_digest")
            or self._build_batch_digest(records, str(payload.get("policy_version", "shadow-only")))
        )
        furnace_run_id = str(payload.get("furnace_run_id") or records[0].furnace_run_id)
        try:
            outcome = self._shadow_router.record_shadow_batch(records, window, batch_digest, furnace_run_id)
        except ShadowTrialError as exc:
            # Terminal trial: late or replayed trial results must never trigger another switch.
            return {
                "status": "IGNORED_LATE_OR_REPLAY", "batch_digest": batch_digest, "reason": str(exc),
            }
        if outcome is None:
            return {"status": "IGNORED_LATE_OR_REPLAY", "batch_digest": batch_digest}
        return {"status": "SHADOW_EVALUATED", **outcome}

    def get_audit_snapshot(self, limit: int = 50) -> dict[str, Any]:
        """Return WAL checkpoints, recent audit events, and gate verdicts."""
        return {
            "checkpoints": [
                {
                    "checkpoint_id": c.checkpoint_id, "batch_digest": c.batch_digest,
                    "policy_version": c.policy_version, "revision": c.revision,
                    "sample_count": c.sample_count, "residual_porosity": c.residual_porosity,
                    "state": c.state, "idempotency_key": c.idempotency_key,
                }
                for c in self._ledger.list_checkpoints()
            ],
            "audit_events": [
                {
                    "event_id": e.event_id, "event_type": e.event_type, "policy_version": e.policy_version,
                    "revision": e.revision, "batch_digest": e.batch_digest, "detail": e.detail,
                }
                for e in self._ledger.list_audit_events(limit=limit)
            ],
            "recent_verdicts": self._last_verdicts[-limit:],
            "shadow_trial": self._shadow_router.get_trial_status(),
            "underburn_warnings": self._shadow_router.get_underburn_warnings()[-limit:],
        }

    def run_demo_diagnostic(self) -> dict[str, Any]:
        """Execute end-to-end HIP demo and five-way parity verification."""
        active = self._ledger.get_active_policy()
        base_ts = 1_700_000_000_000
        lot = self._verifier.build_synthetic_lot(64, base_ts_ms=base_ts, seed=9710)
        window = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=16, pad_to_multiple=True)
        parity = self._verifier.verify_five_way_parity(lot, window, active, self._model_state, micro_batch_size=16)
        batch_resp = self.process_batch_payload(
            {
                "policy_version": active.policy_version, "expected_revision": active.revision,
                "idempotency_key": "demo-hip-lot-001",
                "window": {"window_start_ms": base_ts, "window_end_ms": base_ts + 20_000, "grace_late_ms": 2_000, "micro_batch_size": 16, "pad_to_multiple": True},
                "records": [
                    {
                        "sample_id": r.sample_id, "furnace_run_id": r.furnace_run_id, "basket_id": r.basket_id,
                        "soak_ts_ms": r.soak_ts_ms, "pressure_mpa": r.pressure_mpa, "temp_c": r.temp_c,
                        "green_density_pct": r.green_density_pct, "n2_dwell_min": r.n2_dwell_min,
                        "target_density_pct": r.target_density_pct,
                    }
                    for r in lot
                ],
            }
        )
        return {
            "demo_batch": batch_resp,
            "five_way_parity": {
                "passed": parity.passed, "max_weight_diff": parity.max_weight_diff,
                "max_bias_diff": parity.max_bias_diff, "digest_match": parity.digest_match,
                "modes": list(parity.modes.keys()),
            },
            "state": self.get_state_snapshot(),
        }
