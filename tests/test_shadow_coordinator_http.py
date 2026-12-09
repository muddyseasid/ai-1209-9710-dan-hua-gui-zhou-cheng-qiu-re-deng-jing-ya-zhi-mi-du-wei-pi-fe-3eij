"""Integration tests for shadow trials through the coordinator and HTTP router."""

from __future__ import annotations

import io
import json
import unittest
import contextlib

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.cli import main as cli_main
from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.http_api import HipHttpRouter

BASE_TS = 1_700_000_000_000


def _lot_payload(seed: int, furnace_run_id: str, target_shift: float = 0.0) -> dict:
    lot = BallParityVerifier.build_synthetic_lot(24, base_ts_ms=BASE_TS, seed=seed)
    records = []
    for record in lot:
        records.append(
            {
                "sample_id": record.sample_id,
                "furnace_run_id": furnace_run_id,
                "basket_id": record.basket_id,
                "soak_ts_ms": record.soak_ts_ms,
                "pressure_mpa": record.pressure_mpa,
                "temp_c": record.temp_c,
                "green_density_pct": record.green_density_pct,
                "n2_dwell_min": record.n2_dwell_min,
                "target_density_pct": record.target_density_pct + target_shift,
            }
        )
    return {
        "window": {
            "window_start_ms": BASE_TS,
            "window_end_ms": BASE_TS + 20_000,
            "grace_late_ms": 2_000,
            "micro_batch_size": 12,
            "pad_to_multiple": True,
        },
        "records": records,
    }


class TestShadowCoordinatorFlow(unittest.TestCase):
    def test_shadow_only_evaluation_keeps_production_state_and_rejects_replay(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            coord.start_shadow_trial(
                {
                    "trial_id": "shadow-iso",
                    "candidate_policy_version": "hip-sinter-v2-shadow",
                    "min_evaluated_furnaces": 6,
                    "policy_overrides": {"porosity_drift_limit": 0.30},
                }
            )
            before = coord.get_state_snapshot()
            payload = _lot_payload(seed=700, furnace_run_id="FURNACE-00")
            out = coord.evaluate_shadow_batch({**payload, "furnace_run_id": "FURNACE-00"})
            self.assertEqual(out["status"], "SHADOW_EVALUATED")
            self.assertEqual(out["decision"]["decision"], "COLLECTING")

            after = coord.get_state_snapshot()
            self.assertEqual(after["weights"], before["weights"])
            self.assertEqual(after["bias"], before["bias"])
            self.assertEqual(after["revision"], before["revision"])
            self.assertEqual(after["policy_version"], "hip-sinter-v1")

            replay = coord.evaluate_shadow_batch({**payload, "furnace_run_id": "FURNACE-00"})
            self.assertEqual(replay["status"], "IGNORED_LATE_OR_REPLAY")
            self.assertEqual(coord.get_state_snapshot()["revision"], before["revision"])
        finally:
            coord.close()

    def test_sidecar_dual_run_promotes_then_guard_underburn_auto_rolls_back(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            start = coord.start_shadow_trial(
                {
                    "trial_id": "shadow-sidecar",
                    "candidate_policy_version": "hip-sinter-v2-shadow",
                    "min_evaluated_furnaces": 3,
                    "guard_observation_batches": 2,
                    "policy_overrides": {"porosity_drift_limit": 0.30},
                }
            )
            self.assertEqual(start["status"], "TRIAL_REGISTERED")

            revision = 1
            for idx in range(3):
                payload = _lot_payload(seed=700 + idx, furnace_run_id=f"FURNACE-{idx:02d}")
                payload.update(
                    {
                        "policy_version": "hip-sinter-v1",
                        "expected_revision": revision,
                        "idempotency_key": f"sidecar-key-{idx}",
                    }
                )
                resp = coord.process_batch_payload(payload)
                self.assertEqual(resp["status"], "COMMITTED")
                self.assertEqual(resp["shadow"]["mode"], "DUAL_RUN")
                revision = resp["revision"]

            promoted_state = coord.get_state_snapshot()
            self.assertEqual(promoted_state["policy_version"], "hip-sinter-v2-shadow")
            self.assertEqual(promoted_state["shadow_trial"]["state"], "PROMOTED")
            audit = coord.get_audit_snapshot()
            self.assertTrue(any(e["event_type"] == "SHADOW_PROMOTED" for e in audit["audit_events"]))

            # Drifted furnace under the promoted policy: production gate rejects, guard rolls back.
            drift = _lot_payload(seed=810, furnace_run_id="FURNACE-DRIFT", target_shift=-3.5)
            drift.update(
                {
                    "policy_version": "hip-sinter-v2-shadow",
                    "expected_revision": promoted_state["revision"],
                    "idempotency_key": "guard-drift-key",
                }
            )
            drift_resp = coord.process_batch_payload(drift)
            self.assertEqual(drift_resp["status"], "QUARANTINED_OR_REJECTED")
            self.assertEqual(drift_resp["shadow"]["mode"], "GUARD_OBSERVATION")
            self.assertEqual(drift_resp["shadow"]["outcome"]["decision"], "AUTO_ROLLED_BACK")

            rolled_back = coord.get_state_snapshot()
            self.assertEqual(rolled_back["policy_version"], "hip-sinter-v1")
            self.assertEqual(rolled_back["shadow_trial"]["state"], "ROLLED_BACK")

            audit = coord.get_audit_snapshot()
            self.assertTrue(any(e["event_type"] == "SHADOW_AUTO_ROLLBACK" for e in audit["audit_events"]))
            self.assertTrue(
                any(w["role"] == "PRODUCTION" and w["policy_version"] == "hip-sinter-v2-shadow"
                    for w in audit["underburn_warnings"])
            )
        finally:
            coord.close()

    def test_underburn_warnings_are_version_bound(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            coord.start_shadow_trial(
                {
                    "trial_id": "shadow-warn",
                    "candidate_policy_version": "hip-sinter-tight",
                    "min_evaluated_furnaces": 6,
                    "policy_overrides": {"porosity_drift_limit": 0.05},
                }
            )
            out = coord.evaluate_shadow_batch(
                {**_lot_payload(seed=501, furnace_run_id="FURNACE-TIGHT"), "furnace_run_id": "FURNACE-TIGHT"}
            )
            self.assertTrue(out["result"]["underburn_disagreement"])
            warnings = coord.get_shadow_trial()["underburn_warnings"]
            versions = {w["policy_version"] for w in warnings}
            self.assertIn("hip-sinter-tight", versions)
            self.assertTrue(all(w["role"] == "CANDIDATE" for w in warnings
                                if w["policy_version"] == "hip-sinter-tight"))
        finally:
            coord.close()


class TestShadowHttpRoutes(unittest.TestCase):
    def test_shadow_http_routes_and_conflicts(self) -> None:
        coord = HipDensityCoordinator(":memory:")
        try:
            router = HipHttpRouter(coord)
            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/hip/shadow/trials", paths)
            self.assertIn("/api/v1/hip/shadow/batches", paths)

            start_body = json.dumps(
                {
                    "trial_id": "shadow-http",
                    "candidate_policy_version": "hip-sinter-v2-shadow",
                    "min_evaluated_furnaces": 6,
                }
            ).encode("utf-8")
            code, started = router.dispatch("POST", "/api/v1/hip/shadow/trials", start_body)
            self.assertEqual(code, 200)
            self.assertEqual(started["status"], "TRIAL_REGISTERED")

            code, current = router.dispatch("GET", "/api/v1/hip/shadow/trials/current")
            self.assertEqual(code, 200)
            self.assertEqual(current["trial"]["state"], "RUNNING")

            batch_body = json.dumps(
                {**_lot_payload(seed=701, furnace_run_id="FURNACE-HTTP"), "furnace_run_id": "FURNACE-HTTP"}
            ).encode("utf-8")
            code, evaluated = router.dispatch("POST", "/api/v1/hip/shadow/batches", batch_body)
            self.assertEqual(code, 200)
            self.assertEqual(evaluated["status"], "SHADOW_EVALUATED")

            # A second concurrent trial conflicts while the first is RUNNING.
            conflict_body = json.dumps(
                {"trial_id": "shadow-http-2", "candidate_policy_version": "hip-sinter-v3-shadow"}
            ).encode("utf-8")
            code, conflict = router.dispatch("POST", "/api/v1/hip/shadow/trials", conflict_body)
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "version_or_revision_conflict")

            abort_body = json.dumps({"reason": "http abort"}).encode("utf-8")
            code, aborted = router.dispatch("POST", "/api/v1/hip/shadow/abort", abort_body)
            self.assertEqual(code, 200)
            self.assertEqual(aborted["status"], "TRIAL_ABANDONED")

            # Late evaluation after the terminal state is reported as ignored, not a crash.
            code, late = router.dispatch("POST", "/api/v1/hip/shadow/batches", batch_body)
            self.assertEqual(code, 200)
            self.assertEqual(late["status"], "IGNORED_LATE_OR_REPLAY")
        finally:
            coord.close()

    def test_cli_shadow_demo_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["shadow-demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        steps = {item["step"]: item["detail"] for item in out["timeline"]}
        self.assertEqual(steps["auto_promotion_decision"]["state"], "PROMOTED")
        self.assertEqual(steps["final_state"]["trial"]["state"], "ROLLED_BACK")
        self.assertEqual(steps["replay_after_promotion_rejected"]["status"], "IGNORED_LATE_OR_REPLAY")
        self.assertTrue(steps["production_weights_unchanged_during_dual_run"]["equal"])


if __name__ == "__main__":
    unittest.main()
