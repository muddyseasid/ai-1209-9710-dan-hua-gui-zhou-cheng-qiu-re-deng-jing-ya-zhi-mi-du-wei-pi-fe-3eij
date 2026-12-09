"""Unit tests for shadow_trial_router dual-run, switching, rollback, and replay guards."""

from __future__ import annotations

import threading
import unittest

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.densify_step_ctrl import DensifyModelState
from hip_ball_density.hip_checkpoint_wal import SinterPolicyVersion
from hip_ball_density.shadow_trial_router import (
    ShadowTrialConfig,
    ShadowTrialError,
    ShadowTrialRouter,
)
from hip_ball_density.sinter_batch_feed import WindowSpec


def _policy(version: str, *, porosity_drift_limit: float = 0.35, status: str = "ACTIVE") -> SinterPolicyVersion:
    return SinterPolicyVersion(
        policy_version=version,
        revision=1,
        min_scale_floor=1e-6,
        l2_reg=0.001,
        clip_norm=5.0,
        base_lr=0.08,
        lr_decay=0.02,
        porosity_drift_limit=porosity_drift_limit,
        quarantine_z_limit=4.5,
        downweight_z_limit=2.2,
        status=status,
    )


class TestShadowTrialRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BallParityVerifier()
        self.base_ts = 1_700_000_000_000
        self.window = WindowSpec(self.base_ts, self.base_ts + 20_000, 2_000, 12, True)
        self.promoted: list[SinterPolicyVersion] = []
        self.rollbacks: list[tuple[str, str]] = []
        self.router = ShadowTrialRouter(
            promote_callback=lambda policy: self.promoted.append(policy),
            rollback_callback=lambda version, reason: self.rollbacks.append((version, reason)),
        )
        self.incumbent = _policy("hip-sinter-v1")
        self.candidate = _policy("hip-sinter-v2-shadow", porosity_drift_limit=0.30)
        self.init_state = self.verifier.default_state(self.incumbent)

    def _start(self, **overrides) -> dict:
        cfg = ShadowTrialConfig(
            trial_id="trial-unit",
            candidate_policy_version="hip-sinter-v2-shadow",
            min_evaluated_furnaces=overrides.pop("min_evaluated_furnaces", 3),
            **overrides,
        )
        return self.router.start_trial(cfg, self.incumbent, self.candidate, self.init_state)

    def _lot(self, seed: int, furnace_run_id: str, pressure_offset: float = 0.0):
        lot = self.verifier.build_synthetic_lot(24, base_ts_ms=self.base_ts, seed=seed, pressure_offset=pressure_offset)
        return [
            record.__class__(
                sample_id=record.sample_id, furnace_run_id=furnace_run_id, basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms, pressure_mpa=record.pressure_mpa, temp_c=record.temp_c,
                green_density_pct=record.green_density_pct, n2_dwell_min=record.n2_dwell_min,
                target_density_pct=record.target_density_pct,
                is_padding=record.is_padding, sentinel_tag=record.sentinel_tag,
            )
            for record in lot
        ]

    def test_dual_run_never_mutates_production_state(self) -> None:
        self._start()
        before = (self.init_state.weights, self.init_state.bias)
        for idx in range(3):
            lot = self._lot(seed=700 + idx, furnace_run_id=f"FURNACE-{idx}")
            outcome = self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
            self.assertIsNotNone(outcome)
        # The caller's production state object is untouched; only router-private states evolved.
        self.assertEqual((self.init_state.weights, self.init_state.bias), before)
        status = self.router.get_trial_status()
        self.assertEqual(status["state"], "PROMOTED")
        self.assertEqual(len(self.promoted), 1)
        self.assertEqual(self.promoted[0].policy_version, "hip-sinter-v2-shadow")

    def test_shard_parity_matches_furnace_under_large_pressure_offset(self) -> None:
        self._start(min_evaluated_furnaces=6)
        lot = self._lot(seed=909, furnace_run_id="FURNACE-OFFSET", pressure_offset=1e8)
        outcome = self.router.record_shadow_batch(lot, self.window, "digest-offset", "FURNACE-OFFSET")
        result = outcome["result"]
        self.assertTrue(result["shard_parity_passed"])
        self.assertEqual(result["shard_parity_delta"], 0.0)
        self.assertEqual(
            result["candidate_furnace"]["canonical_digest"],
            result["candidate_shard"]["canonical_digest"],
        )
        self.assertEqual(
            result["candidate_furnace"]["weights"],
            result["candidate_shard"]["weights"],
        )

    def test_collecting_until_enough_distinct_furnaces(self) -> None:
        self._start(min_evaluated_furnaces=3)
        # Repeated furnace ids count once toward promotion depth.
        for repeat in range(4):
            lot = self._lot(seed=300 + repeat, furnace_run_id="FURNACE-SOLO")
            outcome = self.router.record_shadow_batch(lot, self.window, f"digest-solo-{repeat}", "FURNACE-SOLO")
            self.assertEqual(outcome["decision"]["decision"], "COLLECTING")
        self.assertEqual(self.router.get_trial_status()["evaluated_furnaces"], 1)

        for idx in range(2):
            lot = self._lot(seed=400 + idx, furnace_run_id=f"FURNACE-{idx}")
            outcome = self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
        self.assertEqual(outcome["decision"]["decision"], "PROMOTED")
        self.assertEqual(self.router.get_trial_status()["evaluated_furnaces"], 3)

    def test_underburn_disagreement_abandons_without_switching(self) -> None:
        # Candidate threshold is far tighter so it flags underburn while the incumbent accepts.
        tight_candidate = _policy("hip-sinter-v2-shadow", porosity_drift_limit=0.05)
        cfg = ShadowTrialConfig(trial_id="trial-tight", candidate_policy_version="hip-sinter-v2-shadow")
        self.router.start_trial(cfg, self.incumbent, tight_candidate, self.init_state)
        lot = self._lot(seed=501, furnace_run_id="FURNACE-TIGHT")
        outcome = self.router.record_shadow_batch(lot, self.window, "digest-tight", "FURNACE-TIGHT")
        self.assertTrue(outcome["result"]["underburn_disagreement"])
        self.assertTrue(outcome["result"]["incumbent"]["accepted"])
        self.assertFalse(outcome["result"]["candidate_furnace"]["accepted"])
        self.assertTrue(outcome["result"]["candidate_furnace"]["underburn_warning"])
        self.assertEqual(outcome["decision"]["decision"], "ABANDONED")
        self.assertEqual(self.promoted, [])
        warnings = self.router.get_underburn_warnings("hip-sinter-v2-shadow")
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["role"], "CANDIDATE")

    def test_budget_breach_abandons_trial(self) -> None:
        self._start(max_shadow_elapsed_ms=1e-9, max_budget_breaches=0)
        lot = self._lot(seed=601, furnace_run_id="FURNACE-BUDGET")
        outcome = self.router.record_shadow_batch(lot, self.window, "digest-budget", "FURNACE-BUDGET")
        self.assertTrue(outcome["result"]["budget_breached"])
        self.assertEqual(outcome["decision"]["decision"], "ABANDONED")
        self.assertIn("budget", outcome["decision"]["status"]["end_reason"])
        self.assertEqual(self.promoted, [])

    def test_replayed_digest_ignored_while_running(self) -> None:
        self._start(min_evaluated_furnaces=6)
        lot = self._lot(seed=701, furnace_run_id="FURNACE-REPLAY")
        first = self.router.record_shadow_batch(lot, self.window, "digest-dup", "FURNACE-REPLAY")
        self.assertIsNotNone(first)
        # Same digest again: late/replayed result must not produce a second evaluation.
        second = self.router.record_shadow_batch(lot, self.window, "digest-dup", "FURNACE-REPLAY")
        self.assertIsNone(second)
        self.assertEqual(len(self.router.list_trial_results()), 1)

    def test_late_result_after_terminal_state_cannot_switch_again(self) -> None:
        self._start()
        for idx in range(3):
            lot = self._lot(seed=800 + idx, furnace_run_id=f"FURNACE-{idx}")
            self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
        self.assertEqual(self.router.get_trial_status()["state"], "PROMOTED")
        promoted_count = len(self.promoted)

        lot = self._lot(seed=899, furnace_run_id="FURNACE-LATE")
        with self.assertRaises(ShadowTrialError):
            self.router.record_shadow_batch(lot, self.window, "digest-late", "FURNACE-LATE")
        # No additional promotion happened.
        self.assertEqual(len(self.promoted), promoted_count)

    def test_guard_window_underburn_triggers_auto_rollback(self) -> None:
        self._start(guard_observation_batches=3)
        for idx in range(3):
            lot = self._lot(seed=900 + idx, furnace_run_id=f"FURNACE-{idx}")
            self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
        self.assertEqual(self.router.get_trial_status()["state"], "PROMOTED")

        guard = self.router.record_production_batch(
            policy_version="hip-sinter-v2-shadow",
            batch_digest="guard-digest-1",
            furnace_run_id="FURNACE-GUARD",
            underburn_warning=True,
            residual_porosity_drift=0.92,
            reason="all sinter baskets quarantined",
        )
        self.assertEqual(guard["decision"], "AUTO_ROLLED_BACK")
        self.assertEqual(self.router.get_trial_status()["state"], "ROLLED_BACK")
        self.assertEqual(len(self.rollbacks), 1)
        self.assertEqual(self.rollbacks[0][0], "hip-sinter-v1")
        # Once rolled back, further production batches cannot trigger another switch.
        again = self.router.record_production_batch(
            policy_version="hip-sinter-v2-shadow",
            batch_digest="guard-digest-2",
            furnace_run_id="FURNACE-GUARD-2",
            underburn_warning=True,
            residual_porosity_drift=0.80,
            reason="late replay",
        )
        self.assertIsNone(again)
        self.assertEqual(len(self.rollbacks), 1)
        warnings = self.router.get_underburn_warnings("hip-sinter-v2-shadow")
        self.assertTrue(any(w["role"] == "PRODUCTION" for w in warnings))

    def test_guard_window_passes_after_clean_batches_without_rollback(self) -> None:
        self._start(guard_observation_batches=2)
        for idx in range(3):
            lot = self._lot(seed=950 + idx, furnace_run_id=f"FURNACE-{idx}")
            self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
        first = self.router.record_production_batch(
            "hip-sinter-v2-shadow", "g1", "FURNACE-G1", False, 0.12, "within limit",
        )
        self.assertEqual(first["decision"], "GUARD_WINDOW_OBSERVING")
        second = self.router.record_production_batch(
            "hip-sinter-v2-shadow", "g2", "FURNACE-G2", False, 0.10, "within limit",
        )
        self.assertEqual(second["decision"], "GUARD_WINDOW_PASSED")
        self.assertEqual(self.rollbacks, [])

    def test_concurrent_dual_runs_keep_state_and_no_switch(self) -> None:
        self._start(min_evaluated_furnaces=20)
        errors: list[Exception] = []

        def worker(worker_idx: int) -> None:
            try:
                lot = self._lot(seed=1100 + worker_idx, furnace_run_id=f"FURNACE-T{worker_idx}")
                outcome = self.router.record_shadow_batch(
                    lot, self.window, f"digest-t{worker_idx}", f"FURNACE-T{worker_idx}",
                )
                self.assertEqual(outcome["decision"]["decision"], "COLLECTING")
            except Exception as exc:  # pragma: no cover - surfaced via assertion below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertEqual(errors, [])
        status = self.router.get_trial_status()
        self.assertEqual(status["state"], "RUNNING")
        self.assertEqual(status["evaluated_furnaces"], 8)
        self.assertEqual(len(self.router.list_trial_results()), 8)
        self.assertEqual(self.promoted, [])

    def test_retention_bounds_memory_but_counters_survive(self) -> None:
        self._start(min_evaluated_furnaces=20, max_retained_results=3)
        for idx in range(6):
            lot = self._lot(seed=1200 + idx, furnace_run_id=f"FURNACE-{idx}")
            self.router.record_shadow_batch(lot, self.window, f"digest-{idx}", f"FURNACE-{idx}")
        status = self.router.get_trial_status()
        self.assertEqual(status["results_retained"], 3)
        self.assertEqual(status["results_dropped"], 3)
        self.assertEqual(status["evaluated_furnaces"], 6)

    def test_cannot_start_second_running_trial_or_same_version(self) -> None:
        self._start()
        with self.assertRaises(ShadowTrialError):
            self.router.start_trial(
                ShadowTrialConfig(trial_id="other", candidate_policy_version="hip-sinter-v3"),
                self.incumbent, _policy("hip-sinter-v3"), self.init_state,
            )
        with self.assertRaises(ShadowTrialError):
            self.router.start_trial(
                ShadowTrialConfig(trial_id="same", candidate_policy_version="hip-sinter-v1"),
                self.incumbent, self.incumbent, self.init_state,
            )

    def test_abort_trial_blocks_later_evaluations(self) -> None:
        self._start()
        aborted = self.router.abort_trial("manual stop")
        self.assertEqual(aborted["state"], "ABANDONED")
        lot = self._lot(seed=1300, furnace_run_id="FURNACE-X")
        with self.assertRaises(ShadowTrialError):
            self.router.record_shadow_batch(lot, self.window, "digest-x", "FURNACE-X")


if __name__ == "__main__":
    unittest.main()
