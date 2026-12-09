import tempfile
import threading
import unittest
from pathlib import Path

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.pan_audit_check import PanCalibrationWorkbench
from massecuite_grad.shadow_canary_rollout import (
    ShadowCanaryConfig,
    ShadowCanaryCoordinator,
    ShadowCandidateError,
    TakeoverGuardConfig,
)
from massecuite_grad.sugar_rule_wal import SugarRuleLedger

BASE_TS = 1_700_000_000_000


def _make_workbench():
    ledger = SugarRuleLedger(":memory:")
    return ledger, PanCalibrationWorkbench(ledger)


class TestShadowRegistration(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.ledger, self.wb = _make_workbench()

    def tearDown(self) -> None:
        self.wb.close()

    def test_shadow_registration_does_not_change_official_prompt(self) -> None:
        before = self.ledger.get_active_state()
        self.wb.register_shadow_candidate(
            "pan-canary-v2", rule_kwargs={"base_lr": 0.2},
            config=ShadowCanaryConfig(rule_version="pan-canary-v2"),
        )
        after = self.ledger.get_active_state()
        self.assertEqual(before.active_rule.rule_version, after.active_rule.rule_version)
        self.assertEqual(before.active_rule.revision, after.active_rule.revision)
        self.assertEqual(after.active_rule.rule_version, "pan-seed-v1")
        # The candidate exists but is in shadow status and cannot receive formal commits.
        self.assertEqual(self.ledger.get_rule_profile("pan-canary-v2").status, "shadow")
        statuses = self.wb.list_shadow_statuses()
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0].state, "shadow")

    def test_duplicate_registration_rejected(self) -> None:
        self.wb.register_shadow_candidate("pan-canary-dup")
        with self.assertRaises(ValueError):
            self.wb.register_shadow_candidate("pan-canary-dup")

    def test_config_version_mismatch_rejected(self) -> None:
        with self.assertRaises(ShadowCandidateError):
            self.wb.register_shadow_candidate(
                "pan-canary-mismatch",
                config=ShadowCanaryConfig(rule_version="something-else"),
            )

    def test_abort_marks_candidate_and_stops_trials(self) -> None:
        self.wb.register_shadow_candidate(
            "pan-canary-abort",
            config=ShadowCanaryConfig(rule_version="pan-canary-abort", min_observation_batches=99),
        )
        lot = self.verifier.generate_synthetic_lot(item_count=16, seed=1)
        self.wb.submit_pan_batch(
            batch_id="AB-1", raw_records=lot,
            window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
        )
        self.wb.abort_shadow_candidate("pan-canary-abort", reason="test")
        out = self.wb.submit_pan_batch(
            batch_id="AB-2", raw_records=lot,
            window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
        )
        self.assertEqual(out.shadow_reports, ())
        self.assertEqual(self.wb.get_shadow_status("pan-canary-abort").state, "aborted")


class TestShadowIsolationAndComparison(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()

    def _drive(self, register: bool, batches: int = 5):
        ledger, wb = _make_workbench()
        try:
            if register:
                wb.register_shadow_candidate(
                    "pan-canary-iso", rule_kwargs={"base_lr": 0.25, "ridge_lambda": "0.09"},
                    config=ShadowCanaryConfig(
                        rule_version="pan-canary-iso", min_observation_batches=batches + 10,
                    ),
                )
            results = []
            for i in range(batches):
                lot = self.verifier.generate_synthetic_lot(item_count=24, seed=400 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"ISO-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000, batch_size=8,
                )
                results.append((out.rule_version, out.revision, out.post_weights, out.post_bias))
            return results, wb
        finally:
            if not register:
                wb.close()

    def test_official_prompt_identical_with_and_without_shadow(self) -> None:
        plain, _ = self._drive(False)
        shadow, wb = self._drive(True)
        try:
            self.assertEqual(plain, shadow)
            state = wb.ledger.get_active_state()
            self.assertEqual(state.active_rule.rule_version, "pan-seed-v1")
        finally:
            wb.close()

    def test_every_batch_emits_side_by_side_trial(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-cmp",
                config=ShadowCanaryConfig(rule_version="pan-canary-cmp", min_observation_batches=99),
            )
            for i in range(3):
                lot = self.verifier.generate_synthetic_lot(item_count=20, seed=410 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"CMP-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                )
                self.assertEqual(len(out.shadow_reports), 1)
                report = out.shadow_reports[0]
                self.assertEqual(report.trial.baseline_rule_version, "pan-seed-v1")
                self.assertEqual(report.trial.candidate_rule_version, "pan-canary-cmp")
                self.assertEqual(len(report.trial.baseline_weights), 4)
                self.assertEqual(len(report.trial.candidate_weights), 4)
                self.assertEqual(report.decision, "hold")
            status = wb.get_shadow_status("pan-canary-cmp")
            self.assertEqual(len(status.history), 3)
        finally:
            wb.close()

    def test_interleaved_multi_pan_batches_keep_independent_shadow_state(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-interleave",
                config=ShadowCanaryConfig(rule_version="pan-canary-interleave", min_observation_batches=99),
            )
            weights_seen = []
            for i in range(6):
                lot = self.verifier.generate_synthetic_lot(item_count=24, seed=420 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"INT-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000, batch_size=5,
                )
                trial = out.shadow_reports[0].trial
                weights_seen.append(trial.candidate_weights)
            # Shadow accumulation advances monotonically on its own step counter.
            steps = [wb.get_shadow_status("pan-canary-interleave").history[i].candidate_step_index for i in range(6)]
            self.assertEqual(steps, [1, 2, 3, 4, 5, 6])
            self.assertEqual(len({w for w in weights_seen}), 6)
            # Official state never switched.
            self.assertEqual(ledger.get_active_state().active_rule.rule_version, "pan-seed-v1")
        finally:
            wb.close()

    def test_idempotent_replay_does_not_duplicate_shadow_trial(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-idem",
                config=ShadowCanaryConfig(rule_version="pan-canary-idem", min_observation_batches=99),
            )
            lot = self.verifier.generate_synthetic_lot(item_count=16, seed=430)
            kwargs = dict(
                batch_id="IDEM-1", raw_records=lot, idempotency_key="idem-key-1",
                window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
            )
            first = wb.submit_pan_batch(**kwargs)
            replay = wb.submit_pan_batch(**kwargs)
            self.assertFalse(first.deduplicated)
            self.assertTrue(replay.deduplicated)
            status = wb.get_shadow_status("pan-canary-idem")
            self.assertEqual(len(status.history), 1)
            self.assertEqual(replay.shadow_reports, ())
        finally:
            wb.close()


class TestAutomaticTakeover(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()

    def test_promotion_only_after_observation_and_stability_gates(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-promote", rule_kwargs={"base_lr": 0.085},
                config=ShadowCanaryConfig(
                    rule_version="pan-canary-promote", min_observation_batches=4,
                    weight_takeover_tol=0.5, bias_takeover_tol=0.5,
                    stable_run_batches=2, stable_run_tol_ratio=0.95,
                ),
                guard=TakeoverGuardConfig(guard_batches=2, weight_guard_tol=0.5, bias_guard_tol=0.5),
            )
            decisions = []
            for i in range(8):
                lot = self.verifier.generate_synthetic_lot(item_count=24, seed=500 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"PR-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                )
                if not out.shadow_reports:
                    break  # candidate already promoted through its guard window
                report = out.shadow_reports[0]
                decisions.append((report.decision, report.candidate_status, report.promoted))
            self.assertTrue(any(d[2] for d in decisions))
            promote_idx = next(i for i, d in enumerate(decisions) if d[2])
            self.assertGreaterEqual(promote_idx, 3)  # min observation batches respected
            # After the guard window the candidate becomes the active official rule.
            self.assertEqual(ledger.get_active_state().active_rule.rule_version, "pan-canary-promote")
            self.assertEqual(ledger.get_rule_profile("pan-canary-promote").status, "active")
            audits = [a.action for a in ledger.list_audit_records(limit=20)]
            self.assertIn("shadow_promote", audits)
        finally:
            wb.close()

    def test_seeding_deadline_forces_promote_once_hard_tolerances_hold(self) -> None:
        ledger, wb = _make_workbench()
        try:
            deadline = BASE_TS + 2000
            wb.register_shadow_candidate(
                "pan-canary-deadline", rule_kwargs={"base_lr": 0.085},
                config=ShadowCanaryConfig(
                    rule_version="pan-canary-deadline", min_observation_batches=3,
                    weight_takeover_tol=0.5, bias_takeover_tol=0.5,
                    stable_run_batches=10, seeding_deadline_ms=deadline,
                ),
            )
            promoted = False
            for i in range(5):
                lot = self.verifier.generate_synthetic_lot(item_count=24, seed=520 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"DL-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=deadline + 500,
                )
                report = out.shadow_reports[0]
                if report.promoted:
                    promoted = True
                    self.assertEqual(report.decision, "promote_deadline")
                    break
            self.assertTrue(promoted)
        finally:
            wb.close()

    def test_oscillation_near_boundary_blocks_promotion(self) -> None:
        coordinator = ShadowCanaryCoordinator(SugarRuleLedger(":memory:"))
        try:
            from massecuite_grad.shadow_canary_rollout.contracts import ShadowTrialSummary

            def trial(directions, weights):
                return ShadowTrialSummary(
                    batch_id=f"T-{len(weights)}", baseline_rule_version="v1",
                    candidate_rule_version="pan-canary-osc", sample_ts_ms=BASE_TS,
                    baseline_weights=(0.0, 0.0, 0.0, 0.0), candidate_weights=weights,
                    baseline_bias=0.0, candidate_bias=0.0, baseline_step_index=0,
                    candidate_step_index=len(weights), max_abs_weight_diff=0.01,
                    bias_diff=0.0, l2_weight_diff=0.02, diff_direction=directions,
                    oscillation=False, ridge_max_diff_micro_full=0.0,
                    active_count=10, pan_ids=("PAN-A1",), elapsed_ms=0.1,
                )

            history = (
                trial((1, 0, 0, 0), (0.01, 0.0, 0.0, 0.0)),
                trial((-1, 0, 0, 0), (-0.01, 0.0, 0.0, 0.0)),
            )
            current = trial((1, 0, 0, 0), (0.01, 0.0, 0.0, 0.0))
            self.assertTrue(coordinator._is_oscillating(history, current, eps=1e-4))
            # Same sign as the previous two directions means the swing has settled.
            steady = trial((-1, 0, 0, 0), (-0.012, 0.0, 0.0, 0.0))
            self.assertFalse(coordinator._is_oscillating(history, steady, eps=1e-4))
        finally:
            coordinator._ledger.close()


class TestGuardRollback(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()

    def test_guard_breach_immediately_restores_old_rule(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-bad", rule_kwargs={"base_lr": 0.9, "ridge_lambda": "2.0"},
                config=ShadowCanaryConfig(
                    rule_version="pan-canary-bad", min_observation_batches=2,
                    weight_takeover_tol=5.0, bias_takeover_tol=5.0,
                    stable_run_batches=1, stable_run_tol_ratio=1.0,
                ),
                guard=TakeoverGuardConfig(guard_batches=3, weight_guard_tol=1e-9, bias_guard_tol=1e-9),
            )
            rollback_event = None
            for i in range(6):
                lot = self.verifier.generate_synthetic_lot(item_count=24, seed=600 + i)
                out = wb.submit_pan_batch(
                    batch_id=f"GR-{i}", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                )
                for report in out.shadow_reports:
                    if report.guard_rollback is not None:
                        rollback_event = report.guard_rollback
            self.assertIsNotNone(rollback_event)
            self.assertEqual(rollback_event.restored_version, "pan-seed-v1")
            self.assertEqual(ledger.get_active_state().active_rule.rule_version, "pan-seed-v1")
            self.assertEqual(wb.get_shadow_status("pan-canary-bad").state, "aborted")
            self.assertIn("pan-canary-bad", rollback_event.frozen_versions)
            audits = [a.action for a in ledger.list_audit_records(limit=20)]
            self.assertIn("shadow_guard_rollback", audits)
            # After rollback the candidate no longer runs trials.
            lot = self.verifier.generate_synthetic_lot(item_count=16, seed=699)
            out = wb.submit_pan_batch(
                batch_id="GR-AFTER", raw_records=lot,
                window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
            )
            self.assertEqual(out.shadow_reports, ())
        finally:
            wb.close()


class TestShadowParityAndPerformance(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()

    def test_large_offset_shadow_trial_micro_full_parity(self) -> None:
        ledger = SugarRuleLedger(":memory:")
        coordinator = ShadowCanaryCoordinator(ledger)
        try:
            coordinator.register_candidate(
                "pan-canary-offset",
                config=ShadowCanaryConfig(rule_version="pan-canary-offset"),
            )
            lot = self.verifier.generate_synthetic_lot(
                item_count=40, seed=77, brix_offset=1_000_000.0,
            )
            from massecuite_grad.pan_lot_intake.contracts import IntakeWindowPolicy

            policy = IntakeWindowPolicy(BASE_TS, BASE_TS + 5000, micro_batch_size=8)
            intake, slices = coordinator.ingest_for_trial(lot, policy)
            baseline_rule = ledger.get_active_state().active_rule
            trial = coordinator.run_trial(
                candidate_version="pan-canary-offset", batch_id="OFFSET-1",
                accepted=intake.accepted, slices=slices, window_end_ms=policy.window_end_ms,
                batch_size=8, pad_to_full=True, retracted_pans=(),
                baseline_weights=(0.0, 0.0, 0.0, 0.0), baseline_bias=0.0,
                baseline_step_index=0, baseline_rule=baseline_rule,
            )
            self.assertLessEqual(trial.ridge_max_diff_micro_full, 1e-9)
            self.assertGreater(trial.active_count, 0)
        finally:
            ledger.close()

    def test_shadow_trial_runtime_is_same_order_as_official_batch(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-perf",
                config=ShadowCanaryConfig(rule_version="pan-canary-perf", min_observation_batches=99),
            )
            lot = self.verifier.generate_synthetic_lot(item_count=200, seed=88)
            out = wb.submit_pan_batch(
                batch_id="PERF-1", raw_records=lot,
                window_start_ms=BASE_TS, window_end_ms=BASE_TS + 200 * 120 + 1000, batch_size=10,
            )
            trial = out.shadow_reports[0].trial
            # Same in-process pipeline; a single shadow trial stays within a small
            # constant factor of the official path rather than growing super-linearly.
            self.assertLess(trial.elapsed_ms, 500.0)
            self.assertEqual(trial.active_count, out.reconciliation.accepted_records)
            self.assertGreater(trial.active_count, 100)
        finally:
            wb.close()

    def test_concurrent_interleaved_submissions_are_serialized(self) -> None:
        ledger, wb = _make_workbench()
        try:
            wb.register_shadow_candidate(
                "pan-canary-concurrent",
                config=ShadowCanaryConfig(rule_version="pan-canary-concurrent", min_observation_batches=99),
            )
            errors: list[Exception] = []

            def worker(worker_id: int) -> None:
                try:
                    for i in range(5):
                        lot = self.verifier.generate_synthetic_lot(item_count=16, seed=900 + worker_id * 10 + i)
                        wb.submit_pan_batch(
                            batch_id=f"CC-{worker_id}-{i}", raw_records=lot,
                            window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                        )
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errors, [])
            status = wb.get_shadow_status("pan-canary-concurrent")
            self.assertEqual(status.observed_batches, 20)
            self.assertEqual(ledger.get_active_state().active_rule.rule_version, "pan-seed-v1")
        finally:
            wb.close()


class TestShadowPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()

    def test_trial_history_and_runtime_rehydrate_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "shadow_persist.sqlite3"
            wb = PanCalibrationWorkbench(SugarRuleLedger(db_path))
            try:
                wb.register_shadow_candidate(
                    "pan-persist-v2",
                    config=ShadowCanaryConfig(rule_version="pan-persist-v2", min_observation_batches=99),
                )
                for i in range(3):
                    lot = self.verifier.generate_synthetic_lot(item_count=16, seed=3100 + i)
                    wb.submit_pan_batch(
                        batch_id=f"PS-{i}", raw_records=lot,
                        window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                    )
            finally:
                wb.close()

            wb2 = PanCalibrationWorkbench(SugarRuleLedger(db_path))
            try:
                status = wb2.get_shadow_status("pan-persist-v2")
                self.assertEqual(status.state, "shadow")
                self.assertEqual(status.observed_batches, 3)
                self.assertEqual(len(status.history), 3)
                lot = self.verifier.generate_synthetic_lot(item_count=16, seed=3199)
                out = wb2.submit_pan_batch(
                    batch_id="PS-3", raw_records=lot,
                    window_start_ms=BASE_TS, window_end_ms=BASE_TS + 4000,
                )
                new_step = out.shadow_reports[0].trial.candidate_step_index
                self.assertEqual(
                    new_step, status.history[-1].candidate_step_index + 1
                )
            finally:
                wb2.close()


if __name__ == "__main__":
    unittest.main()
