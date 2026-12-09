from __future__ import annotations

from dataclasses import asdict
import json
import math
import time
from typing import Iterable, Mapping, Sequence

from massecuite_grad.brix_mask_align.service import BrixMaskAligner
from massecuite_grad.crystal_merge_core.service import CrystalMergeEngine
from massecuite_grad.falsegrain_gate.service import FalseGrainGate
from massecuite_grad.pan_lot_intake.contracts import IntakeWindowPolicy, PanReading
from massecuite_grad.pan_lot_intake.service import PanLotIngestor, parse_pan_reading
from massecuite_grad.sugar_rule_wal.contracts import RuleProfile
from massecuite_grad.sugar_rule_wal.service import SugarRuleLedger
from massecuite_grad.syrup_grad_sched.contracts import SeedingWeightState
from massecuite_grad.syrup_grad_sched.service import SyrupGradScheduler

from .contracts import (
    GuardRollbackEvent,
    ShadowCandidateError,
    ShadowCandidateStatus,
    ShadowCanaryConfig,
    ShadowPromotionDecision,
    ShadowTrialReport,
    ShadowTrialSummary,
    TakeoverGuardConfig,
)


class _ShadowRuntime:
    """In-memory accumulated weight state for one shadow rule, never touching the WAL."""

    __slots__ = ("state",)

    def __init__(self, state: SeedingWeightState) -> None:
        self.state = state


class ShadowCanaryCoordinator:
    """Runs side-by-side rule trials, decides takeover timing, and guards the promoted rule.

    The official prompt is driven exclusively by the WAL ledger. Shadow candidates get an
    isolated pipeline whose accumulated weights live only in this coordinator (and their
    per-batch trial rows in the WAL shadow tables), so interleaved multi-pan batches can
    never mutate the official prompt.
    """

    def __init__(
        self,
        ledger: SugarRuleLedger,
        *,
        ingestor: PanLotIngestor | None = None,
        aligner: BrixMaskAligner | None = None,
        merger: CrystalMergeEngine | None = None,
        scheduler: SyrupGradScheduler | None = None,
        gate: FalseGrainGate | None = None,
    ) -> None:
        self._ledger = ledger
        self._ingestor = ingestor or PanLotIngestor()
        self._aligner = aligner or BrixMaskAligner()
        self._merger = merger or CrystalMergeEngine()
        self._scheduler = scheduler or SyrupGradScheduler()
        self._gate = gate or FalseGrainGate(self._merger)
        self._runtimes: dict[str, _ShadowRuntime] = {}

    # ------------------------------------------------------------------ registration
    def register_candidate(
        self,
        rule_version: str,
        *,
        rule_kwargs: Mapping[str, object] | None = None,
        config: ShadowCanaryConfig | None = None,
        guard: TakeoverGuardConfig | None = None,
    ) -> RuleProfile:
        if not rule_version or not rule_version.strip():
            raise ShadowCandidateError("rule_version must be non-empty")
        profile = self._ledger.register_shadow_rule(rule_version, **(dict(rule_kwargs) if rule_kwargs else {}))
        canary = config or ShadowCanaryConfig(rule_version=rule_version)
        if canary.rule_version != rule_version:
            raise ShadowCandidateError("config.rule_version must match the registered rule_version")
        guard_cfg = guard or TakeoverGuardConfig()
        self._ledger.upsert_shadow_candidate(
            rule_version,
            config_json=json.dumps(asdict(canary), sort_keys=True),
            guard_json=json.dumps(asdict(guard_cfg), sort_keys=True),
        )
        # Start the shadow accumulation from the current official checkpoint so the
        # side-by-side trial measures the incremental effect of the new rule on the
        # same massecuite lot, rather than an unfair zero-vs-trained comparison.
        active_state = self._ledger.get_active_state()
        ckpt = active_state.latest_checkpoint
        seed_state = SeedingWeightState(
            rule_version=rule_version, revision=profile.revision,
            step_index=ckpt.step_index, weights=ckpt.weights, bias=ckpt.bias,
        )
        self._runtimes.setdefault(rule_version, _ShadowRuntime(seed_state))
        return profile

    def _ensure_runtime(self, rule_version: str) -> _ShadowRuntime:
        runtime = self._runtimes.get(rule_version)
        if runtime is not None:
            return runtime
        profile = self._ledger.get_rule_profile(rule_version)
        # Rehydrate the in-memory shadow accumulation after a process restart from the
        # last persisted trial (candidate weights are fully determined by prior batches).
        rows = self._ledger.list_shadow_trials(rule_version)
        if rows:
            last = rows[-1]
            state = SeedingWeightState(
                rule_version=rule_version, revision=profile.revision,
                step_index=int(last["candidate_step"]),
                weights=tuple(float(v) for v in json.loads(last["candidate_weights_json"])),
                bias=float(last["candidate_bias"]),
            )
        else:
            active_state = self._ledger.get_active_state()
            ckpt = active_state.latest_checkpoint
            state = SeedingWeightState(
                rule_version=rule_version, revision=profile.revision,
                step_index=ckpt.step_index, weights=ckpt.weights, bias=ckpt.bias,
            )
        runtime = _ShadowRuntime(state)
        self._runtimes[rule_version] = runtime
        return runtime

    # ------------------------------------------------------------------ trial pipeline
    def run_trial(
        self,
        *,
        candidate_version: str,
        batch_id: str,
        accepted: Sequence[PanReading],
        slices,
        window_end_ms: int,
        batch_size: int,
        pad_to_full: bool,
        retracted_pans: Iterable[str],
        baseline_weights: Sequence[float],
        baseline_bias: float,
        baseline_step_index: int,
        baseline_rule: RuleProfile,
    ) -> ShadowTrialSummary:
        """Replay one already-ingested batch through the candidate rule in isolation."""
        started = time.perf_counter()
        candidate = self._ledger.get_rule_profile(candidate_version)
        runtime = self._ensure_runtime(candidate_version)
        retracted = tuple(retracted_pans)

        moments = self._aligner.compute_moments(accepted, candidate, retracted_pans=retracted)
        aligned_full = self._aligner.align_batch(
            accepted, candidate, moments=moments, retracted_pans=retracted,
        )
        aligned_slices = self._aligner.align_slices(
            slices, candidate, moments=moments, retracted_pans=retracted,
        )

        base_shards = [
            self._merger.build_shard(al, shard_id=f"shadow-{candidate_version}-base-{i}")
            for i, al in enumerate(aligned_slices)
        ]
        base_merged = self._merger.merge_shards(
            base_shards, merged_id=f"shadow-{candidate_version}-base", rule_version=candidate_version,
        )
        base_solution = self._merger.solve_ridge(base_merged, candidate)
        decision = self._gate.screen_pan_shards(
            aligned_full.slots, base_solution, candidate, retracted_pans=retracted,
        )

        clean_slices = [
            self._merger.build_shard(
                al, shard_id=f"shadow-{candidate_version}-clean-{i}",
                weight_multipliers=decision.weight_multipliers,
            )
            for i, al in enumerate(aligned_slices)
        ]
        clean_micro_merged = self._merger.merge_shards(
            clean_slices, merged_id=f"shadow-{candidate_version}-micro", rule_version=candidate_version,
        )
        clean_full_shard = self._merger.build_shard(
            aligned_full, shard_id=f"shadow-{candidate_version}-full",
            weight_multipliers=decision.weight_multipliers,
        )
        micro_ridge = self._merger.solve_ridge(clean_micro_merged, candidate)
        full_ridge = self._merger.solve_ridge(clean_full_shard, candidate)
        ridge_parity = self._gate.check_cross_batch_parity(
            reference_weights=full_ridge.weights, candidate_weights=micro_ridge.weights,
            reference_bias=full_ridge.bias, candidate_bias=micro_ridge.bias,
        )

        next_state, _ = self._scheduler.step_via_shards(
            clean_slices, runtime.state, candidate, merge_engine=self._merger,
        )
        runtime.state = next_state

        cand_weights = next_state.weights
        cand_bias = next_state.bias
        max_w_diff = max((abs(a - b) for a, b in zip(baseline_weights, cand_weights)), default=0.0)
        bias_diff = abs(baseline_bias - cand_bias)
        l2_diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(baseline_weights, cand_weights)))
        direction = tuple(self._sign(b - a) for a, b in zip(baseline_weights, cand_weights))
        sample_ts = max((r.sample_ts_ms for r in accepted), default=window_end_ms)
        active_pans = sorted(set(decision.accepted_pans) | set(decision.downweighted_pans))
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        summary = ShadowTrialSummary(
            batch_id=batch_id, baseline_rule_version=baseline_rule.rule_version,
            candidate_rule_version=candidate_version, sample_ts_ms=sample_ts,
            baseline_weights=tuple(baseline_weights), candidate_weights=tuple(cand_weights),
            baseline_bias=float(baseline_bias), candidate_bias=float(cand_bias),
            baseline_step_index=int(baseline_step_index), candidate_step_index=next_state.step_index,
            max_abs_weight_diff=max_w_diff, bias_diff=bias_diff, l2_weight_diff=l2_diff,
            diff_direction=direction, oscillation=False,
            ridge_max_diff_micro_full=ridge_parity.max_abs_diff,
            active_count=aligned_full.active_count, pan_ids=tuple(active_pans), elapsed_ms=elapsed_ms,
        )
        return summary

    @staticmethod
    def _sign(value: float) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    def _is_oscillating(
        self, history: Sequence[ShadowTrialSummary], current: ShadowTrialSummary,
        eps: float | None = None,
    ) -> bool:
        if eps is None:
            eps = self._load_config(current.candidate_rule_version).oscillation_eps
        recent = list(history) + [current]
        if len(recent) < 3:
            return False
        a, b, c = recent[-3], recent[-2], recent[-1]
        swings = 0
        for i in range(len(current.diff_direction)):
            seq = (a.diff_direction[i], b.diff_direction[i], c.diff_direction[i])
            if seq[1] != 0 and seq[0] == -seq[1] and seq[2] == -seq[1]:
                if (
                    abs(b.candidate_weights[i] - b.baseline_weights[i]) > eps
                    or abs(c.candidate_weights[i] - c.baseline_weights[i]) > eps
                ):
                    swings += 1
        return swings > 0

    # ------------------------------------------------------------------ decisioning
    def _load_config(self, rule_version: str) -> ShadowCanaryConfig:
        row = self._ledger.get_shadow_candidate_row(rule_version)
        if row is None:
            raise ShadowCandidateError(f"Shadow candidate not registered: {rule_version}")
        return ShadowCanaryConfig(**json.loads(row["config_json"]))

    def _load_guard(self, rule_version: str) -> TakeoverGuardConfig:
        row = self._ledger.get_shadow_candidate_row(rule_version)
        if row is None:
            raise ShadowCandidateError(f"Shadow candidate not registered: {rule_version}")
        return TakeoverGuardConfig(**json.loads(row["guard_json"]))

    def evaluate_promotion(
        self, rule_version: str, history: Sequence[ShadowTrialSummary], current: ShadowTrialSummary,
    ) -> ShadowPromotionDecision:
        cfg = self._load_config(rule_version)
        observed = len(history) + 1
        reasons: list[str] = []

        if observed < cfg.min_observation_batches:
            reasons.append(
                f"insufficient_observations:{observed}<{cfg.min_observation_batches}"
            )
        if current.max_abs_weight_diff > cfg.weight_takeover_tol:
            reasons.append(
                f"weight_diff_out_of_tol:{current.max_abs_weight_diff:.6f}>{cfg.weight_takeover_tol}"
            )
        if current.bias_diff > cfg.bias_takeover_tol:
            reasons.append(
                f"bias_diff_out_of_tol:{current.bias_diff:.6f}>{cfg.bias_takeover_tol}"
            )

        window = list(history) + [current]
        tail = window[-cfg.stable_run_batches:]
        stable_enough = len(tail) >= cfg.stable_run_batches and all(
            t.max_abs_weight_diff <= cfg.weight_takeover_tol * cfg.stable_run_tol_ratio
            and t.bias_diff <= cfg.bias_takeover_tol * cfg.stable_run_tol_ratio
            for t in tail
        )
        if not stable_enough:
            reasons.append(
                f"stability_run_incomplete:need_{cfg.stable_run_batches}_batches_below_{cfg.stable_run_tol_ratio:.0%}_tol"
            )

        oscillating = self._is_oscillating(history, current)
        if oscillating:
            reasons.append("direction_oscillation_near_nucleation_boundary")

        deadline_pressing = (
            cfg.seeding_deadline_ms is not None
            and current.sample_ts_ms >= cfg.seeding_deadline_ms
        )
        hard_gates_ok = not oscillating and (
            current.max_abs_weight_diff <= cfg.weight_takeover_tol
            and current.bias_diff <= cfg.bias_takeover_tol
        )
        eligible = observed >= cfg.min_observation_batches and hard_gates_ok and stable_enough

        if eligible:
            decision = "promote"
        elif deadline_pressing and hard_gates_ok and observed >= cfg.min_observation_batches:
            # Seeding window is closing: take over once hard tolerances hold, even if the
            # extra stability run has not fully accumulated.
            decision = "promote_deadline"
            reasons = [r for r in reasons if not r.startswith("stability_run_incomplete")]
        elif deadline_pressing:
            decision = "hold_deadline_breach"
            reasons.append("seeding_deadline_reached_but_hard_tol_or_oscillation_blocks_promotion")
        else:
            decision = "hold"

        return ShadowPromotionDecision(
            rule_version=rule_version, eligible=eligible, decision=decision,
            reasons=tuple(reasons), observed_batches=observed,
            last_max_weight_diff=current.max_abs_weight_diff, last_bias_diff=current.bias_diff,
            oscillating=oscillating, seeding_deadline_ms=cfg.seeding_deadline_ms,
        )

    # ------------------------------------------------------------------ per-batch entry
    def process_batch(
        self,
        *,
        batch_id: str,
        accepted: Sequence[PanReading],
        slices,
        window_end_ms: int,
        batch_size: int,
        pad_to_full: bool,
        retracted_pans: Iterable[str],
        baseline_weights: Sequence[float],
        baseline_bias: float,
        baseline_step_index: int,
        baseline_rule: RuleProfile,
        baseline_ridge_parity: float,
    ) -> tuple[ShadowTrialReport, ...]:
        reports: list[ShadowTrialReport] = []
        for candidate_version in self._ledger.list_shadow_candidates():
            row = self._ledger.get_shadow_candidate_row(candidate_version)
            status = str(row["status"])
            if status in {"promoted", "aborted"}:
                continue

            current = self.run_trial(
                candidate_version=candidate_version, batch_id=batch_id, accepted=accepted,
                slices=slices, window_end_ms=window_end_ms, batch_size=batch_size,
                pad_to_full=pad_to_full, retracted_pans=retracted_pans,
                baseline_weights=baseline_weights, baseline_bias=baseline_bias,
                baseline_step_index=baseline_step_index, baseline_rule=baseline_rule,
            )
            history = self._history_from_rows(self._ledger.list_shadow_trials(candidate_version))
            oscillating = self._is_oscillating(history, current)
            current = ShadowTrialSummary(**{**asdict(current), "oscillation": oscillating})

            self._ledger.record_shadow_trial(
                rule_version=candidate_version, batch_id=batch_id,
                sample_ts_ms=current.sample_ts_ms, baseline_version=current.baseline_rule_version,
                baseline_weights=current.baseline_weights, candidate_weights=current.candidate_weights,
                baseline_bias=current.baseline_bias, candidate_bias=current.candidate_bias,
                baseline_step=current.baseline_step_index, candidate_step=current.candidate_step_index,
                max_abs_weight_diff=current.max_abs_weight_diff, bias_diff=current.bias_diff,
                l2_weight_diff=current.l2_weight_diff, diff_direction=current.diff_direction,
                oscillation=current.oscillation, ridge_max_diff=current.ridge_max_diff_micro_full,
                active_count=current.active_count, pan_ids=current.pan_ids, elapsed_ms=current.elapsed_ms,
            )

            guard_event: GuardRollbackEvent | None = None
            promoted = False

            if status == "guarding":
                report, guard_event = self._handle_guarding_batch(
                    candidate_version, row, current, batch_id,
                )
                reports.append(report)
                if guard_event is not None:
                    self._runtimes.pop(candidate_version, None)
                continue

            decision_obj = self.evaluate_promotion(candidate_version, history, current)
            should_promote = decision_obj.decision in {"promote", "promote_deadline"}
            if should_promote:
                guard_cfg = self._load_guard(candidate_version)
                prev_ver, new_rev = self._ledger.promote_shadow_rule(candidate_version)
                self._ledger.update_shadow_candidate(
                    candidate_version, status="guarding",
                    observed_batches=decision_obj.observed_batches, eligible=True,
                    decision=decision_obj.decision, reasons=decision_obj.reasons,
                    promoted_at_rev=new_rev, guard_remaining=guard_cfg.guard_batches - 1,
                )
                promoted = True
                self._append_promotion_audit(
                    candidate_version, prev_ver, new_rev, batch_id, decision_obj,
                )
            else:
                self._ledger.update_shadow_candidate(
                    candidate_version, status="shadow",
                    observed_batches=decision_obj.observed_batches,
                    eligible=decision_obj.eligible, decision=decision_obj.decision,
                    reasons=decision_obj.reasons, promoted_at_rev=None,
                    guard_remaining=int(row["guard_remaining"]),
                )

            final_row = self._ledger.get_shadow_candidate_row(candidate_version)
            reports.append(ShadowTrialReport(
                trial=current, observed_batches=decision_obj.observed_batches,
                eligible=decision_obj.eligible, decision=decision_obj.decision,
                reasons=decision_obj.reasons, candidate_status=str(final_row["status"]),
                promoted=promoted, guard_rollback=guard_event,
            ))
        return tuple(reports)

    def _handle_guarding_batch(
        self, candidate_version: str, row, current: ShadowTrialSummary, batch_id: str,
    ) -> tuple[ShadowTrialReport, GuardRollbackEvent | None]:
        guard_cfg = self._load_guard(candidate_version)
        breach = (
            current.max_abs_weight_diff > guard_cfg.weight_guard_tol
            or current.bias_diff > guard_cfg.bias_guard_tol
        )
        remaining = int(row["guard_remaining"]) - 1

        if breach:
            target = self._ledger.get_guard_rollback_target() or current.baseline_rule_version
            pre_state = self._ledger.get_active_state()
            outcome = self._ledger.rollback_to_version(
                target, reason=f"guard_breach:{batch_id}",
            )
            self._ledger.update_shadow_candidate(
                candidate_version, status="aborted",
                observed_batches=int(row["observed_batches"]) + 1, eligible=False,
                decision="guard_rollback",
                reasons=(
                    f"weight_guard_breach:{current.max_abs_weight_diff:.6f}>{guard_cfg.weight_guard_tol}",
                    f"bias_guard_breach:{current.bias_diff:.6f}>{guard_cfg.bias_guard_tol}",
                ),
                promoted_at_rev=row["promoted_at_rev"], guard_remaining=0,
            )
            self._ledger.clear_guard_rollback_target()
            event = GuardRollbackEvent(
                promoted_version=candidate_version, restored_version=target,
                batch_id=batch_id, max_abs_weight_diff=current.max_abs_weight_diff,
                bias_diff=current.bias_diff, weight_guard_tol=guard_cfg.weight_guard_tol,
                bias_guard_tol=guard_cfg.bias_guard_tol, new_revision=outcome.new_revision,
                frozen_versions=outcome.frozen_versions, frozen_batches=outcome.frozen_batches,
            )
            self._append_guard_rollback_audit(pre_state.active_rule.rule_version, event)
            report = ShadowTrialReport(
                trial=current, observed_batches=int(row["observed_batches"]) + 1,
                eligible=False, decision="guard_rollback",
                reasons=(
                    f"weight_guard_breach:{current.max_abs_weight_diff:.6f}>{guard_cfg.weight_guard_tol}",
                    f"bias_guard_breach:{current.bias_diff:.6f}>{guard_cfg.bias_guard_tol}",
                ),
                candidate_status="aborted", promoted=False, guard_rollback=event,
            )
            return report, event

        if remaining <= 0:
            self._ledger.mark_guard_passed(candidate_version)
            decision, reasons, new_status = "guard_passed", ("guard_window_completed",), "promoted"
        else:
            self._ledger.update_shadow_candidate(
                candidate_version, status="guarding",
                observed_batches=int(row["observed_batches"]) + 1, eligible=True,
                decision="guarding", reasons=("guard_window_ok",),
                promoted_at_rev=row["promoted_at_rev"], guard_remaining=remaining,
            )
            decision, reasons, new_status = "guarding", ("guard_window_ok",), "guarding"
        return ShadowTrialReport(
            trial=current, observed_batches=int(row["observed_batches"]) + 1,
            eligible=True, decision=decision, reasons=reasons,
            candidate_status=new_status, promoted=False, guard_rollback=None,
        ), None

    # ------------------------------------------------------------------ audits / views
    def _append_promotion_audit(
        self, candidate_version: str, prev_version: str, new_rev: int,
        batch_id: str, decision: ShadowPromotionDecision,
    ) -> None:
        from massecuite_grad.sugar_rule_wal.contracts import AuditEntry

        self._ledger.append_audit_record(AuditEntry(
            audit_id=f"AUD-SHADOW-PROMO-R{new_rev}", batch_id=batch_id,
            rule_version=candidate_version, revision=new_rev, action="shadow_promote",
            pre_weights=(), post_weights=(), max_parity_diff=decision.last_max_weight_diff,
            quarantined_pans=(), retracted_pans=(),
            summary_json=json.dumps({
                "previous_version": prev_version,
                "decision": decision.decision,
                "observed_batches": decision.observed_batches,
                "max_weight_diff": decision.last_max_weight_diff,
                "bias_diff": decision.last_bias_diff,
                "reasons": list(decision.reasons),
            }, sort_keys=True),
        ))

    def _append_guard_rollback_audit(self, promoted_version: str, event: GuardRollbackEvent) -> None:
        from massecuite_grad.sugar_rule_wal.contracts import AuditEntry

        self._ledger.append_audit_record(AuditEntry(
            audit_id=f"AUD-SHADOW-ROLLBACK-R{event.new_revision}", batch_id=event.batch_id,
            rule_version=event.restored_version, revision=event.new_revision,
            action="shadow_guard_rollback", pre_weights=(), post_weights=(),
            max_parity_diff=event.max_abs_weight_diff, quarantined_pans=(),
            retracted_pans=(promoted_version,),
            summary_json=json.dumps(asdict(event), sort_keys=True),
        ))

    def _history_from_rows(self, rows: Sequence) -> tuple[ShadowTrialSummary, ...]:
        return tuple(
            ShadowTrialSummary(
                batch_id=str(r["batch_id"]), baseline_rule_version=str(r["baseline_version"]),
                candidate_rule_version=str(r["rule_version"]), sample_ts_ms=int(r["sample_ts_ms"]),
                baseline_weights=tuple(float(v) for v in json.loads(r["baseline_weights_json"])),
                candidate_weights=tuple(float(v) for v in json.loads(r["candidate_weights_json"])),
                baseline_bias=float(r["baseline_bias"]), candidate_bias=float(r["candidate_bias"]),
                baseline_step_index=int(r["baseline_step"]), candidate_step_index=int(r["candidate_step"]),
                max_abs_weight_diff=float(r["max_abs_weight_diff"]), bias_diff=float(r["bias_diff"]),
                l2_weight_diff=float(r["l2_weight_diff"]),
                diff_direction=tuple(int(v) for v in json.loads(r["diff_direction_json"])),
                oscillation=bool(r["oscillation"]), ridge_max_diff_micro_full=float(r["ridge_max_diff"]),
                active_count=int(r["active_count"]),
                pan_ids=tuple(json.loads(r["pan_ids_json"])), elapsed_ms=float(r["elapsed_ms"]),
            )
            for r in rows
        )

    def get_candidate_status(self, rule_version: str) -> ShadowCandidateStatus:
        row = self._ledger.get_shadow_candidate_row(rule_version)
        if row is None:
            raise ShadowCandidateError(f"Shadow candidate not registered: {rule_version}")
        history = self._history_from_rows(self._ledger.list_shadow_trials(rule_version))
        return ShadowCandidateStatus(
            rule_version=rule_version,
            config=ShadowCanaryConfig(**json.loads(row["config_json"])),
            guard=TakeoverGuardConfig(**json.loads(row["guard_json"])),
            state=str(row["status"]), observed_batches=int(row["observed_batches"]),
            eligible=bool(row["eligible"]), last_decision=str(row["last_decision"]),
            last_reasons=tuple(json.loads(row["last_reasons_json"])),
            promoted_at_revision=(None if row["promoted_at_rev"] is None else int(row["promoted_at_rev"])),
            guard_remaining=int(row["guard_remaining"]),
            last_trial=(history[-1] if history else None), history=history,
        )

    def list_candidate_statuses(self) -> tuple[ShadowCandidateStatus, ...]:
        return tuple(self.get_candidate_status(v) for v in self._ledger.list_shadow_candidates())

    def abort_candidate(self, rule_version: str, reason: str = "operator_abort") -> None:
        row = self._ledger.get_shadow_candidate_row(rule_version)
        if row is None:
            raise ShadowCandidateError(f"Shadow candidate not registered: {rule_version}")
        if str(row["status"]) == "promoted":
            raise ShadowCandidateError("Cannot abort an already promoted and guarded rule")
        self._ledger.update_shadow_candidate(
            rule_version, status="aborted", observed_batches=int(row["observed_batches"]),
            eligible=False, decision="aborted", reasons=(reason,),
            promoted_at_rev=None, guard_remaining=0,
        )
        self._runtimes.pop(rule_version, None)

    def ingest_for_trial(
        self, raw_records: Iterable[PanReading | Mapping[str, object]],
        policy: IntakeWindowPolicy,
    ):
        """Shared intake so shadow trials see exactly the same records as the official run."""
        raw_list = [parse_pan_reading(r, default_seq=i) for i, r in enumerate(raw_records)]
        intake = self._ingestor.ingest_records(raw_list, policy)
        slices = self._ingestor.slice_micro_batches(
            intake.accepted, batch_size=policy.micro_batch_size,
            pad_to_full=policy.pad_to_full, window_end_ms=policy.window_end_ms,
        )
        return intake, slices
