from __future__ import annotations

from dataclasses import dataclass, field


class ShadowCandidateError(ValueError):
    """Raised when a shadow-candidate registration or promotion request is invalid."""


class ShadowCandidateNotFound(KeyError):
    """Raised when a shadow rule candidate is not registered in the ledger."""


@dataclass(frozen=True, slots=True)
class ShadowCanaryConfig:
    """Knobs controlling when a shadow rule is allowed to take over the official prompt.

    The coordinator never flips the official rule until every gate is satisfied, so
    operators do not have to choose between missing the seeding window and a prompt
    that oscillates around the crystal-nucleation boundary.
    """

    rule_version: str
    min_observation_batches: int = 6
    weight_takeover_tol: float = 0.08
    bias_takeover_tol: float = 0.05
    stable_run_tol_ratio: float = 0.8
    stable_run_batches: int = 3
    oscillation_eps: float = 1e-4
    seeding_deadline_ms: int | None = None


@dataclass(frozen=True, slots=True)
class TakeoverGuardConfig:
    """Post-takeover guard window: any out-of-tolerance batch forces an immediate rollback."""

    guard_batches: int = 4
    weight_guard_tol: float = 0.1
    bias_guard_tol: float = 0.06


@dataclass(frozen=True, slots=True)
class ShadowTrialSummary:
    """Per-batch side-by-side trial numbers for the official rule and one shadow rule."""

    batch_id: str
    baseline_rule_version: str
    candidate_rule_version: str
    sample_ts_ms: int
    baseline_weights: tuple[float, ...]
    candidate_weights: tuple[float, ...]
    baseline_bias: float
    candidate_bias: float
    baseline_step_index: int
    candidate_step_index: int
    max_abs_weight_diff: float
    bias_diff: float
    l2_weight_diff: float
    diff_direction: tuple[int, ...]
    oscillation: bool
    ridge_max_diff_micro_full: float
    active_count: int
    pan_ids: tuple[str, ...]
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class ShadowTrialReport:
    """Full shadow-trial outcome for a batch, including the automatic takeover decision."""

    trial: ShadowTrialSummary
    observed_batches: int
    eligible: bool
    decision: str
    reasons: tuple[str, ...]
    candidate_status: str
    promoted: bool
    guard_rollback: "GuardRollbackEvent | None" = None


@dataclass(frozen=True, slots=True)
class ShadowPromotionDecision:
    """Snapshot of why the system did or did not hand the official prompt to a candidate."""

    rule_version: str
    eligible: bool
    decision: str
    reasons: tuple[str, ...]
    observed_batches: int
    last_max_weight_diff: float
    last_bias_diff: float
    oscillating: bool
    seeding_deadline_ms: int | None


@dataclass(frozen=True, slots=True)
class GuardRollbackEvent:
    """Record emitted when a freshly promoted rule breaches the guard window."""

    promoted_version: str
    restored_version: str
    batch_id: str
    max_abs_weight_diff: float
    bias_diff: float
    weight_guard_tol: float
    bias_guard_tol: float
    new_revision: int
    frozen_versions: tuple[str, ...]
    frozen_batches: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShadowCandidateStatus:
    rule_version: str
    config: ShadowCanaryConfig
    guard: TakeoverGuardConfig
    state: str
    observed_batches: int
    eligible: bool
    last_decision: str
    last_reasons: tuple[str, ...]
    promoted_at_revision: int | None
    guard_remaining: int
    last_trial: ShadowTrialSummary | None = None
    history: tuple[ShadowTrialSummary, ...] = field(default_factory=tuple)
