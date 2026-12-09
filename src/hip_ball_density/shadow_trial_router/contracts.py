"""Contracts for shadow canary trials that dual-run a candidate policy beside production."""

from __future__ import annotations

from dataclasses import dataclass, field

from hip_ball_density.densify_step_ctrl.contracts import DensifyModelState
from hip_ball_density.hip_checkpoint_wal.contracts import SinterPolicyVersion


# Trial lifecycle states.
TRIAL_RUNNING = "RUNNING"
TRIAL_PROMOTED = "PROMOTED"
TRIAL_ROLLED_BACK = "ROLLED_BACK"
TRIAL_ABANDONED = "ABANDONED"
TERMINAL_STATES = frozenset({TRIAL_PROMOTED, TRIAL_ROLLED_BACK, TRIAL_ABANDONED})


class ShadowTrialError(RuntimeError):
    """Raised when a shadow trial request conflicts with the current trial lifecycle."""


@dataclass(frozen=True, slots=True)
class ShadowTrialConfig:
    """Budgets and promotion gates guarding a shadow trial's resource and quality envelope."""

    trial_id: str
    candidate_policy_version: str
    min_evaluated_furnaces: int = 6
    parity_tolerance: float = 1e-10
    max_underburn_disagreements: int = 0
    max_budget_breaches: int = 0
    max_shadow_elapsed_ms: float = 8_000.0
    max_shadow_peak_kb: float = 65_536.0
    guard_observation_batches: int = 3
    max_retained_results: int = 256

    def __post_init__(self) -> None:
        if not self.trial_id:
            raise ValueError("trial_id must be non-empty")
        if not self.candidate_policy_version:
            raise ValueError("candidate_policy_version must be non-empty")
        if self.min_evaluated_furnaces < 1:
            raise ValueError("min_evaluated_furnaces must be >= 1")
        if self.parity_tolerance < 0.0:
            raise ValueError("parity_tolerance must be >= 0")
        if self.max_underburn_disagreements < 0:
            raise ValueError("max_underburn_disagreements must be >= 0")
        if self.max_budget_breaches < 0:
            raise ValueError("max_budget_breaches must be >= 0")
        if self.max_shadow_elapsed_ms <= 0.0:
            raise ValueError("max_shadow_elapsed_ms must be > 0")
        if self.max_shadow_peak_kb <= 0.0:
            raise ValueError("max_shadow_peak_kb must be > 0")
        if self.guard_observation_batches < 0:
            raise ValueError("guard_observation_batches must be >= 0")
        if self.max_retained_results < 1:
            raise ValueError("max_retained_results must be >= 1")


@dataclass(frozen=True, slots=True)
class ShadowPipelineReport:
    """Numerical output of one shadow policy evaluation on one furnace batch."""

    policy_version: str
    topology: str
    weights: tuple[float, ...]
    bias: float
    mean_loss: float
    canonical_digest: str
    accepted: bool
    residual_porosity_drift: float
    quarantined_baskets: tuple[str, ...]
    downweighted_baskets: tuple[str, ...]
    gate_reason: str
    underburn_warning: bool
    budget_elapsed_ms: float
    budget_peak_kb: float
    within_latency_budget: bool
    within_memory_budget: bool
    budget_breached: bool


@dataclass(frozen=True, slots=True)
class ShadowBatchResult:
    """One shadow evaluation: incumbent vs candidate, including shard/furnace parity."""

    trial_id: str
    furnace_run_id: str
    batch_digest: str
    observed_at_ms: int
    incumbent_report: ShadowPipelineReport
    candidate_furnace_report: ShadowPipelineReport
    candidate_shard_report: ShadowPipelineReport
    shard_parity_delta: float
    shard_parity_passed: bool
    underburn_disagreement: bool
    budget_breached: bool
    dropped: bool = False


@dataclass(frozen=True, slots=True)
class UnderburnWarning:
    """Version-bound underburn (porosity drift rejection) warning record."""

    policy_version: str
    batch_digest: str
    furnace_run_id: str
    observed_at_ms: int
    residual_porosity_drift: float
    reason: str
    role: str  # "INCUMBENT" | "CANDIDATE" | "PRODUCTION"


@dataclass(slots=True)
class ShadowTrialStatus:
    """Mutable lifecycle snapshot of a shadow trial held inside the router."""

    config: ShadowTrialConfig
    incumbent_policy: SinterPolicyVersion
    candidate_policy: SinterPolicyVersion
    state: str = TRIAL_RUNNING
    incumbent_state: DensifyModelState | None = None
    candidate_state: DensifyModelState | None = None
    results: list[ShadowBatchResult] = field(default_factory=list)
    observed_run_ids: set[str] = field(default_factory=set)
    seen_batch_digests: set[str] = field(default_factory=set)
    budget_breach_count: int = 0
    underburn_disagreement_count: int = 0
    guard_batches_seen: int = 0
    guard_rejections: int = 0
    promoted_at_ms: int = 0
    ended_at_ms: int = 0
    end_reason: str = ""
    dropped_result_count: int = 0

    @property
    def evaluated_furnace_count(self) -> int:
        return len(self.observed_run_ids)

    def to_public_dict(self) -> dict[str, object]:
        return {
            "trial_id": self.config.trial_id,
            "state": self.state,
            "incumbent_policy_version": self.incumbent_policy.policy_version,
            "candidate_policy_version": self.candidate_policy.policy_version,
            "evaluated_furnaces": self.evaluated_furnace_count,
            "min_evaluated_furnaces": self.config.min_evaluated_furnaces,
            "results_retained": len(self.results),
            "results_dropped": self.dropped_result_count,
            "budget_breach_count": self.budget_breach_count,
            "max_budget_breaches": self.config.max_budget_breaches,
            "underburn_disagreement_count": self.underburn_disagreement_count,
            "max_underburn_disagreements": self.config.max_underburn_disagreements,
            "shard_parity_tolerance": self.config.parity_tolerance,
            "latency_budget_ms": self.config.max_shadow_elapsed_ms,
            "memory_budget_kb": self.config.max_shadow_peak_kb,
            "guard_batches_seen": self.guard_batches_seen,
            "guard_observation_batches": self.config.guard_observation_batches,
            "guard_rejections": self.guard_rejections,
            "promoted_at_ms": self.promoted_at_ms,
            "ended_at_ms": self.ended_at_ms,
            "end_reason": self.end_reason,
        }
