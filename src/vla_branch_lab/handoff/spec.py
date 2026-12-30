"""Data structures, schemas, and configurations for handoff supervision."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from dataclasses import replace, fields
import yaml
import numpy as np

DEFAULT_CUT_STEP = 32
DEFAULT_CORRECTION_CHUNKS = 1
DEFAULT_CONTINUATION_CHUNKS = 4
ACTIONS_PER_CHUNK = 8
DEFAULT_HORIZON = 600
ACTION_DIM = 7

BRANCH_EXPERT_CONTINUATION = "expert_continuation"
BRANCH_STUDENT_RETURN = "student_return"
BRANCH_ORDINARY_ONPOLICY = "ordinary_onpolicy"
ALL_BRANCHES = (
    BRANCH_EXPERT_CONTINUATION,
    BRANCH_STUDENT_RETURN,
    BRANCH_ORDINARY_ONPOLICY,
)

PHASE_NOT_COMPLETED = "not_completed"
PHASE_SOURCE_PENDING = "source_pending_completed"
PHASE_TEACHER_COMPLETED = "teacher_completed"
PHASE_PENDING_COMPLETED = "pending_completed"
PHASE_STUDENT_APPLIED = "student_applied_completed"
VALID_PHASES = (
    PHASE_NOT_COMPLETED,
    PHASE_SOURCE_PENDING,
    PHASE_TEACHER_COMPLETED,
    PHASE_PENDING_COMPLETED,
    PHASE_STUDENT_APPLIED,
)


class BranchType(str, Enum):
    EXPERT_CONTINUATION = BRANCH_EXPERT_CONTINUATION
    STUDENT_RETURN = BRANCH_STUDENT_RETURN
    ORDINARY_ONPOLICY = BRANCH_ORDINARY_ONPOLICY


@dataclass(frozen=True)
class ParentSource:
    source_id: str
    suite: str
    task_id: int
    state_id: int
    episode_path: str
    trajectory_path: str
    environment_seed: int
    source_policy_seed: int
    cut_step: int = DEFAULT_CUT_STEP
    split: str = "train"
    repeat: int = 0
    delay_steps: int = 0
    trigger: str = "unfinished_at_fixed_cut"
    phase: str = "time_matched_not_contact_label"
    provenance: str = "fixed_development_protocol"


@dataclass(frozen=True)
class HandoffConfig:
    output_root: str = "outputs/handoff_support/pilot"
    base_config: str = "configs/feedback_revision/pilot.yaml"
    cut_step: int = DEFAULT_CUT_STEP
    correction_chunks: int = DEFAULT_CORRECTION_CHUNKS
    continuation_chunks: int = DEFAULT_CONTINUATION_CHUNKS
    seed: int = 20260923
    student_policy: str = "ript"
    teacher_policy: str = "sft"
    horizon: int = DEFAULT_HORIZON
    require_matched_quota: bool = True
    delay_steps: int = 0
    eval_delay_steps: int = 2
    repeats: int = 2
    train_states: tuple[int, ...] = tuple(range(20, 28))
    val_states: tuple[int, ...] = tuple(range(28, 32))
    eval_states: tuple[int, ...] = tuple(range(8, 16))
    suites: tuple[str, ...] = ("libero_goal", "libero_spatial")

    def __post_init__(self):
        if self.cut_step <= 0 or self.cut_step >= self.horizon:
            raise ValueError("cut_step must be positive and within horizon")
        if self.correction_chunks < 1 or self.continuation_chunks < 1:
            raise ValueError("chunk counts must be positive")
        if self.cut_step + (self.correction_chunks + self.continuation_chunks) * ACTIONS_PER_CHUNK > self.horizon:
            raise ValueError("The annotation window must fit within the task horizon")
        if self.repeats < 1 or not 0 <= self.delay_steps <= 8 or self.eval_delay_steps != 2:
            raise ValueError("Use positive repeats, supported collection delay, and explicit 100ms evaluation delay2")
        partitions = [set(self.train_states), set(self.val_states), set(self.eval_states)]
        if any(not part for part in partitions) or any(partitions[i] & partitions[j] for i in range(3) for j in range(i)):
            raise ValueError("Train, validation and evaluation states must be nonempty and disjoint")
        if self.cut_step % ACTIONS_PER_CHUNK != 0:
            raise ValueError("cut_step must align with chunk boundary")


@dataclass(frozen=True)
class BranchOutcome:
    branch: str
    planned_chunks: int
    actual_chunks: int
    quota_shortfall: int
    is_quota_matched: bool
    success: bool
    first_success_step: int | None
    completion_phase: str
    control_steps: int
    annotation_queries: int
    contexts: np.ndarray = field(repr=False)
    tokens: np.ndarray = field(repr=False)
    proposed_actions: np.ndarray = field(repr=False)
    applied_actions: np.ndarray = field(repr=False)
    raw: dict = field(default_factory=dict, repr=False)
    sample_steps: tuple[int, ...] = ()
    teacher_control_calls: int = 0
    student_control_calls: int = 0
    annotation_only_calls: int = 0

    def __post_init__(self):
        if self.completion_phase not in VALID_PHASES:
            raise ValueError(f"Unknown completion phase: {self.completion_phase}")
        if self.success != (self.first_success_step is not None):
            raise ValueError("Success must agree with the actual first-success boundary")
        if self.actual_chunks != len(self.tokens) or len(self.contexts) != len(self.tokens):
            raise ValueError("Reported labels must equal actual context/token samples")
        if self.actual_chunks > self.planned_chunks:
            raise ValueError("actual chunks cannot exceed planned chunks")
        if self.quota_shortfall != self.planned_chunks - self.actual_chunks:
            raise ValueError("quota_shortfall must equal planned - actual")
        if self.is_quota_matched != (self.quota_shortfall == 0):
            raise ValueError("is_quota_matched must equal (quota_shortfall == 0)")


@dataclass(frozen=True)
class HandoffCaseRecord:
    case_id: str
    parent: ParentSource
    shared_correction_chunks: int
    shared_correction_success: bool
    shared_contexts: np.ndarray = field(repr=False)
    shared_tokens: np.ndarray = field(repr=False)
    branches: dict[str, BranchOutcome] = field(default_factory=dict)
    shared_raw: dict = field(default_factory=dict, repr=False)
    shared_first_success: int | None = None
    shared_actual_chunks: int = 0
    handoff_step: int = 0
    replay_steps: int = 0


def load_handoff_config(path):
    values = yaml.safe_load(Path(path).read_text())
    for key in ("suites", "train_states", "val_states", "eval_states"):
        if key in values:
            values[key] = tuple(values[key])
    return HandoffConfig(**values)


def revision_settings(cfg):
    from ..feedback.revision_config import load_revision_config
    base = load_revision_config(cfg.base_config)
    selected = tuple(s for s in base.suites if s.name in cfg.suites)
    if set(cfg.suites) != {s.name for s in selected}:
        raise ValueError("Requested suite is not defined in the asset configuration")
    return replace(base, output_root=cfg.output_root, suites=selected,
                   train_states=cfg.train_states, val_states=cfg.val_states,
                   eval_states=cfg.eval_states, repeats=cfg.repeats,
                   horizon=cfg.horizon, cut_step=cfg.cut_step,
                   delay_steps=cfg.eval_delay_steps, pause_steps=0, seed=cfg.seed)


def completion_phase(first, handoff_step, delay_steps, *, teacher=False, correction_start=None):
    """first is a state boundary, whereas a command at h acts on h -> h+1."""
    if first is None:
        return PHASE_NOT_COMPLETED
    if correction_start is not None and first <= correction_start + delay_steps:
        return PHASE_SOURCE_PENDING
    if teacher or first <= handoff_step:
        return PHASE_TEACHER_COMPLETED
    if first <= handoff_step + delay_steps:
        return PHASE_PENDING_COMPLETED
    return PHASE_STUDENT_APPLIED
