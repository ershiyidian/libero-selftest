"""A small experiment specification, not a workflow engine."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from pathlib import Path
import math
import yaml

EVAL_CONDITIONS = ("native", "continuous_100ms", "x_minus", "x_plus",
                   "appearance_nuisance", "legacy_pause_100ms",
                   "native_x_minus", "native_x_plus")


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    task_id: int
    task_name: str
    movable_object: str
    checkpoints: dict[str, str]
    sources: dict[str, str]


@dataclass(frozen=True)
class RevisionConfig:
    output_root: str = "outputs/feedback_revision"
    base_config: str = "configs/base.yaml"
    suites: tuple[SuiteSpec, ...] = ()
    train_states: tuple[int, ...] = tuple(range(20, 28))
    val_states: tuple[int, ...] = tuple(range(28, 32))
    eval_states: tuple[int, ...] = tuple(range(8, 16))
    train_histories_per_state: int = 2
    validation_histories_per_state: int = 1
    offset_delta: float = .01
    displacement_axis: tuple[float, float, float] = (0., 1., 0.)
    points: tuple[int, ...] = (-2, -1, 0, 1, 2)
    cut_step: int = 32
    pause_steps: int = 0
    delay_steps: int = 2
    repeats: int = 2
    teacher_suffix_repeats: int = 0
    seed: int = 20260922
    horizon: int = 600
    teacher_choice: str = "sft"
    appearance_factor: float = .7
    eval_displacement: float = .015
    eval_conditions: tuple[str, ...] = EVAL_CONDITIONS
    eval_policies: tuple[str, ...] = ("ript", "sft", "short", "TT", "BT", "BT_reverse", "TT_matched")
    training: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.points != (-2, -1, 0, 1, 2):
            raise ValueError("The five-point cache uses ordered coordinates (-2,-1,0,1,2)")
        if self.offset_delta <= 0 or not math.isfinite(self.offset_delta):
            raise ValueError("Displacement must be finite and positive")
        if len(self.displacement_axis) != 3 or not math.isclose(
                sum(x*x for x in self.displacement_axis), 1., abs_tol=1e-8):
            raise ValueError("Specify a unit world-coordinate displacement axis")
        if self.cut_step <= 0 or self.cut_step + self.pause_steps >= self.horizon:
            raise ValueError("The configured cut and pause must leave a continuation horizon")
        if min(self.delay_steps, self.pause_steps, self.teacher_suffix_repeats) < 0 or self.repeats < 1:
            raise ValueError("Invalid delay, pause or repetition count")
        if set(self.train_states) & set(self.val_states):
            raise ValueError("Training and validation initial states overlap")
        if set(self.eval_states) & (set(self.train_states) | set(self.val_states)):
            raise ValueError("Evaluation initial states overlap this run's learning states")
        if self.delay_steps > 8 or min(self.train_histories_per_state, self.validation_histories_per_state) < 1:
            raise ValueError("Use positive history counts and a delay supported by the eight-action window")
        if any(not states or len(states) != len(set(states)) or min(states) < 0
               for states in (self.train_states, self.val_states, self.eval_states)):
            raise ValueError("Initial-state lists must be nonempty, unique and nonnegative")
        if not math.isfinite(self.eval_displacement) or self.eval_displacement <= 0:
            raise ValueError("Evaluation displacement must be finite and positive")
        if set(self.eval_conditions) - set(EVAL_CONDITIONS):
            raise ValueError("Unknown evaluation condition")
        if self.appearance_factor <= 0 or not math.isfinite(self.appearance_factor):
            raise ValueError("Appearance factor must be finite and positive")
        output = Path(self.output_root).resolve()
        historical = [Path("outputs/feedback_transfer"), *[Path(f"outputs/v{i}") for i in range(1,11)]]
        if any(root.resolve() == output or root.resolve() in output.parents for root in historical):
            raise ValueError("Revision outputs must not overwrite historical experiments")


def load_revision_config(path="configs/feedback_revision/pilot.yaml"):
    raw = yaml.safe_load(Path(path).read_text())
    known = {f.name for f in fields(RevisionConfig)}
    if set(raw) - known:
        raise ValueError(f"Unknown experiment settings: {sorted(set(raw) - known)}")
    suites = []
    for item in raw["suites"]:
        values = dict(item)
        values["movable_object"] = values.pop("object")
        suites.append(SuiteSpec(**values))
    values = dict(raw)
    values["suites"] = tuple(suites)
    for name in ("train_states", "val_states", "eval_states", "displacement_axis", "points",
                 "eval_conditions", "eval_policies"):
        if name in values:
            values[name] = tuple(values[name])
    return RevisionConfig(**values)
