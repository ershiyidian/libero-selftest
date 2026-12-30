from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import yaml
from ..feedback.revision_config import load_revision_config


@dataclass(frozen=True)
class LatencyConfig:
    output_root: str = "outputs/latency/study_l1"
    base_config: str = "configs/feedback_revision/pilot.yaml"
    suites: tuple = ("libero_goal", "libero_spatial")
    train_states: tuple = tuple(range(20, 28))
    val_states: tuple = tuple(range(28, 32))
    eval_states: tuple = tuple(range(8, 16))
    source_policies: tuple = ("ript", "sft")
    delay_steps: int = 2
    horizon: int = 600
    seed: int = 20260924
    source_repeats: int = 1
    fork_repeats: int = 2
    input_repeats: int = 1
    eval_repeats: int = 2
    event: str = "first_target_contact"
    fixed_cut: int = 16
    lead_steps: int = 2
    record_observations: bool = True
    checkpoint_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if not 0 <= self.delay_steps < 8 or self.horizon < 8:
            raise ValueError("Expected 0<=delay<8 and horizon>=8")
        if min(self.source_repeats, self.fork_repeats, self.input_repeats, self.eval_repeats) < 1:
            raise ValueError("Repetition counts must be positive")
        if self.event not in ("first_target_contact", "fixed_cut"):
            raise ValueError("Unknown event")
        if self.event == "fixed_cut" and not 0 < self.fixed_cut < self.horizon:
            raise ValueError("Fixed cut must leave a continuation")
        if not 0 <= self.lead_steps < 8:
            raise ValueError("Async lead must be smaller than the executed chunk")
        parts = [set(self.train_states), set(self.val_states), set(self.eval_states)]
        if any(not p for p in parts) or any(parts[i] & parts[j] for i in range(3) for j in range(i)):
            raise ValueError("Training, validation and evaluation initial states must be disjoint")

    def states(self, split):
        return {"train": self.train_states, "validation": self.val_states, "eval": self.eval_states}[split]

    def revision(self):
        base = load_revision_config(self.base_config)
        suites = tuple(s for s in base.suites if s.name in self.suites)
        if {s.name for s in suites} != set(self.suites):
            raise ValueError("Requested suite is absent from the actual asset registry")
        unknown = set(self.checkpoint_overrides) - {s.name for s in base.suites}
        if unknown:
            raise ValueError(f"Unknown checkpoint override suites: {sorted(unknown)}")
        suites = tuple(replace(s, checkpoints={**s.checkpoints,
                       **self.checkpoint_overrides.get(s.name, {})}) for s in suites)
        return replace(base, output_root=self.output_root, suites=suites,
                       horizon=self.horizon, seed=self.seed, cut_step=min(16, self.horizon-1))

    def serializable(self):
        return asdict(self)


def from_dict(values):
    values = dict(values)
    for key in ("suites", "train_states", "val_states", "eval_states", "source_policies"):
        if key in values:
            values[key] = tuple(values[key])
    return LatencyConfig(**values)


def load(path, output_root=None, suite=None):
    cfg = from_dict(yaml.safe_load(Path(path).read_text()))
    return replace(cfg, output_root=output_root or cfg.output_root,
                   suites=(suite,) if suite else cfg.suites)


def checkpoint(cfg, suite, name):
    if name in suite.checkpoints:
        return suite.checkpoints[name]
    path = Path(name) if name.endswith(".pth") else Path(cfg.output_root)/"fits"/f"{suite.name}_{name}"/"final.pth"
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)
