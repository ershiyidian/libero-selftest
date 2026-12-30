"""Typed experiment configuration and narrowly scoped YAML inheritance."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import math
import re
import copy

import yaml


@dataclass(frozen=True)
class Checkpoint:
    name: str
    path: str


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_k: int = 5  # zero uses the complete categorical distribution


@dataclass(frozen=True)
class Condition:
    name: str
    friction_scale: float = 1.0
    delay_steps: int = 0
    delay_scope: str = "all"


@dataclass(frozen=True)
class Intervention:
    name: str = "free"
    mode: str = "none"  # none, first_argmax, first_candidate
    candidate_rank: int = 0
    position: int = 0


@dataclass(frozen=True)
class Video:
    enabled: bool = True
    state_ids: tuple[int, ...] = (0, 1)
    repeat_ids: tuple[int, ...] = (0,)
    stride: int = 2


@dataclass(frozen=True)
class Recording:
    objects: bool = False
    contact_forces: bool = False
    profile_policy: bool = False
    full_plans: bool = False
    state_history: bool = False
    lift_height_m: float = 0.02
    contact_force_n: float = 0.1
    sustained_steps: int = 3


@dataclass(frozen=True)
class Training:
    checkpoint: str = "sft"
    state_ids: tuple[int, ...] = tuple(range(30, 50))
    updates: int = 15
    groups_per_update: int = 4
    rollouts_per_group: int = 8
    epochs: int = 2
    episodes_per_batch: int = 4
    chunks_per_microbatch: int = 8
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    clip_epsilon: float = 0.2
    grad_clip: float = 1.0
    kl_coefficient: float = 0.0
    entropy_coefficient: float = 0.0
    temperature: float = 1.0
    save_every: int = 1
    condition_names: tuple[str, ...] = ("nominal",)
    loss_normalization: str = "episode_mean"


@dataclass(frozen=True)
class Experiment:
    name: str
    project_root: str
    output_dir: str
    upstream_root: str
    libero_root: str
    cache_dir: str
    suite: str
    checkpoint_suite: str
    checkpoints: tuple[Checkpoint, ...]
    task_ids: tuple[int, ...]
    state_ids: tuple[int, ...]
    repeats: int = 4
    seed: int = 314159
    horizon: int = 600
    settle_steps: int = 10
    control_hz: int = 20
    image_size: int = 128
    conditions: tuple[Condition, ...] = (Condition("nominal"),)
    interventions: tuple[Intervention, ...] = (Intervention(),)
    sampling: Sampling = field(default_factory=Sampling)
    video: Video = field(default_factory=Video)
    training: Training = field(default_factory=Training)
    candidate_file: str | None = None
    branch_distance_m: float = 0.01
    branch_window_steps: int = 12
    bootstrap_samples: int = 2000
    torch_threads: int = 2
    warmup_chunks: int = 2
    executed_actions_per_chunk: int = 8
    recording: Recording = field(default_factory=Recording)
    monitor_interval_seconds: float = 2.0

    def serializable(self) -> dict:
        # A JSON-compatible representation is also used to compare resume settings.
        import json
        return json.loads(json.dumps(asdict(self)))

    def checkpoint(self, name: str) -> Checkpoint:
        return next(item for item in self.checkpoints if item.name == name)


def _merge(base: dict, update: dict) -> dict:
    output = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = _merge(output[key], value)
        else:
            output[key] = value
    return output


def _read_yaml(path: Path, parents: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in parents:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    # Interpret a relative root where it is DECLARED, not in the leaf YAML.
    if "project_root" in value:
        value["project_root"] = str((path.parent / Path(value["project_root"]).expanduser()).resolve())
    parent = value.pop("extends", None)
    if parent is not None:
        value = _merge(_read_yaml(path.parent / parent, (*parents, path)), value)
    return value


def load_config(path: str | Path) -> Experiment:
    path = Path(path).expanduser().resolve()
    raw = _read_yaml(path)
    root = (path.parent / raw.get("project_root", "..")).resolve()
    raw["project_root"] = str(root)
    for key in ("output_dir", "upstream_root", "libero_root", "cache_dir", "candidate_file"):
        if raw.get(key) is not None:
            raw[key] = str((root / Path(raw[key]).expanduser()).resolve())
    raw["checkpoints"] = tuple(Checkpoint(item["name"], str((root / Path(item["path"]).expanduser()).resolve()))
                               for item in raw["checkpoints"])
    return experiment_from_dict(raw)


def experiment_from_dict(snapshot: dict) -> Experiment:
    """Rebuild a saved protocol without reopening YAML or touching resource paths."""
    raw = copy.deepcopy(snapshot)
    raw["checkpoints"] = tuple(item if isinstance(item, Checkpoint) else Checkpoint(**item)
                               for item in raw["checkpoints"])
    raw["conditions"] = tuple(Condition(**item) for item in raw.get("conditions", [{"name": "nominal"}]))
    raw["interventions"] = tuple(Intervention(**item) for item in raw.get("interventions", [{"name": "free"}]))
    raw["sampling"] = Sampling(**raw.get("sampling", {}))
    raw["recording"] = Recording(**raw.get("recording", {}))
    video = raw.get("video", {})
    for key in ("state_ids", "repeat_ids"):
        if key in video:
            video[key] = tuple(video[key])
    raw["video"] = Video(**video)
    training = raw.get("training", {})
    for key in ("state_ids", "condition_names"):
        if key in training:
            training[key] = tuple(training[key])
    raw["training"] = Training(**training)
    raw["task_ids"] = tuple(raw["task_ids"])
    raw["state_ids"] = tuple(raw["state_ids"])
    result = Experiment(**raw)
    validate(result)
    return result


def validate(cfg: Experiment) -> None:
    for label, values in (("task_ids", cfg.task_ids), ("state_ids", cfg.state_ids),
                          ("training.state_ids", cfg.training.state_ids)):
        if not values or len(set(values)) != len(values) or any(type(x) is not int or x < 0 for x in values):
            raise ValueError(f"{label} must contain distinct nonnegative integer indices")
    for label, values in (("checkpoints", cfg.checkpoints), ("conditions", cfg.conditions),
                          ("interventions", cfg.interventions)):
        names = [item.name for item in values]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{label} must have distinct names")
        if any(re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in names):
            raise ValueError(f"{label} names may contain letters, digits, underscore and hyphen")
    if cfg.suite not in {"libero_spatial", "libero_goal", "libero_object", "libero_10", "libero_90"}:
        raise ValueError(f"Unsupported suite: {cfg.suite}")
    if cfg.checkpoint_suite != cfg.suite:
        raise ValueError("The checkpoint suite and environment suite must match")
    if cfg.image_size != 128 or cfg.control_hz != 20:
        raise ValueError("Released QueST configuration uses 128-pixel observations and 20 Hz control")
    if not math.isfinite(cfg.sampling.temperature) or cfg.sampling.temperature <= 0 or type(cfg.sampling.top_k) is not int or cfg.sampling.top_k < 0:
        raise ValueError("Sampling requires finite temperature > 0 and top_k >= 0")
    for item in cfg.conditions:
        if not math.isfinite(item.friction_scale) or item.friction_scale <= 0:
            raise ValueError("Friction scale must be finite and positive")
        if item.delay_scope not in {"all", "arm", "gripper"}:
            raise ValueError("delay_scope must be all, arm or gripper")
        if type(item.delay_steps) is not int or item.delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
    for item in cfg.interventions:
        if item.mode not in {"none", "first_argmax", "first_candidate", "position_argmax", "peer_entry"} or type(item.candidate_rank) is not int or item.candidate_rank < 0:
            raise ValueError(f"Invalid intervention: {item}")
        if type(item.position) is not int or not 0 <= item.position < 8:
            raise ValueError("Intervention position must be between 0 and 7")
        if item.mode != "position_argmax" and item.position != 0:
            raise ValueError("Only position_argmax accepts a nonzero position")
        if item.mode == "peer_entry" and (len(cfg.checkpoints) != 2 or cfg.sampling.top_k != 0):
            raise ValueError("peer_entry requires two checkpoints and full-distribution sampling")
        if item.mode == "first_candidate" and cfg.candidate_file is None:
            raise ValueError("first_candidate requires candidate_file")
    for label in ("horizon", "repeats", "torch_threads", "branch_window_steps", "bootstrap_samples"):
        if type(getattr(cfg, label)) is not int or getattr(cfg, label) < 1:
            raise ValueError(f"{label} must be a positive integer")
    for label, value, minimum in (("settle_steps", cfg.settle_steps, 0),
                                  ("video.stride", cfg.video.stride, 1),
                                  ("warmup_chunks", cfg.warmup_chunks, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}")
    for label, values in (("video.state_ids", cfg.video.state_ids), ("video.repeat_ids", cfg.video.repeat_ids)):
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError(f"{label} must contain nonnegative integers")
    if not math.isfinite(cfg.branch_distance_m) or cfg.branch_distance_m <= 0:
        raise ValueError("branch_distance_m must be positive")
    t = cfg.training
    if set(t.state_ids) & set(cfg.state_ids):
        raise ValueError("Local-training initial states and evaluation initial states must be disjoint")
    if type(t.rollouts_per_group) is not int or t.rollouts_per_group < 2:
        raise ValueError("Leave-one-out advantages require at least two rollouts per group")
    for label in ("updates", "groups_per_update", "epochs", "episodes_per_batch", "chunks_per_microbatch", "save_every"):
        if type(getattr(t, label)) is not int or getattr(t, label) < 1:
            raise ValueError(f"training.{label} must be a positive integer")
    for label in ("learning_rate", "grad_clip", "temperature"):
        if not math.isfinite(getattr(t, label)) or getattr(t, label) <= 0:
            raise ValueError(f"training.{label} must be positive and finite")
    if not 0 < t.clip_epsilon < 1:
        raise ValueError("training.clip_epsilon must be in (0, 1)")
    if any(not math.isfinite(value) or value < 0 for value in (t.weight_decay, t.kl_coefficient, t.entropy_coefficient)):
        raise ValueError("Training regularization coefficients must be nonnegative")

    if type(cfg.seed) is not int or cfg.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(cfg.executed_actions_per_chunk) is not int or not 1 <= cfg.executed_actions_per_chunk <= 32:
        raise ValueError("executed_actions_per_chunk must be in [1, 32]")
    if not math.isfinite(cfg.monitor_interval_seconds) or cfg.monitor_interval_seconds <= 0:
        raise ValueError("monitor_interval_seconds must be finite and positive")
    if not t.condition_names or len(set(t.condition_names)) != len(t.condition_names):
        raise ValueError("training.condition_names must be nonempty and distinct")
    if t.loss_normalization not in {"episode_mean", "fixed_budget"}:
        raise ValueError("loss_normalization must be episode_mean or fixed_budget")
    r = cfg.recording
    if r.contact_forces and not r.objects:
        raise ValueError("Contact force recording requires object recording")
    if any(type(x) is not bool for x in (r.objects, r.contact_forces, r.profile_policy, r.full_plans, r.state_history)):
        raise ValueError("Recording switches must be booleans")
    if any(not math.isfinite(x) or x <= 0 for x in (r.lift_height_m, r.contact_force_n)):
        raise ValueError("Event thresholds must be finite and positive")
    if type(r.sustained_steps) is not int or r.sustained_steps < 1:
        raise ValueError("sustained_steps must be a positive integer")
