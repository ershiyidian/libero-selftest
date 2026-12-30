"""Normal-start evaluation: separate geometry signs, delay and matched pauses."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from ..config import Condition, Sampling
from ..envs.perturbations import ActionDelay
from ..plan import seed_for
from .pairs import apply_displacement, find_free_joint_adr, refresh_obs_without_reset
from .revision_config import EVAL_CONDITIONS
from .revision_rollout import Segment, run_segment, snapshot


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    suite: str
    task_id: int
    initial_state_id: int
    repeat: int
    condition: str
    policy_name: str
    checkpoint_path: str
    seed: int
    policy_seed: int
    movable_object: str
    displacement_m: float
    direction: int
    delay_steps: int
    pause_steps: int
    horizon: int
    cut_step: int
    light_factor: float


def resolve_policy_checkpoint(suite, name, root):
    if name in suite.checkpoints:
        return suite.checkpoints[name]
    return str(Path(root) / "fits" / f"{suite.name}_{name}" / "final.pth")


def build_eval_cases(cfg, suite, policies=None, conditions=None):
    cases = []
    for condition in conditions or cfg.eval_conditions:
        if condition not in EVAL_CONDITIONS:
            raise ValueError(f"Unknown evaluation condition: {condition}")
        direction = {"x_minus": -1, "x_plus": 1, "native_x_minus": -1, "native_x_plus": 1}.get(condition, 0)
        for state in cfg.eval_states:
            for repeat in range(cfg.repeats):
                for policy in policies or cfg.eval_policies:
                    name = f"{suite.name}_t{suite.task_id}_{condition}_s{state:02d}_r{repeat}_{policy}"
                    cases.append(EvalCase(case_id=name, suite=suite.name, task_id=suite.task_id,
                        initial_state_id=state, repeat=repeat, condition=condition, policy_name=policy,
                        checkpoint_path=resolve_policy_checkpoint(suite, policy, cfg.output_root),
                        seed=seed_for(cfg.seed, suite.task_id, state, 600),
                        policy_seed=seed_for(cfg.seed, suite.task_id, state, repeat, 700),
                        movable_object=suite.movable_object, displacement_m=cfg.eval_displacement,
                        direction=direction, delay_steps=0 if condition in ("native", "native_x_minus", "native_x_plus") else cfg.delay_steps,
                        pause_steps=5 if condition == "legacy_pause_100ms" else 0,
                        horizon=cfg.horizon, cut_step=cfg.cut_step,
                        light_factor=cfg.appearance_factor if condition == "appearance_nuisance" else 1.))
    return cases


def run_single_eval_episode(env, policy, case):
    condition = Condition(case.condition, delay_steps=case.delay_steps)
    obs, _ = env.reset(case.initial_state_id, case.seed, condition)
    queue = ActionDelay(case.delay_steps)
    policy.reset(case.policy_seed, Sampling(temperature=1., top_k=0))
    before = snapshot(env, obs, queue)
    sim = env.env.sim
    try:
        sim.model.light_diffuse[:] = env.nominal_light_diffuse * case.light_factor
        if case.direction:
            address = find_free_joint_adr(sim.model, case.movable_object, env)
            apply_displacement(env, address, np.array([case.direction * case.displacement_m, 0., 0.]))
        if case.direction or case.light_factor != 1.:
            obs = refresh_obs_without_reset(env)
        immediate = snapshot(env, obs, queue)
        intervention_success = bool(env.env.check_success())
        segment = Segment(case.task_id, 0, case.horizon,
                          pause_at=case.cut_step if case.pause_steps else -1,
                          pause_steps=case.pause_steps,
                          first_success_before=0 if intervention_success else None)
        summary, arrays, _, _ = run_segment(env, policy, obs, queue, segment)
        summary["intervention_success"] = intervention_success
        summary["first_success_at_intervention"] = intervention_success
        arrays.update({"before_intervention_" + k: value for k, value in before.items()})
        arrays.update({"after_intervention_" + k: value for k, value in immediate.items()})
    finally:
        sim.model.light_diffuse[:] = env.nominal_light_diffuse
        refresh_obs_without_reset(env)
    summary.update(asdict(case))
    summary.update(policy_family=policy.feedback_metadata.get("family", case.policy_name),
                   training_seed=policy.feedback_metadata.get("options", {}).get("optimizer_seed", 0),
                   protocol="normal_start", observation_after_setup=True)
    return summary, arrays
