"""Fixed source attempts and explicit cache unions for static versus two-round data."""
from __future__ import annotations
from pathlib import Path
import json
import shutil
from ..config import Condition, Sampling
from ..envs.perturbations import ActionDelay
from ..io import atomic_json, atomic_npz
from ..plan import seed_for
from .revision_eval import resolve_policy_checkpoint
from .revision_models import model, environment
from .revision_rollout import Segment, run_segment
from .revision_io import write_manifest


def rollin_jobs(cfg, args):
    if args.histories_per_state < 1:
        raise ValueError("Source attempts per state must be positive")
    root = Path(args.source_output).resolve()
    if root == Path("outputs/feedback_transfer").resolve() or any(
            p.resolve() == root or p.resolve() in root.parents for p in [Path(f"outputs/v{i}") for i in range(1,11)]):
        raise ValueError("New roll-ins must use a new source directory")
    jobs = []
    for suite in cfg.suites:
        for state in args.states:
            for repeat in range(args.histories_per_state):
                identity = f"source_s{state:02d}_r{repeat:02d}"
                jobs.append({"kind": "rollin", "suite": suite.name, "identity": identity,
                    "state": state, "repeat": repeat, "policy": args.policy,
                    "checkpoint": resolve_policy_checkpoint(suite, args.policy, cfg.output_root),
                    "output": str(root / suite.name)})
    return jobs


def collect_rollin(cfg, suite, job):
    output, identity = Path(job["output"]), job["identity"]
    path = output / "episodes" / (identity + ".json")
    spec = {**job, "cut_step": cfg.cut_step, "delay_steps": cfg.delay_steps, "seed": cfg.seed}
    if path.exists():
        old = json.loads(path.read_text())
        if old["source_specification"] != spec or not (output / "trajectories" / (identity + ".npz")).is_file():
            raise ValueError(f"Existing roll-in differs or is incomplete: {path}")
        return old
    env = environment(cfg, suite)
    try:
        policy, base = model(cfg, suite, job["checkpoint"]), model(cfg, suite, suite.checkpoints["ript"])
        env_seed = seed_for(cfg.seed, suite.task_id, job["state"], 410)
        policy_seed = seed_for(cfg.seed, suite.task_id, job["state"], job["repeat"], 420)
        condition = Condition("delay_two" if cfg.delay_steps == 2 else "source_delay", delay_steps=cfg.delay_steps)
        obs, reset = env.reset(job["state"], env_seed, condition)
        queue = ActionDelay(cfg.delay_steps)
        policy.reset(policy_seed, Sampling(temperature=1., top_k=0))
        segment = Segment(suite.task_id, 0, cfg.cut_step, tail_steps=0)
        summary, arrays, _, _ = run_segment(env, policy, obs, queue, segment, context_policy=base)
        arrays.update(initial_agentview=arrays["initial_agentview_image"],
                      initial_wristview=arrays["initial_robot0_eye_in_hand_image"],
                      assigned_state=reset["assigned_state"], final_state=env.state())
        summary.update(suite=suite.name, task_id=suite.task_id, task_name=suite.task_name,
            state_id=job["state"], method=job["policy"], checkpoint=job["policy"],
            checkpoint_path=job["checkpoint"], context_checkpoint="ript", episode_id=identity,
            policy_seed=policy_seed, environment_seed=env_seed, condition=condition.name,
            delay_steps=cfg.delay_steps, delay_scope="all", friction_scale=1.,
            steps=summary["total_steps"], source_specification=spec,
            first_task_success_step=summary["first_success_step"],
            reset_settle_steps=env.cfg.settle_steps, acquisition="fixed source attempt; no future-failure selection")
        atomic_npz(output / "trajectories" / (identity + ".npz"), **arrays)
        atomic_json(path, summary)
        return summary
    finally:
        env.close()


def merge_caches(inputs, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Merged output is not empty: {output}")
    records, identities = [], set()
    for source in inputs:
        source = Path(source).resolve()
        paths = sorted((source / "cases").glob("*.json"))
        if not paths:
            raise ValueError(f"No completed paired cases: {source}")
        for path in paths:
            if path.stem in identities:
                raise ValueError(f"Repeated parent identity in union: {path.stem}")
            identities.add(path.stem)
            record = json.loads(path.read_text())
            if record["status"] != "collected":
                raise ValueError(f"Not a completed case: {path}")
            (output / "cases").mkdir(parents=True, exist_ok=True)
            for artifact in (path, path.with_suffix(".npz")):
                shutil.copyfile(artifact, output / "cases" / artifact.name)
            records.append(record)
    write_manifest(output, records)
    atomic_json(output / "union.json", {"inputs": [str(Path(p).resolve()) for p in inputs],
        "parents": len(records), "selection": "complete union; no success filtering or source-label rewriting"})
    return {"parent_histories": len(records), "output": str(output)}
