"""Receiver comparisons from one real source history, not each receiver's own roll-in."""
from pathlib import Path
from dataclasses import asdict
from ..config import Sampling
from ..io import atomic_json
from ..plan import seed_for
from .revision_io import qualify_source_episode
from .revision_models import model, environment
from .revision_physics import restore_point, point_arrays, InapplicableSource
from .revision_rollout import Segment, run_segment
from .revision_eval import resolve_policy_checkpoint
from .revision_runtime import completed_episode, publish_episode


def evaluate_fork(cfg, suite, job):
    output = Path(cfg.output_root) / "fork_evaluations" / job["split"]
    ok, reason, record, trace = qualify_source_episode(Path(job["source"]), Path(job["trajectory"]), cfg.cut_step)
    if not ok:
        atomic_json(output / "not_applicable" / (job["identity"] + ".json"), {"source": job, "reason": reason})
        return
    env = environment(cfg, suite)
    try:
        # Define the eligible population from the shared source before any receiver acts.
        restore_point(env, trace, record, cfg, suite, 0)
        for name in job["policies"]:
            checkpoint = resolve_policy_checkpoint(suite, name, cfg.output_root)
            policy = model(cfg, suite, checkpoint)
            for coordinate in job["coordinates"]:
                for repeat in range(cfg.repeats):
                    _one_fork(env, policy, cfg, suite, job, record, trace, output,
                              name=name, checkpoint=checkpoint, coordinate=coordinate, repeat=repeat)
    except InapplicableSource as error:
        atomic_json(output / "not_applicable" / (job["identity"] + ".json"),
                    {"source": job, "reason": str(error)})
    finally:
        env.close()


def _one_fork(env, policy, cfg, suite, job, record, trace, output, *, name, checkpoint, coordinate, repeat):
    identity = f"{job['identity']}_p{coordinate:+d}_r{repeat}_{name}"
    seed = seed_for(cfg.seed, suite.task_id, record["state_id"], repeat, 751)
    spec = {"source": job["source"], "checkpoint": checkpoint, "coordinate": coordinate,
            "repeat": repeat, "seed": seed, "offset": cfg.offset_delta, "axis": list(cfg.displacement_axis),
            "pause_steps": cfg.pause_steps, "cut_step": cfg.cut_step, "horizon": cfg.horizon}
    if completed_episode(output, identity, spec):
        return
    point = restore_point(env, trace, record, cfg, suite, coordinate)
    policy.reset(seed, Sampling(temperature=1., top_k=0))
    options = Segment(suite.task_id, cfg.cut_step + cfg.pause_steps, cfg.horizon,
                      first_success_before=point.first_success)
    summary, arrays, _, _ = run_segment(env, policy, point.observation, point.queue,
                                       options, history=point.history)
    arrays.update(point_arrays(point))
    condition = {-1: "fork_minus", 0: "fork_center", 1: "fork_plus"}.get(coordinate, f"fork_p{coordinate:+d}")
    summary.update(case_id=identity, parent_id=job["identity"], suite=suite.name, task_id=suite.task_id,
        initial_state_id=record["state_id"], repeat=repeat, condition=condition, policy_name=name,
        policy_family=policy.feedback_metadata.get("family", name),
        training_seed=policy.feedback_metadata.get("options", {}).get("optimizer_seed", 0),
        intervention_success=bool(point.snapshots["immediate"]["success"]),
        protocol="shared_source_fork", checkpoint_path=checkpoint, continuation_seed=seed,
        replay_steps=cfg.cut_step, intervention_settle_steps=cfg.pause_steps,
        reset_settle_steps=env.cfg.settle_steps)
    publish_episode(output, identity, summary, arrays, spec)
