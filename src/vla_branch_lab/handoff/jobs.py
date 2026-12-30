"""Concrete GPU jobs using existing QueST, LIBERO and the recorded segment loop."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from ..config import Condition, Sampling
from ..envs.perturbations import ActionDelay
from ..io import atomic_json
from ..plan import seed_for
from ..feedback.revision_models import model
from ..feedback.revision_rollout import Segment, run_segment
from ..feedback.revision_eval import EvalCase, run_single_eval_episode
from ..feedback.revision_runtime import publish_episode, completed_episode
from .spec import ParentSource, completion_phase
from .runtime import InapplicableSource, read_source, restore_parent, replay_actions
from .collect import collect_handoff_case
from .io import write_case, read_case, read_view


def checkpoint(cfg, suite, name):
    if Path(name).suffix == ".pth":
        return str(Path(name))
    if name in suite.checkpoints:
        return suite.checkpoints[name]
    return str(Path(cfg.output_root) / "fits" / f"{suite.name}_{name}" / "final.pth")


class PolicyPool:
    def __init__(self, revision, cfg, suite):
        self.revision, self.cfg, self.suite, self.models = revision, cfg, suite, {}

    def get(self, name):
        if name not in self.models:
            self.models[name] = model(self.revision, self.suite, checkpoint(self.cfg, self.suite, name))
        return self.models[name]


def source_job(cfg, suite, env, policies, job):
    root = Path(cfg.output_root) / "sources" / job["split"]
    specification = {"job": job, "config": json.loads(json.dumps(asdict(cfg)))}
    if completed_episode(root, job["identity"], specification):
        return
    policy = policies.get(cfg.student_policy)
    seed = seed_for(cfg.seed, suite.task_id, job["state"], 601)
    policy_seed = seed_for(cfg.seed, suite.task_id, job["state"], job["repeat"], 701)
    obs, _ = env.reset(job["state"], seed, Condition("source", delay_steps=cfg.delay_steps))
    policy.reset(policy_seed, Sampling(temperature=1., top_k=0))
    summary, arrays, _, _ = run_segment(env, policy, obs, ActionDelay(cfg.delay_steps),
        Segment(suite.task_id, 0, cfg.horizon, tail_steps=0))
    summary.update(case_id=job["identity"], suite=suite.name, task_id=suite.task_id,
        initial_state_id=job["state"], repeat=job["repeat"], condition="source",
        delay_steps=cfg.delay_steps, seed=seed, policy_seed=policy_seed,
        policy_name=cfg.student_policy, policy_family=cfg.student_policy, training_seed=0,
        checkpoint_path=str(Path(checkpoint(cfg, suite, cfg.student_policy)).resolve()),
        protocol="normal_start", split=job["split"])
    publish_episode(root, job["identity"], summary, arrays, specification)


def collection_job(cfg, suite, env, policies, job):
    parent = ParentSource(**job["parent"])
    root = Path(cfg.output_root) / "collection" / parent.split
    path = root / "cases" / (parent.source_id + ".json")
    not_app = root / "not_applicable" / path.name
    expected = json.loads(json.dumps(asdict(cfg)))
    if path.exists():
        old = json.loads(path.read_text())
        if old["parent"] != asdict(parent) or old["config"] != expected:
            raise ValueError("Existing collection belongs to different source/settings")
        read_case(path)
        return
    try:
        record = collect_handoff_case(env, policies.get(cfg.student_policy),
            policies.get(cfg.teacher_policy), parent=parent, cfg=cfg)
    except InapplicableSource as exc:
        atomic_json(not_app, {"parent": asdict(parent), "reason": str(exc), "config": expected})
        return
    write_case(path.parent, record, cfg)


def train_job(cfg, revision, suite, job):
    from .train import train_handoff_model, HandoffTrainOptions
    root = Path(cfg.output_root)
    training, train_meta = read_view(root / "views" / "train" / suite.name / job["branch"])
    validation, val_meta = read_view(root / "views" / "validation" / suite.name / job["branch"])
    if set(train_meta["initial_states"]) & set(val_meta["initial_states"]):
        raise ValueError("Training and validation physical initial states overlap")
    if cfg.require_matched_quota and not (training.is_quota_matched and validation.is_quota_matched):
        raise ValueError("This configuration requires matched label quotas; inspect collection shortfalls")
    policy = model(revision, suite, checkpoint(cfg, suite, cfg.student_policy))
    options = HandoffTrainOptions(updates=job["updates"], batch_size=job["batch_size"],
        learning_rate=job["learning_rate"], lambda_anchor=job["lambda_anchor"],
        seed=job["seed"], name=job["name"])
    train_handoff_model(policy, training, root / "fits" / f"{suite.name}_{job['name']}",
        options=options, validation=validation,
        provenance={"training": train_meta, "validation": val_meta})


def normal_job(cfg, env, policies, job):
    case = EvalCase(**job["case"])
    directory = Path(cfg.output_root) / "evaluations"
    if completed_episode(directory, case.case_id, job["case"]):
        return
    summary, arrays = run_single_eval_episode(env, policies.get(case.policy_name), case)
    publish_episode(directory, case.case_id, summary, arrays, job["case"])


def recipient_job(cfg, suite, env, policies, job):
    record = read_case(job["record"])
    parent = record.parent
    output = Path(cfg.output_root) / "recipients" / parent.split
    specification = {"job": job, "parent": asdict(parent), "horizon": cfg.horizon}
    if completed_episode(output, job["identity"], specification):
        return
    _, trace = read_source(parent)
    obs, queue = restore_parent(env, parent, trace)
    history = trace["applied_actions"][:parent.cut_step]
    start, first = parent.cut_step, None
    if job["mode"] == "handoff":
        obs = replay_actions(env, obs, queue, record.shared_raw)
        history = np.concatenate((history, record.shared_raw["applied_actions"]))
        start, first = record.handoff_step, record.shared_first_success
    receiver = policies.get(job["policy"])
    policy_seed = seed_for(cfg.seed, parent.task_id, parent.state_id, parent.repeat, parent.cut_step, 902)
    receiver.reset(policy_seed, Sampling(temperature=1., top_k=0))
    summary, arrays, _, _ = run_segment(env, receiver, obs, queue,
        Segment(parent.task_id, start, cfg.horizon, tail_steps=0, first_success_before=first),
        history=history)
    phase = completion_phase(summary["first_success_step"], start, parent.delay_steps,
                             correction_start=parent.cut_step if job["mode"] == "handoff" else None)
    if job["mode"] == "direct" and summary["success"]:
        phase = ("direct_source_pending_completed" if summary["first_success_step"] <= start + parent.delay_steps
                 else "direct_receiver_completed")
    metadata = receiver.feedback_metadata
    summary.update(case_id=job["identity"], parent_id=parent.source_id,
        suite=parent.suite, task_id=parent.task_id, initial_state_id=parent.state_id,
        repeat=parent.repeat, condition=job["mode"], policy_name=job["policy"],
        policy_family=metadata.get("family", job["policy"]),
        training_seed=metadata.get("options", {}).get("optimizer_seed", 0),
        protocol="shared_source_fork", completion_phase=phase, handoff_step=start,
        first_receiver_applied_boundary=start + parent.delay_steps + 1,
        delay_steps=parent.delay_steps, policy_seed=policy_seed,
        teacher_correction_steps=len(record.shared_raw["applied_actions"]) if job["mode"] == "handoff" else 0,
        replay_steps=start, intervention_success=False)
    publish_episode(output, job["identity"], summary, arrays, specification)


def mix_job(cfg, revision, suite, job):
    from ..feedback.revision_interpolation import fixed_alpha_interpolation
    left_path, right_path = [checkpoint(cfg, suite, job[key]) for key in ("left", "right")]
    left, right = model(revision, suite, left_path), model(revision, suite, right_path)
    output = Path(cfg.output_root) / "fits" / f"{suite.name}_{job['name']}"
    return fixed_alpha_interpolation(left, right, output, alpha=job["alpha"], name=job["name"],
                                     provenance={"left": left_path, "right": right_path})


def execute_job(cfg, revision, suite, env, policies, job):
    kind = job["kind"]
    if kind == "sources":
        source_job(cfg, suite, env, policies, job)
    elif kind == "collect":
        collection_job(cfg, suite, env, policies, job)
    elif kind == "train":
        train_job(cfg, revision, suite, job)
    elif kind == "evaluate":
        normal_job(cfg, env, policies, job)
    elif kind == "recipients":
        recipient_job(cfg, suite, env, policies, job)
    elif kind == "mix-prior":
        mix_job(cfg, revision, suite, job)
    elif kind == "query-check":
        from .runtime import verify_execution_invariance
        parent = ParentSource(**job["parent"])
        result = verify_execution_invariance(env, policies.get(cfg.student_policy),
                    policies.get(cfg.teacher_policy), parent, cfg)
        atomic_json(Path(cfg.output_root) / "verification" / (parent.source_id + "_query.json"), result)
    else:
        raise ValueError(f"Unknown handoff job kind {kind}")
