"""Five-point observations, aligned logits, native teacher tokens and real suffixes."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ..config import Sampling
from ..io import atomic_json, atomic_npz
from ..plan import seed_for
from ..policies.sampling import sample_skills
from .pairs import render_appearance_nuisance
from .revision_io import (read_source_metadata, qualify_source_episode,
                          build_execution_features, save_case_artifact)
from .revision_sources import case_identity
from .revision_physics import InapplicableSource, restore_point, point_arrays
from .revision_rollout import Segment, run_segment
from .revision_objectives import raw_logits
from .revision_anchors import nominal_anchors


def _tokens(policy, context, seed):
    generator = torch.Generator(device=policy.device).manual_seed(seed)
    return sample_skills(policy.prior, context[None], policy.start_token,
                         policy.length, 1., 0, generator).tokens[0]


def _contexts(base, teacher, point, task):
    for policy in (base, teacher):
        policy.set_execution_context(point.history, point.queue.snapshot())
    return base.context(point.observation, task)[0], teacher.context(point.observation, task)[0]


def _score(policy, context, tokens):
    return raw_logits(policy.prior, context[None].expand(len(tokens), -1, -1),
                      tokens, policy.start_token)


def _case_metadata(cfg, suite, split, source_path, case_id, record):
    source = read_source_metadata(source_path, cfg.cut_step)
    return {"cache_schema": 2, "case_id": case_id, "suite": suite.name, "task_id": suite.task_id,
            "task_name": suite.task_name, "state_id": source.state_id,
            "initial_state_id": source.state_id, "source_path": source.source_path,
            "source_episode": Path(source_path).stem, "source_policy": source.source_policy,
            "source_policy_seed": source.source_policy_seed, "environment_seed": source.environment_seed,
            "context_checkpoint": source.context_checkpoint, "split": split,
            "cut_step": cfg.cut_step, "delay_steps": cfg.delay_steps, "pause_steps": cfg.pause_steps,
            "object": suite.movable_object, "axis": list(cfg.displacement_axis),
            "offset_delta": cfg.offset_delta, "points": list(cfg.points),
            "source_condition": record["condition"], "teacher_checkpoint": suite.checkpoints[cfg.teacher_choice],
            "base_checkpoint": suite.checkpoints["ript"], "collection_seed": cfg.seed,
            "horizon": cfg.horizon, "teacher_suffix_repeats": cfg.teacher_suffix_repeats,
            "appearance_factor": cfg.appearance_factor}


def _suffixes(env, base, teacher, cfg, suite, trace, record, case_id, raw_root):
    records = []
    for coordinate in (-1, 0, 1):
        for repeat in range(cfg.teacher_suffix_repeats):
            point = restore_point(env, trace, record, cfg, suite, coordinate)
            sampling_seed = seed_for(cfg.seed, suite.task_id, record["state_id"], repeat, 710)
            teacher.reset(sampling_seed, Sampling(temperature=1., top_k=0))
            options = Segment(suite.task_id, cfg.cut_step + cfg.pause_steps, cfg.horizon,
                              first_success_before=point.first_success)
            summary, arrays, _, _ = run_segment(env, teacher, point.observation, point.queue,
                options, history=point.history, context_policy=base)
            name = f"{case_id}_p{coordinate:+d}_r{repeat}"
            summary.update(case_id=case_id, coordinate=coordinate, repeat=repeat,
                           intervention_success=bool(point.snapshots["immediate"]["success"]),
                           continuation_seed=sampling_seed, policy=cfg.teacher_choice)
            arrays.update(point_arrays(point))
            atomic_npz(raw_root / (name + ".npz"), **arrays)
            atomic_json(raw_root / (name + ".json"), summary)
            records.append(summary)
    return records


@torch.no_grad()
def collect_case(env, base, teacher, cfg, suite, split, source_path, trajectory_path):
    case_id = case_identity(cfg, suite, split, source_path)
    root = Path(cfg.output_root)
    case_dir = root / f"cache_{split}" / "cases"
    raw_root = root / "pairs" / split / case_id
    ok, reason, record, trace = qualify_source_episode(source_path, trajectory_path, cfg.cut_step)
    metadata = _case_metadata(cfg, suite, split, source_path, case_id, record)
    path = case_dir / (case_id + ".json")
    if path.exists():
        import json
        old = json.loads(path.read_text())
        if old["case"] != metadata or not path.with_suffix(".npz").is_file():
            raise ValueError(f"Existing case differs from the requested data: {path}")
        return old
    if not ok:
        skipped = {"case": metadata, "status": "not_applicable", "reason": reason}
        atomic_json(root / f"cache_{split}" / "not_applicable" / (case_id + ".json"), skipped)
        return skipped
    if record["context_checkpoint"] != "ript":
        raise ValueError("Source anchors must be explicitly encoded by the declared base policy")
    raw_root.mkdir(parents=True, exist_ok=True)
    try:
        points = {}
        # Center comes first so all endpoints can use the exact same prefixes.
        center = restore_point(env, trace, record, cfg, suite, 0)
        cb, ct = _contexts(base, teacher, center, suite.task_id)
        b_seed = seed_for(cfg.seed, suite.task_id, record["state_id"], 200)
        t_seed = seed_for(cfg.seed, suite.task_id, record["state_id"], 300)
        common = torch.stack((_tokens(base, cb, b_seed), _tokens(teacher, ct, t_seed)))
        appearance = render_appearance_nuisance(env, cfg.appearance_factor)
        app_context = base.context(appearance, suite.task_id)[0]
        app_teacher_context = teacher.context(appearance, suite.task_id)[0]
        teacher_app_logits = _score(teacher, app_teacher_context, common)
        atomic_npz(raw_root / "appearance.npz", **{k: v for k, v in appearance.items()})
        for coordinate in (0, -2, -1, 1, 2):
            point = center if coordinate == 0 else restore_point(env, trace, record, cfg, suite, coordinate)
            ctx_b, ctx_t = _contexts(base, teacher, point, suite.task_id)
            native = common[1] if coordinate == 0 else _tokens(teacher, ctx_t,
                seed_for(cfg.seed, suite.task_id, record["state_id"], coordinate + 10, 300))
            features, feature_metadata = build_execution_features(point.history, point.queue.snapshot(), len(point.history))
            points[coordinate] = {"base_contexts": ctx_b, "teacher_contexts": ctx_t,
                "base_logits": _score(base, ctx_b, common), "teacher_logits": _score(teacher, ctx_t, common),
                "native_teacher_tokens": native, "execution_features": features,
                "feature_metadata": feature_metadata, "replay_seconds": point.replay_seconds}
            atomic_npz(raw_root / f"point_{coordinate:+d}.npz", **point_arrays(point))
        suffixes = _suffixes(env, base, teacher, cfg, suite, trace, record, case_id, raw_root)
    except InapplicableSource as error:
        skipped = {"case": metadata, "status": "not_applicable", "reason": str(error)}
        atomic_json(root / f"cache_{split}" / "not_applicable" / (case_id + ".json"), skipped)
        return skipped
    arrays = {}
    for key in ("base_contexts", "teacher_contexts", "base_logits", "teacher_logits", "native_teacher_tokens"):
        arrays[key] = torch.stack([points[k][key] for k in cfg.points]).cpu().numpy()
    ordinary_contexts, ordinary_tokens, ordinary_features, anchor_sources = nominal_anchors(
        suite, split, record["state_id"])
    center_contexts = arrays["base_contexts"][2]
    arrays.update(common_tokens=common.cpu().numpy(), center_contexts=center_contexts,
        appearance_contexts=app_context.cpu().numpy(),
        teacher_appearance_logits=teacher_app_logits.cpu().numpy(),
        execution_features=np.stack([points[k]["execution_features"] for k in cfg.points]),
        anchor_contexts=np.concatenate((ordinary_contexts,
                                        np.repeat(center_contexts[None], len(common), axis=0))),
        anchor_features=np.concatenate((ordinary_features,
            np.repeat(points[0]["execution_features"][None], len(common), axis=0))),
        anchor_tokens=np.concatenate((ordinary_tokens, common.cpu().numpy())))
    replays = len(cfg.points) + len(suffixes)
    output = {"case": metadata, "status": "collected", "anchor_count": len(arrays["anchor_tokens"]),
              "logit_representation": "raw_logits_float32", "suffixes": suffixes,
              "ordinary_anchor_sources": anchor_sources,
              "anchor_interpretation": "nominal native RIPT time-spanning observations plus paired centers; time position is not a contact phase label",
              "execution_features": [points[k]["feature_metadata"] for k in cfg.points],
              "costs": {"teacher_native_chunk_queries": 5,
                "teacher_prefix_score_forward_calls": 5, "teacher_prefix_paths_scored": 10, "teacher_appearance_forward_calls": 1,
                "teacher_suffix_chunk_queries": sum(x["policy_calls"] for x in suffixes),
                "teacher_physical_steps": sum(x["executed_segment_steps"] for x in suffixes),
                "reset_settle_steps": replays * env.cfg.settle_steps,
                "replay_steps": replays * cfg.cut_step, "intervention_settle_steps": replays * cfg.pause_steps}}
    save_case_artifact(case_dir, case_id, arrays, output)
    return output
