"""Finite plans, explicit source manifests, matched data views and cost reports."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from ..io import atomic_json, write_csv
from .spec import ParentSource, ALL_BRANCHES


def states_for(cfg, split):
    return {"train": cfg.train_states, "validation": cfg.val_states, "test": cfg.eval_states}[split]


def source_jobs(cfg, revision, split):
    return [{"kind": "sources", "suite": suite.name, "split": split, "state": state,
             "repeat": repeat, "identity": f"{suite.name}_t{suite.task_id}_{split}_s{state:02d}_r{repeat}"}
            for suite in revision.suites for state in states_for(cfg, split) for repeat in range(cfg.repeats)]


def parent_manifest(cfg, revision, split, manifest=None):
    if manifest:
        rows = json.loads(Path(manifest).read_text())
        parents = [ParentSource(**row) for row in rows]
    else:
        parents = []
        for job in source_jobs(cfg, revision, split):
            root = Path(cfg.output_root) / "sources" / split
            path = root / "raw" / (job["identity"] + ".json")
            record = json.loads(path.read_text())
            parents.append(ParentSource(record["case_id"], record["suite"], record["task_id"],
                record["initial_state_id"], str(path.resolve()),
                str((root / "trajectories" / (job["identity"] + ".npz")).resolve()),
                record["seed"], record["policy_seed"], cfg.cut_step, split,
                record["repeat"], record["delay_steps"]))
    if not parents or len({p.source_id for p in parents}) != len(parents):
        raise ValueError("A source manifest must contain distinct actual parent IDs")
    suites = {s.name: s for s in revision.suites}
    for parent in parents:
        if parent.split != split or parent.state_id not in states_for(cfg, split):
            raise ValueError("Manifest source is outside the configured physical data split")
        if parent.suite not in suites or parent.task_id != suites[parent.suite].task_id:
            raise ValueError("Manifest task differs from the configured actual task")
        if Path(parent.source_id).name != parent.source_id or parent.cut_step % 8 or parent.cut_step < 1:
            raise ValueError("Use a simple source ID and a positive chunk-boundary cut")
        if not parent.trigger or not parent.provenance or not parent.phase:
            raise ValueError("Explicit observation trigger and provenance are required")
        if parent.cut_step + 8 * (cfg.correction_chunks + cfg.continuation_chunks) > cfg.horizon:
            raise ValueError("Manifest annotation window exceeds horizon")
        record = json.loads(Path(parent.episode_path).read_text())
        expected = suites[parent.suite].checkpoints[cfg.student_policy]
        if Path(record["checkpoint_path"]).resolve() != Path(expected).resolve():
            raise ValueError("Native source must use the configured student's actual checkpoint")
    return parents


def collection_report(cfg, split):
    from .io import read_case
    root = Path(cfg.output_root) / "collection" / split
    plan = json.loads((root / "plan.json").read_text())
    records, unavailable, rows = [], [], []
    for parent_data in plan:
        case_id = parent_data["source_id"]
        path = root / "cases" / (case_id + ".json")
        if not path.exists():
            unavailable.append(json.loads((root / "not_applicable" / path.name).read_text()))
            continue
        rec = read_case(path)
        records.append(rec)
        for branch, outcome in rec.branches.items():
            rows.append({"case_id": case_id, "suite": rec.parent.suite,
                "task_id": rec.parent.task_id, "state_id": rec.parent.state_id,
                "repeat": rec.parent.repeat, "branch": branch,
                "trigger": rec.parent.trigger, "phase": rec.parent.phase,
                "planned_extra_labels": outcome.planned_chunks,
                "actual_extra_labels": outcome.actual_chunks, "shortfall": outcome.quota_shortfall,
                "shared_labels": len(rec.shared_tokens),
                "shared_labels_planned": rec.shared_correction_chunks,
                "full_quota": outcome.is_quota_matched and len(rec.shared_tokens) == rec.shared_correction_chunks,
                "completed_within_collection_window": outcome.success,
                "completion_phase": outcome.completion_phase,
                "branch_environment_steps": outcome.control_steps,
                "teacher_control_calls": outcome.teacher_control_calls,
                "annotation_only_calls": outcome.annotation_only_calls,
                "teacher_calls_including_common_correction": rec.shared_actual_chunks + outcome.teacher_control_calls + outcome.annotation_only_calls})
    source_paths = {p["episode_path"] for p in plan}
    source_records = [json.loads(Path(p).read_text()) for p in source_paths]
    summary = {"planned_parent_attempts": len(plan), "collected": len(records),
        "source_episodes": len(source_records),
        "source_environment_steps": sum(r["executed_segment_steps"] for r in source_records),
        "source_student_calls": sum(r["policy_calls"] for r in source_records),
        "not_applicable": unavailable, "branch_rows": rows,
        "shared_correction_environment_steps": sum(len(r.shared_raw["applied_actions"]) for r in records),
        "replay_environment_steps": sum(r.replay_steps for r in records),
        "ordinary_regeneration_student_calls": sum(r.parent.cut_step // 8 for r in records),
        "interpretation": "Fixed attempt budget; shortfalls retained, no resampling or terminal padding. "
                          "Task/time matched is not a contact-phase label. Collection success is not final task success."}
    atomic_json(root / "coverage.json", summary)
    write_csv(root / "budget.csv", rows)
    return records, summary


def build_views(cfg, split, *, allow_shortfall=False):
    from .data import build_handoff_views
    from .io import write_view
    records, coverage = collection_report(cfg, split)
    if not records:
        raise ValueError("No applicable parents; collection coverage was saved, no training views created")
    # Every branch sees exactly the same original-policy anchors, including
    # failed sources. The saved source episodes are not success-filtered.
    for suite in cfg.suites:
        selected = [r for r in records if r.parent.suite == suite]
        if not selected:
            raise ValueError(f"No applicable source for {suite}")
        anchors, seen = [], set()
        for rec in selected:
            path = rec.parent.trajectory_path
            if path in seen:
                continue
            seen.add(path)
            with np.load(path, allow_pickle=False) as z:
                count = len(z["chunk_tokens"])
                locations = np.unique(np.linspace(0, count - 1, min(4, count), dtype=int))
                anchors.append({"context": z["chunk_contexts"][locations], "tokens": z["chunk_tokens"][locations]})
        views = build_handoff_views(selected, anchors, require_matched_quota=not allow_shortfall)
        for branch, view in views.items():
            write_view(Path(cfg.output_root) / "views" / split / suite / branch, view,
                case_ids=[r.case_id for r in selected],
                initial_states=sorted({r.parent.state_id for r in selected}), split=split)
    return {"collected": len(records), "strict_matched_quota": not allow_shortfall,
            "not_applicable": len(coverage["not_applicable"])}


def plan(cfg, revision):
    source_counts = {split: len(source_jobs(cfg, revision, split)) for split in ("train", "validation", "test")}
    parents = source_counts["train"] + source_counts["validation"]
    common = parents * cfg.correction_chunks
    extra = parents * cfg.continuation_chunks
    result = {"source_attempts": source_counts, "collection_parent_attempts": parents,
        "shared_correction_queries_upper_bound": common,
        "extra_labels_per_branch_upper_bound": extra,
        "training_labels_per_branch_upper_bound": source_counts["train"] * (cfg.correction_chunks + cfg.continuation_chunks),
        "teacher_calls_per_branch_upper_bound": common + extra,
        "teacher_calls_for_all_three_branches_upper_bound": common + 3 * extra,
        "collection_delay_steps": cfg.delay_steps, "correction_chunks": cfg.correction_chunks,
        "label_window_steps": cfg.continuation_chunks * 8,
        "normal_evaluation_per_policy_per_condition": source_counts["test"],
        "recipient_evaluation_per_policy_per_mode": source_counts["validation"],
        "interpretation": "Upper bounds, not achieved quotas or measured research outcomes."}
    atomic_json(Path(cfg.output_root) / "plan.json", result)
    return result


def result_report(cfg, kind, reference, draws=2000, split="validation", policies=None, conditions=None):
    from ..feedback.revision_statistics import report
    directory = Path(cfg.output_root) / ("evaluations" if kind == "normal" else "recipients/" + split)
    output = Path(cfg.output_root) / "reports" / (kind + ("_" + split if kind == "recipients" else "") + "_vs_" + reference)
    result = report(directory / "raw", output, horizon=cfg.horizon, reference=reference,
                    draws=draws, policies=policies, conditions=conditions)
    if kind == "recipients":
        rows = [json.loads(p.read_text()) for p in (directory / "raw").glob("*.json")]
        counts = {}
        for row in rows:
            if policies is not None and row["policy_family"] not in policies:
                continue
            if conditions is not None and row["condition"] not in conditions:
                continue
            key = (row["policy_name"], row["condition"], row["completion_phase"])
            counts[key] = counts.get(key, 0) + 1
        write_csv(output / "completion_attribution.csv", [
            {"policy": p, "condition": c, "phase": stage, "attempts": n}
            for (p, c, stage), n in sorted(counts.items())])
    return result
