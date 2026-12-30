"""Turn completed real episodes into tables, paired intervals and figures."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ..config import load_config
from ..io import atomic_json, read_json, write_csv
from ..plan import make_plan
from .statistics import clustered_interval, empirical_entropy, expected_distinct, js_divergence, paired_interval, pass_at_k


GROUPS = ["checkpoint", "condition", "intervention"]
METRICS = ("success", "first_raw_entropy", "first_behavior_entropy", "first_raw_top1",
           "steps", "wall_seconds", "policy_seconds", "latency_p50_seconds", "latency_p95_seconds",
           "peak_allocated_bytes", "object_contact", "motion_resolved", "action_clip_fraction")


def load_episodes(cfg, allow_partial=False):
    root = Path(cfg.output_dir)
    from ..records import normalized_settings
    if not (root / "experiment.json").exists() or normalized_settings(read_json(root / "experiment.json")) != cfg.serializable():
        raise ValueError("The output directory has no matching experiment.json")
    rows, missing, initial_checks, probabilities, latencies = [], [], [], {}, {}
    references = {}
    for job in make_plan(cfg):
        path = root / "episodes" / f"{job.episode_id}.json"
        if not path.exists():
            missing.append({"episode_id": job.episode_id, "checkpoint": job.checkpoint,
                            "condition": job.condition, "intervention": job.intervention,
                            "task_id": job.task_id, "state_id": job.state_id,
                            "repeat_id": job.repeat_id,
                            "error_record": (root / "errors" / f"{job.episode_id}.json").exists()})
            continue
        row = read_json(path)
        from dataclasses import asdict
        if any(row.get(key) != value for key, value in asdict(job).items()):
            raise ValueError(f"Record identity differs from its plan: {path}")
        if row.get("end_reason") not in {"success", "horizon"}:
            raise ValueError(f"Unexpected episode termination: {path}")
        row["object_contact"] = int(row["contact_branch"] != "no_object_contact")
        row["motion_resolved"] = int(row["motion_branch"] != "below_threshold")
        row["action_clip_fraction"] = row["action_clip_steps"] / row["steps"]
        trace_path = root / "trajectories" / f"{job.episode_id}.npz"
        with np.load(trace_path) as trace:
            initial = {name: trace[name].copy() for name in ("initial_state", "initial_agentview", "initial_wristview")}
            key = (job.task_id, job.state_id)
            reference = references.setdefault(key, initial)
            state_error = float(np.max(np.abs(initial["initial_state"] - reference["initial_state"])))
            pixel_error = max(int(np.max(np.abs(initial[name].astype(int) - reference[name].astype(int))))
                              for name in ("initial_agentview", "initial_wristview"))
            initial_checks.append({"episode_id": job.episode_id, "task_id": job.task_id,
                                   "state_id": job.state_id, "max_state_abs_difference": state_error,
                                   "max_camera_byte_difference": pixel_error})
            distribution_key = (job.checkpoint, job.condition, job.intervention, job.task_id, job.state_id)
            p = trace["first_raw_probs"].astype(float)
            q = trace["first_behavior_probs"].astype(float)
            probabilities.setdefault(distribution_key, []).append((p, q))
            group_key = (job.checkpoint, job.condition, job.intervention)
            latencies.setdefault(group_key, []).extend(trace["chunk_inference_seconds"].tolist())
            # Hypothetical independent draws at this exact initial observation.
            for k in (1, 4, 16, 64):
                row[f"expected_raw_tokens_{k}"] = expected_distinct(p, k)
                row[f"expected_behavior_tokens_{k}"] = expected_distinct(q, k)
        rows.append(row)
    report_dir = root / "analysis"
    report_dir.mkdir(exist_ok=True)
    write_csv(report_dir / "missing_episodes.csv", missing)
    write_csv(report_dir / "initial_observation_differences.csv", initial_checks)
    if not rows:
        raise ValueError("No completed episodes exist; error records are not task failures")
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} episodes are missing; finish/resume evaluation or explicitly use --allow-partial")
    maximum_state = max(row["max_state_abs_difference"] for row in initial_checks)
    maximum_pixel = max(row["max_camera_byte_difference"] for row in initial_checks)
    if maximum_state > 1e-6 or maximum_pixel > 2:
        raise ValueError("Matched conditions have different initial states or camera observations; inspect initial_observation_differences.csv")
    return pd.DataFrame(rows), missing, probabilities, latencies


def summarize(config_path: str, allow_partial: bool = False) -> None:
    cfg = load_config(config_path)
    root = Path(cfg.output_dir)
    output = root / "analysis"
    frame, missing, probabilities, latencies = load_episodes(cfg, allow_partial)
    # Flat human-readable table; high-volume physical metadata stays in episode JSON files.
    flat = frame.drop(columns=[name for name in ("friction", "contact_events", "first_contact_details",
                                                "initial_contact_friction") if name in frame.columns])
    flat.to_csv(output / "episodes.csv", index=False)
    summaries, state_rows, conditional_rows, hardware_rows = [], [], [], []
    extra_metrics = [f"expected_{kind}_tokens_{k}" for kind in ("raw", "behavior") for k in (1, 4, 16, 64)]
    for key, group in frame.groupby(GROUPS, sort=True):
        identity = dict(zip(GROUPS, key))
        for metric in (*METRICS, *extra_metrics):
            result = clustered_interval(group, metric, cfg.bootstrap_samples, cfg.seed)
            summaries.append({**identity, "metric": metric, **result})
        for (task, state), cluster in group.groupby(["task_id", "state_id"], sort=True):
            successes = int(cluster.success.sum())
            row = {**identity, "task_id": task, "state_id": state, "attempts": len(cluster),
                   "success_rate": successes / len(cluster),
                   "observed_first_tokens": int(cluster.first_token.nunique()),
                   "successful_first_tokens": int(cluster.loc[cluster.success, "first_token"].nunique()),
                   "empirical_first_token_entropy": empirical_entropy(cluster.first_token),
                   "observed_motion_labels": int(cluster.loc[cluster.motion_resolved == 1, "motion_branch"].nunique()),
                   "observed_contact_labels": int(cluster.loc[cluster.object_contact == 1, "contact_branch"].nunique()),
                   "empirical_contact_entropy_including_no_contact": empirical_entropy(cluster.contact_branch)}
            for k in (1, 2, 4):
                row[f"pass_at_{k}"] = pass_at_k(len(cluster), successes, k) if k <= len(cluster) else None
            state_rows.append(row)
            for token, subset in cluster.groupby("first_token"):
                conditional_rows.append({**identity, "task_id": task, "state_id": state,
                                         "token": int(token), "visits": len(subset),
                                         "successes": int(subset.success.sum()),
                                         "conditional_success": float(subset.success.mean()),
                                         "kind": "interventional" if subset.first_forced.any() else "observational"})
        durations = np.asarray(latencies[key])
        hardware_rows.append({**identity, "completed_episodes": len(group),
                              "successes": int(group.success.sum()), "policy_calls": len(durations),
                              "pooled_policy_latency_p50_s": float(np.quantile(durations, .5)),
                              "pooled_policy_latency_p95_s": float(np.quantile(durations, .95)),
                              "policy_seconds_sum": float(durations.sum()),
                              "episode_wall_seconds_sum": float(group.wall_seconds.sum()),
                              "reset_seconds_sum": float(group.reset_seconds.sum()),
                              "episode_worker_hours": float(group.wall_seconds.sum() / 3600),
                              "peak_allocated_bytes": int(group.peak_allocated_bytes.max()),
                              "peak_reserved_bytes": int(group.peak_reserved_bytes.max())})
    write_csv(output / "summary.csv", summaries)
    task_rows = []
    for labels, subset in frame.groupby([*GROUPS, "task_id"], sort=True):
        for metric in ("success", "first_raw_entropy", "steps"):
            task_rows.append({**dict(zip([*GROUPS, "task_id"], labels)), "metric": metric,
                              **clustered_interval(subset, metric, cfg.bootstrap_samples, cfg.seed)})
    write_csv(output / "task_summary.csv", task_rows)
    write_csv(output / "state_metrics.csv", state_rows)
    write_csv(output / "token_conditional_success.csv", conditional_rows)
    write_csv(output / "hardware.csv", hardware_rows)
    state_frame = pd.DataFrame(state_rows)
    state_summaries = []
    for key, group in state_frame.groupby(GROUPS, sort=True):
        for metric in ("observed_first_tokens", "successful_first_tokens", "empirical_first_token_entropy",
                       "observed_motion_labels", "observed_contact_labels", "pass_at_1", "pass_at_2", "pass_at_4"):
            available = group.dropna(subset=[metric])
            if not available.empty:
                state_summaries.append({**dict(zip(GROUPS, key)), "metric": metric,
                                        **clustered_interval(available, metric, cfg.bootstrap_samples, cfg.seed)})
    write_csv(output / "state_summary.csv", state_summaries)
    contrasts = []
    def contrast(left, right, label, metric, metadata):
        if left.empty or right.empty:
            return
        contrasts.append({"contrast": label, "metric": metric, **metadata,
                          **paired_interval(left, right, metric, cfg.bootstrap_samples, cfg.seed)})
    for first, second in combinations([cp.name for cp in cfg.checkpoints], 2):
        for condition in cfg.conditions:
            for intervention in cfg.interventions:
                common = (frame.condition == condition.name) & (frame.intervention == intervention.name)
                left, right = frame[common & (frame.checkpoint == first)], frame[common & (frame.checkpoint == second)]
                for metric in ("success", "first_raw_entropy", "first_raw_top1", "object_contact"):
                    contrast(left, right, f"{second}_minus_{first}", metric,
                             {"condition": condition.name, "intervention": intervention.name})
    nominal = next((c for c in cfg.conditions if c.friction_scale == 1 and c.delay_steps == 0), None)
    if nominal is not None:
        for checkpoint in cfg.checkpoints:
            for intervention in cfg.interventions:
                subset = frame[(frame.checkpoint == checkpoint.name) & (frame.intervention == intervention.name)]
                for condition in cfg.conditions:
                    if condition.name != nominal.name:
                        contrast(subset[subset.condition == nominal.name], subset[subset.condition == condition.name],
                                 f"{condition.name}_minus_{nominal.name}", "success",
                                 {"checkpoint": checkpoint.name, "intervention": intervention.name})
    for checkpoint in cfg.checkpoints:
        for condition in cfg.conditions:
            subset = frame[(frame.checkpoint == checkpoint.name) & (frame.condition == condition.name)]
            free = next((i for i in cfg.interventions if i.mode == "none"), None)
            if free is not None:
                for intervention in cfg.interventions:
                    if intervention.name != free.name:
                        contrast(subset[subset.intervention == free.name], subset[subset.intervention == intervention.name],
                                 f"{intervention.name}_minus_{free.name}", "success",
                                 {"checkpoint": checkpoint.name, "condition": condition.name})
    write_csv(output / "paired_contrasts.csv", contrasts)
    # Difference in robustness changes between checkpoints, with all four outcomes paired.
    did_rows = []
    if nominal is not None:
        for first, second in combinations([cp.name for cp in cfg.checkpoints], 2):
            for arm in cfg.interventions:
                for condition in cfg.conditions:
                    if condition.name == nominal.name:
                        continue
                    table = frame[(frame.intervention == arm.name) & frame.checkpoint.isin([first, second]) &
                                  frame.condition.isin([nominal.name, condition.name])].pivot(
                                      index=["task_id", "state_id", "repeat_id"],
                                      columns=["checkpoint", "condition"], values="success")
                    expected = [(cp, c) for cp in (first, second) for c in (nominal.name, condition.name)]
                    if not all(item in table.columns for item in expected):
                        continue
                    table = table.dropna(subset=expected).astype(float)
                    if table.empty:
                        continue
                    values = ((table[(second, condition.name)] - table[(second, nominal.name)]) -
                              (table[(first, condition.name)] - table[(first, nominal.name)]))
                    sample = values.rename("difference").reset_index()
                    did_rows.append({"early": first, "late": second, "condition": condition.name,
                                     "intervention": arm.name,
                                     **clustered_interval(sample, "difference", cfg.bootstrap_samples, cfg.seed)})
    write_csv(output / "robustness_difference_in_differences.csv", did_rows)
    js_rows = []
    pairing_path = root / "model_pairings.json"
    pairings = read_json(pairing_path) if pairing_path.exists() else []
    comparable = {(item["early"], item["late"]): item["equal"] for item in pairings}
    for first, second in combinations([cp.name for cp in cfg.checkpoints], 2):
        if not comparable.get((first, second), False):
            continue
        for key, first_values in probabilities.items():
            cp, condition, intervention, task, state = key
            other = (second, condition, intervention, task, state)
            if cp != first or other not in probabilities:
                continue
            p = np.mean([pair[0] for pair in first_values], axis=0)
            q = np.mean([pair[0] for pair in probabilities[other]], axis=0)
            js_rows.append({"early": first, "late": second, "condition": condition,
                            "intervention": intervention, "task_id": task, "state_id": state,
                            "first_raw_js_nats": js_divergence(p, q)})
    write_csv(output / "initial_token_js.csv", js_rows)
    counts = {"planned_episodes": len(make_plan(cfg)), "completed_episodes": len(frame),
              "missing_episodes": len(missing), "partial_analysis": bool(missing),
              "tasks_are_fixed_strata": True, "decoder_pairings": pairings, "interval_method": "initial-state stratified percentile bootstrap"}
    atomic_json(output / "analysis_status.json", counts)
    from .figures import create_figures
    create_figures(pd.DataFrame(summaries), pd.DataFrame(state_summaries), cfg, output)
    report = [f"# {cfg.name} Experiment Report", "", f"Completed {len(frame)} / {len(make_plan(cfg))} planned trajectories.",
              "", "## Interpretation Scope", "",
              "Success rates come from native LIBERO task predicates. Skill tokens and motion/contact labels are observable proxies and do not enumerate all valid strategies.",
              "Confidence intervals resample initial states within each task, keeping all four policy samples in the same initial-state cluster; tasks are fixed strata.",
              "This report does not automatically certify mode lock-in or causality, nor does it treat unobserved tokens as unreachable.",
              "", "## Main Results", "", "|Checkpoint|Condition|Intervention|Success Rate|95% CI|Raw Entry Entropy|", "|---|---|---|---:|---|---:|"]
    table = pd.DataFrame(summaries)
    for key, group in table.groupby(GROUPS, sort=True):
        sr = group[group.metric == "success"].iloc[0]
        h = group[group.metric == "first_raw_entropy"].iloc[0]
        report.append(f"|{key[0]}|{key[1]}|{key[2]}|{sr['mean']:.4f}|[{sr.ci_low:.4f}, {sr.ci_high:.4f}]|{h['mean']:.4f}|")
    report += ["", "## Output Files", "",
               "summary.csv contains initial-state cluster confidence intervals; state_metrics.csv stores per-state coverage proxies and pass@k.",
               "paired_contrasts.csv stores paired differences; robustness_difference_in_differences.csv stores robustness difference-in-differences.",
               "token_conditional_success.csv separates observation-conditioned success from externally clamped-token success.",
               "Worker hours in hardware.csv sum episode wall-clock durations, which are neither GPU busy time nor energy consumption and exclude model loading, warmup, serialization, and idle time.",
               "initial_observation_differences.csv provides direct numerical comparisons of matched initial conditions.",
               "", "## Limitations", "",
               "Training initial-state provenance for public checkpoints is not fully reconstructed here; local RL uses an independent indexed set.",
               "Empirical entropy and observed token counts over four samples per state reflect finite-sample noise and do not measure full solution-space coverage.",
               "Temperature, top-k, environment reset procedure, and input preprocessing must be reported alongside results." ]
    if missing:
        report += ["", "**Incomplete dataset analysis; missing episodes are not task failures. See missing_episodes.csv.**"]
    (output / "Report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(output / "Report.md")
