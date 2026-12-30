"""Descriptive counts generated only from the selected actual records."""
from pathlib import Path
from ..io import atomic_json, write_csv


def generate_machine_summary(frame, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    overall = frame.groupby("policy", as_index=False).agg(
        attempts=("success", "count"), successes=("success", "sum"))
    overall["rate"] = overall["successes"] / overall["attempts"]
    by_condition = frame.groupby(["condition", "policy"], as_index=False).agg(
        attempts=("success", "count"), successes=("success", "sum"))
    by_condition["rate"] = by_condition["successes"] / by_condition["attempts"]
    clusters = len(frame[["suite", "task_id", "state_id"]].drop_duplicates())
    result = {"total_episodes": len(frame), "state_clusters": clusters,
        "overall_by_policy": overall.to_dict("records"),
        "by_condition": by_condition.to_dict("records"),
        "interpretation": "Descriptive execution counts, not independent initial states or a mechanism claim."
            " Direct differences require the separately matched-panel analysis."}
    lines = ["# Descriptive Summary from Evaluation Records", "",
             f"Execution records: {len(frame)}; task-initial-state clusters: {clusters}.", "",
             "| Policy | Success/Runs | Success Rate |", "|---|---:|---:|"]
    for row in result["overall_by_policy"]:
        lines.append(f"| {row['policy']} | {row['successes']}/{row['attempts']} | {row['rate']:.2%} |")
    lines += ["", "| Condition | Policy | Success/Runs | Success Rate |", "|---|---|---:|---:|"]
    for row in result["by_condition"]:
        lines.append(f"| {row['condition']} | {row['policy']} | {row['successes']}/{row['attempts']} | {row['rate']:.2%} |")
    lines += ["", "This is a run-weighted descriptive summary of the selected panel and does not imply significance, equivalence, or mechanistic conclusions.",
              "See paired statistics for direct comparisons across protocols, tasks, initial states, and seeds; do not treat unmatched counts as effects."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    atomic_json(output / "summary.json", result)
    write_csv(output / "summary_overall.csv", result["overall_by_policy"])
    write_csv(output / "summary_by_condition.csv", result["by_condition"])
    return result


def recompute_r2_summary(raw_dir, output_dir):
    from .revision_statistics import read_evaluations
    return generate_machine_summary(read_evaluations(raw_dir, horizon=600), output_dir)
