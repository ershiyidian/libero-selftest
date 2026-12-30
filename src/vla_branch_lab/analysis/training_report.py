"""Separate collection, reward signal, optimization, and held-out evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import read_json, write_csv
from ..plan import seed_for


def signal_statistics(row, settings):
    """Reconstruct group signal and the historical minibatch permutation.

    This measures which batches contain reward differences. It does not assert
    that every recorded optimizer step changed parameters without snapshots.
    """
    groups = row.get("groups", [])
    if not groups:
        raise ValueError("Training diagnostics require recorded rollout groups")
    advantages = np.asarray([a for group in groups for a in group["advantages"]], dtype=float)
    active = sum(len(set(group["rewards"])) > 1 for group in groups)
    zeros = 0
    if np.any(advantages):
        rng = np.random.default_rng(seed_for(row["training_seed"], 6, row["update"]))
        for _ in range(settings["epochs"]):
            order = rng.permutation(len(advantages))
            for begin in range(0, len(order), settings["episodes_per_batch"]):
                zeros += not np.any(advantages[order[begin:begin + settings["episodes_per_batch"]]])
    return {"active_groups": active, "total_groups": len(groups),
            "active_group_fraction": active / len(groups),
            "all_success_groups": sum(all(r == 1 for r in g["rewards"]) for g in groups),
            "all_failure_groups": sum(all(r == 0 for r in g["rewards"]) for g in groups),
            "nonzero_advantage_episodes": int(np.count_nonzero(advantages)),
            "zero_advantage_minibatches_in_active_round": int(zeros)}


def training_report(root: str, output: str | None = None) -> None:
    directory = Path(root).expanduser().resolve()
    rows = []
    totals = {}
    for path in sorted(directory.glob("seed_*/metrics/update_*.json")):
        row = read_json(path)
        metadata = read_json(path.parent.parent / "training_config.json")
        settings = metadata["experiment"]["training"]
        signals = signal_statistics(row, settings)
        seed = row["training_seed"]
        total = totals.setdefault(seed, {"optimizer_steps": 0, "active_rounds": 0})
        total["optimizer_steps"] += row["optimizer_steps"]
        total["active_rounds"] += int(row["optimizer_steps"] > 0)
        # Read-only correction of ambiguous legacy telemetry. Original files stay intact.
        recorded_version = metadata.get("algorithm", "")
        old = not recorded_version.endswith("_v2")
        item = {key: value for key, value in row.items() if key != "groups"}
        if not settings["kl_coefficient"]:
            item["reference_kl"] = None
        if not row["optimizer_steps"]:
            for key in ("entropy", "policy_loss", "clip_fraction", "grad_norm"):
                item[key] = None
        item.update(signals)
        item.update({"sampling_round": row["update"], "cumulative_optimizer_steps": total["optimizer_steps"],
                     "active_rounds": total["active_rounds"], "legacy_telemetry_interpreted": old,
                     "reference_kl_measured": bool(settings["kl_coefficient"] and row["optimizer_steps"]),
                     "optimization_entropy_measured": bool(row["optimizer_steps"]),
                     "algorithm": recorded_version, "source_record": str(path)})
        rows.append(item)
    if not rows:
        raise ValueError(f"No training update records under {directory}")
    destination = Path(output).expanduser().resolve() if output else directory / "analysis_v2"
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "training_updates.csv", rows)
    frame = pd.DataFrame(rows)
    summaries = []
    for seed, values in frame.groupby("training_seed", sort=True):
        summaries.append({"training_seed": seed, "sampling_rounds": len(values),
                          "active_rounds": int((values.optimizer_steps > 0).sum()),
                          **{key: int(values[key].sum()) for key in
                             ("optimizer_steps", "active_groups", "total_groups", "all_success_groups",
                              "all_failure_groups", "zero_advantage_minibatches_in_active_round")}})
    write_csv(destination / "training_signal_by_seed.csv", summaries)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, label in (("success_rate", "Online group success rate"),
                          ("raw_first_entropy", "Online first-skill entropy (nats)"),
                          ("active_group_fraction", "Fraction of mixed-reward groups"),
                          ("training_seconds", "Cumulative rollout + optimization seconds")):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for seed, group in frame.groupby("training_seed", sort=True):
            group = group.sort_values("update")
            ax.plot(group["update"], group[metric], marker="o", label=f"seed {seed}")
        if metric in {"success_rate", "active_group_fraction"}:
            ax.set_ylim(-.02, 1.02)
        ax.set_xlabel("Sampling round")
        ax.set_ylabel(label)
        ax.legend()
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(destination / f"{metric}.{extension}", dpi=180)
        plt.close(fig)
    (destination / "README.md").write_text(
        "# Local Training Progress\n\nOnline group success rate and entropy reflect shifting visited states rather than a fixed-observation policy curve."
        "Sampling rounds, groups with nonzero reward variance, and actual optimization steps are counted separately. Unmeasured KL/entropy in legacy logs are treated as missing;"
        "source files remain unchanged. Zero-advantage minibatch counts reconstruct sampling and grouping only and do not alone prove parameter updates occurred."
        "training_seconds measures loop wall time rather than board energy or exact GPU busy time.\n", encoding="utf8")
    print(destination)
