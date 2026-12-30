"""One figure per plot, with raw plotted values supplied in CSV tables."""
from pathlib import Path
import numpy as np


def create_figures(summary, state_summary, cfg, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = output / "figures"
    plots.mkdir(exist_ok=True)
    nominal = next((c.name for c in cfg.conditions if c.friction_scale == 1 and c.delay_steps == 0), None)
    for arm in cfg.interventions:
        for axis, field, candidates in (
            ("Sliding-friction multiplier", "friction_scale", [c for c in cfg.conditions if c.delay_steps == 0]),
            ("Additional action delay (control cycles)", "delay_steps", [c for c in cfg.conditions if c.friction_scale == 1]),
        ):
            candidates = sorted(candidates, key=lambda c: getattr(c, field))
            if len(candidates) < 2:
                continue
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            for checkpoint in cfg.checkpoints:
                rows = summary[(summary.metric == "success") & (summary.checkpoint == checkpoint.name) &
                               (summary.intervention == arm.name)].set_index("condition")
                available = [c for c in candidates if c.name in rows.index]
                if not available:
                    continue
                values = rows.loc[[c.name for c in available]]
                means = values["mean"].to_numpy()
                errors = np.maximum(0., np.stack((means - values.ci_low.to_numpy(), values.ci_high.to_numpy() - means)))
                ax.errorbar([getattr(c, field) for c in available], means, yerr=errors,
                            marker="o", capsize=3, label=checkpoint.name)
            ax.set_xlabel(axis)
            ax.set_ylabel("Task success rate")
            ax.set_ylim(-.03, 1.03)
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots / f"success_{field}_{arm.name}.png", dpi=180)
            fig.savefig(plots / f"success_{field}_{arm.name}.svg")
            plt.close(fig)
        if nominal is not None:
            for metric, label in (("first_raw_entropy", "First-skill entropy (nats; full distribution)"),
                                  ("first_raw_top1", "Highest first-skill probability")):
                rows = summary[(summary.metric == metric) & (summary.condition == nominal) &
                               (summary.intervention == arm.name)]
                if rows.empty:
                    continue
                fig, ax = plt.subplots(figsize=(6.4, 4.2))
                means = rows["mean"].to_numpy()
                errors = np.maximum(0., np.stack((means - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - means)))
                ax.bar(rows.checkpoint, means, yerr=errors, capsize=4)
                ax.set_ylabel(label)
                fig.tight_layout()
                fig.savefig(plots / f"{metric}_{arm.name}.png", dpi=180)
                fig.savefig(plots / f"{metric}_{arm.name}.svg")
                plt.close(fig)
