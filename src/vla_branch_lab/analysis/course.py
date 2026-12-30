"""Generate factual course tables/figures from raw records, not hard-coded values."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import atomic_json, read_json, write_csv
from ..records import episode_records, normalized_settings
from .statistics import clustered_interval


def course_report(runs: list[str], destination: str, draws=10000, seed=917):
    out=Path(destination).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    if len({Path(run).resolve().name for run in runs}) != len(runs):
        raise ValueError("Course plots require distinct run directory names; use the paired seed report for repeated seed directories")
    summary, counts, clocks, all_rows = [], [], [], []
    for run in runs:
        root=Path(run).expanduser().resolve()
        config=normalized_settings(read_json(root/"experiment.json"))
        frame=pd.DataFrame(episode_records(root));frame["run"]=root.name
        all_rows.append(frame)
        counts.append({"run":root.name,"episodes":len(frame),"successes":int(frame.success.sum()),
                       "tasks":frame.task_id.nunique(),"task_state_pairs":len(frame[["task_id","state_id"]].drop_duplicates()),
                       "trajectory_files":len(list((root/"trajectories").glob("*.npz")))})
        clocks.append({"run":root.name,"control_hz":config["control_hz"],
                       "executed_actions":config["executed_actions_per_chunk"],
                       "replanning_hz":config["control_hz"]/config["executed_actions_per_chunk"],
                       "episode_worker_hours":float(frame.wall_seconds.sum()/3600),
                       "environment_fraction_of_episode_wall":float(frame.environment_seconds.sum()/frame.wall_seconds.sum()),
                       "peak_torch_allocated_bytes":int(frame.peak_allocated_bytes.max()),
                       "energy_available_from_episode_records":False})
        keys=["checkpoint","condition","intervention"]
        for group, subset in frame.groupby(keys,sort=True):
            for metric in ("success","first_raw_entropy","first_raw_top1"):
                summary.append({"run":root.name,**dict(zip(keys,group)),"metric":metric,
                                **clustered_interval(subset,metric,draws,seed)})
    write_csv(out/"course_summary.csv",summary);write_csv(out/"course_counts.csv",counts)
    write_csv(out/"course_timing.csv",clocks)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table=pd.DataFrame(summary)
    for run, subset in table[(table.metric=="success")].groupby("run",sort=True):
        for arm, arm_data in subset.groupby("intervention",sort=True):
            fig,ax=plt.subplots(figsize=(7,4.5))
            conditions=list(dict.fromkeys(arm_data.condition))
            for cp, data in arm_data.groupby("checkpoint",sort=True):
                data=data.set_index("condition").reindex(conditions)
                means=data["mean"].to_numpy();low=data.ci_low.to_numpy();high=data.ci_high.to_numpy()
                ax.errorbar(np.arange(len(conditions)),means,yerr=[means-low,high-means],fmt="o-",label=cp,capsize=3)
            ax.set_xticks(np.arange(len(conditions)),conditions,rotation=25,ha="right")
            ax.set_ylim(-.02,1.02);ax.set_ylabel("Task success rate");ax.legend();fig.tight_layout()
            fig.savefig(out/f"{run}_{arm}_success.png",dpi=180);fig.savefig(out/f"{run}_{arm}_success.svg");plt.close(fig)
    text=["# Experiment Summary Table","","The values below are read directly from the episode JSON records of the specified run; source files are unmodified.", "",
          "|Run|Completed|Successes|Tasks|Task-State Pairs|Valid NPZ|","|---|---:|---:|---:|---:|---:|"]
    text.extend(f"|{r['run']}|{r['episodes']}|{r['successes']}|{r['tasks']}|{r['task_state_pairs']}|{r['trajectory_files']}|" for r in counts)
    text += ["","## Interpretation Scope","","Initial-skill entropy measures the discrete latent distribution. Establishing its causal link to dynamics-perturbation sensitivity requires independent intervention.",
             "Distinct skill tokens do not automatically correspond to distinct physical strategies; contact and bilateral forces are proxies rather than proof of a stable grasp.",
             "Confidence intervals overlapping zero do not establish equivalence. Tasks are fixed, and finite-state results should not be extrapolated to all VLA tasks.",
             "Control frequency, visual replanning frequency, and model inference latency are reported separately. Torch allocated memory is not full-GPU memory; episode wall time is not energy consumption.",
             "Manual notes and prior reports are not overwritten by this script; all figure values come directly from the generated CSV files.",""]
    (out/"CourseFacts.md").write_text("\n".join(text),encoding="utf8")
    atomic_json(out/"inputs.json",{"runs":[str(Path(p).resolve()) for p in runs],"bootstrap_samples":draws,"seed":seed})
    print(out/"CourseFacts.md")
