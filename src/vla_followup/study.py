from copy import deepcopy
from pathlib import Path
import os
import sys

from .io import read_json, read_yaml, write_json
from .interventions import unique_controls


def runtime_config(project: Path, config_path: Path, stage: str,
                   selection: Path | None = None) -> tuple[dict, dict]:
    os.chdir(project)
    source = read_yaml(config_path)
    section = source["stages"][stage]
    family = "oft" if stage == "OFT_confirm" else "quest"
    base_path = ("configs/latency_next/ript_oft.yaml" if family == "oft"
                 else "configs/latency_next/quest.yaml")
    cfg = read_yaml(project / base_path)
    cfg = deepcopy(cfg)
    cfg.update(
        name="followup_f1_" + stage.lower(), family=family,
        output_root=str(project / "outputs/latency_followup" / stage),
        state_root=str(project / source["state_roots"][family]),
        seed=source["seed"], screen_count=1 if family == "oft" else source["stages"]["A_pair"]["states"],
        confirm_count=section["states"] if family == "oft" else source["stages"]["A_confirm"]["states"],
        horizon=section["horizon"], torch_threads=1, packet_size=8,
        causal_contract="followup_channel_pairs_v1",
        allocator_limit_mib=source["resources"][family + "_allocator_limit_mib_per_worker"],
    )
    cfg["tasks"] = [{"suite": t["suite"], "task_id": t["id"], "role": "primary"}
                    for t in section["tasks"]]
    names = section["controls"]
    if stage == "A_confirm":
        if selection is None:
            raise ValueError("New-task confirmation requires a completed screening selection file")
        chosen = read_json(selection)
        source_definition = read_json(Path(chosen["source_definition"]))
        if source_definition["config"] != chosen["source_config"]:
            raise ValueError("Screening config has changed; verify the actual screening records")
        if chosen["selection_rules"] != source["selection"]:
            raise ValueError("Confirmation config altered the pre-registered screening rule")
        for field in ("models", "seed", "state_root", "image_size", "settle_steps", "horizon", "screen_count"):
            if cfg.get(field) != chosen["source_config"].get(field):
                raise ValueError(f"Shared experimental setting differs between screening and confirmation: {field}")
        if chosen["status"] not in ("eligible", "no_candidate"):
            raise ValueError("Invalid selection status")
        selected = chosen["candidate"] if chosen["status"] == "eligible" else None
        if selected is not None and selected not in ("ISSUED_ROT06", "XYZMID_ROT06"):
            raise ValueError("Selection file contains unplanned candidates")
        cfg["selected_candidate"] = selected
    else:
        selected = "ISSUED_ROT06"
    cfg["followup_controls"] = [selected if n == "CANDIDATE" else n for n in names
                                if n != "CANDIDATE" or selected is not None]
    cfg["followup_delays"] = section["delays"]
    cfg["followup_split"] = "screen" if stage == "A_pair" else "confirm"
    cfg["followup_stage"] = stage
    cfg["followup_selection_rules"] = source["selection"]
    return cfg, source


def control_dict(spec: dict, delay: int) -> dict:
    return {
        "control_name": spec["name"],
        "interface": "issued_goal" if spec["full_issued_goal"] else "relative",
        "gain": 1.0, "prediction_start": 0, "lead_steps": 0,
        "protocol": "fifo", "delay": delay,
        "xyz_gain": spec["xyz_gain"], "rotation_gain": spec["rotation_gain"],
        "xyz_prediction_start": spec["xyz_index"],
        "rotation_prediction_start": spec["rotation_index"],
        "gripper_prediction_start": spec["gripper_index"],
        "xyz_reference_lag": None if spec["full_issued_goal"] else spec["xyz_reference_lag"],
    }


def build_jobs(cfg: dict, *, require_states: bool = True) -> tuple[list, list]:
    from vla_branch_lab.latency.causal_plan import make_job
    from vla_branch_lab.latency.study_config import study_states
    jobs, coverage = [], []
    for task in cfg["tasks"]:
        states = study_states(cfg, task, cfg["followup_split"], require_states)
        first = 0 if cfg["followup_split"] == "screen" else cfg["screen_count"]
        size = cfg["screen_count"] if cfg["followup_split"] == "screen" else cfg["confirm_count"]
        present = {r["state_id"] for r in states}
        coverage.append({"suite": task["suite"], "task_id": task["task_id"],
                         "planned_states": list(range(first, first + size)),
                         "ready_states": sorted(present),
                         "unavailable_states": sorted(set(range(first, first + size)) - present)})
        for delay in cfg["followup_delays"]:
            for item in unique_controls(delay, cfg["followup_controls"]):
                definition = item["definition"]
                condition = control_dict(definition, delay)
                for state in states:
                    for role in ("sft", "ript"):
                        job = make_job(cfg, task, state, role, condition, cfg["followup_stage"])
                        job.update(aliases=item["aliases"], followup_control=definition)
                        jobs.append(job)
    if len({j["case_id"] for j in jobs}) != len(jobs):
        raise ValueError("Plan contains duplicate case identifiers")
    return jobs, coverage


def prepare_states(project: Path, cfg: dict, gpus: list[int], workers: int) -> dict:
    _execution_allowed()
    from vla_branch_lab.latency.study_runtime import launch_study
    jobs = [{"operation": "initial_states", "task": task} for task in cfg["tasks"]]
    return launch_study(cfg, jobs, gpus, "followup_states", workers_per_gpu=workers)


def _execution_allowed() -> None:
    if os.environ.get("VLA_FOLLOWUP_SUPERVISED") != "1":
        raise RuntimeError("GPU execution must run through supervise to monitor per-job and full-GPU memory")
    from vla_branch_lab.latency.resources import prepare_runtime
    prepare_runtime()


def run_stage(project: Path, cfg: dict, *, gpus: list[int], workers: int,
              execute: bool = False) -> dict:
    from vla_branch_lab.latency.study_runtime import launch_study
    jobs, coverage = build_jobs(cfg, require_states=execute)
    definition = {"config": cfg, "jobs": jobs, "coverage": coverage}
    target = Path(cfg["output_root"]) / ("definition.json" if execute else "plan.json")
    if execute and target.exists() and read_json(target) != definition:
        raise ValueError("Output directory corresponds to a different experiment; use a new directory")
    write_json(target, definition)
    if not execute:
        return {"jobs": len(jobs), "definition": str(target), "executed": False}
    _execution_allowed()
    return launch_study(cfg, jobs, gpus, cfg["followup_stage"], workers_per_gpu=workers)


def command(args) -> dict:
    project = args.project.resolve()
    sys.path.insert(0, str(project / "src"))
    config_path = args.config.resolve()
    selection = args.selection.resolve() if args.selection else None
    cfg, source = runtime_config(project, config_path, args.stage, selection)
    workers = source["resources"]["workers_per_gpu_" + cfg["family"]]
    if args.output_root:
        cfg["output_root"] = str(args.output_root.resolve())
    if args.workers is not None:
        workers = args.workers
    if cfg["family"] == "oft" and workers != 1:
        raise ValueError("OFT uses one large model per GPU")
    if args.command == "states":
        if not args.execute:
            return {"state_root": cfg["state_root"], "tasks": cfg["tasks"], "executed": False,
                    "states_per_task": cfg["screen_count"] + cfg["confirm_count"]}
        return prepare_states(project, cfg, args.gpus, workers)
    return run_stage(project, cfg, gpus=args.gpus, workers=workers, execute=args.execute)
