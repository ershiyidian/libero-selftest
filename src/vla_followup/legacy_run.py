from pathlib import Path
import json
import os
import sys

from .checkpoints import require_selected
from .io import write_json


def plan_existing(project: Path, source_config: str, output: Path, *,
                  updates: list[int], public_roles: list[str], tasks: list[int], first_state: int,
                  state_count: int, delays: list[int], controls: list[str],
                  split: str = "confirm") -> tuple[dict, list]:
    output = output.resolve()
    project = project.resolve()
    os.chdir(project)
    # Reuse the verified project entrypoint directly rather than duplicating simulation or model loading code.
    sys.path.insert(0, str(project / "src"))
    from vla_branch_lab.latency.causal_plan import load_causal, control, make_job
    from vla_branch_lab.latency.study_config import study_states

    if not set(controls) <= {"R0", "C1", "C8u", "C2"}:
        raise ValueError("This bridge supports only the four known control modes; use run-stage for new combinations")
    cfg = load_causal(str(project / source_config))
    cfg["output_root"] = str(output.resolve())
    cfg["allocator_limit_mib"] = 3072
    cfg["packet_size"] = 4
    checkpoints = require_selected(
        project / "outputs/latency_causal/d0/seed_0/training", updates
    ) if updates else {}
    if not checkpoints and not public_roles:
        raise ValueError("Specify at least one checkpoint or public model role")
    if not set(public_roles) <= {"sft", "ript", "mix050", "mix075"} or len(set(public_roles)) != len(public_roles):
        raise ValueError("Public role must be parent, RIPT, or one of the two specified interpolated models")
    for role in public_roles:
        if role not in cfg["models"]:
            raise KeyError(f"Source config does not define model role: {role}")
    roles = list(public_roles)
    for update, path in checkpoints.items():
        role = f"d0_s000_u{update:03d}"
        cfg["models"][role] = {"checkpoint": str(path)}
        roles.append(role)
    jobs = []
    coverage = []
    wanted = set(range(first_state, first_state + state_count))
    selected_tasks = [t for t in cfg["tasks"] if t["task_id"] in tasks
                      and t["suite"] == "libero_spatial"]
    if {t["task_id"] for t in selected_tasks} != set(tasks):
        raise ValueError("Source config does not include the selected Spatial task")
    for task in selected_tasks:
        states = [s for s in study_states(cfg, task, split, True) if s["state_id"] in wanted]
        present = {s["state_id"] for s in states}
        coverage.append({
            "task_id": task["task_id"], "planned_states": sorted(wanted),
            "available_states": sorted(present), "missing_states": sorted(wanted - present),
        })
        for role in roles:
            for state in states:
                for delay in delays:
                    for name in controls:
                        jobs.append(make_job(cfg, task, state, role,
                                             control(name, delay), "followup_saved_checkpoints"))
    definition = {"config": cfg, "jobs": jobs, "initial_state_coverage": coverage,
                  "completed_updates": updates, "public_roles": public_roles, "new_training": False}
    target = output / "definition.json"
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        compared = dict(definition)
        runtime_keys = {"gpus", "workers_per_gpu", "allocator_limit_mib", "packet_size"}
        old["config"] = {k:v for k,v in old["config"].items() if k not in runtime_keys}
        compared["config"] = {k:v for k,v in cfg.items() if k not in runtime_keys}
        if old != compared:
            raise ValueError("Output directory corresponds to a different experiment definition; use another directory")
    write_json(target, definition)
    return cfg, jobs


def execute(project: Path, cfg: dict, jobs: list, *, gpus: list[int], workers: int) -> dict:
    if os.environ.get("VLA_FOLLOWUP_SUPERVISED") != "1":
        raise RuntimeError("Run live execution via the supervise entrypoint to enable GPU memory monitoring")
    sys.path.insert(0, str(project / "src"))
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.latency.study_runtime import launch_study

    prepare_runtime()
    return launch_study(cfg, jobs, gpus, "followup_saved_checkpoints",
                        workers_per_gpu=workers)
