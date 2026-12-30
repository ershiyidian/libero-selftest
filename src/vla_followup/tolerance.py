from pathlib import Path
import argparse
import json
import os
import sys
import subprocess
import numpy as np

from .io import read_yaml, read_json, write_json
from .checkpoints import require_selected
from .legacy_run import execute


def allocated_hours(root: Path, gpus: list[int], label_prefix: str | None = None) -> dict:
    result={str(g):0.0 for g in gpus}
    for path in sorted((root/"resources").glob("*/resources.json")):
        if label_prefix is not None and not path.parent.name.startswith(label_prefix):
            continue
        row=read_json(path)
        for gpu in row["gpu_ids"]:
            if str(gpu) in result:
                result[str(gpu)]+=row["wall_seconds"]/3600
    return result


def training_status(root: Path, seed: int, target: int) -> dict:
    from .checkpoints import discover
    run_dir = (root / f"seed_{seed}" / "training/libero/LIBERO_SPATIAL/quest/"
               f"latency_d0_reference/official_quest/{seed}/stage_1")
    progress_path = run_dir / "training_progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else {}
    available = discover(run_dir) if run_dir.is_dir() else {}
    states = sorted(run_dir.glob("training_state_update_*.pth")) if run_dir.is_dir() else []
    latest_state = str(states[-1].resolve()) if states else None
    completed = int(progress.get("completed_updates", max(available, default=0)))
    return {
        "seed": seed, "target": target, "run_dir": str(run_dir),
        "completed_updates": completed, "available_updates": sorted(available),
        "latest_training_state": latest_state,
        "reached_target": completed >= target,
        "progress_path": str(progress_path) if progress_path.is_file() else None,
    }


def make_plan(project: Path, spec: dict, stage: str, seed: int, output: Path,
              *, count=None, horizon=None, tasks=None, updates=None) -> tuple[dict, list]:
    from vla_branch_lab.latency.causal_plan import load_causal, make_job, control
    from vla_branch_lab.latency.study_config import study_states
    cfg = load_causal(project / spec["source_config"])
    cfg.update(output_root=str(output.resolve()), allocator_limit_mib=3072,
               workers_per_gpu=spec["workers_per_gpu"], packet_size=4,
               horizon=spec["horizon"] if horizon is None else horizon)
    ids = spec["tasks"] if tasks is None else tasks
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(spec["tasks"]):
        raise ValueError("Checkpoint evaluation uses only pre-registered, unique task indices")
    cfg["tasks"] = [t for t in cfg["tasks"] if t["task_id"] in ids]
    allowed = [5, 20] if stage == "sides" else spec["updates"]
    updates = allowed if updates is None else updates
    if not updates or len(set(updates)) != len(updates) or not set(updates) <= set(allowed):
        raise ValueError(f"Allowed checkpoints for this stage are {allowed}; use a completed explicit subset")
    if seed not in spec["checkpoint_roots"]:
        raise ValueError(f"Checkpoint directory not declared for training seed {seed}")
    paths = require_selected(project / spec["checkpoint_roots"][seed], updates)
    roles = []
    for update, path in paths.items():
        role = f"d0_s{seed:03d}_u{update:03d}"
        roles.append(role)
        cfg["models"][role] = {"checkpoint": str(path)}
    n = spec["state_count"] if count is None else count
    first = spec["first_state"]
    jobs, coverage = [], []
    for task in cfg["tasks"]:
        states = [s for s in study_states(cfg, task, "confirm", True)
                  if first <= s["state_id"] < first + n]
        coverage.append({"task_id": task["task_id"], "expected": n,
                         "available": [s["state_id"] for s in states]})
        delay = spec["delays"][task["task_id"]]
        if stage == "repair":
            controls = [control("C1", 0), control("C1", delay), control("C2", delay)]
        elif stage == "sides":
            controls = []
            for gain in spec["physical_gains"]:
                item = control("R0", 0)
                item.update(control_name=f"PHYS{round(gain*100):03d}", physical_gain=gain)
                controls.append(item)
        elif stage == "native":
            controls = [control("R0", 0), control("R0", delay)]
        else:
            raise ValueError(stage)
        for role in roles:
            for state in states:
                for condition in controls:
                    jobs.append(make_job(cfg, task, state, role, condition, stage))
    definition = {"config": cfg, "jobs": jobs, "initial_state_coverage": coverage,
                  "stage": stage, "training_seed": seed, "new_training": False,
                  "units": "PHYS: scale 6-DoF delta after input clipping and OSC meter/radian mapping; C1: 0.6 pre-submission 6-DoF scaling."}
    path = output / "definition.json"
    if path.exists() and read_json(path) != definition:
        raise ValueError("Existing output has a different definition; preserve it and choose a new directory")
    write_json(path, definition)
    return cfg, jobs


def official_plan(project: Path, spec: dict, output: Path, corrected=False, oft=False,
                  *, count=None, horizon=None, tasks=None, require_states=True):
    from vla_branch_lab.latency.causal_plan import load_causal, make_job, control
    from vla_branch_lab.latency.study_config import study_states
    cfg = (read_json(project / spec['official']['oft_source_definition'])['config'] if oft
           else load_causal(project / spec["source_config"]))
    cfg.update(output_root=str(output.resolve()), allocator_limit_mib=17920 if oft else 3072,
               horizon=spec["horizon"] if horizon is None else horizon,
               benchmark_states=list(range(spec["official"]["initial_states"] if count is None else count)))
    if count is not None and not 1 <= count <= spec["official"]["initial_states"] and not corrected:
        raise ValueError("Official initial-state count exceeds available range")
    cfg["tasks"] = [{"suite": suite, "task_id": t, "role": "control"}
                    for suite in (["libero_spatial"] if oft else spec["official"]["suites"]) for t in range(10)]
    if corrected:
        item = spec["corrected"]
        cfg.update(state_root=str(project / item["oft_state_root" if oft else "state_root"]), seed=item["seed"],
                   screen_count=item["screen_count"], confirm_count=item["oft_confirm_count" if oft else "confirm_count"],
                   sampler_revision=item["sampler_revision"])
        cfg["tasks"] = [t for t in cfg["tasks"] if t["suite"] == "libero_spatial"
                        and t["task_id"] in item["affected_tasks"]]
    if tasks is not None:
        cfg["tasks"] = [t for t in cfg["tasks"] if t["task_id"] in tasks]
        if not cfg["tasks"]:
            raise ValueError("No tasks match the specified indices")
    jobs=[]
    coverage=[]
    for task in cfg["tasks"]:
        states=study_states(cfg, task, "confirm" if corrected else "benchmark", require_states)
        if corrected and count is not None:
            states=[s for s in states if s["state_id"] < count]
        coverage.append({"task":task,"available_ids":[s["state_id"] for s in states],
                         "expected":count if count is not None else cfg["confirm_count"] if corrected else len(cfg["benchmark_states"])})
        for state in states:
            for role in ("sft", "ript"):
                for d in spec["official"]["delays"]:
                    for name in spec["official"]["controls"]:
                        if d == 0 and name == "C2":
                            continue
                        jobs.append(make_job(cfg, task, state, role, control(name, d), "corrected" if corrected else "official"))
    definition={"config":cfg,"jobs":jobs,"initial_state_coverage":coverage,
                "source":"corrected_fresh" if corrected else "official_saved_initials"}
    path=output/"definition.json"
    if path.exists() and read_json(path)!=definition:
        raise ValueError("Main-table output directory contains a different definition")
    write_json(path,definition)
    return cfg,jobs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/latency_tolerance/study.yaml"))
    sub=parser.add_subparsers(dest="command",required=True)
    plan=sub.add_parser("plan")
    plan.add_argument("--seed",type=int,default=0)
    run=sub.add_parser("run")
    run.add_argument("--stage",choices=["repair","sides","native","official","corrected","official-oft","corrected-oft"],required=True)
    run.add_argument("--seed",type=int,default=0)
    run.add_argument("--output",type=Path)
    run.add_argument("--states",type=int)
    run.add_argument("--horizon",type=int)
    run.add_argument("--tasks",type=int,nargs="+")
    run.add_argument("--updates",type=int,nargs="+")
    run.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    run.add_argument("--execute",action="store_true")
    report=sub.add_parser("report")
    report.add_argument("--seed",type=int,default=0)
    tables=sub.add_parser("table-report")
    tables.add_argument("--root",type=Path,required=True)
    for name in ("train", "seed1"):
        train=sub.add_parser(name)
        if name == "train":
            train.add_argument("--seed",type=int,required=True)
        train.add_argument("--execute",action="store_true")
        train.add_argument("--compose",action="store_true")
        train.add_argument("--resume-state",type=Path)
        train.add_argument("--stop-after-updates",type=int,default=20)
        train.add_argument("--boundary-hours",type=float)
        train.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    feedback=sub.add_parser("feedback")
    feedback.add_argument("--output",type=Path)
    feedback.add_argument("--states",type=int)
    feedback.add_argument("--response-steps",type=int)
    feedback.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    feedback.add_argument("--execute",action="store_true")
    feedback_report=sub.add_parser("feedback-report")
    feedback_report.add_argument("--root",type=Path)
    asynchronous=sub.add_parser("async-wallclock")
    asynchronous.add_argument("--output",type=Path)
    asynchronous.add_argument("--states",type=int)
    asynchronous.add_argument("--horizon",type=int)
    asynchronous.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    asynchronous.add_argument("--execute",action="store_true")
    async_report=sub.add_parser("async-report")
    async_report.add_argument("--root",type=Path)
    status=sub.add_parser("training-status")
    status.add_argument("--seed",type=int,required=True)
    status.add_argument("--target",type=int,default=20)
    status.add_argument("--field",choices=["completed","state","updates","reached"])
    sub.add_parser("budget")
    audit=sub.add_parser("audit")
    audit.add_argument("--roots",type=Path,nargs="+",required=True)
    audit.add_argument("--output",type=Path,required=True)
    audit.add_argument("--tasks",type=int,nargs="+")
    audit.add_argument("--per-task",type=int)
    audit.add_argument("--gpu",type=int,default=0)
    states=sub.add_parser("states")
    states.add_argument("--tasks",type=int,nargs="+")
    states.add_argument("--per-task",type=int)
    states.add_argument("--output",type=Path)
    states.add_argument("--family",choices=["quest","oft"],default="quest")
    states.add_argument("--gpu",type=int,default=0)
    args=parser.parse_args()
    project=Path(__file__).resolve().parents[2]
    os.chdir(project)
    spec=read_yaml(args.config)
    root=project/spec["output_root"]
    if args.command=="plan":
        results=[]
        for stage in ("repair","sides"):
            cfg,jobs=make_plan(project,spec,stage,args.seed,root/f"seed_{args.seed}"/stage)
            results.append({"stage":stage,"cases":len(jobs),"execute":False})
        main_cases=len(spec["official"]["suites"])*10*2*spec["official"]["initial_states"]*8
        results.append({"official_quest_cases":main_cases,"official_oft_cases":main_cases//2,
                        "corrected_quest_cases":len(spec["corrected"]["affected_tasks"])*2*spec["corrected"]["confirm_count"]*8,
                        "corrected_oft_cases":len(spec["corrected"]["affected_tasks"])*2*spec["corrected"]["oft_confirm_count"]*8,
                        "seed0_native_records":"Reads existing B_curve directly; 0 new records added",
                        "corrected_training_seeds":spec["training"]["seeds"],
                        "recipe_rounds":spec["training"]["recipe_updates"],
                        "planned_stop":spec["training"]["stop_after_updates"],
                        "new_training_started":False})
        from vla_branch_lab.latency.feedback_response import make_plan as make_feedback_plan
        feedback_root=root/"feedback_response"
        _,feedback_jobs=make_feedback_plan(project,spec,feedback_root)
        from .deployment import make_async_plan
        async_root=root/"async_wallclock"
        _,async_jobs=make_async_plan(project,spec,async_root)
        results.append({"feedback_response_cases":len(feedback_jobs),
                        "async_wallclock_cases":len(async_jobs)})
        print(json.dumps(results,ensure_ascii=False))
    elif args.command=="run":
        out=args.output or root/f"seed_{args.seed}"/args.stage
        if args.output is None and args.updates is not None:
            out=out/("updates_"+"_".join(map(str,args.updates)))
        if args.stage in ("official","corrected","official-oft","corrected-oft"):
            if args.updates is not None:
                raise ValueError("Public-model main table does not select training checkpoints")
            cfg,jobs=official_plan(project,spec,out,args.stage.startswith("corrected"),args.stage.endswith("-oft"),
                                  count=args.states,horizon=args.horizon,tasks=args.tasks)
        else:
            cfg,jobs=make_plan(project,spec,args.stage,args.seed,out,count=args.states,
                               horizon=args.horizon,tasks=args.tasks,updates=args.updates)
        result={"planned":len(jobs),"output":str(out),"executed":False}
        if args.execute:
            result.update(executed=True,execution=execute(project,cfg,jobs,gpus=args.gpus,
                                                         workers=1 if cfg['family']=='oft' else spec["workers_per_gpu"]))
        print(json.dumps(result,ensure_ascii=False))
    elif args.command=="report":
        from .tolerance_report import report
        print(json.dumps(report(project,spec,args.seed),ensure_ascii=False))
    elif args.command=="table-report":
        from .tolerance_report import table_report
        print(json.dumps(table_report(args.root,spec["deadlines"]),ensure_ascii=False))
    elif args.command=="feedback":
        from vla_branch_lab.latency.feedback_response import make_plan as make_feedback_plan
        out=args.output or root/"feedback_response"
        cfg,jobs=make_feedback_plan(project,spec,out,max_sources_per_task=args.states,
                                    response_steps=args.response_steps)
        result={"planned":len(jobs),"output":str(out),"executed":False}
        if args.execute:
            result.update(executed=True,execution=execute(project,cfg,jobs,gpus=args.gpus,
                                                         workers=spec["workers_per_gpu"]))
        print(json.dumps(result,ensure_ascii=False))
    elif args.command=="feedback-report":
        from vla_branch_lab.latency.feedback_response import report as feedback_response_report
        print(json.dumps(feedback_response_report(args.root or root/"feedback_response"),ensure_ascii=False))
    elif args.command=="async-wallclock":
        from .deployment import make_async_plan
        out=args.output or root/"async_wallclock"
        cfg,jobs=make_async_plan(project,spec,out,states=args.states,horizon=args.horizon)
        result={"planned":len(jobs),"output":str(out),"executed":False}
        if args.execute:
            result.update(executed=True,execution=execute(project,cfg,jobs,gpus=args.gpus,workers=1))
        print(json.dumps(result,ensure_ascii=False))
    elif args.command=="async-report":
        from .deployment import async_report as deployment_report
        print(json.dumps(deployment_report(args.root or root/"async_wallclock"),ensure_ascii=False))
    elif args.command=="training-status":
        status=training_status(root,args.seed,args.target)
        if args.field=="completed":
            print(status["completed_updates"])
        elif args.field=="state":
            print(status["latest_training_state"] or "")
        elif args.field=="updates":
            print(" ".join(map(str,status["available_updates"])))
        elif args.field=="reached":
            print("1" if status["reached_target"] else "0")
        else:
            print(json.dumps(status,ensure_ascii=False))
    elif args.command in ("seed1","train"):
        seed=1 if args.command=="seed1" else args.seed
        if seed not in spec["training"]["seeds"]:
            raise ValueError(f"Training seed must be in {spec['training']['seeds']}")
        original=read_json(project/"outputs/latency_causal/d0/seed_0/reference_libero_spatial_seed0.json")
        def setting(key):
            values=[v.split("=",1)[1] for v in original["command"] if v.startswith(key+"=")]
            if len(values)!=1:
                raise ValueError(f"Legacy recipe missing path: {key}")
            return json.loads(values[0])
        spent=allocated_hours(root,args.gpus,label_prefix=f"train_seed_{seed}_")
        hours=(args.boundary_hours if args.boundary_hours is not None else
               min(max(0,spec["training"]["boundary_wall_hours"]-v) for v in spent.values()))
        if hours<=0:
            raise ValueError("The 24-hour budget for this job is exhausted; specify a new budget to continue")
        command=[sys.executable,str(project/"scripts/latency_reference.py"),"--suite","libero_spatial",
            "--checkpoint",setting("checkpoint_path"),"--data-root",setting("data_prefix"),
            "--output-root",str(root/f"seed_{seed}"),"--seed",str(seed),"--gpus",*map(str,args.gpus),
            "--stop-after-updates",str(args.stop_after_updates),"--boundary-hours",
            str(hours),"--check-data"]
        if args.resume_state:
            command += ["--resume-state",str(args.resume_state)]
        if args.execute:
            if os.environ.get("VLA_FOLLOWUP_SUPERVISED")!="1":
                raise RuntimeError("Use the memory-monitored batch entrypoint for full training")
            command += ["--execute"]
        elif args.compose:
            command += ["--compose-only"]
        environment={**os.environ,"VLA_TRAIN_ALLOCATOR_MIB":str(spec["training"]["allocator_mib_per_rank"])}
        subprocess.run(command,env=environment,check=True)
    elif args.command=="budget":
        rows={seed:allocated_hours(root,spec["gpus"],label_prefix=f"train_seed_{seed}_")
              for seed in spec["training"]["seeds"]}
        print(json.dumps({"training_allocated_hours_by_seed":rows,
             "scope":"Counts allocated GPU wall time for the corresponding training tag only; in-progress batches are excluded."},ensure_ascii=False))
    elif args.command=="states":
        from .initial_semantics import generate
        print(json.dumps(generate(project,spec,args.tasks,args.per_task,args.output,args.family,args.gpu),ensure_ascii=False))
    else:
        from .initial_semantics import audit
        print(json.dumps(audit(project,args.roots,args.output,args.tasks,args.per_task,args.gpu),ensure_ascii=False))


if __name__=="__main__":
    main()
