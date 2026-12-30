from pathlib import Path
import json
import sys
import time
import numpy as np
from ..io import atomic_json
from ..plan import seed_for
from ..processes import run_processes
from .config import from_dict, checkpoint


def policy_label(name):
    return Path(name).stem if str(name).endswith(".pth") else name


def checkpoint_identity(cfg, suite, name):
    path = Path(checkpoint(cfg, suite, name)).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "modified_ns": stat.st_mtime_ns}


def source_identity(suite, name, state, repeat):
    return f"{suite.name}_{policy_label(name)}_s{state:03d}_r{repeat}"


def evaluation_identity(suite, job):
    source = source_identity(suite, job["policy"], job["state"], job["repeat"])
    return source + f"_{job['protocol']}_{job['interface']}_d{job['delay']}_g{job['gain']:g}"


def plan(cfg):
    rev = cfg.revision()
    counts = {s: len(rev.suites)*len(cfg.states(s))*len(cfg.source_policies)*cfg.source_repeats
              for s in ("train", "validation", "eval")}
    return {"config": cfg.serializable(), "source_counts": counts,
            "cross_upper_bound": counts["eval"]*2*cfg.fork_repeats,
            "inputs_upper_bound": counts["eval"]*2*4*cfg.input_repeats,
            "inputs_scope": "first_receiver_chunk_only",
            "estimand": "event-conditioned continuation; normal-start measured separately",
            "automatic_training": False,
            "models": {s.name: {p: checkpoint_identity(cfg,s,p) for p in cfg.source_policies}
                       for s in rev.suites}}


def load_parents(cfg, split):
    path = Path(cfg.output_root)/"parents"/f"{split}.json"
    data = json.loads(path.read_text())
    for parent in data["parents"]:
        if parent["delay_steps"] != cfg.delay_steps or parent["initial_state_id"] not in cfg.states(split):
            raise ValueError("Parent protocol differs from current configuration")
    return data["parents"]


def build_jobs(cfg, args):
    rev = cfg.revision()
    kind = args.command
    jobs = []
    if kind == "sources":
        for suite in rev.suites:
            for state in cfg.states(args.split):
                for policy in cfg.source_policies:
                    for repeat in range(cfg.source_repeats):
                        jobs.append(dict(kind=kind, suite=suite.name, state=state, policy=policy,
                                         repeat=repeat, split=args.split))
    elif kind in ("cross", "inputs", "replay-check"):
        for parent in load_parents(cfg,args.split):
            if parent["suite"] not in cfg.suites:
                continue
            if kind == "replay-check":
                jobs.append(dict(kind=kind,suite=parent["suite"],parent=parent))
                continue
            modes = args.modes if kind == "inputs" else ["B0"]
            repeats = cfg.input_repeats if kind == "inputs" else cfg.fork_repeats
            for receiver in args.receivers:
                for mode in modes:
                    for repeat in range(repeats):
                        jobs.append(dict(kind=kind,suite=parent["suite"],parent=parent,
                                         receiver=receiver,mode=mode,repeat=repeat))
    elif kind == "evaluate":
        if args.protocol != "fifo" and args.interface != "relative":
            raise ValueError("The asynchronous comparison uses the relative control interface")
        if args.protocol == "async_wallclock" and args.delays != [0]:
            raise ValueError("Wallclock latency is measured: use --delays 0, not a simulated delay grid")
        if args.interface == "forecast" and not args.forecaster:
            raise ValueError("Forecast evaluation requires a fitted predictor path/template")
        if any(not 0 <= d < 8 for d in args.delays):
            raise ValueError("This protocol requires delays smaller than an eight-action chunk")
        for suite in rev.suites:
            for state in cfg.states(args.split):
                for policy in args.policies:
                    for delay in args.delays:
                        for gain in args.gains:
                            for repeat in range(cfg.eval_repeats):
                                jobs.append(dict(kind=kind,suite=suite.name,state=state,policy=policy,
                                    delay=delay,gain=gain,repeat=repeat,protocol=args.protocol,
                                    interface=args.interface,forecaster=args.forecaster,split=args.split))
    elif kind == "goal-check":
        jobs = [dict(kind=kind,suite=s.name,state=cfg.eval_states[0],policy=args.policy) for s in rev.suites]
    elif kind == "mix-prior":
        jobs = [dict(kind=kind,suite=s.name,left=args.left,right=args.right,alpha=args.alpha,name=args.name)
                for s in rev.suites]
    elif kind == "offset-data":
        jobs = [dict(kind=kind,suite=s.name,split=args.split,teacher=args.teacher,offsets=args.offsets)
                for s in rev.suites]
    elif kind == "offset-train":
        jobs = [dict(kind=kind,suite=s.name,initial=args.initial,offset=args.offset,
                    updates=args.updates,batch_size=args.batch_size,learning_rate=args.learning_rate,
                    anchor=args.anchor,seed=args.seed,name=args.name) for s in rev.suites]
    else:
        raise ValueError(f"Unknown job kind: {kind}")
    return jobs


def launch(cfg, jobs, gpus, operation):
    if not gpus or len(gpus) != len(set(gpus)):
        raise ValueError("Use distinct physical GPU IDs")
    if not jobs:
        return {"jobs": 0, "operation": operation, "status": "no_applicable_jobs; inspect coverage"}
    directory = Path(cfg.output_root)/"execution"/f"{operation}_{time.time_ns()}"
    job_file = directory/"jobs.json"
    atomic_json(job_file, {"config": cfg.serializable(), "jobs": jobs})
    count = min(len(gpus),len(jobs))
    commands = [([sys.executable,"scripts/latency.py","_worker","--jobs",str(job_file),
                  "--gpu",str(gpus[r]),"--rank",str(r),"--world-size",str(count)],
                 directory/f"worker_{r}.log") for r in range(count)]
    run_processes(commands)
    return {"jobs": len(jobs), "operation": operation, "execution_directory": str(directory)}


def normal_episode(cfg, suite, env, policy, job):
    from ..config import Condition
    from ..envs.perturbations import ActionDelay
    from ..feedback.revision_runtime import completed_episode, publish_episode
    from .rollout import run_fifo
    source = job["kind"] == "sources"
    delay = cfg.delay_steps if source else job["delay"]
    gain = 1.0 if source else job["gain"]
    protocol = "fifo" if source else job["protocol"]
    interface = "relative" if source else job["interface"]
    name = job["policy"]
    identity = source_identity(suite,name,job["state"],job["repeat"])
    if not source:
        identity = evaluation_identity(suite,job)
    out = Path(cfg.output_root)/("sources/"+job["split"] if source else "evaluations")
    spec = json.loads(json.dumps({"config":cfg.serializable(),"job":job,
                                 "checkpoint":checkpoint_identity(cfg,suite,name)}))
    if not source and interface == "forecast":
        p = Path(job["forecaster"].format(suite=suite.name)).resolve()
        st = p.stat()
        spec["forecaster"] = {"path":str(p),"size":st.st_size,"modified_ns":st.st_mtime_ns}
    if completed_episode(out,identity,spec):
        return
    env_seed = seed_for(cfg.seed,suite.task_id,job["state"],101)
    pol_seed = seed_for(cfg.seed,suite.task_id,job["state"],job["repeat"],202)
    obs,_ = env.reset(job["state"],env_seed,Condition("latency",delay_steps=delay))
    if protocol == "fifo":
        transform = None
        if interface == "forecast":
            from .forecast import ForwardProprio
            transform = ForwardProprio(env,Path(job["forecaster"].format(suite=suite.name)))
        summary,trace = run_fifo(env,policy,obs,ActionDelay(delay),task=suite.task_id,
            target=suite.movable_object,start=0,horizon=cfg.horizon,policy_seed=pol_seed,gain=gain,
            images=cfg.record_observations if source else False,
            issued_goal=interface=="issued_goal",observation_transform=transform)
        if transform is not None:
            summary["forecast_seconds"] = transform.seconds
            summary["forecast_calls"] = transform.calls
    else:
        from .async_rollout import run_async
        lead = 0 if (protocol == "async_simulated" and delay == 0) else cfg.lead_steps
        summary,trace = run_async(env,policy,obs,task=suite.task_id,target=suite.movable_object,
            horizon=cfg.horizon,policy_seed=pol_seed,lead_steps=lead,compute_steps=delay,
            clock_mode="simulated" if protocol=="async_simulated" else "wallclock",gain=gain,images=False)
    summary.update(case_id=identity,suite=suite.name,task_id=suite.task_id,
        initial_state_id=job["state"],environment_seed=env_seed,policy_seed=pol_seed,
        policy_name=name,repeat=job["repeat"],protocol="command_fifo" if protocol=="fifo" else protocol,
        delay_steps=delay,condition=f"{protocol}_{interface}_d{delay}_g{gain:g}",
        split=job["split"],interface=interface,checkpoint_path=spec["checkpoint"]["path"],
        sampling_temperature=1.0,sampling_top_k=0)
    publish_episode(out,identity,summary,trace,spec)


def goal_check(cfg,suite,env,policy,job):
    from ..config import Condition
    from ..envs.perturbations import ActionDelay
    from .rollout import run_fifo
    env_seed=seed_for(cfg.seed,suite.task_id,job["state"],101)
    seed=seed_for(cfg.seed,suite.task_id,job["state"],0,202)
    traces=[]
    for goal in (False,True):
        obs,_=env.reset(job["state"],env_seed,Condition("goal_equivalence"))
        _,trace=run_fifo(env,policy,obs,ActionDelay(0),task=suite.task_id,
            target=suite.movable_object,start=0,horizon=min(cfg.horizon,32),
            policy_seed=seed,issued_goal=goal,images=False)
        traces.append(trace)
    result={"suite":suite.name,"steps":len(traces[0]["applied_actions"])}
    for key in ("state_history","controller_goal_pos_history","controller_goal_ori_history",
                "gripper_target_history","success_flags","chunk_tokens"):
        if traces[0][key].shape!=traces[1][key].shape:
            raise AssertionError(f"Zero-delay target conversion changed {key} shape")
        error=float(np.max(np.abs(traces[0][key].astype(float)-traces[1][key].astype(float))))
        result[key+"_max_abs"]=error
        if error>1e-7:
            raise AssertionError(f"Zero-delay target conversion changed {key}: {error}")
    atomic_json(Path(cfg.output_root)/"verification"/f"{suite.name}_issued_goal_d0.json",result)


def worker(path,gpu,rank,world_size):
    from ..runtime import select_gpu,configure_torch
    select_gpu(gpu)
    from ..feedback.revision_models import environment,model,experiment_config
    from .forks import evaluate_parent,replay_check
    payload=json.loads(Path(path).read_text())
    cfg=from_dict(payload["config"])
    rev=cfg.revision()
    configure_torch(experiment_config(rev,rev.suites[0]),cfg.seed)
    suites={s.name:s for s in rev.suites}
    envs,policies={},{}
    try:
        for job in payload["jobs"][rank::world_size]:
            suite=suites[job["suite"]]
            if suite.name not in envs:
                envs[suite.name]=environment(rev,suite)
            env=envs[suite.name]
            kind=job["kind"]
            name=job["policy"] if kind in ("sources","evaluate","goal-check") else job.get("receiver")
            if name is not None:
                key=(suite.name,name)
                if key not in policies:
                    policies[key]=model(rev,suite,checkpoint(cfg,suite,name))
                policy=policies[key]
            if kind in ("sources","evaluate"):
                normal_episode(cfg,suite,env,policy,job)
            elif kind in ("cross","inputs"):
                evaluate_parent(cfg,suite,env,policy,job["parent"],name,job["repeat"],job["mode"],kind)
            elif kind=="replay-check":
                result=replay_check(env,job["parent"])
                atomic_json(Path(cfg.output_root)/"verification"/(job["parent"]["parent_id"]+"_replay.json"),result)
            elif kind=="goal-check":
                goal_check(cfg,suite,env,policy,job)
            elif kind=="mix-prior":
                from ..feedback.revision_interpolation import fixed_alpha_interpolation
                left=model(rev,suite,checkpoint(cfg,suite,job["left"]))
                right=model(rev,suite,checkpoint(cfg,suite,job["right"]))
                fixed_alpha_interpolation(left,right,Path(cfg.output_root)/"fits"/f"{suite.name}_{job['name']}",
                    alpha=job["alpha"],name=job["name"],provenance={"left":checkpoint(cfg,suite,job["left"]),
                    "right":checkpoint(cfg,suite,job["right"])})
                del left,right
            elif kind=="offset-data":
                from .temporal import make_offset_data
                teacher=model(rev,suite,checkpoint(cfg,suite,job["teacher"]))
                make_offset_data(cfg,suite,teacher,job["split"],job["offsets"],job["teacher"])
                del teacher
            elif kind=="offset-train":
                from .temporal import train_offset
                train_offset(cfg,rev,suite,job)
            else:
                raise ValueError(kind)
            print(json.dumps({"completed":kind,"suite":suite.name,"job":job},ensure_ascii=False),flush=True)
    finally:
        for env in envs.values():
            env.close()
