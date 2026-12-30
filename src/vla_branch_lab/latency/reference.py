import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from ..io import atomic_json
from .resources import prepare_runtime


def reference_command(project, suite, checkpoint, data_root, output_root, gpus, seed, save_every=1,
                      stop_after_updates=None, boundary_hours=None, resume_state=None):
    if suite not in {"libero_spatial", "libero_goal"}:
        raise ValueError("Reference suite must be libero_spatial or libero_goal")
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError("GPU identifiers must be distinct nonnegative integers")
    if 180 % len(gpus):
        raise ValueError("Reference batch 180 must divide evenly among selected GPUs")
    if seed < 0 or save_every < 1:
        raise ValueError("Seed must be nonnegative and save interval positive")
    project = Path(project).resolve()
    upstream = project / "external/ript-vla"
    checkpoint = Path(checkpoint).resolve()
    data_root, output_root = Path(data_root).resolve(), Path(output_root).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (upstream / "train_ript.py").is_file():
        raise FileNotFoundError(upstream / "train_ript.py")
    # Sampling and optimization parameters follow the official suite script; checkpoint frequency and local paths are recorded separately.
    overrides = [
        "--config-name=train_prior_rl", f"task={suite}_rl",
        "train_dataloader.batch_size=180", "algo.rloo_batch_size=8",
        "algo.ppo_batch_size=2", "algo.num_ppo_epochs=20",
        "rollout.rollouts_per_env=48", "task.env_runner.num_parallel_envs=4",
        "training.n_steps=30", "training.rollout_steps=1",
        "algo.early_stop_porcentage=0.8", "algo.enable_dynamic_sampling=true",
        "algo.use_token_level_loss_avg=true", "algo.policy.scheduler_factory.eta_min=9e-7",
        "task.env_runner.reset_type=ori", f"checkpoint_path={json.dumps(str(checkpoint))}",
        f"data_prefix={json.dumps(str(data_root))}",
        f"output_prefix={json.dumps(str(output_root / 'training'))}", f"seed={seed}",
        "exp_name=latency_d0_reference", "variant_name=official_quest",
        "make_unique_experiment_dir=false", f"training.save_interval={save_every}",
        "logging.mode=disabled", "logging.project=vla_latency",
    ]
    if stop_after_updates is not None:
        if not 1 <= stop_after_updates <= 30:
            raise ValueError('Target completed rounds must be between 1 and 30')
        overrides.append(f'+stop_after_updates={stop_after_updates}')
    if boundary_hours is not None:
        if boundary_hours <= 0:
            raise ValueError('Training budget must be a positive number of hours')
        overrides.append(f'+training_wall_hours={boundary_hours}')
    if resume_state is not None:
        resume_state=Path(resume_state).resolve()
        if not resume_state.is_file():
            raise FileNotFoundError(resume_state)
        overrides.append(f'+resume_training_state={json.dumps(str(resume_state))}')
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc-per-node={len(gpus)}", str(upstream / "train_ript.py"), *overrides]
    env = {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "PYTHONPATH": os.pathsep.join([str(project / "src"), str(project / "external/LIBERO"),
            str(upstream), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]),
        "MUJOCO_GL": "egl", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "WANDB_MODE": "disabled",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    return command, env


def inspect_data(project, suite, data_root):
    import h5py
    sys.path.insert(0, str(project / "external/LIBERO"))
    from libero.libero.benchmark import get_benchmark
    benchmark = get_benchmark(suite)()
    rows, missing = [], []
    for task in range(benchmark.n_tasks):
        path = data_root / "libero" / benchmark.get_task_demonstration(task)
        if not path.is_file():
            missing.append(str(path))
            continue
        with h5py.File(path, "r") as handle:
            data = handle["data"]
            names = sorted(data.keys())
            if not names:
                raise ValueError(f"Empty demonstration file: {path}")
            first = data[names[0]]
            for name in ("states", "actions", "obs"):
                if name not in first:
                    raise ValueError(f"Missing {name} in {path}:{names[0]}")
            obs_group = first["obs"]
            obs_keys = set(obs_group.keys())
            has_rgb = any("rgb" in k or "image" in k for k in obs_keys)
            has_lowdim = any("joint" in k or "gripper" in k or "ee" in k for k in obs_keys)
            if not has_rgb or not has_lowdim or len(first["states"]) == 0:
                raise ValueError(f"Incomplete demonstration modalities in {path}:{names[0]}")
            rows.append({"task_id": task, "path": str(path), "demonstrations": len(names),
                         "first_actions_shape": list(first["actions"].shape),
                         "modalities": sorted(list(obs_keys))})
    return {"suite": suite, "files": rows, "missing": missing, "ready": not missing}


def main():
    parser = argparse.ArgumentParser(description="Explicitly execute the official QueST RIPT recipe; defaults to plan generation only")
    parser.add_argument("--suite", required=True, choices=["libero_goal", "libero_spatial"])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--boundary-hours", type=float)
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument("--check-data", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compose-only", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[3]
    runtime_environment=prepare_runtime(project)
    from ..assets import configure_libero
    from ..config import load_config
    configure_libero(load_config(project / "configs/base.yaml"))
    command, changes = reference_command(project,args.suite,args.checkpoint,args.data_root,
                                         args.output_root,args.gpus,args.seed,args.save_every,
                                         args.stop_after_updates,args.boundary_hours,args.resume_state)
    changes["LIBERO_CONFIG_PATH"] = os.environ["LIBERO_CONFIG_PATH"]
    changes.update(runtime_environment)
    output=args.output_root.resolve()
    output.mkdir(parents=True,exist_ok=True)
    source_script=project/"external/ript-vla/scripts/quest/stage_3_ript"/f"{args.suite}.sh"
    plan={"suite":args.suite,"seed":args.seed,"command":command,"shell_command":shlex.join(command),
          "environment_changes":changes,"working_directory":str(project/"external/ript-vla"),
          "reference_script":str(source_script),"reference_script_text":source_script.read_text(),
          "training_steps":30,"save_interval":args.save_every,"executed_training":False,
          "initial_observation_contract":"state_observation_v2",
          "randomness_contract":"torch_numpy_python_seeded_fixed_state_reset_v1",
          "note":"Current public recipe with explicit changes to checkpoint frequency and local output/log paths; does not certify the exact historical config of released weights."}
    if args.check_data or args.execute:
        plan["data_check"]=inspect_data(project,args.suite,args.data_root.resolve())
    plan_path=output/f"reference_{args.suite}_seed{args.seed}.json"
    if args.resume_state is not None:
        import torch
        saved=torch.load(args.resume_state,map_location='cpu',weights_only=False)
        if not {'optimizers','rank_rng','rank_sampler','completed_updates'} <= saved.keys():
            raise ValueError('File lacks full training state and cannot be substituted with weights only')
        if saved['world_size'] != len(args.gpus):
            raise ValueError('Resuming must preserve the training world size')
        plan['resumes_completed_updates']=saved['completed_updates']
        if args.stop_after_updates is not None and saved['completed_updates']>=args.stop_after_updates:
            raise ValueError('This state has already reached the target completed round count')
    run_dir=output/"training/libero"/args.suite.upper()/"quest"/"latency_d0_reference"/"official_quest"/str(args.seed)/"stage_1"
    if plan_path.exists():
        previous=json.loads(plan_path.read_text())
        def scientific_command(items):
            return [x for x in items if not x.startswith(('+resume_training_state=', '+training_wall_hours=', '+stop_after_updates='))]
        if scientific_command(previous['command'])!=scientific_command(command):
            raise ValueError('Output contains a different reference plan')
        for key in ('executed_training','execution_status','returncode'):
            if key in previous:
                plan[key]=previous[key]
        if args.execute and previous.get('executed_training') and args.resume_state is None:
            # If the previous call failed before creating the run directory, retry directly; otherwise resume from full training state.
            if previous.get('execution_status')!='failed' or run_dir.exists():
                raise FileExistsError('Training already started here; a new launch is not an exact optimizer resume')
            plan['startup_failures']=previous.get('startup_failures', []) + [{
                'previous_returncode': previous.get('returncode'),
                'previous_status': previous['execution_status'],
            }]
        elif 'startup_failures' in previous:
            plan['startup_failures']=previous['startup_failures']
    atomic_json(plan_path,plan)
    print(json.dumps({"plan":str(plan_path),"command":shlex.join(command),"training_started":False},ensure_ascii=False,indent=2))
    env={**os.environ,**changes}
    if args.compose_only:
        split=command.index("--config-name=train_prior_rl")
        compose=[sys.executable,str(project/"external/ript-vla/train_ript.py"),*command[split:],"--cfg","job","--resolve"]
        with (output/f"composed_{args.suite}_seed{args.seed}.yaml").open("w") as stream:
            subprocess.run(compose,cwd=project/"external/ript-vla",env=env,stdin=subprocess.DEVNULL,
                           stdout=stream,check=True,timeout=120)
    if args.execute:
        if not plan["data_check"]["ready"]:
            raise FileNotFoundError("Missing demonstrations: "+", ".join(plan["data_check"]["missing"]))
        if run_dir.exists() and args.resume_state is None:
            raise FileExistsError(run_dir)
        if args.resume_state is not None and not args.resume_state.resolve().is_relative_to(run_dir.resolve()):
            raise ValueError('Resume checkpoint must belong to this training output directory')
        plan["executed_training"]=True
        plan["execution_status"]="started"
        atomic_json(plan_path,plan)
        result=subprocess.run(command,cwd=project/"external/ript-vla",env=env,
                              stdin=subprocess.DEVNULL,check=False)
        plan["execution_status"]="completed" if result.returncode==0 else "failed"
        plan["returncode"]=result.returncode
        progress=run_dir/'training_progress.json'
        if result.returncode==0 and progress.exists():
            plan['actual_progress']=json.loads(progress.read_text())
            if plan['actual_progress']['completed_updates'] < (args.stop_after_updates or 30):
                plan['execution_status']='paused_at_complete_boundary'
        atomic_json(plan_path,plan)
        result.check_returncode()


if __name__ == "__main__":
    main()
