from pathlib import Path
import gc
import json
import sys
import time
from ..io import atomic_json
from ..plan import seed_for
from ..processes import run_processes
from .study_config import task_key
from .initial_states import environment_config, reset_study_state, generate_states


def model_spec(cfg, task, role):
    values = cfg['models'][role]
    suite_upper = task['suite'].removeprefix('libero_').upper()
    result = {k: v.format(suite=task['suite'], suite_upper=suite_upper)
              if isinstance(v,str) else v for k,v in values.items()}
    if result.get('backend') == 'simple_oft':
        result.update(attention_implementation='sdpa', robot_platform='LIBERO',
                      inference_contract='simple_libero_native_crop_fp32_sdpa_v2')
        if result.get('num_images_in_input') == 1:
            result['inference_contract']='simple_libero_single_external_view_sdpa_v3'
    return result


def model_files(spec):
    checkpoint = Path(spec['checkpoint']).resolve()
    if spec.get('backend') is None:
        return [checkpoint]
    files = [checkpoint/'config.json', checkpoint/'dataset_statistics.json',
             checkpoint/'tokenizer_config.json', checkpoint/'preprocessor_config.json']
    index = checkpoint/'model.safetensors.index.json'
    if index.is_file():
        files.append(index)
        shards = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        files.extend(checkpoint/name for name in shards)
    else:
        files.append(checkpoint/'model.safetensors')
    if spec['backend'] == 'ript_oft':
        files.append(Path(spec['scale_head']).resolve())
        for component in ('action_head', 'proprio_projector'):
            found = sorted(checkpoint.glob(component+'*.pt'))
            files.extend(found)
        if spec['adapter'] is not None:
            adapter = Path(spec['adapter']).resolve()
            files.extend(adapter/name for name in
                         ('adapter_config.json','adapter_model.safetensors','openvla_headers.pt'))
    if spec['backend']=='simple_oft':
        files.extend(checkpoint/name for name in ('modeling_prismatic.py',
            'configuration_prismatic.py','processing_prismatic.py','constants.py','train_utils.py'))
    return files


def missing_model_components(spec):
    missing=[str(p) for p in model_files(spec) if not p.is_file()]
    if spec.get('backend')=='ript_oft':
        for component in ('action_head','proprio_projector'):
            found=list(Path(spec['checkpoint']).glob(component+'*.pt'))
            if len(found)!=1:
                missing.append(f"{spec['checkpoint']}: expected one {component}*.pt, found {len(found)}")
    return missing


def asset_check(cfg):
    from importlib.util import find_spec
    rows = []
    for task in cfg['tasks']:
        for policy in (cfg['models'] if cfg['family']=='oft' else ('ript','sft')):
            spec = model_spec(cfg,task,policy)
            rows.append({'task':task_key(task), 'policy':policy,
                         'missing':missing_model_components(spec),
                         'model_spec':spec})
    packages = ('torch','hydra','mujoco') if cfg['family']=='quest' else (
        'torch','hydra','mujoco','transformers','peft','tensorflow','timm','tokenizers')
    sources=[]
    if cfg['family']=='oft':
        backends={m['backend'] for m in cfg['models'].values()}
        if 'ript_oft' in backends:
            packages=packages+('flash_attn',)
            sources.extend([Path(cfg['oft_code_root'])/'experiments/robot/openvla_utils.py',
                            Path(cfg['ript_code_root'])/'ript/algos/rl_optimizers/openvla_oft_interface.py'])
        if 'simple_oft' in backends:
            sources.append(Path(cfg['simple_code_root'])/'verl/utils/libero_utils.py')
    imports={p:find_spec(p) is not None for p in packages}
    absent_sources=[str(p) for p in sources if not p.is_file()]
    weights=all(not row['missing'] for row in rows)
    return {'assets':rows,'imports':imports,'weights_ready':weights,
            'missing_sources':absent_sources,
            'ready_for_model_smoke':weights and all(imports.values()) and not absent_sources}


def model_identity(spec):
    missing=missing_model_components(spec)
    if missing:
        raise FileNotFoundError('; '.join(missing))
    identity=[]
    for path in model_files(spec):
        stat=path.stat()
        identity.append({'path':str(path),'bytes':stat.st_size,'modified_ns':stat.st_mtime_ns})
    return identity


def launch_study(cfg, jobs, gpus, label, workers_per_gpu=None):
    if not jobs:
        raise ValueError("No runnable jobs; inspect initial-state coverage")
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Use distinct physical GPU identifiers")
    directory = Path(cfg['output_root'])/'execution'/f"{label}_{time.time_ns()}"
    path = directory/'jobs.json'
    jobs = sorted(jobs, key=lambda j:(j['task']['suite'], j.get('policy',''),
                                      j['task']['task_id'],j.get('case_id','')))
    atomic_json(path, {'config':cfg,'jobs':jobs})
    parallel = cfg.get('workers_per_gpu', 1) if workers_per_gpu is None else workers_per_gpu
    if parallel < 1:
        raise ValueError('Workers per GPU must be positive')
    if parallel > 1:
        if cfg['family'] != 'quest' or any(j.get('protocol') == 'async_wallclock' for j in jobs):
            raise ValueError('Multiple workers per GPU are for fixed-clock QueST evaluations only')
        from .dispatch import run_dynamic
        return run_dynamic(path,jobs,gpus,parallel,packet_size=cfg.get('packet_size',16))
    count = min(len(gpus),len(jobs))
    commands = [([sys.executable,'scripts/latency_study.py','_worker','--jobs',str(path),
                  '--gpu',str(gpus[i]),'--rank',str(i),'--world-size',str(count)],
                 directory/f'worker_{i}.log') for i in range(count)]
    started=time.time()
    run_processes(commands)
    result={'operation':label,'jobs':len(jobs),'workers':count,
            'start_time':started,'end_time':time.time(),'status':'completed'}
    atomic_json(directory/'completion.json',result)
    return result


def run_job(cfg, job, env, policy):
    if job.get('operation') == 'feedback_response':
        from .feedback_response import run_job as run_feedback_response
        return run_feedback_response(cfg, job, env, policy)
    if job.get('operation') == 'contact_probe':
        from .contact_probe import run_job as run_probe
        return run_probe(cfg,job,env,policy)
    if job.get('operation') == 'local_gripper':
        from .local_gripper import run_job as run_local_gripper
        return run_local_gripper(cfg,job,env,policy)
    from ..envs.perturbations import ActionDelay
    from ..feedback.revision_runtime import completed_episode, publish_episode
    from .rollout import run_fifo
    from .async_rollout import run_async
    task=job['task']
    output=Path(cfg['output_root'])/job['stage']
    scientific_cfg = cfg
    if cfg.get('causal_contract'):
        scientific_cfg = {k:v for k,v in cfg.items() if k not in (
            'models','workers_per_gpu','gpus','allocator_limit_mib','packet_size')}
        scientific_cfg['models'] = {job['policy']:cfg['models'][job['policy']]}
    recorded_job = {k:v for k,v in job.items() if k != 'phase'} if cfg.get('causal_contract') else job
    specification={'study':scientific_cfg,'job':recorded_job,'model':model_spec(cfg,task,job['policy']),
                   'model_files':model_identity(model_spec(cfg,task,job['policy']))}
    transform=job.get('translation_control')
    if transform is not None and transform.get('free_gain',1.)!=transform.get('contact_gain',1.):
        specification['contact_semantics']='task_site_body_hierarchy_v2'
    if completed_episode(output,job['case_id'],specification):
        return {'case_id':job['case_id'],'status':'existing_complete'}
    start=time.perf_counter()
    env_seed=0 if cfg['family']=='oft' else seed_for(
        cfg['seed'],task['task_id'],job['state']['state_id'],101)
    if job['state']['state_origin']=='fresh_sampler':
        env_seed=job['state']['seed']
    seed=seed_for(cfg['seed'],task['task_id'],job['state']['state_id'],job['repeat'],202)
    obs,reset_info=reset_study_state(env,task,job['state'],env_seed,job['delay'])
    native_settle_seconds=0.
    if cfg['family']=='oft':
        import numpy as np
        settled_at=time.perf_counter()
        for _ in range(cfg['settle_steps']):
            obs, _, _ = env.step(np.array([0,0,0,0,0,0,-1],dtype=np.float32))
        if env.env.check_success():
            raise ValueError("OFT task already complete after native initialization")
        native_settle_seconds=time.perf_counter()-settled_at
    if job['protocol']=='fifo':
        summary, arrays=run_fifo(env,policy,obs,ActionDelay(job['delay']),
            task=task['task_id'],target=None,start=0,horizon=cfg['horizon'],
            policy_seed=seed,gain=job['gain'],images=False,
            issued_goal=job['interface']=='issued_goal',
            prediction_start=job['prediction_start'],
            arm_prediction_start=job.get('arm_prediction_start'),
            gripper_prediction_start=job.get('gripper_prediction_start'),
            translation_control=job.get('translation_control'),
            xyz_prediction_start=job.get('xyz_prediction_start'),
            rotation_prediction_start=job.get('rotation_prediction_start'),
            xyz_gain=job.get('xyz_gain'), rotation_gain=job.get('rotation_gain'),
            xyz_reference_lag=job.get('xyz_reference_lag'), physical_gain=job.get('physical_gain'))
    else:
        summary, arrays=run_async(env,policy,obs,task=task['task_id'],target=None,
            horizon=cfg['horizon'],policy_seed=seed,lead_steps=job['lead_steps'],
            compute_steps=job['delay'],
            clock_mode='wallclock' if job['protocol']=='async_wallclock' else 'simulated',
            gain=job['gain'],images=False)
    summary.update(case_id=job['case_id'],stage=job['stage'],suite=task['suite'],
        task_id=task['task_id'],task_name=env.task.name,task_role=task['role'],
        family=cfg['family'],study_name=cfg['name'],policy_name=job['policy'],
        initial_state_id=job['state']['state_id'],state_origin=job['state']['state_origin'],
        split=job['split'],repeat=job['repeat'],policy_seed=seed,environment_seed=env_seed,
        interface=job['interface'],delay_steps=job['delay'],
        condition_name=job.get('control_name',job.get('condition_name',job['interface'])),
        prediction_start=job['prediction_start'],lead_steps=job['lead_steps'],
        protocol='command_fifo' if job['protocol']=='fifo' else job['protocol'],
        reset_seconds=reset_info['reset_seconds'],native_settle_seconds=native_settle_seconds,
        contact_semantics='any active gripper contact with task objects of interest',
        initialization_command='zeros_xyzrpy_gripper_minus1' if cfg['family']=='oft' else 'zeros7',
        episode_wall_seconds=time.perf_counter()-start,
        token_trace_available=cfg['family']=='quest' or
            model_spec(cfg,task,job['policy']).get('backend')=='simple_oft',
        context_trace_available=cfg['family']=='quest')
    if 'aliases' in job:
        summary['control_aliases'] = job['aliases']
        summary['followup_control'] = job['followup_control']
    publish_episode(output,job['case_id'],summary,arrays,specification)
    return {'case_id':job['case_id'],'success':summary['success'],
            'steps':summary['total_steps'],'status':'completed'}


def worker(job_file,gpu,rank,world_size,job_queue=None):
    from ..runtime import select_gpu
    select_gpu(gpu)
    payload=json.loads(Path(job_file).read_text())
    cfg=payload['config']
    from ..runtime import configure_torch
    import torch
    if 'allocator_limit_mib' in cfg:
        from vla_followup.memory import allocator_cap
        allocator_cap(int(cfg['allocator_limit_mib']), device=0)
    from ..envs.libero import LiberoEnvironment
    env=policy=None
    current_task=current_model=None
    started=time.time()
    completed=0
    try:
        def assigned_jobs():
            if job_queue is None:
                yield from payload['jobs'][rank::world_size]
            else:
                for packet in iter(job_queue.get, None):
                    yield from packet
        for job in assigned_jobs():
            task=job['task']
            if job.get('operation')=='initial_states':
                result=generate_states(cfg,task)
                completed+=1
                print(json.dumps({'generated':task_key(task),
                    'attempts':len(result['attempts']),
                    'ready':sum(r['status']=='ready' for r in result['attempts'])}),flush=True)
                continue
            ecfg=environment_config(cfg,task)
            if current_task!=task_key(task):
                if env is not None:
                    env.close()
                configure_torch(ecfg,cfg['seed'])
                if job_queue is not None:
                    torch.set_num_threads(1)
                env=LiberoEnvironment(ecfg,task['task_id'])
                current_task=task_key(task)
            spec=model_spec(cfg,task,job['policy'])
            key=(task['suite'],job['policy'])
            if current_model!=key:
                if policy is not None:
                    if hasattr(policy, 'close'):
                        policy.close()
                    del policy
                    policy=None
                    gc.collect()
                    torch.cuda.empty_cache()
                if cfg['family']=='quest':
                    from ..assets import load_language
                    from ..feedback.revision_conditioning import ExecutionPolicy
                    policy=ExecutionPolicy(ecfg,spec['checkpoint'],load_language(ecfg),device='cuda:0')
                else:
                    from .oft_policy import OFTPolicy
                    policy=OFTPolicy(cfg,{**task,'language':env.task.language},spec)
                current_model=key
            if cfg['family']=='oft':
                policy.task={**task,'language':env.task.language}
            result=run_job(cfg,job,env,policy)
            completed+=1
            print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        if policy is not None and hasattr(policy, 'close'):
            policy.close()
        if env is not None:
            env.close()
        atomic_json(Path(job_file).parent/f'worker_{rank}_timing.json',
            {'started':started,'ended':time.time(),'completed':completed,
             'assigned':len(payload['jobs'][rank::world_size]),'gpu':gpu})
