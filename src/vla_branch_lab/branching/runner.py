"""Execute physical suffixes after a verified common history."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from ..config import load_config
from ..io import atomic_json,atomic_npz,read_json,read_jsonl
from .spec import load_spec
from .assets import current_assets,prepared_assets
from .core import replay_prefix,execute,CAMERAS
from .persistence import flag_metrics


def continue_episode(env,policy,obs,delay,metadata,arrays,candidate,suffix_seed,cfg,spec):
    """Only the first eight newly issued commands differ; queued commands are preserved."""
    policy.reset(suffix_seed,cfg.sampling)
    policy.first_call=False
    actions=arrays['plans'][candidate]
    name=spec.candidates[candidate]
    pending_at_start=delay.snapshot()
    proposed=[];applied=[];states=[env.state().copy()];successes=[];positions=[]
    policy_calls=0;waiting_steps=0;candidate_steps=0
    post=metadata['post_success']; wait=metadata['wait']; cut=metadata['cut']
    limit=spec.followup_steps if post else cfg.horizon-cut
    if limit is None or limit<1:raise ValueError('No remaining continuation budget')
    recorder=None
    if getattr(spec,'record_objects',False):
        from .recording import SuffixRecorder
        recorder=SuffixRecorder(env,cfg.recording,getattr(cfg,'control_hz',20))
    control=None
    if getattr(spec,'record_control',False):
        from ..envs.commands import ControlTrace
        control=ControlTrace(env,spec.command_semantics)
    dwell_count=0;dwell_decision=None;dwell_command=None
    began=time.perf_counter()
    for local_step in range(limit):
        if name=='arrival' and local_step==wait:
            if not np.allclose(env.state(),arrays['arrival_state'],atol=1e-7,rtol=0):raise ValueError('Arrival observation state does not reproduce')
            if not np.array_equal(np.stack([obs[k] for k in CAMERAS]),arrays['arrival_images']):raise ValueError('Arrival observation images do not reproduce')
        if post and name in {'dwell_hold','dwell_hold_target'} and dwell_command is not None:
            command=dwell_command
        elif post and name in {'continue','dwell_hold','dwell_hold_target'}:
            left=max(0,8-metadata['plan_offset'])
            if local_step<left:
                command=arrays['old_remainder'][local_step]
            else:
                command,chunk=policy.act(obs,metadata['task_id'],cut+local_step)
                policy_calls+=int(chunk is not None)
        elif local_step<wait:
            command=arrays['old_remainder'][local_step];waiting_steps+=1
        elif local_step-wait<8 or (post and name in {'hold','release','hold_target'}):
            command=actions[min(local_step-wait,7)];candidate_steps+=1
        else:
            command,chunk=policy.act(obs,metadata['task_id'],cut+local_step)
            policy_calls+=int(chunk is not None)
        obs,success,info,clipped,actual=execute(env,delay,command)
        proposed.append(np.asarray(command).copy());applied.append(actual.copy())
        states.append(env.state().copy());positions.append(np.asarray(obs['robot0_eef_pos']).copy())
        successes.append(success)
        if recorder is not None:
            recorder.update(obs)
        if control is not None:control.update()
        if post and name in {'dwell_hold','dwell_hold_target'} and dwell_decision is None:
            dwell_count=dwell_count+1 if success else 0
            if dwell_count >= spec.dwell_steps:
                dwell_decision=local_step+1
                dwell_command=np.zeros(7,dtype=np.float32);dwell_command[6]=0. if name=='dwell_hold_target' else clipped[6]
        if success and not post:break
    summary={'success':bool(successes[-1] if post else any(successes)),
             'all_observed_steps_successful':bool(all(successes)),'final_success':bool(successes[-1]),'success_fraction':float(np.mean(successes)),
             'post_success_followup':post,'steps':len(applied),'suffix_policy_calls':policy_calls,
             'waiting_steps':waiting_steps,'candidate_steps':candidate_steps,
             'wall_seconds':time.perf_counter()-began,'task_predicate':'LIBERO check_success',
             'pending_at_start':pending_at_start.tolist(),'queue_scope':delay.scope,
             'first_success_local_step':next((i+1 for i,x in enumerate(successes) if x),None),
             'first_unsuccessful_local_step':next((i+1 for i,x in enumerate(successes) if not x),None)}
    summary.update(flag_metrics(np.asarray(successes,dtype=bool),getattr(cfg,"control_hz",20)))
    if post:summary['success_flags']=list(map(bool,successes))
    if name in {'dwell_hold','dwell_hold_target'}:
        after=np.asarray(successes[dwell_decision:] if dwell_decision is not None else [],dtype=bool)
        summary.update(dwell_decision_local_step=dwell_decision,dwell_required_steps=spec.dwell_steps,
                       dwell_observation_source='LIBERO predicate: privileged diagnostic, not a visual deployment detector',
                       post_dwell_observed_steps=len(after),
                       post_dwell_success_fraction=float(after.mean()) if len(after) else None,
                       dwell_rule='Consecutive post-action predicate boundaries, then issue zero-delta hold; preserve pending FIFO; finish observation horizon.')
    summary['arrival_observation_is_diagnostic']=name=='arrival'
    trace={'proposed_actions':np.stack(proposed),'applied_actions':np.stack(applied),
           'state_history':np.stack(states),'success_flags':np.asarray(successes,dtype=bool),
           'eef_positions':np.stack(positions),'pending_at_start':pending_at_start,
           'pending_at_end':delay.snapshot()}
    if recorder is not None:
        summary.update(recorder.summary())
        trace.update(recorder.arrays())
    if control is not None:
        from ..envs.commands import effective_commands
        trace.update(control.arrays())
        trace['effective_applied_commands']=effective_commands(trace['applied_actions'],control.profile['effective_semantics'])
        summary['control_profile']=control.profile
    summary['gripper_strategy']=('hold_internal_target' if name in {'hold_target','dwell_hold_target'} else
                                  'repeat_direction' if name in {'hold','dwell_hold'} else 'policy_or_script')
    return summary,trace


def check_result(root,job):
    path=root/'outcomes'/(job['job_id']+'.json')
    if not path.exists():return False
    row=read_json(path)
    if any(row.get(k)!=v for k,v in job.items()):raise ValueError('Stored continuation identity changed')
    with np.load(root/'suffix_traces'/(job['job_id']+'.npz'),allow_pickle=False) as data:
        n=row['steps']
        if type(row.get('success')) is not bool or type(n) is not int or n<1:raise ValueError('Invalid suffix summary')
        if data['applied_actions'].shape!=(n,7) or data['proposed_actions'].shape!=(n,7) or data['success_flags'].shape!=(n,):raise ValueError('Corrupt suffix arrays')
        if data['success_flags'].dtype.kind!='b':raise ValueError('Success flags must be measured booleans')
        actual=bool(data['success_flags'][-1] if row.get('post_success_followup') else data['success_flags'].any())
        if row['success']!=actual:raise ValueError('Suffix outcome and physical flags disagree')
        if data['state_history'].shape[0]!=n+1:raise ValueError('Incomplete state boundaries')
        if 'pending_at_start' in data and row.get('queue_scope') is not None:
            from ..envs.perturbations import ActionDelay
            queue=ActionDelay(len(data['pending_at_start']),scope=row['queue_scope']);queue.restore(data['pending_at_start'])
            expected=np.stack([queue.push(np.clip(a,-1,1)) for a in data['proposed_actions']])
            if not np.array_equal(expected,data['applied_actions']):raise ValueError('Saved suffix FIFO disagrees with applied commands')
            if 'pending_at_end' in data and not np.array_equal(queue.snapshot(),data['pending_at_end']):raise ValueError('Saved suffix terminal queue differs')
        for key in data.files:
            if data[key].dtype.kind in 'fc' and not np.isfinite(data[key]).all():raise ValueError('Nonfinite suffix array')
    return True


def worker(spec_path,rank,world_size,gpu):
    from ..runtime import select_gpu,configure_torch
    select_gpu(gpu)
    from ..assets import load_language,environment_info
    from ..policies.quest import QuestPolicy
    from ..envs.libero import LiberoEnvironment
    spec=load_spec(spec_path);cfg=load_config(spec.config);configure_torch(cfg,spec.seed)
    root=Path(spec.output_dir)
    from .spec import normalized_spec
    stored_spec=normalized_spec(read_json(root/'fork.json')['spec'])
    if stored_spec!=spec.serializable():raise ValueError('Prepared spec changed')
    if read_json(root/'fork.json')['source_config'] != cfg.serializable():
        raise ValueError('Prepared source physics/configuration changed; do not collect on a different source protocol')
    if current_assets(cfg,spec.checkpoint)!=prepared_assets(root):raise ValueError('Frozen model or embedding assets changed after preparation')
    jobs=read_jsonl(root/'plan.jsonl');policy=QuestPolicy(cfg,cfg.checkpoint(spec.checkpoint).path,load_language(cfg))
    policy.model.requires_grad_(False);policies={spec.checkpoint:policy};env=None;task=None
    if (root/'handoff.json').exists():
        from .assets import file_record
        model_files=read_json(root/'handoff.json')['model_files']
        for name,record in model_files.items():
            if file_record(record['path'])!=record:raise ValueError('A handoff model changed after proposals were generated')
            if name==spec.checkpoint and record['path']==str(Path(cfg.checkpoint(name).path).resolve()):continue
            policies[name]=QuestPolicy(cfg,record['path'],load_language(cfg));policies[name].model.requires_grad_(False)
    atomic_json(root/'workers'/f'worker_{rank}.json',environment_info())
    try:
        for job in jobs:
            if job['index']%world_size!=rank or check_result(root,job):continue
            meta=read_json(root/'prefixes'/(job['prefix_id']+'.json'))
            record=read_json(Path(meta['source_run'])/'episodes'/(meta['source_episode']+'.json'))
            with np.load(Path(meta['source_run'])/'trajectories'/(meta['source_episode']+'.npz'),allow_pickle=False) as d:
                source={k:d[k] for k in d.files}
            with np.load(root/'prefixes'/(job['prefix_id']+'.npz'),allow_pickle=False) as d:
                arrays={k:d[k] for k in d.files}
            if task!=meta['task_id']:
                if env is not None:env.close()
                env=LiberoEnvironment(cfg,meta['task_id']);task=meta['task_id']
            condition=next(c for c in cfg.conditions if c.name==meta['condition'])
            try:
                begin=time.perf_counter()
                obs,previous,delay,seen=replay_prefix(env,source,record,condition,meta['cut'])
                if not np.allclose(env.state(),arrays['expected_state'],rtol=0,atol=1e-7):raise ValueError('Prefix prepared and replayed states differ')
                if not np.array_equal(delay.snapshot(),arrays['pending']):raise ValueError('Pending commitments differ')
                replay_seconds=time.perf_counter()-begin
                receiver=meta.get('continuation_checkpoint',spec.checkpoint)
                row,trace=continue_episode(env,policies[receiver],obs,delay,meta,arrays,job['candidate'],job['suffix_seed'],cfg,spec)
                row.update({**job,'candidate_name':spec.candidates[job['candidate']],
                            'task_id':meta['task_id'],'state_id':meta['state_id'],'condition':meta['condition'],
                            'split':spec.split,'wait':meta['wait'],'cut':meta['cut'],
                            'prefix_replay_steps':meta['cut'],'prefix_replay_seconds':replay_seconds})
                for key in ('proposal_id','proposal_seed','matched_parent_id','origin_prefix','chunk_phase'):
                    if key in meta:row[key]=meta[key]
                atomic_npz(root/'suffix_traces'/(job['job_id']+'.npz'),**trace)
                atomic_json(root/'outcomes'/(job['job_id']+'.json'),row)
                (root/'errors'/(job['job_id']+'.json')).unlink(missing_ok=True)
                print(f"{job['job_id']} {row['candidate_name']} success={row['success']} steps={row['steps']}",flush=True)
            except Exception as exc:
                atomic_json(root/'errors'/(job['job_id']+'.json'),{**job,'error':repr(exc),'traceback':traceback.format_exc()});raise
    finally:
        if env is not None:env.close()


def launch(spec_path,gpus):
    from ..processes import run_processes
    from ..monitor import GPUMonitor
    import fcntl
    if not gpus or len(set(gpus))!=len(gpus) or any(g<0 for g in gpus):raise ValueError('Distinct physical GPU IDs required')
    spec=load_spec(spec_path);root=Path(spec.output_dir)
    jobs=read_jsonl(root/'plan.jsonl')
    if not jobs:raise ValueError('Prepare prefixes before launching')
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        commands=[([sys.executable,'-u','-m','vla_branch_lab','fork-worker','--spec',str(Path(spec_path).resolve()),
                    '--rank',str(rank),'--world-size',str(len(gpus)),'--gpu',str(gpu)],root/'logs'/f'worker_{rank}.log') for rank,gpu in enumerate(gpus)]
        with GPUMonitor(root/'telemetry',gpus,2):run_processes(commands)
