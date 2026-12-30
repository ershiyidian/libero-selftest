"""Evaluate a learned, executable plan replacement from ordinary episode starts."""
from collections import deque
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import yaml
from ..config import load_config,experiment_from_dict
from ..io import read_json,atomic_json,atomic_npz,write_jsonl,read_jsonl
from ..plan import make_plan,seed_for
from ..envs.perturbations import ActionDelay
from .assets import current_assets,file_record
from .core import copy_obs,candidates,visible_inputs,encoded_context,execute


def load_deployment(path):
    path=Path(path).expanduser().resolve();raw=yaml.safe_load(path.read_text())
    allowed={'config','output_dir','methods','decision_steps','proposals','preserve_schedule','candidate_names','command_semantics','record_control'}
    if set(raw)-allowed:raise ValueError('Unknown deployment fields')
    for key in ('config','output_dir'):raw[key]=str((path.parent/Path(raw[key]).expanduser()).resolve())
    if type(raw.get('preserve_schedule',False)) is not bool:raise ValueError('preserve_schedule must be boolean')
    raw.setdefault('decision_steps',[20]);raw.setdefault('proposals',2)
    if type(raw['proposals']) is not int or raw['proposals']<1:raise ValueError('Positive proposal count required')
    if not raw['decision_steps'] or any(type(x) is not int or x<1 for x in raw['decision_steps']):raise ValueError('Positive decision boundaries required')
    if raw['decision_steps']!=sorted(set(raw['decision_steps'])) or any(b-a<8 for a,b in zip(raw['decision_steps'],raw['decision_steps'][1:])):raise ValueError('Decision boundaries must be distinct and at least eight commands apart')
    candidate_names=raw.get('candidate_names',['continue','replan','consistent'])
    if not isinstance(candidate_names,list) or not candidate_names or candidate_names[0]!='continue' or len(set(candidate_names))!=len(candidate_names) or set(candidate_names)-{'continue','replan','consistent','arm_only','gripper_only','arm_quarter','arm_half'}:
        raise ValueError('Distinct executable candidates beginning with continue required')
    raw.setdefault('command_semantics','raw');raw.setdefault('record_control',False)
    if raw['command_semantics'] not in {'raw','panda_sign'} or type(raw['record_control']) is not bool:raise ValueError('Unknown command semantics or recording switch')
    if raw['command_semantics']=='panda_sign' and not raw['record_control']:raise ValueError('Effective-command deployment records actual control state')
    names=[]
    for method in raw['methods']:
        if set(method)-{'name','mode','weights','minimum_advantage','edit_penalty'}:raise ValueError('Unknown method fields')
        if method['mode'] not in {'native','sham','continue','replan','consistent','arm_only','gripper_only','arm_quarter','arm_half','learned'}:raise ValueError('Unsupported deployment method')
        threshold=method.get('minimum_advantage',0.)
        if not isinstance(threshold,(float,int)) or isinstance(threshold,bool) or not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('minimum_advantage must be a finite probability-difference threshold in [0,1]')
        penalty=method.get('edit_penalty',0.)
        if not isinstance(penalty,(float,int)) or isinstance(penalty,bool) or not np.isfinite(penalty) or not 0<=penalty<=1:raise ValueError('edit_penalty must be in [0,1]')
        if penalty and method['mode']!='learned':raise ValueError('Edit utility requires a learned score')
        if method['mode'] not in {'native','sham','learned'} and method['mode'] not in candidate_names:raise ValueError('Fixed method absent from candidate pool')
        if method['mode']!='learned' and threshold:raise ValueError('Advantage threshold applies only to a learned paired head')
        if method['mode']=='learned':method['weights']=str((path.parent/Path(method['weights'])).resolve())
        import re
        if not re.fullmatch(r'[A-Za-z0-9_-]+',method['name']):raise ValueError('Use simple method identifiers')
        names.append(method['name'])
    if not names or len(set(names))!=len(names):raise ValueError('Distinct method names required')
    cfg=load_config(raw['config'])
    if raw['decision_steps'][-1]>=cfg.horizon:raise ValueError('Decision boundary must precede the episode horizon')
    if cfg.executed_actions_per_chunk!=8 or any(x.mode!='none' for x in cfg.interventions):raise ValueError('Use H8 free-sampling configuration')
    if max(c.delay_steps for c in cfg.conditions)>8:raise ValueError('Too many pending commands')
    return raw,cfg


def run_episode(cfg,env,policy,job,method,steps,proposals,scorer=None,*,preserve_schedule=False,candidate_names=None,command_semantics='raw',record_control=False):
    from .stream import snapshot, equal, synchronize
    from .learning import decision_scores, choose_scores
    from .choices import representatives
    candidate_names=list(candidate_names or ['continue','replan','consistent'])
    condition=next(c for c in cfg.conditions if c.name==job.condition)
    obs,reset=env.reset(job.state_id,job.environment_seed,condition)
    if scorer is not None and 'panda_sign' in (scorer[-1].get('feature_semantics'),scorer[-1].get('candidate_semantics')):
        from ..envs.commands import command_profile
        if command_profile(env)['effective_semantics']!='panda_sign':raise ValueError('Saved feature semantics differ from runtime gripper')
    initial_images=np.stack([obs['agentview_image'],obs['robot0_eye_in_hand_image']]).copy()
    policy.reset(job.policy_seed,cfg.sampling)
    delay=ActionDelay(condition.delay_steps,scope=condition.delay_scope)
    observations=deque([copy_obs(obs)],maxlen=9)
    control=None
    if record_control:
        from ..envs.commands import ControlTrace
        control=ControlTrace(env,command_semantics)
    proposed=[];applied=[];eef=[];flags=[];decisions=[];decision_inputs=[];chunk_steps=[]
    replacement=deque();last_plan=None;last_plan_step=None;resume_seed=None
    proposal_calls=0;native_calls=0;selection_context_calls=0
    proposal_seconds=0.;context_seconds=0.;scorer_seconds=0.;total_decision_seconds=0.;native_seconds=0.;environment_seconds=0.
    started=time.perf_counter()
    for step in range(cfg.horizon):
        if step in steps and method['mode']!='native':
            if last_plan is None:raise ValueError('Live policy did not retain its full plan')
            old=np.clip(last_plan[step-last_plan_step:],-1,1)
            if len(old)<8:raise ValueError('Insufficient remaining old plan at declared decision')
            before=snapshot(policy)
            synchronize(policy);decision_begin=time.perf_counter();start=time.perf_counter()
            ps=seed_for(job.policy_seed,97,step)
            plans,fresh,nearest=candidates(policy,obs,job.task_id,old,np.asarray(applied),
                                           candidate_names,ps,cfg.sampling,proposals)
            synchronize(policy);proposal_time=time.perf_counter()-start
            proposal_seconds+=proposal_time;proposal_calls+=proposals
            images,numeric=visible_inputs(obs,observations[0],old,plans,delay.snapshot(),np.asarray(applied),step,cfg.horizon,delay_mask=delay.mask)
            scores=None;context_time=0.;score_time=0.;selected=None
            if method['mode'] in {'learned','sham'}:
                start=time.perf_counter()
                view=scorer[-1]['view'] if scorer is not None else 'current'
                context=encoded_context(policy,obs,observations[0],job.task_id,view)
                selection_context_calls+=2;synchronize(policy);context_time=time.perf_counter()-start
                context_seconds+=context_time
                if method['mode']=='learned':
                    model,mean,scale,meta=scorer
                    x=np.concatenate([np.repeat(context[None],len(candidate_names),axis=0),numeric],axis=1)
                    start=time.perf_counter();scores=decision_scores(model,x,mean,scale,meta)
                    mapping=representatives(plans)[None] if meta.get('deduplicate',False) else None
                    if meta['candidates']!=candidate_names:raise ValueError('Scorer candidate contract differs')
                    from .selection import choose_edit
                    choice,_=choose_edit(scores,plans,candidate_names,meta.get('objective','absolute_bce'),
                        method.get('minimum_advantage',0.),method.get('edit_penalty',0.),meta.get('candidate_semantics') or command_semantics)
                    selected=int(choice[0])
                    score_time=time.perf_counter()-start;scorer_seconds+=score_time
            if method['mode']=='sham':
                # Candidate/context work has no physical or stochastic side effect.
                if not equal(before,snapshot(policy)):raise ValueError('Sham changed the native policy stream or queue')
                replaced=0
            else:
                if selected is None:selected=candidate_names.index(method['mode'])
                replaced=(len(policy.queue) or 8) if preserve_schedule else 8
                replacement=deque(a.copy() for a in plans[selected,:replaced])
                if preserve_schedule:
                    policy.queue.clear();resume_seed=None
                else:resume_seed=seed_for(job.policy_seed,98,step)
                if selected!=0:
                    selected_name=candidate_names[selected]
                    if selected_name in {'arm_only','gripper_only','arm_quarter','arm_half'}:
                        last_plan=old.copy();last_plan[:8]=plans[selected]
                    else:
                        last_plan=fresh[nearest if selected_name=='consistent' else 0].copy()
                    last_plan_step=step
            elapsed=time.perf_counter()-decision_begin;total_decision_seconds+=elapsed
            decisions.append({'step':step,'selected':selected,'scores':scores.tolist() if scores is not None else None,
                              'proposal_seed':ps,'proposal_seconds':proposal_time,'context_seconds':context_time,
                              'scorer_seconds':score_time,'decision_seconds':elapsed,
                              'selection_seconds':context_time+score_time,'nearest_proposal':nearest,
                              'replacement_steps':replaced,'native_queue_length_before':len(before['queue']),
                              'sham_state_unchanged':method['mode']=='sham'})
            decision_inputs.append(plans)
        if replacement:
            command=replacement.popleft()
            if not replacement and resume_seed is not None:
                policy.reset(resume_seed,cfg.sampling);policy.first_call=False
        else:
            synchronize(policy);start=time.perf_counter()
            command,chunk=policy.act(obs,job.task_id,step)
            synchronize(policy);native_seconds+=time.perf_counter()-start
            if chunk is not None:
                last_plan=chunk.full_actions.copy();last_plan_step=step;native_calls+=1;chunk_steps.append(step)
        start=time.perf_counter()
        obs,success,info,clipped,actual=execute(env,delay,command);environment_seconds+=time.perf_counter()-start
        proposed.append(np.asarray(command).copy());applied.append(actual.copy());flags.append(success)
        eef.append(np.asarray(obs['robot0_eef_pos']).copy());observations.append(copy_obs(obs))
        if control is not None:control.update()
        if success:break
    summary={'success':bool(any(flags)),'end_reason':'success' if any(flags) else 'horizon','steps':len(applied),
             'method':method['name'],'mode':method['mode'],'composed_plan':method['mode'] not in {'native','sham'},
             'wall_seconds':time.perf_counter()-started,'reset_seconds':reset['reset_seconds'],
             'native_chunk_calls':native_calls,'candidate_proposal_calls':proposal_calls,
             'selection_context_calls':selection_context_calls,'decisions':decisions,
             'native_policy_seconds':native_seconds,'candidate_generation_seconds':proposal_seconds,
             'selection_context_seconds':context_seconds,'scorer_seconds':scorer_seconds,
             'total_decision_seconds':total_decision_seconds,'environment_seconds':environment_seconds,
             'preserve_native_schedule':preserve_schedule,'native_chunk_steps':chunk_steps,
             'candidate_names':candidate_names,'minimum_advantage':method.get('minimum_advantage',0.),
             'edit_penalty':method.get('edit_penalty',0.),
             'decision_steps_planned':steps,'task_id':job.task_id,'state_id':job.state_id,'repeat_id':job.repeat_id,
             'environment_seed':job.environment_seed,'policy_seed':job.policy_seed,'condition':job.condition,
             'checkpoint':job.checkpoint,'intervention':'free','suite':cfg.suite,
             'controller_note':'Frozen proposals plus discrete plan replacement. Sham preserves queue and RNG. Costs are separate; model compute does not advance simulator time.'}
    if scorer is not None and method['mode']=='learned':
        sm=scorer[-1]
        summary['scorer']={k:sm.get(k) for k in ('objective','architecture','hidden','view','seed','train_states','validation_states','feature_semantics','candidate_semantics')}
    trace={'proposed_actions':np.stack(proposed),'applied_actions':np.stack(applied),'eef_positions':np.stack(eef),
           'success_flags':np.asarray(flags,dtype=bool),'initial_state':reset['initial_state'],'initial_images':initial_images,
           'final_state':env.state(),'native_chunk_steps':np.asarray(chunk_steps,dtype=np.int64),
           'decision_candidate_plans':np.asarray(decision_inputs,dtype=np.float32).reshape(-1,len(candidate_names),8,7)}
    if control is not None:
        from ..envs.commands import effective_commands
        summary['control_profile']=control.profile
        trace.update(control.arrays())
        trace['effective_applied_commands']=effective_commands(trace['applied_actions'],control.profile['effective_semantics'])
    summary['command_semantics']=command_semantics
    return summary,trace



def check_saved_deployment(root,index,job,method):
    """A completion marker is valid only with measured, matching numerical data."""
    jid=f'episode_{index:07d}';path=Path(root)/'episodes'/(jid+'.json')
    if not path.is_file():return False
    saved=read_json(path)
    if saved.get('index')!=index or saved.get('method')!=method['name']:
        raise ValueError('Saved deployment identity differs')
    for key in ('task_id','state_id','repeat_id','environment_seed','policy_seed','condition','checkpoint'):
        if saved.get(key)!=getattr(job,key):raise ValueError('Saved deployment case differs: '+key)
    n=saved.get('steps')
    if type(n) is not int or n<1 or type(saved.get('success')) is not bool:
        raise ValueError('Invalid deployment summary')
    with np.load(Path(root)/'trajectories'/(jid+'.npz'),allow_pickle=False) as d:
        if d['applied_actions'].shape!=(n,7) or d['proposed_actions'].shape!=(n,7):
            raise ValueError('Saved deployment action trace is incomplete')
        if d['success_flags'].shape!=(n,) or d['success_flags'].dtype.kind!='b':
            raise ValueError('Invalid deployment success flags')
        if bool(d['success_flags'].any())!=saved['success']:
            raise ValueError('Deployment success and measured flags disagree')
        if any(d[k].dtype.kind in 'fc' and not np.isfinite(d[k]).all() for k in d.files):
            raise ValueError('Nonfinite deployment trace')
    return True

def worker(spec_path,rank,world_size,gpu):
    from ..runtime import select_gpu,configure_torch
    select_gpu(gpu)
    from ..assets import load_language
    from ..policies.quest import QuestPolicy
    from ..envs.libero import LiberoEnvironment
    from .learning import load_model
    raw,cfg=load_deployment(spec_path);configure_torch(cfg,cfg.seed)
    root=Path(raw['output_dir']);jobs=make_plan(cfg);methods=raw['methods']
    declared=read_json(root/'deployment.json')
    if declared['spec']!=raw or declared['experiment']!=cfg.serializable():raise ValueError('Worker deployment settings differ')
    if declared['source_assets']!={cp.name:current_assets(cfg,cp.name) for cp in cfg.checkpoints}:raise ValueError('Deployment model assets changed')
    if declared['scorer_files']!={m['name']:file_record(m['weights']) for m in methods if m['mode']=='learned'}:raise ValueError('Scorer changed after launch')
    embeddings=load_language(cfg);policy=None;env=None;cp=None;task=None;loaded={}
    try:
        for i,job in enumerate(jobs):
            for m,method in enumerate(methods):
                index=i*len(methods)+m
                if index%world_size!=rank:continue
                jid=f'episode_{index:07d}';path=root/'episodes'/(jid+'.json')
                if check_saved_deployment(root,index,job,method):continue
                if cp!=job.checkpoint:
                    policy=QuestPolicy(cfg,cfg.checkpoint(job.checkpoint).path,embeddings);policy.model.requires_grad_(False);cp=job.checkpoint
                if task!=job.task_id:
                    if env is not None:env.close()
                    env=LiberoEnvironment(cfg,job.task_id);task=job.task_id
                scorer=None
                if method['mode']=='learned':
                    if method['weights'] not in loaded:loaded[method['weights']]=load_model(method['weights'])
                    scorer=loaded[method['weights']];meta=scorer[-1]
                    if current_assets(cfg,job.checkpoint)!=meta['source_assets']:raise ValueError('Deployed scorer uses a different feature-model identity')
                    if meta['candidates']!=raw.get('candidate_names',['continue','replan','consistent']):raise ValueError('Deployment candidate contract differs from scorer')
                    if [job.task_id,job.state_id] in meta['train_states']+meta['validation_states']:raise ValueError('Deployment test state overlaps scorer fitting')
                try:
                    summary,trace=run_episode(cfg,env,policy,job,method,raw['decision_steps'],raw['proposals'],scorer,preserve_schedule=raw.get('preserve_schedule',False),candidate_names=raw.get('candidate_names'),command_semantics=raw.get('command_semantics','raw'),record_control=raw.get('record_control',False))
                    atomic_npz(root/'trajectories'/(jid+'.npz'),**trace)
                    atomic_json(path,{**summary,'index':index,'episode_id':jid,'record_kind':'plan_repair_v4'})
                    print(jid,method['name'],summary['success'],flush=True)
                except Exception as exc:
                    atomic_json(root/'errors'/(jid+'.json'),{'error':repr(exc),'traceback':traceback.format_exc()});raise
    finally:
        if env is not None:env.close()


def launch(spec_path,gpus):
    import fcntl
    from ..processes import run_processes
    from ..monitor import GPUMonitor
    raw,cfg=load_deployment(spec_path);root=Path(raw['output_dir']);root.mkdir(parents=True,exist_ok=True)
    if not gpus or len(set(gpus))!=len(gpus) or any(g<0 for g in gpus):raise ValueError('Distinct GPU IDs required')
    with (root/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expected={'spec':raw,'experiment':cfg.serializable(),
                  'source_assets':{cp.name:current_assets(cfg,cp.name) for cp in cfg.checkpoints},
                  'scorer_files':{m['name']:file_record(m['weights']) for m in raw['methods'] if m['mode']=='learned'}}
        if (root/'deployment.json').exists() and read_json(root/'deployment.json')!=expected:raise ValueError('Deployment configuration changed')
        atomic_json(root/'deployment.json',expected)
        cmds=[([sys.executable,'-u','-m','vla_branch_lab','repair-worker','--spec',str(Path(spec_path).resolve()),'--rank',str(i),'--world-size',str(len(gpus)),'--gpu',str(g)],root/'logs'/f'worker_{i}.log') for i,g in enumerate(gpus)]
        with GPUMonitor(root/'telemetry',gpus,2):run_processes(cmds)


def report(root,output=None):
    from .deployment_report import deployment_report
    return deployment_report(root,output)
