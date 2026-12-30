"""One command convention and observation contract for all continuation choices."""
from __future__ import annotations
import numpy as np
from ..envs.perturbations import ActionDelay
from ..plan import seed_for

CAMERAS=('agentview_image','robot0_eye_in_hand_image')


def copy_obs(obs):
    return {k:np.asarray(v).copy() for k,v in obs.items()}


def execute(env, delay, proposed):
    clipped=env.clip_action(np.asarray(proposed,dtype=np.float32))
    applied=delay.push(clipped)
    obs,success,info=env.step(applied)
    return obs,bool(success),info,clipped,applied


def remainder(trace,cut,minimum=8):
    index=int(np.searchsorted(trace['chunk_steps'],cut,side='left')-1)
    if index<0:raise ValueError('Prefix must follow an already-generated plan')
    offset=int(cut-trace['chunk_steps'][index])
    old=np.clip(trace['chunk_action_predictions'][index,offset:],-1,1).astype(np.float32)
    if len(old)<minimum:raise ValueError('Insufficient unexecuted old-plan predictions')
    return old.copy(),index,offset


def replay_prefix(env,trace,record,condition,cut):
    obs,info=env.reset(record['state_id'],record['environment_seed'],condition)
    if not np.allclose(info['initial_state'],trace['initial_state'],rtol=0,atol=1e-8):
        raise ValueError('Source initial state no longer reproduces')
    for key,saved in zip(CAMERAS,('initial_agentview','initial_wristview')):
        if not np.array_equal(obs[key],trace[saved]):raise ValueError('Source initial image differs')
    if not 0<cut<=len(trace['applied_actions']):raise ValueError('Invalid prefix boundary')
    previous=copy_obs(obs); queue=ActionDelay(condition.delay_steps,scope=condition.delay_scope)
    seen_success=False
    for boundary in range(1,cut+1):
        expected=queue.push(env.clip_action(trace['proposed_actions'][boundary-1]))
        applied=trace['applied_actions'][boundary-1]
        if not np.array_equal(expected,applied):raise ValueError('Source FIFO does not reproduce')
        # Applied actions already passed the source queue: no second delay.
        obs,success,_=env.step(applied);seen_success|=bool(success)
        if boundary==max(0,cut-8):previous=copy_obs(obs)
    if not np.allclose(env.state(),trace['state_history'][cut],rtol=0,atol=1e-7):
        raise ValueError('Matched prefix replay differs; keep these cases separate')
    return obs,previous,queue,seen_success


def distance(a,b):
    d=np.asarray(a,float)-np.asarray(b,float)
    if d.ndim!=2 or d.shape[1]!=7 or not np.isfinite(d).all():raise ValueError('Invalid action plans')
    return float(np.mean(d[:,:3]**2)+np.mean(d[:,3:6]**2)+.1*np.mean(d[:,6]**2))


def candidates(policy,obs,task,old,history,names,seed,sampling,proposals=2,*,alignment_steps=0,arrival_actions=None):
    old=np.clip(old,-1,1).astype(np.float32)
    if len(old)<8:raise ValueError('Eight old commands are required')
    fresh=[np.clip(policy.propose(obs,task,seed_for(seed,k),sampling)[0],-1,1) for k in range(proposals)]
    nearest=min(range(proposals),key=lambda k:distance(old[:8],fresh[k][:8]))
    hold=np.zeros((8,7),np.float32);hold[:,-1]=history[-1,-1] if len(history) else -1.
    release=hold.copy();release[:,-1]=-1.
    backtrack=hold.copy()
    if len(history):
        back=np.asarray(history[-8:][::-1]);backtrack[:len(back),:6]=-back[:,:6]
    if type(alignment_steps) is not int or not 0<=alignment_steps<=24:raise ValueError('Invalid prediction time offset')
    choices={'continue':old[:8],'replan':fresh[0][:8],'consistent':fresh[nearest][:8],
             'hold':hold,'release':release,'dwell_hold':hold,'backtrack':backtrack,
             'hold_target':np.zeros_like(hold),'dwell_hold_target':np.zeros_like(hold)}
    if {'arm_only','gripper_only'} & set(names):
        from .components import component_plans, COMPONENT_NAMES
        choices.update(zip(COMPONENT_NAMES, component_plans(old[:8], fresh[0][:8])))
    if {'arm_quarter','arm_half'} & set(names):
        from ..envs.commands import amplitude_plans, DOSE_NAMES
        choices.update(zip(DOSE_NAMES, amplitude_plans(old[:8], fresh[0][:8])))
    if 'replan_aligned' in names:
        if len(fresh[0])<alignment_steps+8:raise ValueError('Prediction does not cover aligned execution window')
        choices['replan_aligned']=fresh[0][alignment_steps:alignment_steps+8]
    if 'arrival' in names:
        if arrival_actions is None:raise ValueError('Arrival diagnostic requires the observation at execution time')
        arrival=np.asarray(arrival_actions,dtype=np.float32)
        if arrival.ndim!=2 or arrival.shape[1]!=7 or len(arrival)<8 or not np.isfinite(arrival).all():raise ValueError('Invalid arrival prediction')
        choices['arrival']=np.clip(arrival[:8],-1,1)
    return np.stack([choices[n] for n in names]),np.stack(fresh),nearest


def proprio(obs):
    a=np.concatenate([np.asarray(obs[k]).ravel() for k in
                      ('robot0_joint_pos','robot0_gripper_qpos','robot0_eef_pos')]).astype(np.float32)
    if a.shape!=(12,) or not np.isfinite(a).all():raise ValueError('Expected Panda proprioception')
    return a


def visible_inputs(obs,previous,old,plans,pending,history,cut,horizon,wait=0,delay_mask=None):
    images=np.stack([previous[CAMERAS[0]],previous[CAMERAS[1]],obs[CAMERAS[0]],obs[CAMERAS[1]]])
    if images.shape!=(4,128,128,3) or images.dtype!=np.uint8:raise ValueError('Invalid RGB history')
    q=np.zeros((8,7),np.float32);mask=np.zeros(8,np.float32)
    if len(pending)>8:raise ValueError('At most eight pending commands are supported')
    component_mask=np.ones(7,dtype=bool) if delay_mask is None else np.asarray(delay_mask,dtype=bool).copy()
    if component_mask.shape!=(7,):raise ValueError("Invalid delayed component mask")
    if not len(pending):component_mask[:]=False
    q[:len(pending)]=np.where(component_mask,pending,0);mask[:len(pending)]=1
    past=np.zeros((8,7),np.float32)
    if len(history):past[-len(history[-8:]):]=history[-8:]
    shared=np.concatenate([proprio(previous),proprio(obs),old[:8].ravel(),q.ravel(),mask,component_mask,
                           past.ravel(),[cut/horizon,wait/20,len(pending)/8]])
    numeric=np.stack([np.r_[shared,x.ravel()] for x in plans]).astype(np.float32)
    if not np.isfinite(numeric).all():raise ValueError('Nonfinite visible features')
    return images,numeric


def encoded_context(policy,obs,previous,task,view):
    current=copy_obs(obs);past=copy_obs(previous)
    if view=='stale':
        for key in CAMERAS:current[key]=past[key].copy()
    elif view=='blind':
        for key in CAMERAS:
            current[key]=np.zeros_like(current[key]);past[key]=np.zeros_like(past[key])
    elif view!='current':raise ValueError('Unknown vision condition')
    # Frozen task-conditioned VLA representation; no object ground truth or suffix outcome.
    a=policy.context(current,task).cpu().numpy().ravel()
    b=policy.context(past,task).cpu().numpy().ravel()
    result=np.r_[a,b].astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite frozen representation')
    return result
