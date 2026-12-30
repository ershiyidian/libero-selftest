from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import os
import numpy as np
from .collision_geometry import object_finger_gaps
from .initial_states import environment_config
from .mechanism_prepare import write_csv


def set_recorded_state(env,state):
    env.env.sim.set_state_from_flattened(np.asarray(state))
    env.env.sim.forward()


def body_pose(env,name):
    data=env.env.sim.data
    body=int(env.env.env.obj_body_id[name])
    return np.asarray(data.body_xpos[body]).copy(),np.asarray(data.body_xquat[body]).copy()


def angle(q0,q1):
    return float(2*np.arccos(np.clip(abs(float(np.dot(q0,q1))),0,1)))


def first_closing(data):
    changed=np.linalg.norm(np.diff(data['gripper_target_history'],axis=0),axis=1)>1e-9
    candidates=np.flatnonzero((data['applied_actions'][:,6]>0)&changed)
    return int(candidates[0]) if len(candidates) else None


def execution_identity(row):
    job=row['specification']['job']
    return {'condition':job.get('condition_name','legacy_interface'),
            'arm_index':job.get('arm_prediction_start',row['prediction_start']),
            'gripper_index':job.get('gripper_prediction_start',row['prediction_start']),
            'closure_advance':row.get('advance_steps',0)}


def plate_geometry(env,start,quaternion,final,final_quaternion):
    name='main_table_stove_front_region'
    model,data=env.env.sim.model,env.env.sim.data
    site=int(model.site_name2id(name))
    center=np.asarray(data.site_xpos[site])
    rotation=np.asarray(data.site_xmat[site]).reshape(3,3)
    half=np.asarray(model.site_size[site])
    local=rotation.T@(final-center)
    extent=np.abs(rotation[:2,:2])@half[:2]
    direction=center[:2]-start[:2]
    length=float(np.linalg.norm(direction))
    if length==0:
        raise ValueError('Plate initially at the target center')
    direction/=length
    lateral=np.array([-direction[1],direction[0]])
    progress=float(np.dot(final[:2]-start[:2],direction))
    offset=float(np.dot(final[:2]-center[:2],lateral))
    return {'target_site':name,'progress_m':progress,'target_distance_m':length,
            'longitudinal_error_m':progress-length,'lateral_error_m':offset,
            'site_local_xyz':local.tolist(),'site_half_size':half.tolist(),
            'before_region':bool(progress<length-np.dot(np.abs(direction),extent)),
            'past_region':bool(progress>length+np.dot(np.abs(direction),extent)),
            'outside_lateral_region':bool(abs(offset)>np.dot(np.abs(lateral),extent)),
            'rotation_change_rad':angle(quaternion,final_quaternion),
            'interpretation':'Nonexclusive geometric descriptions, not identified failure causes'}


def episode(env,row,path,queries):
    with np.load(path,allow_pickle=False) as z:
        data={k:z[k] for k in ('state_history','applied_actions','gripper_target_history',
                               'eef_history','target_contact_history')}
    result={k:row[k] for k in ('case_id','suite','task_id','policy_name','initial_state_id',
                              'success','first_success_step','total_steps')}
    result.update(interface=row['interface'],gain=row['arm_gain'],delay=row['delay_steps'],
                  prediction_start=row['prediction_start'])
    result.update(execution_identity(row))
    target='plate_1' if row['suite']=='libero_goal' else 'akita_black_bowl_1'
    set_recorded_state(env,data['state_history'][0])
    initial,rotation=body_pose(env,target)
    cold=min(int(row['delay_steps']),len(data['state_history'])-1)
    set_recorded_state(env,data['state_history'][cold])
    cold_pos,cold_rot=body_pose(env,target)
    cold_start=row.get('start_step',0)==0
    result.update(cold_boundary=cold if cold_start else None,
                  cold_object_motion_m=float(np.linalg.norm(cold_pos-initial)) if cold_start else None,
                  cold_object_rotation_rad=angle(rotation,cold_rot) if cold_start else None)
    closing=first_closing(data)
    result['first_closing_action']=closing
    if target=='akita_black_bowl_1' and closing is not None:
        set_recorded_state(env,data['state_history'][closing])
        position,_=body_pose(env,target)
        result['center_distance_at_closing_m']=float(np.linalg.norm(data['eef_history'][closing]-position))
        result['finger_surface_gaps']={side:q.measure(env.env.sim.data) for side,q in queries.items()}
        held=[]; heights=[]; relative=[]
        for boundary in range(closing,min(len(data['state_history']),closing+65)):
            set_recorded_state(env,data['state_history'][boundary])
            position,_=body_pose(env,target)
            sides={c['finger_side'] for c in env.contacts() if c['object']==target and c['constraint_active']}
            held.append('left' in sides and 'right' in sides)
            heights.append(float(position[2]-initial[2]))
            relative.append(position-data['eef_history'][boundary])
        first=None
        for index in range(4,len(held)):
            positions=np.asarray(relative[index-4:index+1])
            if (all(held[index-4:index+1]) and min(heights[index-4:index+1])>=.02
                    and np.max(np.linalg.norm(positions-positions[0],axis=1))<=.01):
                first=closing+index
                break
        result.update(stable_grasp_proxy=first is not None,stable_grasp_first_boundary=first,
                      stable_grasp_definition={'bilateral_steps':5,'lift_m':.02,'relative_drift_m':.01,
                                               'search_steps':64,'official_success':False})
    set_recorded_state(env,data['state_history'][-1])
    final,final_rot=body_pose(env,target)
    result.update(object_initial_position=initial.tolist(),object_final_position=final.tolist(),
                  object_displacement_m=float(np.linalg.norm(final-initial)))
    if target=='plate_1':
        result['plate_geometry']=plate_geometry(env,initial,rotation,final,final_rot)
    result['horizon_reached']=row['first_success_step'] is None and row['total_steps']>=row['horizon']
    return result


def run(root,stages,output,limit=None,task_filter=None):
    from ..envs.libero import LiberoEnvironment
    paths=sorted(p for stage in stages for p in (root/stage/'raw').glob('*.json'))
    records=[]
    for path in paths:
        row=json.loads(path.read_text())
        if row['family']=='quest' and (row['suite'],row['task_id']) in [
                ('libero_goal',5),('libero_spatial',0),('libero_spatial',2)]:
            if task_filter is None or row['task_id']==task_filter:
                records.append((path,row))
    if limit is not None:records=records[:limit]
    if not records:raise ValueError('No matching raw trajectories')
    env=None;current=None;queries={};results=[]
    try:
        for path,row in records:
            task=row['specification']['job']['task'];cfg=row['specification']['study']
            key=(task['suite'],task['task_id'])
            if key!=current:
                if env is not None:env.close()
                env=LiberoEnvironment(environment_config(cfg,task),task['task_id'])
                queries=object_finger_gaps(env,'akita_black_bowl_1') if task['suite']=='libero_spatial' else {}
                current=key
            results.append(episode(env,row,path.parent.parent/'trajectories'/(path.stem+'.npz'),queries))
    finally:
        if env is not None:env.close()
    moving={r['initial_state_id'] for r in results if r['suite']=='libero_spatial' and r['task_id']==0
            and r['delay']==4 and r['cold_object_motion_m'] is not None
            and r['cold_object_motion_m']>.001}
    grouped=defaultdict(list)
    for r in results:
        if r['suite']=='libero_spatial' and r['task_id']==0:
            grouped[(r['policy_name'],r['interface'],r['gain'],r['delay'],r['condition'],
                     r['arm_index'],r['gripper_index'],r['closure_advance'])].append(r)
    sensitivity=[]
    for key,rs in sorted(grouped.items()):
        for scope in ('all','exclude_posthoc_moving'):
            chosen=rs if scope=='all' else [r for r in rs if r['initial_state_id'] not in moving]
            sensitivity.append(dict(zip(['policy','interface','gain','delay','condition',
                                         'arm_index','gripper_index','closure_advance'],key))|
                               {'scope':scope,'n':len(chosen),'successes':sum(r['success'] for r in chosen)})
    output.mkdir(parents=True,exist_ok=True)
    payload={'records':results,'distance_engine':'FCL primitives and convex collision meshes',
             'cold_moving_state_ids':sorted(moving),'posthoc_sensitivity':sensitivity,
             'scope':'Recorded states only; full data remain primary'}
    (output/'scene_diagnostics.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    flat=[]
    for r in results:
        values={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        if 'plate_geometry' in r:
            values.update({k:v for k,v in r['plate_geometry'].items() if not isinstance(v,(dict,list))})
        for side,value in r.get('finger_surface_gaps',{}).items():
            values[side+'_gap_m']=value['gap_m']
            values[side+'_overlap']=value['overlap']
        flat.append(values)
    write_csv(output/'scene_diagnostics.csv',flat)
    write_csv(output/'cold_sensitivity.csv',sensitivity)
    return {'episodes':len(results),'output':str(output)}


def main():
    p=ArgumentParser(description='Raw object geometry, gripper-finger surface gap, and grasp proxies')
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stages',nargs='+',default=['P2','P4']);p.add_argument('--limit',type=int)
    p.add_argument('--task',type=int)
    args=p.parse_args()
    os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    print(json.dumps(run(args.root,args.stages,args.output,args.limit,args.task),ensure_ascii=False))


if __name__=='__main__':main()
