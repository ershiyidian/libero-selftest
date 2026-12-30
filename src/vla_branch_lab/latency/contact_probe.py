from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from ..config import Sampling
from ..io import atomic_json,atomic_npz
from ..plan import seed_for
from .initial_states import reset_study_state


def plan(cfg, source_root, output_root, per_source_policy=25, samples=16,
         receivers=('ript','sft')):
    if per_source_policy<1 or samples<1:
        raise ValueError('Positive source and sample counts required')
    groups=defaultdict(list)
    for path in sorted((Path(source_root)/'runs/raw').glob('*.json')):
        row=json.loads(path.read_text());job=row['specification']['job']
        if ((job['task']['suite'],job['task']['task_id'])==('libero_goal',5)
                and job['condition_name']=='R0' and job['delay']==0
                and job['policy'] in ('ript','sft')):
            groups[job['policy']].append((job,path))
    if set(groups) != {'ript', 'sft'}:
        raise FileNotFoundError('Native Goal5 sources from both ript and sft are required')
    if not receivers or len(set(receivers)) != len(receivers) or set(receivers)-{'ript','sft'}:
        raise ValueError('Specify distinct receivers from ript and sft')
    jobs=[];coverage=[]
    for role,parents in sorted(groups.items()):
        if len(parents) < per_source_policy:
            raise ValueError(f'Only {len(parents)} sources for {role}; requested {per_source_policy}')
        for source,path in sorted(parents,key=lambda v:v[0]['state']['state_id'])[:per_source_policy]:
            trajectory=path.parent.parent/'trajectories'/(path.stem+'.npz')
            with np.load(trajectory,allow_pickle=False) as z:
                contacts=np.flatnonzero(z['target_contact_history'])
                cut=int(contacts[0])+4 if len(contacts) else None
                usable=cut is not None and cut<len(z['state_history']) and not bool(z['success_flags'][cut])
            coverage.append({'source':str(path.resolve()),'status':'selected' if usable else 'no_unfinished_contact_window'})
            if not usable:continue
            for receiver in receivers:
                job={**source,'operation':'contact_probe','stage':'response','policy':receiver,
                     'source_json':str(path.resolve()),'source_npz':str(trajectory.resolve()),
                     'cut':cut,'samples':samples,'target_object':'plate_1',
                     'offsets_m':[0.,-.01,-.005,.005,.01]}
                job['case_id']=path.stem+'_receiver_'+receiver+'_contact_response'
                jobs.append(job)
    result={'config':{**cfg,'output_root':str(output_root)},'jobs':jobs,'coverage':coverage,
            'planned_model_queries':len(jobs)*9*samples,
            'meaning':'physical observation response; command sums are not executed displacements'}
    path=Path(output_root)/'probe_plan.json'
    if path.exists() and json.loads(path.read_text())!=result:
        raise ValueError('Existing probe plan differs; use a new output root')
    atomic_json(path,result)
    return result


def object_penetration(sim, body):
    geoms=set(np.flatnonzero(np.asarray(sim.model.geom_bodyid)==body).tolist())
    return max([0.]+[-float(sim.data.contact[i].dist) for i in range(sim.data.ncon)
                     if sim.data.contact[i].geom1 in geoms or sim.data.contact[i].geom2 in geoms])


def run_job(cfg, job, env, policy):
    from .study_runtime import model_identity,model_spec
    output=Path(cfg['output_root'])/'response'
    record_path=output/'records'/(job['case_id']+'.json')
    arrays_path=output/'arrays'/(job['case_id']+'.npz')
    spec={'study':cfg,'job':job,'model':model_spec(cfg,job['task'],job['policy']),
          'model_files':model_identity(model_spec(cfg,job['task'],job['policy']))}
    if record_path.exists():
        saved=json.loads(record_path.read_text())
        if saved['specification']!=spec or not arrays_path.exists():
            raise ValueError('Existing response query has another definition or lacks arrays')
        return {'case_id':job['case_id'],'status':'existing_complete'}
    parent=json.loads(Path(job['source_json']).read_text());original=parent['specification']['job']
    with np.load(job['source_npz'],allow_pickle=False) as z:
        initial=z['state_history'][0];state=z['state_history'][job['cut']]
        commands=z['proposed_actions'][:job['cut']].copy()
    obs,_=reset_study_state(env,original['task'],original['state'],parent['environment_seed'],0)
    if not np.allclose(env.state(),initial,rtol=0,atol=1e-7):
        raise ValueError('Probe source initial state differs')
    for command in commands:
        obs,success,_=env.step(env.clip_action(command))
        if success:raise ValueError('Probe source completed before its contact window')
    if not np.allclose(env.state(),state,rtol=0,atol=1e-7):
        raise ValueError('Probe source history did not reproduce')
    sim=env.env.sim
    body=int(env.env.env.obj_body_id[job['target_object']])
    joint=int(sim.model.body_jntadr[body])
    if joint<0 or int(sim.model.jnt_type[joint])!=0:
        raise ValueError('This local response query requires the actual free-joint target object')
    address=int(sim.model.jnt_qposadr[joint])
    baseline_state=env.state()
    baseline_penetration=object_penetration(sim,body)
    controller=env.env.robots[0].controller
    goal_pos=controller.goal_pos.copy();goal_ori=controller.goal_ori.copy()
    gripper=env.env.robots[0].gripper.current_action.copy()
    variants=[('center',-1,0.)]+[(f'{axis}_{value:+.3f}',axis,value) for axis in (0,1)
                                    for value in job['offsets_m'] if value!=0]
    saved_arrays={};rows=[]
    for name,axis,offset in variants:
        sim.set_state_from_flattened(baseline_state)
        if axis>=0:sim.data.qpos[address+axis]+=offset
        sim.forward()
        penetration=object_penetration(sim,body)
        contact=any(c['object']==job['target_object'] and c['constraint_active'] for c in env.contacts())
        legal=penetration<=baseline_penetration+.001
        row={'variant':name,'axis':axis,'offset_m':offset,'legal':legal,
             'max_penetration_m':penetration,'active_target_contact':contact}
        if legal:
            fresh=env.env.env._get_observations(force_update=True)
            policy.set_execution_context(commands,np.empty((0,7),dtype=np.float32))
            predictions=[];tokens=[];sums=[]
            for sample in range(job['samples']):
                seed=seed_for(cfg['seed'],job['task']['task_id'],job['state']['state_id'],sample,559)
                actions,sequence=policy.propose(fresh,job['task']['task_id'],seed,Sampling(temperature=1.,top_k=0))
                predictions.append(actions);tokens.append(sequence)
                sums.append(np.sum([controller.scale_action(env.clip_action(a)[:6])[:3] for a in actions[:8]],axis=0))
            saved_arrays[name+'_actions']=np.stack(predictions)
            saved_arrays[name+'_tokens']=np.stack(tokens)
            saved_arrays[name+'_translation_command_sums']=np.stack(sums)
            row['mean_translation_command_sum_m']=np.mean(sums,axis=0).tolist()
        rows.append(row)
    np.testing.assert_array_equal(controller.goal_pos,goal_pos)
    np.testing.assert_array_equal(controller.goal_ori,goal_ori)
    np.testing.assert_array_equal(env.env.robots[0].gripper.current_action,gripper)
    paired=[]
    lookup={(r['axis'],r['offset_m']):r for r in rows}
    for axis in (0,1):
        for amplitude in (.005,.01):
            negative=lookup[(axis,-amplitude)];positive=lookup[(axis,amplitude)]
            valid=negative['legal'] and positive['legal']
            row={'axis':axis,'amplitude_m':amplitude,'paired_legal':valid,
                 'contact_preserved_both':negative['active_target_contact'] and positive['active_target_contact']}
            if valid:
                a=saved_arrays[positive['variant']+'_translation_command_sums']
                b=saved_arrays[negative['variant']+'_translation_command_sums']
                derivative=(a-b)/(2*amplitude)
                row['mean_command_response']=derivative.mean(axis=0).tolist()
                row['sample_std']=derivative.std(axis=0,ddof=1).tolist() if len(derivative)>1 else None
            paired.append(row)
    saved_arrays['source_state']=baseline_state
    atomic_npz(arrays_path,**saved_arrays)
    record={'case_id':job['case_id'],'specification':spec,'variants':rows,'pairs':paired,
            'baseline_penetration_m':baseline_penetration,'penetration_tolerance_m':.001,
            'control_execution_performed':False,'formal_feedback_gain_identified':False}
    atomic_json(record_path,record)
    return {'case_id':job['case_id'],'status':'completed','model_queries':sum(r['legal'] for r in rows)*job['samples']}


def report(root):
    from .mechanism_prepare import write_csv
    root=Path(root);plan=json.loads((root/'probe_plan.json').read_text())
    rows=[];missing=[]
    for job in plan['jobs']:
        path=root/'response/records'/(job['case_id']+'.json')
        if not path.exists():missing.append(job['case_id']);continue
        data=json.loads(path.read_text())
        if data['specification']['job'] != job or data['specification']['study'] != plan['config']:
            raise ValueError(f'Response record differs from its plan: {job["case_id"]}')
        if not (root/'response/arrays'/(job['case_id']+'.npz')).is_file():
            raise FileNotFoundError(job['case_id'])
        for pair in data['pairs']:
            rows.append({'case_id':job['case_id'],'receiver':job['policy'],**pair})
    write_csv(root/'reports/response_pairs.csv',rows)
    result={'expected':len(plan['jobs']),'completed':len(plan['jobs'])-len(missing),'missing':missing,
            'paired_legal':sum(r['paired_legal'] for r in rows),
            'paired_legal_and_contact_preserved':sum(r['paired_legal'] and r['contact_preserved_both'] for r in rows)}
    atomic_json(root/'reports/coverage.json',result)
    return result
