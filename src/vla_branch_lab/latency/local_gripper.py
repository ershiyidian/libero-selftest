from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from ..io import atomic_json
from ..plan import seed_for
from ..envs.perturbations import ActionDelay
from ..feedback.revision_runtime import completed_episode, publish_episode
from .initial_states import reset_study_state
from .physics import IssuedGoalQueue
from .rollout import run_fifo


def intervention_window(arrays, delay, advance, lead=20, window=32):
    applied=arrays['applied_actions']
    targets=arrays['gripper_target_history']
    closings=np.flatnonzero((applied[:,6]>0)&(np.diff(targets[:,0]) < -1e-8))
    if not len(closings):
        return None, 'no_effective_closure'
    submission=int(closings[0])-delay
    if submission<lead or advance>lead or advance<0:
        return None, 'insufficient_preclosure_history'
    cut=((submission-lead)//8)*8
    end=cut+window
    if end>len(arrays['proposed_actions']) or submission>=end:
        return None, 'source_ends_before_complete_intervention_window'
    commands=arrays['proposed_actions'][cut:end].copy()
    local=submission-cut
    commands[local-advance:local,6]=arrays['proposed_actions'][submission,6]
    return {'cut':cut,'end':end,'first_closure_submission':submission,
            'first_closure_applied_boundary':int(closings[0])+1,'commands':commands}, None


def plan(cfg, source_root, output_root, states_per_cell=20, repeats=4,
         advances=(0,4,8,12), window=32, policies=('ript','sft'), task_ids=(0,2), horizon=None):
    if states_per_cell<1 or repeats<1 or not advances or min(advances)<0 or max(advances)>20:
        raise ValueError('Use positive counts and advances between 0 and 20')
    if len(set(advances))!=len(advances) or 0 not in advances or window<28:
        raise ValueError('Include unique advance=0 control and a window of at least 28 steps')
    root=Path(source_root)
    groups=defaultdict(list)
    for path in sorted((root/'runs/raw').glob('*.json')):
        row=json.loads(path.read_text());job=row['specification']['job']
        if job['policy'] not in policies or job['condition_name']!='C2' or job['delay']!=4:
            continue
        if job['arm_prediction_start'] or job['gripper_prediction_start']:
            continue
        if job['task']['suite']=='libero_spatial' and job['task']['task_id'] in task_ids:
            groups[(job['task']['suite'],job['task']['task_id'],job['policy'])].append((job,path))
    if not groups:
        raise FileNotFoundError('No recorded Spatial C2 d4 unshifted parents; run the core study first')
    expected={("libero_spatial",task,policy) for task in task_ids for policy in policies}
    if set(groups)!=expected:
        raise ValueError(f'Missing source task/model groups: {sorted(expected-set(groups))}')
    jobs=[];coverage=[]
    for cell,parents in sorted(groups.items()):
        parents=sorted(parents,key=lambda item:item[0]['state']['state_id'])[:states_per_cell]
        if len(parents)!=states_per_cell:
            raise ValueError(f'Incomplete source count for {cell}: {len(parents)}/{states_per_cell}')
        for original,path in parents:
            trajectory=root/'runs/trajectories'/(path.stem+'.npz')
            with np.load(trajectory,allow_pickle=False) as arrays:
                selected,reason=intervention_window(arrays,4,max(advances),window=window)
            coverage.append({'source':str(path.resolve()),'task':cell[1],'policy':cell[2],
                    'state':original['state']['state_id'],'status':reason or 'eligible'})
            if reason is not None:
                continue
            for advance in advances:
                for repeat in range(repeats):
                    job={**original,'operation':'local_gripper','stage':'local_gripper',
                         'advance':advance,'repeat':repeat,'source_json':str(path.resolve()),
                         'source_npz':str(trajectory.resolve()),'cut':selected['cut'],
                         'window_end':selected['end'],'intervention_window':window}
                    job['case_id']=path.stem+f'_closure_advance{advance:02d}_r{repeat}'
                    jobs.append(job)
    run_cfg={**cfg,'output_root':str(output_root)}
    if horizon is not None:
        run_cfg['horizon']=horizon
    if any(job['window_end']>run_cfg['horizon'] for job in jobs):
        raise ValueError('Requested horizon ends before the recorded intervention window')
    result={'config':run_cfg,'jobs':jobs,'coverage':coverage,
            'source_root':str(root.resolve()),'states_selected_before_event_filter':len(coverage),
            'eligible_parents':sum(r['status']=='eligible' for r in coverage),
            'expected_executions':len(jobs),'advances':list(advances),'repeats':repeats,
            'purpose':'offline causal replay of recorded future commands; not a deployable controller'}
    destination=Path(output_root)/'local_plan.json'
    if destination.exists() and json.loads(destination.read_text())!=result:
        raise ValueError('Existing local experiment definition differs; use a new output directory')
    atomic_json(destination,result)
    return result


def run_job(cfg, job, env, policy):
    from .study_runtime import model_identity,model_spec
    destination=Path(cfg['output_root'])/job['stage']
    specification={'study':cfg,'job':job,'model':model_spec(cfg,job['task'],job['policy']),
                   'model_files':model_identity(model_spec(cfg,job['task'],job['policy']))}
    if completed_episode(destination,job['case_id'],specification):
        return {'case_id':job['case_id'],'status':'existing_complete'}
    parent=json.loads(Path(job['source_json']).read_text());original=parent['specification']['job']
    if parent['specification']['model']!=specification['model']:
        raise ValueError('Local receiver checkpoint differs from the declared source model')
    with np.load(job['source_npz'],allow_pickle=False) as saved:
        arrays={k:saved[k] for k in saved.files}
    obs,_=reset_study_state(env,original['task'],original['state'],parent['environment_seed'],4)
    if not np.allclose(env.state(),arrays['state_history'][0],rtol=0,atol=1e-7):
        raise ValueError('Local source initial state does not reproduce')
    queue=ActionDelay(4);targets=IssuedGoalQueue(env,4)
    selected,reason=intervention_window(arrays,4,job['advance'],window=job['intervention_window'])
    if reason is not None or selected['cut']!=job['cut']:
        raise ValueError('Local source event no longer matches the planned event')
    cut=selected['cut']
    for index in range(cut):
        (obs,success,_),clipped=targets.step(arrays['proposed_actions'][index])
        applied=queue.push(clipped)
        if not np.array_equal(applied,arrays['applied_actions'][index]) or success:
            raise ValueError('Source command replay diverged before intervention')
    if not np.allclose(env.state(),arrays['state_history'][cut],rtol=0,atol=1e-7):
        raise ValueError('Source physical history did not reproduce at intervention')
    if not np.array_equal(queue.snapshot(),arrays['pending_history'][cut]):
        raise ValueError('Source pending commands changed')
    prefix=selected['commands']
    np.testing.assert_array_equal(prefix[:,:6],arrays['proposed_actions'][cut:selected['end'],:6])
    seed=seed_for(cfg['seed'],job['task']['task_id'],job['state']['state_id'],job['repeat'],441)
    summary,result=run_fifo(env,policy,obs,queue,task=job['task']['task_id'],target=None,
        start=cut,horizon=cfg['horizon'],policy_seed=seed,gain=1.,images=False,
        issued_goal=True,issued_queue=targets,history=arrays['applied_actions'][:cut],command_prefix=prefix)
    if job['advance']==0:
        length=min(len(prefix),len(result['applied_actions']))
        np.testing.assert_allclose(result['state_history'][:length+1],
                                   arrays['state_history'][cut:cut+length+1],rtol=0,atol=1e-7)
    result['local_recorded_commands']=prefix
    result['source_intervention_state']=arrays['state_history'][cut]
    summary.update(case_id=job['case_id'],suite=job['task']['suite'],task_id=job['task']['task_id'],
        family='quest',interface='issued_goal',study_name=cfg['name'],split=job['split'],
        state_origin=job['state']['state_origin'],
        policy_name=job['policy'],initial_state_id=job['state']['state_id'],repeat=job['repeat'],
        environment_seed=parent['environment_seed'],policy_seed=seed,delay_steps=4,
        protocol='local_gripper_recorded_commands',source_json=job['source_json'],
        advance_steps=job['advance'],intervention_end=selected['end'],
        source_closure_submission=selected['first_closure_submission'],
        arm_commands_fixed_until=selected['end'],recorded_future_commands_are_privileged=True,
        completion_during_recorded_window=summary['first_success_step'] is not None and summary['first_success_step']<=selected['end'])
    publish_episode(destination,job['case_id'],summary,result,specification)
    return {'case_id':job['case_id'],'success':summary['success'],'steps':summary['total_steps'],'status':'completed'}


def report(output_root):
    from .mechanism_prepare import write_csv
    root=Path(output_root)
    planned=json.loads((root/'local_plan.json').read_text());rows=[];missing=[]
    for job in planned['jobs']:
        p=root/'local_gripper/raw'/(job['case_id']+'.json')
        if not p.exists():
            missing.append(job['case_id']);continue
        row=json.loads(p.read_text())
        if row['specification']['job']!=job or row['specification']['study']!=planned['config']:
            raise ValueError('Local result differs from its plan')
        rows.append(row)
    group=defaultdict(list)
    for row in rows:
        group[(row['suite'],row['task_id'],row['policy_name'],row['advance_steps'])].append(row)
    table=[]
    for (suite,task,policy,advance),values in sorted(group.items()):
        for deadline in sorted({planned['config']['horizon'],min(220,planned['config']['horizon'])}):
            table.append(dict(suite=suite,task=task,policy=policy,advance=advance,deadline=deadline,
                attempts=len(values),successes=sum(v['first_success_step'] is not None and v['first_success_step']<=deadline for v in values),
                successes_in_recorded_window=sum(v['completion_during_recorded_window'] for v in values)))
    write_csv(root/'reports/local_conditions.csv',table)
    result={'expected':len(planned['jobs']),'completed':len(rows),'missing':missing,
            'eligible_parents':planned['eligible_parents'],
            'repeats_are_clustered_within_source':'Do not treat continuation seeds as independent initial states'}
    atomic_json(root/'reports/local_coverage.json',result)
    return result
