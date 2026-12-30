from pathlib import Path
import copy
import json
import numpy as np
from ..io import atomic_json


def smoke(cfg, gpu, steps):
    if not 8<=steps<=128:
        raise ValueError('Short checks use 8 to 128 steps')
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    from ..envs.libero import LiberoEnvironment
    from ..assets import load_language
    from ..feedback.revision_conditioning import ExecutionPolicy
    from .initial_states import environment_config,generate_states
    from .study_config import study_states
    from .study_runtime import run_job,model_spec
    from .causal_plan import make_job,control
    cfg=copy.deepcopy(cfg)
    root=Path(cfg['output_root'])/'verification'
    cfg.update(output_root=str(root),state_root=str(root/'states'),horizon=steps,
               screen_count=1,confirm_count=1,name=cfg['name']+'_smoke')
    task=next(t for t in cfg['tasks'] if t['task_id']==0)
    cfg['tasks']=[task]
    ecfg=environment_config(cfg,task);configure_torch(ecfg,cfg['seed'])
    generate_states(cfg,task)
    state=study_states(cfg,task,'screen')[0]
    conditions=[control('R0',0),control('C1',4),control('C8u',4),control('C2',4)]
    for k,m in ((0,0),(0,2),(0,4),(2,2),(4,0)):
        c=control('R0',4);c.update(control_name=f'X_k{k}_m{m}',xyz_prediction_start=k,
           rotation_prediction_start=0,gripper_prediction_start=0,xyz_reference_lag=m)
        conditions.append(c)
    c=control('R0',0);c.update(control_name='X_zero',xyz_reference_lag=0);conditions.append(c)
    c=control('R0',4);c.update(control_name='rotation_index4',xyz_prediction_start=0,
           rotation_prediction_start=4,gripper_prediction_start=0);conditions.append(c)
    env=LiberoEnvironment(ecfg,task['task_id'])
    policy=ExecutionPolicy(ecfg,model_spec(cfg,task,'ript')['checkpoint'],load_language(ecfg),device='cuda:0')
    results=[]
    try:
        for condition in conditions:
            job=make_job(cfg,task,state,'ript',condition,'smoke')
            results.append(run_job(cfg,job,env,policy))
    finally:
        env.close()
    records={}
    for p in (root/'runs/raw').glob('*.json'):
        r=json.loads(p.read_text());records[r['condition_name']]=r
        with np.load(root/'runs/trajectories'/(p.stem+'.npz'),allow_pickle=False) as z:
            found=np.flatnonzero(z['success_flags'])
            first=int(found[0]) if len(found) else None
            if first!=r['first_success_step']:
                raise AssertionError((p,'first success'))
            if 'xyz_reference_steps' in z.files:
                valid=z['xyz_reference_steps']>=0
                target=z['controller_reference_pos_history'][z['xyz_reference_steps'][valid]]
                np.testing.assert_allclose(z['xyz_reference_positions'][valid],target,atol=1e-10,rtol=0)
    def arrays(name):
        r=records[name]
        return np.load(root/'runs/trajectories'/(r['case_id']+'.npz'),allow_pickle=False)
    with arrays('R0') as a,arrays('X_zero') as b:
        for key in ('state_history','chunk_tokens','applied_actions'):
            np.testing.assert_array_equal(a[key],b[key])
    result={'records':len(results),'steps_per_episode_limit':steps,'zero_lag_matches_native':True,
            'reference_history_is_actual_past':True,'root':str(root),
            'not_a_scientific_success_rate':True}
    from .causal_report import report
    result['partial_ridge_report']=report(cfg,['ridge'])
    if result['partial_ridge_report']['completed']!=5 or result['partial_ridge_report']['complete']:
        raise AssertionError('Partial smoke records were incorrectly reported as a complete grid')
    atomic_json(root/'verification.json',result)
    return result
