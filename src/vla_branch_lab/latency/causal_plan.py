from pathlib import Path
from itertools import product
import json
import yaml
from .study_config import study_states, task_key
from ..io import atomic_json


STAGES = ('rotation', 'indices', 'ridge', 'public', 'interpolation', 'd0')


def load_causal(path):
    supplied = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load(Path(supplied['base']).read_text())
    cfg = {**base, **{k:v for k,v in supplied.items() if k != 'base'}}
    cfg['causal_contract'] = 'rotation_and_causal_history_v1'
    if cfg['family'] != 'quest' or cfg['horizon'] < 8:
        raise ValueError('Causal experiments require QueST and at least one complete action window')
    for fraction in (25,50,75):
        cfg['models'][f'mix{fraction:03d}'] = {'checkpoint': str(Path(cfg['output_root'])/'models'/f'libero_spatial_mix{fraction:03d}.pth')}
    return cfg


def control(name, delay):
    result = dict(control_name=name, interface='relative', gain=1., prediction_start=0,
                  lead_steps=0, protocol='fifo', delay=delay)
    if name == 'C1':
        result.update(xyz_gain=.6, rotation_gain=.6)
    elif name == 'C8u':
        result.update(xyz_gain=.6, rotation_gain=1.)
    elif name == 'C2':
        result['interface'] = 'issued_goal'
    elif name != 'R0':
        raise ValueError(name)
    return result


def evaluation_conditions():
    return [control(n,d) for n,d in [('R0',0),('R0',2),('R0',4),
        ('C1',0),('C8u',0),('C1',4),('C8u',4),('C2',4)]]


def fixed_state_prefix(cfg,states,split,n):
    first=cfg['screen_count'] if split=='confirm' else 0
    return [state for state in states if first<=state['state_id']<first+n]


def make_job(cfg, task, state, role, condition, phase):
    code = condition['control_name']
    name = f"{cfg['name']}_{task_key(task)}_{state['split']}_s{state['state_id']:04d}_{role}_{code}_d{condition['delay']}"
    return dict(case_id=name, stage='runs', phase=phase, task=task, state=state,
                split=state['split'], repeat=0, policy=role, **condition)


def add_checkpoint_models(cfg):
    path = Path(cfg['output_root'])/'checkpoint_catalog.json'
    if not path.exists():
        raise FileNotFoundError('Create checkpoint_catalog.json from actual D0 outputs first')
    catalog = json.loads(path.read_text())
    if not catalog['complete']:
        raise FileNotFoundError(f"Declared D0 checkpoints are missing: {catalog['missing']}")
    for row in catalog['checkpoints']:
        if row['update']:
            cfg['models'][row['role']] = {'checkpoint':row['path']}
    return catalog['checkpoints']


def build_causal(cfg, stage, require_states=True, checkpoints=None):
    if stage not in STAGES:
        raise ValueError(stage)
    jobs = {}
    for task in cfg['tasks']:
        primary = task['role'] == 'primary'
        if not primary and stage in ('rotation','indices','ridge','interpolation'):
            continue
        split = 'screen' if stage in ('indices','ridge','interpolation') else 'confirm'
        states = study_states(cfg,task,split,require_states)
        groups = []
        if stage == 'rotation':
            groups = [(r,states,[control(n,d) for n in ('R0','C1','C8u') for d in (0,4)]) for r in ('ript','sft')]
        elif stage == 'indices':
            conditions = []
            for interface, xyz, rotation in product(('relative','issued_goal'),(0,4),(0,4)):
                c = control('R0',4)
                c.update(control_name=f'I_{interface}_x{xyz}_r{rotation}',interface=interface,
                         xyz_prediction_start=xyz,rotation_prediction_start=rotation,
                         gripper_prediction_start=0)
                conditions.append(c)
            groups = [(r,states,conditions) for r in ('ript','sft')]
        elif stage == 'ridge':
            conditions = []
            for k,m in product((0,2,4),repeat=2):
                c = control('R0',4)
                c.update(control_name=f'X_k{k}_m{m}',xyz_prediction_start=k,
                         rotation_prediction_start=0,gripper_prediction_start=0,xyz_reference_lag=m)
                conditions.append(c)
            groups = [(r,states,conditions) for r in ('ript','sft')]
        elif stage in ('public','interpolation'):
            roles = ('ript','sft') if stage=='public' else ('sft','mix025','mix050','mix075','ript')
            chosen = fixed_state_prefix(cfg,states,split,cfg['d0_large_states']) if primary and stage=='public' else states
            if not primary:
                chosen = fixed_state_prefix(cfg,states,split,cfg['native_suite_states'])
            conditions = evaluation_conditions() if primary else [control('R0',0)]
            groups = [(r,chosen,conditions) for r in roles]
        else:
            if checkpoints is None:
                if require_states:
                    checkpoints = add_checkpoint_models(cfg)
                else:
                    checkpoints = [{'seed':None,'update':0,'role':'sft'}]+[
                        {'seed':seed,'update':update,'role':f'd0_s{seed:03d}_u{update:03d}'}
                        for seed in cfg['d0_seeds'] for update in cfg['d0_updates'] if update]
            for row in checkpoints:
                n = cfg['d0_large_states'] if row['update'] in cfg['d0_large_updates'] else cfg['d0_small_states']
                if not primary:
                    n = cfg['native_suite_states']
                groups.append((row['role'],fixed_state_prefix(cfg,states,split,n),evaluation_conditions() if primary else [control('R0',0)]))
        for role, selected, conditions in groups:
            for state,c in product(selected,conditions):
                job = make_job(cfg,task,state,role,c,stage)
                jobs[job['case_id']] = job
    return list(jobs.values())


def index_checkpoints(cfg, roots):
    if len(roots) != len(cfg['d0_seeds']):
        raise ValueError('Provide one training output directory per declared D0 seed')
    rows = [{'seed':None,'update':0,'role':'sft','path':str(Path(cfg['models']['sft']['checkpoint'].format(suite_upper='SPATIAL')).resolve())}]
    missing = []
    for seed,root in zip(cfg['d0_seeds'],roots):
        for update in cfg['d0_updates']:
            if update == 0:
                continue
            # Official filenames use 0-indexed global_step; the 5th completed update corresponds to 000004.
            candidates = list(Path(root).rglob(f'multitask_model_step_{update-1:06d}.pth'))
            if len(candidates)>1:
                raise ValueError(f'Multiple checkpoints for seed={seed}, update={update}: {candidates}')
            if not candidates:
                missing.append({'seed':seed,'update':update,'root':str(root)})
                continue
            rows.append({'seed':seed,'update':update,'role':f'd0_s{seed:03d}_u{update:03d}',
                         'path':str(candidates[0].resolve())})
    result = {'checkpoints':rows,'missing':missing,'complete':not missing,
              'mapping':'completed update N -> official global_step N-1; update 0 is original SFT'}
    atomic_json(Path(cfg['output_root'])/'checkpoint_catalog.json',result)
    return result
