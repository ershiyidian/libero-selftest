from pathlib import Path
import json
import yaml
from .study_config import study_states, task_key


STAGES = ('components', 'gain_match', 'interpolation', 'local_seeds', 'temporal',
          'oft_gain', 'simple_native', 'simple_full', 'confirm_contact')


def load_mechanism(path):
    supplied = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load(Path(supplied['base']).read_text())
    cfg = {**base, **{k:v for k,v in supplied.items() if k != 'base'}}
    cfg.setdefault('screen_count',64)
    cfg.setdefault('confirm_count',96)
    cfg.setdefault('benchmark_states',list(range(8)))
    cfg.setdefault('calibration_file',str(Path(cfg['output_root'])/'calibration.json'))
    cfg.setdefault('gpus',[0,1])
    cfg['experiment_contract'] = 'contact_translation_and_separate_indices_v2'
    if min(cfg['screen_count'],cfg['confirm_count']) < 1:
        raise ValueError('Positive initial-state splits required')
    if len(set((t['suite'],t['task_id']) for t in cfg['tasks'])) != len(cfg['tasks']):
        raise ValueError('Duplicate task definitions')
    if cfg['family']=='quest':
        for fraction in (25,50,75):
            cfg['models'][f'mix{fraction:03d}'] = {
                'checkpoint': str(Path(cfg['output_root'])/'models'/('{suite}_mix'+f'{fraction:03d}'+'.pth'))}
        for index in range(4):
            cfg['models'][f'local{index:03d}'] = {
                'checkpoint':f'outputs/local_training/seed_{index:03d}/checkpoints/latest.pth'}
        for offset in (0,2):
            cfg['models'][f'offset{offset}'] = {
                'checkpoint':f'outputs/latency/study_l1/fits/{{suite}}_offset{offset}/final.pth'}
    return cfg


def task_matches(task, pairs):
    return (task['suite'],task['task_id']) in pairs


def control_definition(name, task, calibration):
    if name not in {'R0', *[f'C{i}' for i in range(1, 11)]}:
        raise ValueError(f'Unknown control: {name}')
    gain = .6 if name in ('C1','C3') else 1.
    interface = 'issued_goal' if name in ('C2','C3','C5','C7','C10') else 'relative'
    translation = None
    if name in ('C4','C5'):
        if calibration is None:
            raise FileNotFoundError('C4/C5 require actual calibration; run calibrate first')
        cal_key = task.get('calibration_from', task_key(task))
        ratios = calibration['parameters'][cal_key]
        if name == 'C4':
            translation = dict(free_gain=ratios['free'], contact_gain=ratios['contact'])
        else:
            translation = dict(free_gain=1., contact_gain=.6/ratios['contact'])
    elif name == 'C6':
        translation = dict(free_gain=.6,contact_gain=.4)
    elif name == 'C7':
        translation = dict(direction='command')
    elif name in ('C8','C9','C10'):
        value = .4 if name=='C9' else .6
        translation = dict(free_gain=value,contact_gain=value)
    if translation is not None:
        translation['contact_target'] = task.get('contact_target')
    return dict(condition_name=name,interface=interface,gain=gain,
                translation_control=translation,arm_prediction_start=0,gripper_prediction_start=0)


def build_mechanism(cfg, stage, require_states=True):
    if stage not in STAGES:
        raise ValueError(stage)
    quest = cfg['family']=='quest'
    if (stage in ('oft_gain','simple_native','simple_full')) == quest:
        raise ValueError(f'{stage} is incompatible with {cfg["family"]}')
    p = Path(cfg['calibration_file'])
    calibration = json.loads(p.read_text()) if p.exists() else None
    split = 'confirm' if stage=='confirm_contact' else 'screen' if quest else 'benchmark'
    jobs=[]
    for task in cfg['tasks']:
        pair=(task['suite'],task['task_id'])
        roles=['ript','sft']
        max_states=None
        if stage=='components':
            if pair not in [('libero_spatial',0),('libero_spatial',2)]:
                continue
            max_states=32
            conditions=[]
            for name in ('R0','C2'):
                for arm in (0,4):
                    for grip in (0,4):
                        c=control_definition(name,task,calibration)
                        c.update(arm_prediction_start=arm,gripper_prediction_start=grip)
                        conditions.append((c,4))
            conditions.append((control_definition('R0',task,calibration),0))
        elif stage=='gain_match':
            if pair not in [('libero_goal',5),('libero_spatial',0)]:
                continue
            names=['R0']+[f'C{i}' for i in range(1,11)]
            conditions=[(control_definition(n,task,calibration),d) for n in names for d in (0,4)]
        elif stage=='interpolation':
            if pair not in [('libero_goal',5),('libero_spatial',2)]:
                continue
            roles=['sft','mix025','mix050','mix075','ript']
            conditions=[(control_definition(n,task,calibration),d)
                        for n,d in [('R0',0),('R0',4),('C1',4),('C2',4)]]
        elif stage=='local_seeds':
            if pair not in [('libero_spatial',0),('libero_spatial',2)]:
                continue
            roles=['sft']+[f'local{i:03d}' for i in range(4)]
            conditions=[(control_definition(n,task,calibration),d)
                        for n,d in [('R0',0),('R0',4),('C2',4)]]
        elif stage=='temporal':
            if pair not in [('libero_goal',5),('libero_spatial',0)]:
                continue
            roles=['offset0','offset2']
            conditions=[(control_definition(n,task,calibration),d)
                        for n,d in [('R0',0),('R0',4),('C1',4),('C2',4)]]
        elif stage=='oft_gain':
            if any(m['backend']!='ript_oft' for m in cfg['models'].values()):
                raise ValueError('oft_gain requires the RIPT-OFT pair')
            conditions=[(control_definition('C1',task,calibration),d) for d in (0,2,4)]
        elif stage=='simple_native':
            max_states=5
            roles=list(cfg['models'])
            conditions=[(control_definition('R0',task,calibration),0)]
        elif stage=='simple_full':
            roles=list(cfg['models'])
            conditions=[(control_definition(n,task,calibration),d)
                        for n,d in [('R0',0),('C1',0)]+[(n,d) for n in ('R0','C1','C2') for d in (2,4)]]
        else:
            if task.get('role')!='extension':
                continue
            selection_path = Path(cfg.get('selection_file', Path(cfg['output_root'])/'selected_conditions.json'))
            if not selection_path.exists():
                raise FileNotFoundError(f'Selection file {selection_path} not found; generate via select-conditions before confirm_contact')
            chosen = json.loads(selection_path.read_text())
            if chosen.get('selection_kind') != 'complete_screen_observed_outcomes_v1':
                raise ValueError('Confirmation requires selection from complete recorded screen outcomes')
            extras = chosen['additional_conditions']
            if len(extras) > 2 or any(x not in ('C4', 'C5', 'C6', 'C7') for x in extras):
                raise ValueError('Select at most two predeclared new controls')
            conditions = [(control_definition(n, task, calibration), d)
                          for n in ['C1', 'C2', 'C3', 'C8', 'C10'] + extras for d in (0, 1, 2, 4)]
        states=study_states(cfg,task,split,require_states)
        if max_states is not None:
            states=states[:max_states]
        for state in states:
            for role in roles:
                for c,delay in conditions:
                    arm,grip=c['arm_prediction_start'],c['gripper_prediction_start']
                    job=dict(stage='runs',task=task,state=state,policy=role,delay=delay,
                             prediction_start=0,protocol='fifo',lead_steps=0,repeat=0,
                             split=split,**c)
                    job['case_id']=(f"{cfg['name']}_{task_key(task)}_{split}_s{state['state_id']:04d}"
                                    f"_{role}_{c['condition_name']}_d{delay}_a{arm}_g{grip}")
                    jobs.append(job)
    if not jobs:
        raise ValueError(f'No supported tasks for {stage}')
    return jobs


def unique_jobs(cfg, stages, require_states=True):
    jobs={}
    for stage in stages:
        for job in build_mechanism(cfg,stage,require_states):
            old=jobs.setdefault(job['case_id'],job)
            if old!=job:
                raise ValueError('One physical case identifier has inconsistent definitions')
    return list(jobs.values())
