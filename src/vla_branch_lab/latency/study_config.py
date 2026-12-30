from pathlib import Path
import json
import yaml


def load_study(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ('name', 'family', 'tasks', 'models', 'output_root', 'state_root', 'seed'):
        if key not in cfg:
            raise ValueError(f"Missing study setting: {key}")
    if cfg['family'] not in ('quest', 'oft') or set(cfg['models']) != {'ript', 'sft'}:
        raise ValueError("Specify a quest/oft study with explicit ript and sft models")
    tasks = [(t['suite'], t['task_id']) for t in cfg['tasks']]
    if len(set(tasks)) != len(tasks) or not tasks:
        raise ValueError("Tasks must be nonempty and unique")
    if any(t['role'] not in ('primary', 'control') for t in cfg['tasks']):
        raise ValueError("Task role must be primary or control")
    cfg.setdefault('base_config', 'configs/base.yaml')
    cfg.setdefault('horizon', 600)
    cfg.setdefault('screen_count', 16)
    cfg.setdefault('confirm_count', 96)
    cfg.setdefault('benchmark_states', list(range(8)))
    cfg.setdefault('image_size', 128 if cfg['family'] == 'quest' else 256)
    cfg.setdefault('settle_steps', 10)
    if min(cfg['screen_count'], cfg['confirm_count']) < 1 or cfg['horizon'] < 8:
        raise ValueError("Positive splits and a complete action window are required")
    if len(set(cfg['benchmark_states'])) != len(cfg['benchmark_states']):
        raise ValueError("Duplicate benchmark state")
    return cfg


def task_key(task):
    return f"{task['suite']}_t{task['task_id']:02d}"


def manifest_path(cfg, task):
    return Path(cfg['state_root']) / task_key(task) / 'manifest.json'


def state_settings(cfg, task):
    result = {'suite': task['suite'], 'task_id': task['task_id'], 'seed': cfg['seed'],
            'screen_count': cfg['screen_count'], 'confirm_count': cfg['confirm_count'],
            'settle_steps': 0 if cfg['family'] == 'oft' else cfg['settle_steps'], 'control_hz': 20,
            'source': 'LIBERO placement sampler; no policy-based selection'}
    if 'sampler_revision' in cfg:
        result['sampler_revision'] = cfg['sampler_revision']
        result['family'] = cfg['family']
    return result


def study_states(cfg, task, split, require=True):
    if split == 'benchmark':
        return [{'state_id': i, 'state_origin': 'benchmark', 'split': split}
                for i in cfg['benchmark_states']]
    if split not in ('screen', 'confirm'):
        raise ValueError(split)
    path = manifest_path(cfg, task)
    if not path.exists():
        if require:
            raise FileNotFoundError(f"Generate initial states first: {path}")
        first, count = ((0, cfg['screen_count']) if split == 'screen'
                        else (cfg['screen_count'], cfg['confirm_count']))
        return [{'state_id': i, 'split': split, 'state_origin': 'planned_fresh'}
                for i in range(first, first+count)]
    manifest = json.loads(path.read_text())
    if manifest['settings'] != state_settings(cfg, task):
        raise ValueError(f"Initial-state manifest belongs to different settings: {path}")
    return [{**r, 'manifest': str(path.resolve()), 'state_origin': 'fresh_sampler'}
            for r in manifest['attempts'] if r['split'] == split and r['status'] == 'ready']


def build_grid(cfg, stage, selection=None, require_states=True):
    if stage not in ('P1', 'P2', 'P3', 'P4', 'async'):
        raise ValueError(stage)
    if stage == 'P3' and cfg['family'] != 'oft':
        raise ValueError("P3 requires an OFT model pair")
    if stage != 'P3' and cfg['family'] != 'quest':
        raise ValueError("QueST stages require the QueST configuration")
    if stage == 'P4':
        if selection is None or selection['study_name'] != cfg['name']:
            raise ValueError("P4 requires this study's completed P1 selection")
        alpha = float(selection['alpha'])
        if alpha not in (1., .8, .6, .4):
            raise ValueError("Selected alpha is outside the screen grid")
    split = 'benchmark' if stage == 'P3' else 'confirm' if stage == 'P4' else 'screen'
    jobs = []
    for task in cfg['tasks']:
        primary = task['role'] == 'primary'
        if stage in ('P2', 'async') and not primary:
            continue
        if stage == 'P1':
            gains = [1., .8, .6, .4] if primary else [1., .8]
            delays = list(range(5)) if primary else [0,2,4]
            conditions = [('relative', g, d, 0, 'fifo', 0)
                          for g in gains for d in delays]
            conditions += [('issued_goal', 1., d, 0, 'fifo', 0) for d in delays]
        elif stage == 'P2':
            conditions = [(i, 1., d, d, 'fifo', 0)
                          for i in ('relative','issued_goal') for d in (2,4)]
        elif stage == 'P3':
            conditions = [(i, 1., d, 0, 'fifo', 0)
                          for i in ('relative','issued_goal') for d in (0,2,4)]
        elif stage == 'P4':
            conditions = [('relative', g, d, 0, 'fifo', 0)
                          for g in sorted({1.,alpha},reverse=True) for d in (0,2,4)]
            conditions += [('issued_goal',1.,d,0,'fifo',0) for d in (0,2,4)]
        else:
            alpha = .8 if selection is None else float(selection['alpha'])
            conditions = [('relative',g,d,0,'async_simulated',lead)
                          for g in sorted({1.,alpha},reverse=True)
                          for d in (1,2) for lead in (1,2)]
        for state in study_states(cfg,task,split,require_states):
            for policy in ('ript','sft'):
                for interface,gain,delay,index,protocol,lead in conditions:
                    job = dict(stage=stage,task=task,state=state,policy=policy,
                               interface=interface,gain=gain,delay=delay,
                               prediction_start=index,protocol=protocol,
                               lead_steps=lead,repeat=0,split=split)
                    job['case_id'] = (f"{cfg['name']}_{task_key(task)}_{split}_s{state['state_id']:04d}_"
                        f"{policy}_{protocol}_{interface}_g{gain:g}_d{delay}_i{index}_l{lead}_r0")
                    jobs.append(job)
    if len({j['case_id'] for j in jobs}) != len(jobs):
        raise ValueError("Study contains duplicate execution identities")
    return jobs
