from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from ..io import atomic_json
from .mechanism_config import build_mechanism


def rank_conditions(metrics, max_native_drop=.05):
    required = ['R0'] + [f'C{i}' for i in range(1, 11)]
    if set(metrics) != set(required):
        raise ValueError('Selection requires every declared control and both deadlines')
    baselines = ['C1', 'C2', 'C3', 'C8', 'C10']
    strongest = max(metrics[c]['delayed_success'] for c in baselines)
    candidates = []
    for name in ['C4', 'C5', 'C6', 'C7']:
        row = dict(metrics[name], condition=name)
        row['native_drop'] = metrics['R0']['native_success'] - row['native_success']
        row['delayed_increment_vs_best_baseline'] = row['delayed_success'] - strongest
        row['eligible'] = row['native_drop'] <= max_native_drop and row['delayed_success'] > strongest
        candidates.append(row)
    ranked = sorted((r for r in candidates if r['eligible']),
                    key=lambda r: (-r['delayed_success'], r['delayed_restricted_steps'], r['condition']))
    return [r['condition'] for r in ranked[:2]], candidates


def select_conditions(cfg, screen_root, output):
    root = Path(screen_root)
    if root.resolve() != Path(cfg['output_root']).resolve():
        raise ValueError('Use the screen configuration matching --screen-root')
    jobs = build_mechanism(cfg, 'gain_match', require_states=True)
    records = []
    for job in jobs:
        path = root/'runs/raw'/(job['case_id']+'.json')
        if not path.is_file():
            raise FileNotFoundError(f'Incomplete screen: {path}')
        if not (root/'runs/trajectories'/(job['case_id']+'.npz')).is_file():
            raise FileNotFoundError(f'Missing screen trajectory: {job["case_id"]}')
        row = json.loads(path.read_text())
        if row['specification']['study'] != cfg or row['specification']['job'] != job:
            raise ValueError(f'Screen result definition differs: {job["case_id"]}')
        if row['split'] != 'screen':
            raise ValueError('Confirmation data cannot select a control')
        records.append((job, row))
    grouped = defaultdict(list)
    for job, row in records:
        grouped[(job['condition_name'], job['delay'], row['suite'], row['task_id'], row['policy_name'])].append(row)
    cells = []
    for (control, delay, suite, task, policy), rows in sorted(grouped.items()):
        cells.append(dict(condition=control, delay=delay, suite=suite, task=task, policy=policy,
                          n=len(rows), success_rate=float(np.mean([r['success'] for r in rows])),
                          restricted_steps=float(np.mean([r['first_success_step'] if r['success'] else r['horizon'] for r in rows]))))
    metrics = {}
    for control in ['R0']+[f'C{i}' for i in range(1,11)]:
        native = [r for r in cells if r['condition']==control and r['delay']==0]
        delayed = [r for r in cells if r['condition']==control and r['delay']==4]
        expected_cells = 4
        if len(native)!=expected_cells or len(delayed)!=expected_cells:
            raise ValueError(f'Incomplete task/policy support for {control}')
        metrics[control] = {'native_success':float(np.mean([r['success_rate'] for r in native])),
                            'delayed_success':float(np.mean([r['success_rate'] for r in delayed])),
                            'delayed_restricted_steps':float(np.mean([r['restricted_steps'] for r in delayed]))}
    selected, candidates = rank_conditions(metrics)
    result = {'selection_kind':'complete_screen_observed_outcomes_v1',
              'screen_source_root':str(root.resolve()), 'screen_records':len(records),
              'screen_config':cfg, 'deadline':cfg['horizon'],
              'additional_conditions':selected, 'candidate_metrics':candidates,
              'all_controls':metrics, 'task_policy_cells':cells,
              'rule':'equal-task-and-policy mean; native drop <= .05; delayed success exceeds C1/C2/C3/C8/C10; at most two',
              'no_improving_candidate':not selected}
    destination=Path(output)
    if destination.exists():
        previous=json.loads(destination.read_text())
        if previous!=result:
            raise ValueError('Existing selection differs; do not replace a published confirmation choice')
    else:
        atomic_json(destination,result)
    return result
