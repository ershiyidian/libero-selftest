"""Completion by physical deadline, with failures retained and censoring explicit."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import read_json, read_jsonl, write_csv, atomic_json


def outcome_at(record, budget):
    """A success boundary is one-based; an early failure is not observed forever."""
    if type(budget) is not int or budget < 1:
        raise ValueError('A deadline is a positive number of control cycles')
    steps = int(record['steps'])
    t = record.get('first_task_success_step', record.get('first_success_local_step'))
    if t is None and record.get('success') and record.get('end_reason') == 'success':
        t = steps  # legacy ordinary episodes terminate at first success
    if type(record.get('success')) is not bool:
        raise ValueError('Success must be a measured boolean')
    if t is not None and not record['success']:
        raise ValueError('This first-success analysis requires first-success termination, not post-success followups')
    if t is not None:
        if type(t) not in (int, np.int64, np.int32) or not 1 <= t <= steps:
            raise ValueError('Invalid first-success boundary')
        if t <= budget:
            return 1.0, float(t)
    if steps < budget:
        raise ValueError(f'Right-censored at {steps} cycles, requested {budget}')
    return 0.0, float(budget)


def cluster_estimate(frame, value, draws=4000, seed=719):
    """Task strata fixed, state clusters resampled. Also return attempt-weighted mean."""
    if type(draws) is not int or draws < 1:
        raise ValueError('Bootstrap draws must be positive')
    if frame.empty or not np.isfinite(frame[value]).all():
        raise ValueError('Expected nonempty, finite observations')
    means = frame.groupby(['task_key', 'state_id'], sort=True)[value].mean()
    strata = [x.to_numpy() for _, x in means.groupby(level=0, sort=True)]
    estimate = float(np.mean([x.mean() for x in strata]))
    rng = np.random.default_rng(seed)
    boot = np.mean([x[rng.integers(len(x), size=(draws, len(x)))].mean(1) for x in strata], axis=0)
    return {'micro': float(frame[value].mean()), 'macro': estimate,
            'ci_low': float(np.quantile(boot, .025)), 'ci_high': float(np.quantile(boot, .975)),
            'tasks': len(strata), 'state_clusters': len(means), 'attempts': len(frame)}


def completion_tables(rows, budgets, baseline, draws=4000):
    frame = pd.DataFrame(rows)
    key = ['task_key', 'state_id', 'condition', 'repeat_id', 'environment_seed', 'policy_seed']
    if frame.duplicated(['method'] + key).any():
        raise ValueError('Repeated method/episode identity')
    expected = set(map(tuple, frame[key].to_numpy()))
    for method, part in frame.groupby('method'):
        if set(map(tuple, part[key].to_numpy())) != expected:
            raise ValueError(f'Incomplete matched panel for {method}')
    if baseline not in set(frame.method):
        raise ValueError('Requested baseline is absent')
    expanded = []
    omit_keys = {"contact_events", "first_contact_details", "friction", "initial_contact_friction"}
    for row in rows:
        row_clean = {k: v for k, v in row.items() if k not in omit_keys}
        for b in budgets:
            success, restricted = outcome_at(row, b)
            expanded.append({**row_clean, 'deadline_steps': b, 'deadline_seconds': b / row['control_hz'],
                             'completion': success, 'restricted_steps': restricted})
    df = pd.DataFrame(expanded)
    cells, effects, tasks = [], [], []
    for (method, condition, b), sub in df.groupby(['method', 'condition', 'deadline_steps'], sort=True):
        result = cluster_estimate(sub, 'completion', draws)
        restricted = cluster_estimate(sub, 'restricted_steps', draws)
        cells.append({'method': method, 'condition': condition, 'deadline_steps': int(b),
                      **result, 'restricted_mean_steps_macro': restricted['macro'],
                      'restricted_mean_steps_micro': restricted['micro']})
        for task, ss in sub.groupby('task_key'):
            tasks.append({'method': method, 'condition': condition, 'deadline_steps': int(b),
                          'task_key': task, **cluster_estimate(ss, 'completion', draws)})
        if method == baseline:
            continue
        ref = df[(df.method == baseline) & (df.condition == condition) & (df.deadline_steps == b)]
        paired = sub.merge(ref[key + ['completion', 'restricted_steps']], on=key,
                           suffixes=('', '_baseline'), validate='one_to_one')
        paired['gain'] = paired.completion - paired.completion_baseline
        paired['time_gain'] = paired.restricted_steps_baseline - paired.restricted_steps
        effects.append({'method': method, 'baseline': baseline, 'condition': condition,
                        'deadline_steps': int(b), **cluster_estimate(paired, 'gain', draws),
                        'won': int((paired.gain == 1).sum()), 'lost': int((paired.gain == -1).sum()),
                        'both_success': int(((paired.completion == 1) & (paired.completion_baseline == 1)).sum()),
                        'restricted_time_saved_macro': cluster_estimate(paired, 'time_gain', draws)['macro']})
    return cells, effects, tasks, expanded


def report(root, baseline='native_ript', draws=4000):
    root = Path(root)
    snapshot = read_json(root / 'switch.json')
    cfg = snapshot['experiment']
    jobs = read_jsonl(root / 'plan.jsonl')
    rows = []
    for job in jobs:
        record = read_json(root / 'episodes' / f"{job['episode_id']}.json")
        if any(record.get(k) != v for k, v in job.items()):
            raise ValueError('Episode differs from the saved switch plan')
        rows.append({**record, 'task_key': f"{cfg['suite']}:{job['task_id']}", 'control_hz': cfg['control_hz']})
    tables = completion_tables(rows, snapshot['deadlines'], baseline, draws)
    for name, values in zip(('curves', 'paired_effects', 'by_task', 'episode_deadlines'), tables):
        write_csv(root / 'analysis' / f'{name}.csv', values)
    atomic_json(root / 'analysis' / 'interpretation.json', {
        'time_origin': 'first physical action after reset/settle',
        'failure_denominator': 'all assigned attempts; no successful-only timing',
        'intervals': 'pointwise task-stratified state bootstrap, not simultaneous confidence bands',
        'restricted_mean': 'E[min(T_success, B)], time to first success capped at B',
        'baseline': baseline, 'records': len(rows),
        'new_executions': sum(r.get('reused_from') is None for r in rows),
        'reused_records': sum(r.get('reused_from') is not None for r in rows),
        'switches': sum(r['switch_count'] for r in rows)})
    # One chart per condition; plotting never participates in estimates.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table = pd.DataFrame(tables[0])
    for condition, sub in table.groupby('condition'):
        fig, ax = plt.subplots()
        for method, part in sub.groupby('method'):
            part = part.sort_values('deadline_steps')
            x = part.deadline_steps.to_numpy() / cfg['control_hz']
            ax.plot(x, part.macro, marker='o', label=method)
        ax.set(xlabel='Physical seconds from episode start', ylabel='Completion probability', ylim=(0, 1))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(root / 'analysis' / f'completion_{condition}.png', dpi=160)
        plt.close(fig)
    return tables[0]


def compare_self(root, native='native_ript', control='self_ript'):
    root = Path(root)
    snapshot = read_json(root / 'switch.json')
    names = {m['name']: m for m in snapshot['methods']}
    if names[control]['initial'] != names[control]['receiver']:
        raise ValueError('The control must receive the same checkpoint')
    jobs = read_jsonl(root / 'plan.jsonl')
    fields = ('task_id', 'state_id', 'repeat_id', 'condition', 'environment_seed', 'policy_seed')
    groups = {name: {tuple(j[k] for k in fields): j for j in jobs if j['method'] == name}
              for name in (native, control)}
    if set(groups[native]) != set(groups[control]):
        raise ValueError('Self-switch panel is not paired')
    reached = 0
    for key, left in groups[native].items():
        right = groups[control][key]
        a = read_json(root / 'episodes' / f"{left['episode_id']}.json")
        b = read_json(root / 'episodes' / f"{right['episode_id']}.json")
        if (a['success'], a['steps']) != (b['success'], b['steps']):
            raise ValueError('Self-switch changed the result')
        reached += int(b['actual_switch_step'] is not None)
        with np.load(root / 'trajectories' / f"{left['episode_id']}.npz", allow_pickle=False) as x, \
             np.load(root / 'trajectories' / f"{right['episode_id']}.npz", allow_pickle=False) as y:
            fields = ['proposed_actions', 'applied_actions', 'chunk_steps', 'chunk_tokens',
                      'initial_state', 'final_state', 'eef_positions']
            fields += [k for k in ('state_history', 'success_flags', 'initial_agentview', 'initial_wristview') if k in x.files]
            for field in fields:
                if not np.array_equal(x[field], y[field]):
                    raise ValueError(f'Self-switch changed {field} for {key}')
    result = {'pairs': len(groups[native]), 'pairs_reaching_switch': reached,
              'same_commands_and_states': True, 'switch_path_covered': reached > 0}
    atomic_json(root / 'analysis' / 'self_comparison.json', result)
    return result


def handoff_curves(root, output, budgets=(64, 128, 256, 512), draws=4000):
    """Recompute existing v6 continuations without old absolute paths or weights."""
    root, output = Path(root), Path(output)
    parents = {p['prefix_id']: p for p in read_jsonl(root / 'prefixes.jsonl')}
    snapshot = read_json(root / 'fork.json')
    config = snapshot['source_config']
    rows = []
    # A receiver is the method. Proposer and repeat remain part of the matched trial identity.
    donor_names = sorted({j['proposal_checkpoint'] for j in read_jsonl(root / 'plan.jsonl')})
    for job in read_jsonl(root / 'plan.jsonl'):
        record = read_json(root / 'outcomes' / f"{job['job_id']}.json")
        p = parents[job['prefix_id']]
        rows.append({**record, 'method': job['continuation_checkpoint'],
                     'task_key': f"{config['suite']}:{p['task_id']}", 'task_id': p['task_id'],
                     'state_id': p['state_id'], 'condition': p['condition'],
                     'repeat_id': 1000 * donor_names.index(job['proposal_checkpoint']) + job['repeat'],
                     'environment_seed': p['environment_seed'], 'policy_seed': p['policy_seed'],
                     'control_hz': config['control_hz']})
    tables = completion_tables(rows, list(budgets), 'ript', draws)
    for name, values in zip(('curves', 'paired_effects', 'by_task', 'episode_deadlines'), tables):
        write_csv(output / f'{name}.csv', values)
    atomic_json(output / 'scope.json', {'time_origin': 'v6 common contact fork, including eight shared issued commands',
                                        'analysis_only': True, 'new_physical_episodes': 0,
                                        'rows': len(rows), 'confidence_bands': 'pointwise, exploratory'})
    return tables[0]
