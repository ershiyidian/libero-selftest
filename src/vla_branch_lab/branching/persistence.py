"""Separate endpoint success from continuous task-predicate persistence.

No result is relabelled. Durations refer to sampled control boundaries, not to
unobserved substeps or a claim that a grasp/support relation has been verified.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
from ..io import read_json, write_csv, atomic_json


def flag_metrics(flags: Sequence[bool], control_hz: float = 20.0) -> dict:
    values = np.asarray(flags)
    if values.ndim != 1 or len(values) == 0 or values.dtype.kind != 'b':
        raise ValueError('A nonempty measured boolean success sequence is required')
    if not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError('control_hz must be positive and finite')
    longest_bad = longest_good = bad = good = 0
    first_bad = recovery = None
    for index, value in enumerate(values):
        if value:
            good += 1; bad = 0
            if first_bad is not None and recovery is None:
                recovery = index + 1
        else:
            bad += 1; good = 0
            if first_bad is None:
                first_bad = index + 1
        longest_bad = max(longest_bad, bad)
        longest_good = max(longest_good, good)
    result = {
        'terminal_success_steps': good,
        'final_success': bool(values[-1]),
        'continuous_success': bool(values.all()),
        'fraction_successful': float(values.mean()),
        'observed_steps': len(values),
        'observed_seconds': len(values) / control_hz,
        'longest_failure_steps': longest_bad,
        'longest_failure_seconds': longest_bad / control_hz,
        'longest_success_steps': longest_good,
        'longest_success_seconds': longest_good / control_hz,
        'first_failure_step': first_bad,
        'first_recovery_step': recovery,
    }
    for milliseconds in (100,250,500):
        required=int(np.ceil(milliseconds*control_hz/1000))
        result[f'terminal_dwell_{milliseconds}ms']=bool(good>=required)
    return result


def report_persistence(root, output=None, control_hz=None):
    """Read all outcomes; require raw flags when reporting run-length statistics."""
    from .analysis import dataset, clustered_interval
    root = Path(root).expanduser().resolve()
    out = Path(output).resolve() if output else root / 'persistence_analysis'
    prefixes, names, _, outcomes = dataset(root)
    if not all(p.get('post_success') is True for p in prefixes):
        raise ValueError('Use a post-success dataset, separate from task completion')
    snapshot = read_json(root / 'fork.json')['source_config']
    hz = snapshot.get('control_hz', 20) if control_hz is None else control_hz
    ids = {p['prefix_id']: p for p in prefixes}
    rows = []
    for row in outcomes:
        path = root / 'suffix_traces' / (row['job_id'] + '.npz')
        if 'success_flags' in row:
            flags = np.asarray(row['success_flags'])
        elif path.is_file():
            with np.load(path, allow_pickle=False) as data:
                flags = data['success_flags'].copy()
        else:
            raise FileNotFoundError(f'Raw flags required for persistence durations: {path}')
        metrics = flag_metrics(flags, hz)
        if metrics['observed_steps'] != row['steps']:
            raise ValueError('Success flags and suffix duration disagree')
        if metrics['final_success'] != row['success']:
            raise ValueError('Post-success endpoint label and raw flags disagree')
        prefix = ids[row['prefix_id']]
        rows.append({**row, 'task_id': prefix['task_id'], 'state_id': prefix['state_id'], **metrics})
    write_csv(out / 'per_suffix.csv', rows)
    summaries = []
    metrics = ('final_success', 'continuous_success', 'fraction_successful',
               'longest_failure_seconds', 'longest_success_seconds',
               'terminal_dwell_100ms','terminal_dwell_250ms','terminal_dwell_500ms')
    for name in names:
        subset = [r for r in rows if r['candidate_name'] == name]
        if not subset:
            continue
        for metric in metrics:
            values = np.asarray([r[metric] for r in subset], float)
            summaries.append({'method': name, 'metric': metric,
                              'micro_mean': float(values.mean()),
                              'observed_min': float(values.min()), 'observed_max': float(values.max()),
                              'observed_median':float(np.median(values)), 'observed_q95':float(np.quantile(values,.95)),
                              'sample_count':len(values),
                              **clustered_interval(values, subset)})
    write_csv(out / 'metrics.csv', summaries)
    atomic_json(out / 'definition.json', {
        'control_hz': hz, 'primary_benchmark_success_unchanged': True,
        'interpretation': 'Endpoint, continuous predicate and occupancy are distinct. '
                          'Force/release branches do not redefine original task success.'})
    return out
