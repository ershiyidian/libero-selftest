"""Separate the supervised support from the distribution used to train on it."""
from __future__ import annotations
from collections import defaultdict
import numpy as np

SAMPLING_UNITS = ('parent', 'chunk', 'stratum_chunk', 'stratum_state')


def stratum(row):
    return (str(row.get('suite', '')), int(row['task_id']), str(row['condition']))


def state_key(row):
    return (str(row.get('suite', '')), int(row['task_id']), int(row['state_id']))


def _units(rows):
    if not rows or any(len(r['tokens']) == 0 for r in rows):
        raise ValueError('Teacher demonstrations must contain nonempty chunk sequences')
    return [(i, j) for i, r in enumerate(rows) for j in range(len(r['tokens']))]


def teacher_schedule(rows, updates, batch_size, seed, sampling_unit='parent'):
    if sampling_unit not in SAMPLING_UNITS:
        raise ValueError(f'Unknown sampling unit: {sampling_unit}')
    if any(type(x) is not int or x < 1 for x in (updates, batch_size)):
        raise ValueError('updates and batch_size must be positive integers')
    units = np.asarray(_units(rows), dtype=np.int64)
    if sampling_unit == 'chunk':
        return units[np.random.default_rng(seed).integers(len(units), size=(updates, batch_size))]
    if sampling_unit == 'parent':
        # Historical order and random draws stay unchanged.
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault(row['prefix_id'], []).append(i)
        names = sorted(groups); rng = np.random.default_rng(seed)
        result = np.empty((updates, batch_size, 2), dtype=np.int64)
        for step in range(updates):
            for j in range(batch_size):
                group = groups[names[int(rng.integers(len(names)))]]
                i = group[int(rng.integers(len(group)))]
                result[step, j] = i, int(rng.integers(len(rows[i]['tokens'])))
        return result
    domains = defaultdict(list)
    for i, j in units:
        domains[stratum(rows[int(i)])].append((int(i), int(j)))
    names = sorted(domains)
    # Domain choices are independent of support size and within-domain choices.
    domain_rng = np.random.default_rng(np.random.SeedSequence([seed, 911]))
    unit_rng = np.random.default_rng(np.random.SeedSequence([seed, 912]))
    n = updates * batch_size
    domain_slots = np.concatenate([domain_rng.permutation(len(names))
                                   for _ in range((n + len(names)-1)//len(names))])[:n]
    state_pools = {}
    if sampling_unit == 'stratum_state':
        for d in names:
            pool = defaultdict(list)
            for i, j in domains[d]: pool[state_key(rows[i])].append((i,j))
            state_pools[d] = [pool[k] for k in sorted(pool)]
    result = []
    for index in domain_slots:
        domain = names[int(index)]; pool = domains[domain]
        if sampling_unit == 'stratum_state':
            states = state_pools[domain]
            pool = states[int(unit_rng.integers(len(states)))]
        result.append(pool[int(unit_rng.integers(len(pool)))])
    return np.asarray(result, dtype=np.int64).reshape(updates, batch_size, 2)


def sampling_probabilities(rows, sampling_unit='parent'):
    """Marginal mass per supervised chunk; data quality is not inferred here."""
    if sampling_unit not in SAMPLING_UNITS:
        raise ValueError(f'Unknown sampling unit: {sampling_unit}')
    units = _units(rows)
    result = [np.zeros(len(r['tokens']), np.float64) for r in rows]
    if sampling_unit == 'chunk':
        for out in result: out[:] = 1 / len(units)
    elif sampling_unit == 'parent':
        parents = defaultdict(list)
        for i,r in enumerate(rows): parents[r['prefix_id']].append(i)
        for indices in parents.values():
            for i in indices: result[i][:] = 1 / len(parents) / len(indices) / len(result[i])
    else:
        domains = defaultdict(list)
        for i,j in units: domains[stratum(rows[i])].append((i,j))
        for domain_units in domains.values():
            if sampling_unit == 'stratum_chunk':
                for i,j in domain_units: result[i][j] = 1 / len(domains) / len(domain_units)
            else:
                states = defaultdict(list)
                for i,j in domain_units: states[state_key(rows[i])].append((i,j))
                for state_units in states.values():
                    for i,j in state_units:
                        result[i][j] = 1 / len(domains) / len(states) / len(state_units)
    return result


def exposure_rows(rows, schedule, sampling_unit, weights=None):
    """Expected and realized domain/state exposure; loss weights remain separate."""
    p = sampling_probabilities(rows, sampling_unit)
    counts = [np.zeros(len(r['tokens']), np.int64) for r in rows]
    for i,j in schedule.reshape(-1, 2): counts[int(i)][int(j)] += 1
    total = schedule.shape[0] * schedule.shape[1]
    groups = {}
    for i,r in enumerate(rows):
        d = stratum(r) if 'task_id' in r and 'condition' in r else ('', -1, 'unspecified')
        for level,state in [('stratum', None), ('state', int(r.get('state_id', -1)))]:
            k = (level,*d,state)
            g = groups.setdefault(k, dict(level=level, suite=d[0], task_id=d[1], condition=d[2],
                                         state_id=state, expected_probability=0., draws=0,
                                         unique_chunks=0, weighted_expected_mass=0., weighted_draws=0.))
            g['expected_probability'] += float(p[i].sum())
            g['draws'] += int(counts[i].sum()); g['unique_chunks'] += len(p[i])
            w = 1. if weights is None else float(weights[i])
            g['weighted_expected_mass'] += float(p[i].sum()) * w
            g['weighted_draws'] += int(counts[i].sum()) * w
    for g in groups.values(): g['actual_probability'] = g['draws'] / total
    return sorted(groups.values(), key=lambda g:(g['suite'],g['task_id'],g['condition'],g['level'],
                                                  -1 if g['state_id'] is None else g['state_id']))
