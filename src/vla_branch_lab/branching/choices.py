"""Exact command identity, independent of candidate names and token identities."""
from pathlib import Path
import numpy as np


def representatives(plans, steps=None, semantics='raw'):
    from ..envs.commands import effective_commands
    a = np.asarray(plans)
    if a.ndim != 3 or a.shape[2] != 7 or not np.isfinite(a).all():
        raise ValueError('Expected finite candidate-by-time-by-seven commands')
    if steps is not None:
        if type(steps) is not int or not 1 <= steps <= a.shape[1]:
            raise ValueError('Invalid executed comparison window')
        a = a[:, :steps]
    if semantics != 'raw':a = effective_commands(a, semantics)
    result = []
    for i in range(len(a)):
        result.append(next((j for j in range(i) if np.array_equal(a[i], a[j])), i))
    return np.asarray(result, dtype=np.int64)


def run_representatives(root, prefixes, names, semantics=None):
    """Legacy fixtures without plan arrays retain their explicit candidate identity."""
    mappings = []
    for p in prefixes:
        with np.load(Path(root) / 'prefixes' / (p['prefix_id'] + '.npz'), allow_pickle=False) as d:
            mapping = representatives(d['plans'], p.get('replacement_steps'), p.get('command_semantics','raw')) if 'plans' in d and not p.get('post_success', False) else np.arange(len(names))
        if len(mapping) != len(names):
            raise ValueError('Candidate array and declared names differ')
        declared = p.get('candidate_representatives')
        if declared is not None and not np.array_equal(mapping, declared):
            raise ValueError('Stored candidate aliases do not match executed commands')
        if semantics is not None:
            with np.load(Path(root)/'prefixes'/(p['prefix_id']+'.npz'),allow_pickle=False) as d:
                if 'plans' in d and not p.get('post_success',False):mapping=representatives(d['plans'],p.get('replacement_steps'),semantics)
        mappings.append(mapping)
    return np.stack(mappings)


def unique_weights(mappings):
    a = np.asarray(mappings)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('Expected integer prefix-by-candidate representatives')
    if np.any(a < 0) or np.any(a > np.arange(a.shape[1])):
        raise ValueError('Representatives must point backwards or to themselves')
    for row in a:
        if not np.array_equal(row[row], row):
            raise ValueError('Representative mapping must be idempotent')
    w = (a == np.arange(a.shape[1])).astype(np.float32)
    return w / w.sum(1, keepdims=True)


def verify_alias_rewards(rewards, mappings):
    r = np.asarray(rewards)
    for i, mapping in enumerate(mappings):
        for c, ref in enumerate(mapping):
            if not np.array_equal(r[i, c], r[i, ref]):
                raise ValueError('Identical commands have different paired outcomes; inspect seeds/history')
