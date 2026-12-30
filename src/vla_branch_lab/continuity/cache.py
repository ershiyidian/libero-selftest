"""Portable teacher-token/student-context data. No simulator or model is needed to inspect it."""
from pathlib import Path
import os
import numpy as np
from ..io import read_json, atomic_json, atomic_npz, write_csv


def write_cache(output, saved, trajectories, anchors, states):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    arrays, manifest = {}, {'format_version': 1, 'saved': saved,
                            'states': sorted([list(s) for s in states]), 'teacher': [], 'anchors': []}
    for kind, rows in [('teacher', trajectories), ('anchors', anchors)]:
        for i, row in enumerate(rows):
            context, tokens = np.asarray(row['context']), np.asarray(row['tokens'])
            if not len(tokens) or len(context) != len(tokens) or not np.isfinite(context).all():
                raise ValueError('Aligned, finite, nonempty contexts/tokens are required')
            if not np.issubdtype(tokens.dtype, np.integer):
                raise ValueError('Teacher tokens must be integer IDs')
            key = f'{kind}_{i:06d}'
            arrays[key + '_context'] = context.copy()
            arrays[key + '_tokens'] = tokens.copy()
            metadata = {k: v for k, v in row.items() if k not in ('context', 'tokens')}
            if 'source_raw' in metadata:
                metadata['source_raw_relative'] = os.path.relpath(metadata.pop('source_raw'), output)
            manifest[kind].append({**metadata, 'array_key': key, 'chunks': len(tokens)})
    if not trajectories:
        raise ValueError('No successful teacher trajectories to cache')
    atomic_npz(output / 'training_cache.npz', **arrays)
    atomic_json(output / 'training_cache.json', manifest)
    from .distill import population
    summary = {mode: population(trajectories, anchors, mode)
               for mode in ('uniform', 'positive_gain', 'positive_uniform')}
    atomic_json(output / 'population.json', summary)
    write_csv(output / 'demonstrations.csv', [
        {**{k: v for k, v in row.items() if k not in ('context', 'tokens')}, 'chunks': len(row['tokens'])}
        for row in trajectories])
    return manifest


def read_cache(root):
    root = Path(root).resolve()
    manifest = read_json(root / 'training_cache.json')
    if manifest['format_version'] != 1:
        raise ValueError('Unknown training cache format')
    groups = []
    with np.load(root / 'training_cache.npz', allow_pickle=False) as data:
        for kind in ('teacher', 'anchors'):
            rows = []
            for item in manifest[kind]:
                meta = dict(item)
                key = meta.pop('array_key')
                context, tokens = data[key + '_context'].copy(), data[key + '_tokens'].copy()
                if len(tokens) != meta['chunks'] or len(context) != len(tokens) or not np.isfinite(context).all():
                    raise ValueError(f'Incomplete cache member {key}')
                if 'source_raw_relative' in meta:
                    meta['source_raw'] = str((root / meta.pop('source_raw_relative')).resolve())
                rows.append({**meta, 'context': context, 'tokens': tokens})
            groups.append(rows)
    return manifest['saved'], groups[0], groups[1], {tuple(s) for s in manifest['states']}


def prepare_cache(source, output):
    from .distill import examples
    saved, trajectories, anchors, states = examples(source)
    saved = dict(saved)
    saved['cache_origin'] = str(Path(source).resolve())
    return write_cache(output, saved, trajectories, anchors, states)


def evidence_files(cache_root, project_root, checkpoint=None):
    """Pin the actually used positive demos and complete small learning arrays, not every rollout."""
    cache_root, project_root = Path(cache_root).resolve(), Path(project_root).resolve()
    _, trajectories, _, _ = read_cache(cache_root)
    paths = [cache_root / name for name in ('training_cache.json', 'training_cache.npz',
                                           'population.json', 'demonstrations.csv')]
    for row in trajectories:
        if row['weight'] > 0 and 'source_raw' in row:
            raw = Path(row['source_raw'])
            paths.extend([raw, raw.parent.parent / 'outcomes' / (raw.stem + '.json')])
    if checkpoint:
        paths.append(Path(checkpoint).resolve())
    files = []
    for path in dict.fromkeys(paths):
        if not path.is_file():
            raise FileNotFoundError(f'Learning evidence is missing on this server: {path}')
        files.append(str(path.relative_to(project_root)))
    return {'format_version': 1, 'files': sorted(set(files)),
            'selection': 'all cached teacher data and anchors; all positive-weight raw demos; fixed seed prior'}


def subset_cache(source, output, count=5, condition='delay_two', seed=0):
    saved, teacher, anchors, states = read_cache(source)
    eligible = [r for r in teacher if r.get('condition') == condition]
    if type(count) is not int or not 0 < count <= len(eligible):
        raise ValueError('Requested number of successful demonstrations is unavailable')
    rng = np.random.default_rng(seed)
    chosen = [eligible[int(i)] for i in rng.choice(len(eligible), count, replace=False)]
    saved = dict(saved)
    saved['random_subset'] = {'seed':seed,'condition':condition,'count':count,
                              'eligible_successful_demonstrations':len(eligible),
                              'selection':'uniform without replacement; demonstration count, not token budget matched'}
    return write_cache(output, saved, chosen, anchors, states)
