"""Explicit views of existing successful demonstrations; no new labels or rollouts.

Position experiments retain the same demonstrations and relative sampling slots.
Support experiments retain an exact set of (demonstration, original chunk) units.
Dataset randomness is independent of all optimizer and environment randomness.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import os
import numpy as np

from ..io import atomic_json, write_csv, read_json
from .cache import read_cache, write_cache
from .distill import teacher_schedule


def demo_key(row):
    """Job filenames change across routes; paired history and suffix seed do not."""
    return (row.get('suite'), int(row['task_id']), int(row['state_id']),
            row['prefix_id'], row['condition'], int(row['suffix_seed']))


def _indices(row):
    n = len(row['tokens'])
    ids = row.get('original_chunk_indices', list(range(n)))
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError('Original chunk indices must identify unique aligned observations')
    return list(map(int, ids))


def _take(row, slots):
    slots = np.asarray(slots, dtype=np.int64)
    if slots.ndim != 1 or not len(slots) or len(np.unique(slots)) != len(slots):
        raise ValueError('Select nonempty, unique chunk slots')
    if slots.min() < 0 or slots.max() >= len(row['tokens']):
        raise ValueError('Chunk slot is outside its demonstration')
    ids = _indices(row)
    result = {**row, 'context': row['context'][slots].copy(), 'tokens': row['tokens'][slots].copy(),
              'original_chunk_indices': [ids[i] for i in slots],
              'original_chunks': int(row.get('original_chunks', len(row['tokens'])))}
    result.pop('chunks', None)
    return result


def _publish(source, output, saved, rows, anchors, states, definition, extra=()):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source:
        raise ValueError('Write a separate view; keep the complete source cache')
    definition = {'format_version': 1, 'source_relative': os.path.relpath(source, output), **definition}
    marker = output / 'selection.json'
    selected = [{'identity': list(demo_key(r)), 'demo_id': r.get('demo_id'),
                 'original_chunk_indices': _indices(r)} for r in rows]
    definition['selected'] = selected
    if (output / 'training_cache.json').exists():
        if not marker.exists() or read_json(marker) != definition:
            raise FileExistsError('This cache view already has a different selection; choose a new output')
        old_saved, old_rows, old_anchors, old_states = read_cache(output)
        if old_states != states or len(old_rows) != len(rows) or len(old_anchors) != len(anchors):
            raise ValueError('Previously saved view is incomplete')
        for a, b in zip(old_rows + old_anchors, rows + anchors):
            for name in ('context', 'tokens'):
                if not np.array_equal(a[name], b[name]):
                    raise ValueError('Source arrays differ from the saved selection')
        return read_json(output / 'selection_summary.json')
    meta = dict(saved)
    meta['fragment_view'] = definition
    write_cache(output, meta, rows, anchors, states)
    atomic_json(marker, definition)
    units = []
    for row in rows:
        for slot, original in enumerate(_indices(row)):
            units.append({'suite': row.get('suite'), 'task_id': row['task_id'], 'state_id': row['state_id'],
                          'condition': row['condition'], 'prefix_id': row['prefix_id'],
                          'suffix_seed': row['suffix_seed'], 'demo_id': row.get('demo_id'),
                          'relative_slot': slot, 'original_chunk_index': original})
    write_csv(output / 'selected_chunks.csv', units)
    if extra:
        write_csv(output / 'excluded_demonstrations.csv', list(extra))
    summary = {'demonstrations': len(rows), 'parents': len({r['prefix_id'] for r in rows}),
               'state_clusters': len({(r.get('suite'), r['task_id'], r['state_id']) for r in rows}),
               'unique_chunks': len(units), 'tokens': sum(np.asarray(r['tokens']).size for r in rows),
               'anchor_contexts': sum(len(r['tokens']) for r in anchors),
               'selection_kind': definition['kind'], 'data_seed': definition.get('data_seed'),
               'new_environment_interactions': 0,
               'strata_chunks': {f'{k[0]}:{k[1]}': v for k, v in
                                  sorted(Counter((u['task_id'], u['condition']) for u in units).items())}}
    atomic_json(output / 'selection_summary.json', summary)
    return summary


def window_cache(source, output, position='first', chunks=4, data_seed=0):
    if position not in ('first', 'last', 'random'):
        raise ValueError('Position must be first, last, or random')
    if type(chunks) is not int or chunks < 1 or type(data_seed) is not int or data_seed < 0:
        raise ValueError('Positive window length and nonnegative integer data seed are required')
    saved, teacher, anchors, states = read_cache(source)
    rng = np.random.default_rng(data_seed)
    selected = []
    for row in teacher:
        n = len(row['tokens']); k = min(chunks, n)
        start = 0 if position == 'first' else n - k if position == 'last' else int(rng.integers(n-k+1))
        selected.append(_take(row, np.arange(start, start+k)))
    return _publish(source, output, saved, selected, anchors, states,
                    {'kind': 'contiguous_window', 'position': position, 'chunks': chunks,
                     'data_seed': data_seed if position == 'random' else None,
                     'unit': 'teacher-generated chunk, not an independent physical action'})


def _reference_slots(full_rows, reference_rows):
    lookup = {demo_key(r): (i, r) for i, r in enumerate(full_rows)}
    if len(lookup) != len(full_rows):
        raise ValueError('Duplicate physical demonstration identities')
    selections = {}
    for ref in reference_rows:
        key = demo_key(ref)
        if key not in lookup:
            raise ValueError(f'Reference demonstration is absent from the complete teacher pool: {key}')
        i, row = lookup[key]
        n = len(ref['tokens'])
        if n > len(row['tokens']):
            raise ValueError('Reference is longer than its complete-teacher prefix')
        for field in ('context', 'tokens'):
            if not np.array_equal(ref[field], row[field][:n]):
                raise ValueError(f'Reference is not the exact beginning of the complete teacher {field}')
        if i in selections:
            raise ValueError('Repeated reference identity would duplicate supervision')
        selections[i] = np.arange(n)
    return selections


def support_cache(source, reference, output, mode='return_selected', data_seed=0):
    """Match the reference chunk count, task and condition; state coverage remains measured.

    Random mode samples distinct CHUNKS without replacement, not contiguous traces.
    It uses the reference's per-(task,condition) quotas, so these two covariates are
    matched in addition to total supervision. It does not match parents or difficulty.
    """
    if mode not in ('return_selected', 'random_matched') or type(data_seed) is not int or data_seed < 0:
        raise ValueError('Unknown support mode or invalid dataset seed')
    saved, teacher, anchors, states = read_cache(source)
    rsaved, refs, _, rstates = read_cache(reference)
    if states != rstates:
        raise ValueError('Reference and teacher views must use the same source-state panel')
    exact = _reference_slots(teacher, refs)
    quota = Counter()
    for i, slots in exact.items():
        quota[(teacher[i]['task_id'], teacher[i]['condition'])] += len(slots)
    if mode == 'return_selected':
        selections = exact
    else:
        pools = defaultdict(list)
        for i, r in enumerate(teacher):
            for j in range(len(r['tokens'])):
                pools[(r['task_id'], r['condition'])].append((i, j))
        rng = np.random.default_rng(data_seed)
        selections = defaultdict(list)
        for stratum, count in sorted(quota.items()):
            pool = pools[stratum]
            for pick in rng.choice(len(pool), count, replace=False):
                i, j = pool[int(pick)]; selections[i].append(j)
    selected = [_take(teacher[i], sorted(slots)) for i, slots in sorted(selections.items())]
    excluded = [{**{k:r[k] for k in ('prefix_id','task_id','state_id','condition','suffix_seed','demo_id')},
                 'excluded_chunks': len(r['tokens']),
                 'meaning': 'full-teacher successful demonstration absent from old-return-selected cache'}
                for i,r in enumerate(teacher) if i not in exact]
    return _publish(source, output, saved, selected, anchors, states,
                    {'kind': mode, 'reference_relative': os.path.relpath(Path(reference).resolve(), Path(output).resolve()),
                     'data_seed': data_seed if mode == 'random_matched' else None,
                     'quota': {f'{k[0]}:{k[1]}':v for k,v in sorted(quota.items())},
                     'selection_unit': 'distinct supervised chunks; no trajectory-contiguity claim'}, excluded)


def compare_positions(roots, output, updates=200, batch_size=8, seeds=(0,1,2)):
    """Prove the stated matched-budget comparison using the actual selected tensors."""
    roots = [Path(p).resolve() for p in roots]
    caches = [read_cache(p) for p in roots]
    _, baseline, anchors, states = caches[0]
    result = []
    for root, (_, rows, other_anchors, other_states) in zip(roots, caches):
        if states != other_states or len(rows) != len(baseline) or len(other_anchors) != len(anchors):
            raise ValueError('Position views differ in source population')
        if [demo_key(r) for r in rows] != [demo_key(r) for r in baseline]:
            raise ValueError('Position views differ in demonstration order or identity')
        if [len(r['tokens']) for r in rows] != [len(r['tokens']) for r in baseline]:
            raise ValueError('Position views must have identical per-demonstration chunk counts')
        for a,b in zip(anchors, other_anchors):
            if not all(np.array_equal(a[f], b[f]) for f in ('context','tokens')):
                raise ValueError('KL anchor arrays differ')
        for seed in seeds:
            if not np.array_equal(teacher_schedule(baseline,updates,batch_size,seed),
                                  teacher_schedule(rows,updates,batch_size,seed)):
                raise ValueError('Relative-slot training schedules differ')
        result.append({'root':str(root),'demonstrations':len(rows),
                       'unique_chunks':sum(len(r['tokens']) for r in rows),
                       'teacher_draws_per_seed':updates*batch_size,'seeds':list(seeds),
                       'same_relative_slot_schedule':True,'same_anchors':True})
    atomic_json(Path(output), {'comparisons':result,
                'interpretation':'Same data identities and optimizer draws; actual temporal positions differ.'})
    return result


def check_first4_reference(view_root, validation_view, old_fit_root, output):
    """Check the exact saved v8 crop reference before reusing its evaluation.

    This reads old sampling records, not old test results, and never chooses a seed.
    A mismatch asks for the supplied first4 retraining configuration instead.
    """
    view_root, validation_view = Path(view_root).resolve(), Path(validation_view).resolve()
    train_saved, rows, _, train_states = read_cache(view_root)
    val_saved, _, _, val_states = read_cache(validation_view)
    if train_states & val_states:
        raise ValueError('Training and validation states overlap')
    expected_sources = [Path(train_saved['fragment_view']['source_relative']).name,
                        Path(val_saved['fragment_view']['source_relative']).name]
    expected = dict(updates=200,batch_size=8,learning_rate=1e-5,retention=.1,
                    weighting='uniform',grad_clip=1.,save_every=50)
    reports=[]
    for seed in (0,1,2):
        directory=Path(old_fit_root).resolve()/f'seed_{seed:03d}'
        fit=read_json(directory/'fit.json');spec=fit['spec']
        if spec.get('max_teacher_chunks') != 4 or spec['optimizer'] != expected:
            raise ValueError('Old first4 reference used a different fitting recipe; retrain first4')
        if [Path(spec['train_root']).name,Path(spec['validation_root']).name] != expected_sources:
            raise ValueError('Old first4 fit referenced different training/validation caches')
        student=train_saved['spec']['student']
        original = {c['name']:c['path'] for c in fit['experiment']['checkpoints']}[student]
        current = {c['name']:c['path'] for c in train_saved['experiment']['checkpoints']}[student]
        if original != current:
            raise ValueError('Old first4 reference used a different initial student')
        meta=read_json(directory/'teacher_schedule.json')['demonstrations']
        expected_meta=[dict(index=i,demo_id=r.get('demo_id',str(i)),prefix_id=r['prefix_id'],chunks=len(r['tokens']))
                       for i,r in enumerate(rows)]
        if meta != expected_meta:
            raise ValueError('Old first4 data order or per-demonstration length differs')
        with np.load(directory/'teacher_schedule.npz',allow_pickle=False) as data:
            if not np.array_equal(data['indices'], teacher_schedule(rows,200,8,seed)):
                raise ValueError('Old first4 relative-slot sample schedule differs')
        reports.append({'seed':seed,'data_order_and_schedule_equal':True,'optimizer_equal':True})
    atomic_json(Path(output),{'old_fit_root':str(Path(old_fit_root).resolve()),'comparisons':reports,
                'meaning':'Reference uses the exact full-teacher first4 view. No new policy was run.'})
    return reports
