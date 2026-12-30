"""How much closed-loop teacher control is needed before returning to the student?

All alternatives start from the same observed, unfinished history. Each teacher
chunk is generated from a fresh observation; no open-loop 32-step prediction is
miscounted as four feedback steps. The committed command queue is never cleared.
"""
from pathlib import Path
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
import yaml
from ..config import experiment_from_dict
from ..io import atomic_json, atomic_npz, read_json, read_jsonl, write_jsonl, write_csv
from ..plan import seed_for
from .spec import SwitchMethod, publish_snapshot
from .policy import SwitchingPolicy
from .recovery import _balanced, collect_suffix, read_complete


def load_spec(path):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    source = (path.parent / data['source_run']).resolve()
    source_snapshot = read_json(source / 'switch.json')
    cfg = experiment_from_dict(source_snapshot['experiment'])
    data.setdefault('student', 'ript'); data.setdefault('teacher', 'sft')
    data.setdefault('source_methods', ['native_ript'])
    data.setdefault('cut_step', 128); data.setdefault('prefix_limit', 16)
    data.setdefault('repeats', 2); data.setdefault('seed', 819)
    data.setdefault('split', 'development')
    data.setdefault('methods', [dict(name='student', initial=data['student']),
                               dict(name='teacher_1', teacher_chunks=1),
                               dict(name='teacher_4', teacher_chunks=4),
                               dict(name='teacher_8', teacher_chunks=8),
                               dict(name='teacher_end', initial=data['teacher'])])
    # Additional trained recipients are explicit paths, never best-seed discovery.
    if data.get('checkpoints'):
        from dataclasses import replace
        from ..config import Checkpoint
        existing = {c.name for c in cfg.checkpoints}
        added = []
        for cp in data['checkpoints']:
            if cp['name'] in existing:
                raise ValueError('Additional checkpoint names must be distinct')
            added.append(Checkpoint(cp['name'], str((path.parent / cp['path']).resolve())))
            existing.add(cp['name'])
        cfg = replace(cfg, checkpoints=cfg.checkpoints + tuple(added))
    for key in ('cut_step', 'prefix_limit', 'repeats'):
        if type(data[key]) is not int or data[key] < 1:
            raise ValueError(f'{key} must be positive')
    if data['cut_step'] % cfg.executed_actions_per_chunk or data['cut_step'] >= cfg.horizon:
        raise ValueError('The cut must be an existing chunk boundary before the horizon')
    if data['repeats'] < 2:
        raise ValueError('At least two repeats are needed for independent estimate/demonstrate phases')
    names = [m['name'] for m in data['methods']]
    if len(set(names)) != len(names) or 'student' not in names:
        raise ValueError('Unique methods and a student baseline are required')
    for m in data['methods']:
        if 'teacher_chunks' in m:
            n = m['teacher_chunks']
            if type(n) is not int or n < 1 or n * cfg.executed_actions_per_chunk >= cfg.horizon - data['cut_step']:
                raise ValueError('A finite teacher burst must end before the remaining horizon')
            cfg.checkpoint(m.get('return_to', data['student']))
        else:
            if 'return_to' in m:
                raise ValueError('return_to is only defined for a finite teacher burst')
            cfg.checkpoint(m['initial'])
    cfg.checkpoint(data['teacher']); cfg.checkpoint(data['student'])
    if source_snapshot['context_checkpoint'] != data['student']:
        raise ValueError('Source contexts must come from the initial student')
    output = (Path(cfg.project_root) / data['output_dir']).resolve()
    return data, cfg, source, output, source_snapshot


def prepare(path):
    spec, cfg, source, root, source_snapshot = load_spec(path)
    snapshot = {'format_version': 1, 'spec': spec, 'experiment': cfg.serializable(),
                'source_snapshot': source_snapshot, 'source_relative': os.path.relpath(source, root),
                'source_spec': str(Path(path).resolve())}
    publish_snapshot(root, 'burst.json', snapshot)
    records, eligible, excluded = [], [], []
    for job in read_jsonl(source / 'plan.jsonl'):
        if job['method'] not in spec['source_methods']:
            continue
        row = read_json(source / 'episodes' / (job['episode_id'] + '.json'))
        if any(row.get(k) != v for k, v in job.items()):
            raise ValueError('Source job identity differs')
        records.append(row)
        if row['steps'] <= spec['cut_step']:
            excluded.append({'source_episode': row['episode_id'], 'reason': 'finished_by_observed_cut'})
            continue
        with np.load(source / 'trajectories' / (row['episode_id'] + '.npz'), allow_pickle=False) as z:
            if 'state_history' not in z or 'student_contexts' not in z:
                raise ValueError('Source needs full boundary states and student contexts')
        eligible.append(row)
    parents, jobs = [], []
    for index, row in enumerate(_balanced(eligible, spec['prefix_limit'], spec['seed'])):
        parent = {'prefix_id': f'prefix_{index:06d}', 'source_episode': row['episode_id'],
                  'source_run': str(source), 'source_method': row['method'],
                  'task_id': row['task_id'], 'state_id': row['state_id'], 'condition': row['condition'],
                  'cut_step': spec['cut_step'], 'suite': cfg.suite,
                  'environment_seed': row['environment_seed'], 'policy_seed': row['policy_seed']}
        parents.append(parent)
        for repeat in range(spec['repeats']):
            continuation_seed = seed_for(spec['seed'], index, repeat, 8201)
            for method in spec['methods']:
                name = method['name']
                initial = spec['teacher'] if 'teacher_chunks' in method else method['initial']
                jobs.append({'index': len(jobs), 'job_id': f'suffix_{len(jobs):07d}',
                             'prefix_id': parent['prefix_id'], 'candidate': name, 'method': name,
                             'receiver': initial, 'teacher_chunks': method.get('teacher_chunks'),
                             'repeat': repeat, 'suffix_seed': continuation_seed,
                             'phase': 'estimate' if repeat < spec['repeats'] // 2 else 'demonstrate',
                             'task_id': row['task_id'], 'state_id': row['state_id'],
                             'condition': row['condition'], 'suite': cfg.suite})
                if 'return_to' in method:
                    jobs[-1]['return_to'] = method['return_to']
        atomic_json(root / 'prefixes' / (parent['prefix_id'] + '.json'), parent)
    write_jsonl(root / 'prefixes.jsonl', parents)
    write_jsonl(root / 'source_records.jsonl', records)
    write_jsonl(root / 'plan.jsonl', jobs)
    write_jsonl(root / 'not_applicable.jsonl', excluded)
    atomic_json(root / 'budget.json', {'source_records': len(records), 'eligible_prefixes': len(eligible),
                'selected_prefixes': len(parents),
                'state_clusters': len({(p['task_id'], p['state_id']) for p in parents}),
                'suffix_upper_bound': len(jobs), 'replay_steps_upper_bound': len(jobs) * spec['cut_step'],
                'selection': 'unfinished at fixed time, state-first; no future outcome selection'})
    return root, jobs


def make_receiver(policies, method, spec, cfg):
    if 'teacher_chunks' in method:
        initial, receiver = spec['teacher'], method.get('return_to', spec['student'])
        step = method['teacher_chunks'] * cfg.executed_actions_per_chunk
        obj = SwitchMethod(method['name'], initial, receiver, step)
        return SwitchingPolicy({'initial': policies[initial], 'receiver': policies[receiver]}, obj)
    name = method['initial']
    return SwitchingPolicy({'initial': policies[name]}, SwitchMethod(method['name'], name))


def worker(path, rank, world_size, gpu):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    spec, cfg, source, root, source_snapshot = load_spec(path)
    saved = read_json(root / 'burst.json')
    if saved['spec'] != spec or saved['experiment'] != cfg.serializable() or saved['source_snapshot'] != source_snapshot:
        raise ValueError('Prepared burst sources/configuration changed')
    configure_torch(cfg, spec['seed'])
    from ..assets import load_language
    from ..policies.quest import QuestPolicy, compare_decoders
    from ..envs.libero import LiberoEnvironment
    from ..branching.core import replay_prefix
    names = ({spec['student'], spec['teacher']}
             | {m['initial'] for m in spec['methods'] if 'initial' in m}
             | {m['return_to'] for m in spec['methods'] if 'return_to' in m})
    embeddings = load_language(cfg)
    policies = {name: QuestPolicy(cfg, cfg.checkpoint(name).path, embeddings) for name in sorted(names)}
    for name, policy in policies.items():
        policy.model.requires_grad_(False)
        if not compare_decoders(cfg.checkpoint(spec['student']).path, cfg.checkpoint(name).path)['equal']:
            raise ValueError('Burst study uses one shared skill decoder/codebook')
    methods = {m['name']: m for m in spec['methods']}
    parents = {p['prefix_id']: p for p in read_jsonl(root / 'prefixes.jsonl')}
    env, task = None, None
    try:
        for job in read_jsonl(root / 'plan.jsonl')[rank::world_size]:
            if read_complete(root, job):
                continue
            parent = parents[job['prefix_id']]
            if task != parent['task_id']:
                if env is not None:
                    env.close()
                task = parent['task_id']; env = LiberoEnvironment(cfg, task)
            record = read_json(source / 'episodes' / (parent['source_episode'] + '.json'))
            condition = next(c for c in cfg.conditions if c.name == parent['condition'])
            try:
                with np.load(source / 'trajectories' / (parent['source_episode'] + '.npz'), allow_pickle=False) as z:
                    trace = {k: z[k] for k in z.files}
                begin = time.perf_counter()
                obs, _, delay, success = replay_prefix(env, trace, record, condition, parent['cut_step'])
                replay_time = time.perf_counter() - begin
                if success:
                    raise ValueError('Source already completed at/before cut')
                receiver = make_receiver(policies, methods[job['method']], spec, cfg)
                result, arrays = collect_suffix(cfg, env, receiver, policies[spec['student']], obs, delay,
                                                task=task, cut=parent['cut_step'], seed=job['suffix_seed'])
                owners = arrays['chunk_policy_names']
                arrays['teacher_chunk_mask'] = owners == spec['teacher']
                teacher_steps = 0
                for i, start in enumerate(arrays['chunk_steps']):
                    end = int(arrays['chunk_steps'][i+1]) if i+1 < len(owners) else result['steps']
                    if owners[i] == spec['teacher']:
                        teacher_steps += end - int(start)
                result.update({**job, 'record_kind': 'burst_suffix', 'parent_episode': parent['source_episode'],
                    'source_method': parent['source_method'], 'physical_gpu': gpu,
                    'replay_steps': parent['cut_step'], 'replay_seconds': replay_time,
                    'actual_return_step': receiver.switched_at, 'teacher_proposed_steps': teacher_steps,
                    'teacher_policy_calls': int(arrays['teacher_chunk_mask'].sum()),
                    'delay_steps': condition.delay_steps, 'delay_scope': condition.delay_scope,
                    'context_checkpoint': cfg.checkpoint(spec['student']).path})
                from .attribution import describe
                timing, role_arrays = describe(result, methods[job['method']], spec)
                result.update(timing); arrays.update(role_arrays)
                from .attribution import TEACHER
                arrays['teacher_chunk_mask'] = role_arrays['proposed_policy_roles'][arrays['chunk_steps']] == TEACHER
                result['teacher_proposed_steps'] = int(np.count_nonzero(role_arrays['proposed_policy_roles'] == TEACHER))
                result['teacher_policy_calls'] = int(arrays['teacher_chunk_mask'].sum())
                atomic_npz(root / 'suffix_traces' / (job['job_id'] + '.npz'), **arrays)
                atomic_json(root / 'outcomes' / (job['job_id'] + '.json'), result)
                (root / 'errors' / (job['job_id'] + '.json')).unlink(missing_ok=True)
                print(job['job_id'], job['method'], result['success'], flush=True)
            except Exception:
                atomic_json(root / 'errors' / (job['job_id'] + '.json'), {**job, 'traceback': traceback.format_exc()})
                raise
    finally:
        if env is not None:
            env.close()


def launch(path, gpus):
    from ..processes import run_processes
    from ..monitor import GPUMonitor
    spec, cfg, _, root, _ = load_spec(path)
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Use distinct physical GPUs')
    _, jobs = prepare(path)
    if not jobs:
        raise ValueError('No applicable sources; inspect not_applicable.jsonl')
    commands = [([sys.executable, '-m', 'vla_branch_lab', 'burst-worker', '--spec', str(Path(path).resolve()),
                 '--rank', str(rank), '--world-size', str(len(gpus)), '--gpu', str(gpu)],
                 root / 'logs' / f'worker_{rank}.log') for rank, gpu in enumerate(gpus)]
    with GPUMonitor(root / 'telemetry', gpus, cfg.monitor_interval_seconds):
        run_processes(commands)


def read_results(root):
    root = Path(root).resolve()
    saved = read_json(root / 'burst.json')
    rows = []
    for job in read_jsonl(root / 'plan.jsonl'):
        r = read_json(root / 'outcomes' / (job['job_id'] + '.json'))
        if any(r.get(k) != v for k, v in job.items()):
            raise ValueError('Burst outcome identity differs from plan')
        if type(r.get('success')) is not bool or type(r.get('steps')) is not int or r['steps'] <= 0:
            raise ValueError('Outcome needs boolean success and positive observed steps')
        expected = r['steps'] if r['success'] else None
        if r.get('first_success_local_step') != expected:
            raise ValueError('Burst stops at first success; summary timing is inconsistent')
        rows.append(r)
    if not rows:
        raise ValueError('No applicable burst prefixes')
    return saved, rows


def report(root, draws=4000):
    from .deadlines import completion_tables, cluster_estimate
    root = Path(root).resolve(); saved, rows = read_results(root)
    for row in rows:
        row['repeat_id'] = row['repeat']
        row['policy_seed'] = row['suffix_seed']
        row['environment_seed'] = 0
        # More than one roll-in may share a state: preserve prefix identity in pairing.
        row['pair_prefix'] = row['prefix_id']
        row['repeat_id'] = f"{row['prefix_id']}:{row['repeat']}"
        row['task_key'] = f"{row['suite']}:{row['task_id']}"
        row['first_task_success_step'] = row['first_success_local_step']
    horizon = saved['experiment']['horizon'] - saved['spec']['cut_step']
    budgets = sorted(set([b for b in (64,128,256) if b <= horizon] + [horizon]))
    cells, effects, task_rows, restricted = completion_tables(rows, budgets, 'student', draws)
    output = root / 'analysis'; output.mkdir(exist_ok=True)
    write_csv(output / 'completion.csv', cells); write_csv(output / 'paired_effects.csv', effects)
    write_csv(output / 'by_task.csv', task_rows); write_csv(output / 'episode_deadlines.csv', restricted)
    write_csv(output / 'episodes.csv', rows)
    df = pd.DataFrame(rows)
    per = df.groupby(['task_key','state_id','prefix_id','method'], as_index=False).agg(
        success=('success','mean'), teacher_proposed_steps=('teacher_proposed_steps','mean'))
    write_csv(output / 'per_prefix.csv', per.to_dict('records'))
    # Two folds: choose using one repeat half, evaluate using the other. No same-repeat oracle claim.
    method_order = [m['name'] for m in saved['spec']['methods']]
    selected = []
    for prefix, part in df.groupby('prefix_id'):
        repeats = sorted(part['repeat'].unique())
        if len(repeats) < 2:
            continue
        folds = [repeats[::2], repeats[1::2]]
        for fold in (0,1):
            train = part[part['repeat'].isin(folds[fold])]
            test = part[part['repeat'].isin(folds[1-fold])]
            means = train.groupby('method')['success'].mean()
            costs = train.groupby('method')['teacher_proposed_steps'].mean()
            chosen = min(method_order, key=lambda m: (-means[m], costs[m], method_order.index(m)))
            chosen_rate = float(test[test.method == chosen].success.mean())
            baseline = float(test[test.method == 'student'].success.mean())
            selected.append({'prefix_id':prefix,'task_key':part.iloc[0].task_key,
                'state_id':int(part.iloc[0].state_id),'selection_fold':fold,'chosen':chosen,
                'success':chosen_rate,'baseline':baseline,'gain':chosen_rate-baseline})
    write_csv(output / 'split_repeat_selections.csv', selected)
    if selected:
        atomic_json(output / 'split_repeat_gain.json', cluster_estimate(pd.DataFrame(selected), 'gain', draws))
    return cells


def cache_method(root, method, output):
    """Only teacher-owned chunks from independent successful composite demonstrations are imitated."""
    from .cache import write_cache
    root = Path(root).resolve(); saved, outcomes = read_results(root)
    spec = saved['spec']
    if spec['repeats'] < 4:
        raise ValueError('Burst learning needs at least two estimate and two independent demonstration repeats')
    if method == 'student' or method not in {m['name'] for m in spec['methods']}:
        raise ValueError('Select a teacher-burst method')
    parents = {p['prefix_id']: p for p in read_jsonl(root / 'prefixes.jsonl')}
    trajectories, labels = [], []
    for prefix, parent in parents.items():
        estimate = [r for r in outcomes if r['prefix_id'] == prefix and r['phase'] == 'estimate']
        def series(name):
            return {r['suffix_seed']: float(r['success']) for r in estimate if r['method'] == name}
        control, chosen = series('student'), series(method)
        if control.keys() != chosen.keys() or not control:
            raise ValueError('Estimate repeats must be paired')
        gain = float(np.mean([chosen[k]-control[k] for k in control]))
        labels.append({'prefix_id':prefix,'gain':gain,'weight':max(0.,gain)})
        for r in outcomes:
            if r['prefix_id'] != prefix or r['method'] != method or r['phase'] != 'demonstrate' or not r['success']:
                continue
            if r['suffix_seed'] in control:
                raise ValueError('Estimate and demonstration seeds overlap')
            trace = root / 'suffix_traces' / (r['job_id'] + '.npz')
            with np.load(trace, allow_pickle=False) as z:
                keep = z['teacher_chunk_mask']
                if not keep.any():
                    continue
                trajectories.append({'prefix_id':prefix, 'demo_id':r['job_id'], 'weight':max(0.,gain),
                    'task_id':parent['task_id'], 'state_id':parent['state_id'], 'suite':parent['suite'],
                    'condition':parent['condition'], 'phase':'demonstrate','suffix_seed':r['suffix_seed'],
                    'context':z['student_contexts'][keep].copy(),'tokens':z['chunk_tokens'][keep].copy(),
                    'source_raw':str(trace), 'teacher_method':method})
    anchors = []
    source = (root / saved['source_relative']).resolve()
    records = read_jsonl(root / 'source_records.jsonl')
    for row in records:
        if row['initial_policy'] != spec['student'] or row['condition'] != 'nominal':
            continue
        with np.load(source / 'trajectories' / (row['episode_id'] + '.npz'), allow_pickle=False) as z:
            keep = z['chunk_steps'] < spec['cut_step']
            if keep.any():
                anchors.append({'context':z['student_contexts'][keep].copy(),'tokens':z['chunk_tokens'][keep].copy(),
                                'episode_id':row['episode_id'],'task_id':row['task_id'],'state_id':row['state_id']})
    states = {(saved['experiment']['suite'],int(r['task_id']),int(r['state_id'])) for r in records}
    meta = dict(saved);meta['teacher_fragment_method'] = method
    result = write_cache(output, meta, trajectories, anchors, states)
    write_csv(Path(output) / 'paired_labels.csv', labels)
    return result


def reuse_controls(source, target):
    """Reuse identical span methods when adding recipients; matching is semantic, not filename-based."""
    import shutil
    source, target = Path(source).resolve(), Path(target).resolve()
    a, b = read_json(source / 'burst.json'), read_json(target / 'burst.json')
    source_methods = {m['name']:m for m in a['spec']['methods']}
    target_methods = {m['name']:m for m in b['spec']['methods']}
    common = set(source_methods) & set(target_methods)
    if any(source_methods[k] != target_methods[k] for k in common):
        raise ValueError('A shared method changed its execution definition')
    for field in ('cut_step','repeats','seed','student','teacher','source_methods','prefix_limit'):
        if a['spec'][field] != b['spec'][field]:
            raise ValueError(f'Shared control setting changed: {field}')
    if a['source_snapshot'] != b['source_snapshot']:
        raise ValueError('Source roll-in snapshot differs')
    ea, eb = dict(a['experiment']), dict(b['experiment'])
    ca = {c['name']: c for c in ea.pop('checkpoints')}
    cb = {c['name']: c for c in eb.pop('checkpoints')}
    if ea != eb:
        raise ValueError('Suffix experiment configuration changed')
    needed = {a['spec']['student'], a['spec']['teacher']}
    for name in common:
        m = source_methods[name]
        needed.add(m.get('initial', a['spec']['teacher']))
        if 'teacher_chunks' in m: needed.add(m.get('return_to', a['spec']['student']))
    if any(ca.get(name) != cb.get(name) for name in needed):
        raise ValueError('Shared continuation checkpoint changed')
    if read_jsonl(source/'prefixes.jsonl') != read_jsonl(target/'prefixes.jsonl'):
        raise ValueError('Source physical histories differ')
    key=lambda j:(j['prefix_id'],j['method'],j['repeat'],j['suffix_seed'])
    mapping={key(j):j for j in read_jsonl(source/'plan.jsonl')}
    transfers=[]
    for job in read_jsonl(target/'plan.jsonl'):
        if job['method'] not in common:
            continue
        if key(job) not in mapping:
            raise ValueError('Shared continuation seed is missing')
        original=mapping[key(job)]
        if not read_complete(source,original):
            raise FileNotFoundError('Complete original controls are required for reuse')
        transfers.append((original,job))
    # Read all sources before publishing any copy.
    for original, job in transfers:
        if read_complete(target,job):
            continue
        src=source/'suffix_traces'/(original['job_id']+'.npz')
        dst=target/'suffix_traces'/(job['job_id']+'.npz')
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_suffix('.npz.tmp');shutil.copyfile(src,tmp);os.replace(tmp,dst)
        row=read_json(source/'outcomes'/(original['job_id']+'.json'))
        row.update({**job,'reused_from':{'root':str(source),'job_id':original['job_id']},
                    'new_environment_interactions':0})
        atomic_json(target/'outcomes'/(job['job_id']+'.json'),row)
    atomic_json(target/'reuse.json',{'source':str(source),'copied_controls':len(transfers),
                'new_sampling':0,'source_physics_and_seeds':'identical saved definitions'})
    return len(transfers)


def compare_self(root):
    root=Path(root).resolve();saved,rows=read_results(root)
    if saved['spec']['teacher'] != saved['spec']['student']:
        raise ValueError('Self-return diagnostic uses the same teacher/student checkpoint')
    grouped={}
    for row in rows:
        grouped.setdefault((row['prefix_id'],row['repeat']),{})[row['method']]=row
    fields=('proposed_actions','applied_actions','chunk_tokens','chunk_steps','success_flags','state_history')
    count=0; reached=0
    for group in grouped.values():
        base=group['student']
        for name,row in group.items():
            if name=='student':continue
            with np.load(root/'suffix_traces'/(base['job_id']+'.npz'),allow_pickle=False) as x, \
                 np.load(root/'suffix_traces'/(row['job_id']+'.npz'),allow_pickle=False) as y:
                for field in fields:
                    if not np.array_equal(x[field],y[field]):
                        raise ValueError(f'Self-return changed {field}')
            count+=1;reached+=int(row.get('actual_return_step') is not None)
    if reached == 0:
        raise ValueError('No self-return boundary was reached; this run did not cover hand-back')
    result={'pairs':count,'pairs_reaching_return':reached,'identical':True}
    atomic_json(root/'self_return.json',result)
    return result
