"""Paired, full continuations from a common physical history.

Outcome-estimation repeats and demonstration repeats have distinct random seeds.
Every teacher observation is encoded by the frozen *student* encoder for fitting.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import itertools
import sys
import time
import traceback
import os
import numpy as np
import yaml
from ..config import experiment_from_dict
from ..io import atomic_json, atomic_npz, read_json, read_jsonl, write_jsonl, write_csv
from ..plan import seed_for
from .spec import publish_snapshot


def load_spec(path):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    source = (path.parent / data['source_run']).resolve()
    source_snapshot = read_json(source / 'switch.json')
    cfg = experiment_from_dict(source_snapshot['experiment'])
    root = (Path(cfg.project_root) / data['output_dir']).resolve()
    data.setdefault('student', 'ript')
    data.setdefault('teacher', 'sft')
    data.setdefault('source_methods', ['native_ript', 'native_sft'])
    data.setdefault('cut_step', 64)
    data.setdefault('prefix_limit', 16)
    data.setdefault('label_repeats', 2)
    data.setdefault('demo_repeats', 2)
    data.setdefault('seed', 719)
    data.setdefault('split', 'development')
    data.setdefault('selection', 'state_first_v8')
    if data['selection'] != 'state_first_v8':
        raise ValueError('Use a new output for state-first selection; historical selected sources stay unchanged')
    for field in ('cut_step', 'prefix_limit', 'label_repeats', 'demo_repeats'):
        if type(data[field]) is not int or data[field] < 1:
            raise ValueError(f'{field} must be positive')
    if data['cut_step'] % cfg.executed_actions_per_chunk or data['cut_step'] >= cfg.horizon:
        raise ValueError('Continuation begins at an existing chunk boundary')
    cfg.checkpoint(data['student']); cfg.checkpoint(data['teacher'])
    if data['student'] == data['teacher']:
        raise ValueError('Teacher and student must identify distinct checkpoints')
    if source_snapshot['context_checkpoint'] != data['student']:
        raise ValueError('Sources must capture the initial student encoder for ordinary anchors')
    return data, cfg, source, root, source_snapshot


def _balanced(rows, limit, seed=719):
    """Cover distinct task/state clusters before adding conditions or roll-in replicas."""
    groups = {}
    for row in rows:
        groups.setdefault((int(row['task_id']), int(row['state_id'])), []).append(row)
    rng = np.random.default_rng(seed)
    tasks = sorted({key[0] for key in groups})
    states = {t: sorted(k for k in groups if k[0] == t) for t in tasks}
    for t in tasks:
        rng.shuffle(states[t])
    order = [key for layer in itertools.zip_longest(*(states[t] for t in tasks))
             for key in layer if key is not None]
    # Select one history per state before a second history; balance condition/roll-in.
    result, usage = [], {}
    while order and len(result) < limit:
        remaining = []
        for key in order:
            candidates = groups[key]
            if not candidates:
                continue
            candidates.sort(key=lambda r: (usage.get((r['task_id'], r['condition'], r['method']), 0),
                                           r['condition'], r['method'], r['episode_id']))
            row = candidates.pop(0)
            group = row['task_id'], row['condition'], row['method']
            usage[group] = usage.get(group, 0) + 1
            result.append(row)
            if len(result) == limit:
                break
            if candidates:
                remaining.append(key)
        order = remaining
    return result


def prepare(path):
    spec, cfg, source, root, source_snapshot = load_spec(path)
    snapshot = {'format_version': 1, 'spec': spec, 'experiment': cfg.serializable(),
                'source_snapshot': source_snapshot, 'source_relative': os.path.relpath(source, root),
                'source_spec': str(Path(path).resolve())}
    publish_snapshot(root, 'recovery.json', snapshot)
    records, eligible, exclusions = [], [], []
    cut = spec['cut_step']
    for job in read_jsonl(source / 'plan.jsonl'):
        if job['method'] not in spec['source_methods']:
            continue
        row = read_json(source / 'episodes' / f"{job['episode_id']}.json")
        if any(row.get(k) != v for k, v in job.items()):
            raise ValueError('Source identity differs from its saved plan')
        records.append(row)
        # Eligibility uses only history through the cut, never the eventual outcome.
        if row['steps'] <= cut:
            exclusions.append({'source_episode': job['episode_id'], 'reason': 'terminated_by_cut',
                               'steps': row['steps']})
            continue
        trace_path = source / 'trajectories' / f"{job['episode_id']}.npz"
        with np.load(trace_path, allow_pickle=False) as trace:
            if 'state_history' not in trace or 'student_contexts' not in trace:
                raise ValueError('Regenerate only sources lacking full states/student contexts in a new run')
            if len(trace['state_history']) != row['steps'] + 1:
                raise ValueError('Source physical boundaries are incomplete')
        eligible.append(row)
    selected = _balanced(eligible, spec['prefix_limit'], spec['seed'])
    parents, jobs = [], []
    for index, row in enumerate(selected):
        prefix_id = f'prefix_{index:06d}'
        parents.append({'prefix_id': prefix_id, 'source_episode': row['episode_id'],
                        'source_method': row['method'], 'task_id': row['task_id'],
                        'state_id': row['state_id'], 'condition': row['condition'], 'cut_step': cut,
                        'environment_seed': row['environment_seed'], 'policy_seed': row['policy_seed'],
                        'initial_policy': row['initial_policy'], 'suite': cfg.suite})
        for phase, count, phase_index in [('estimate', spec['label_repeats'], 0),
                                          ('demonstrate', spec['demo_repeats'], 1)]:
            for repeat in range(count):
                shared_seed = seed_for(spec['seed'], index, phase_index, repeat)
                for receiver in (spec['student'], spec['teacher']):
                    jobs.append({'index': len(jobs), 'job_id': f'suffix_{len(jobs):07d}',
                                 'prefix_id': prefix_id, 'candidate': receiver, 'receiver': receiver,
                                 'phase': phase, 'repeat': repeat, 'suffix_seed': shared_seed,
                                 'task_id': row['task_id'], 'state_id': row['state_id'],
                                 'condition': row['condition'], 'suite': cfg.suite})
    for parent in parents:
        parent['source_run'] = str(source)
        atomic_json(root / 'prefixes' / f"{parent['prefix_id']}.json", parent)
    write_jsonl(root / 'prefixes.jsonl', parents)
    write_jsonl(root / 'plan.jsonl', jobs)
    write_jsonl(root / 'source_records.jsonl', records)
    write_jsonl(root / 'not_applicable.jsonl', exclusions)
    atomic_json(root / 'budget.json', {'source_records': len(records), 'eligible_prefixes': len(eligible),
                'selected_prefixes': len(parents),
                'selected_state_clusters': len({(p['task_id'], p['state_id']) for p in parents}),
                'eligible_state_clusters': len({(p['task_id'], p['state_id']) for p in eligible}),
                'new_suffix_upper_bound': len(jobs),
                'source_rollin_counts': {m: sum(p['source_method'] == m for p in parents)
                                        for m in spec['source_methods']},
                'early_terminations': len(exclusions), 'replay_steps_upper_bound': len(jobs) * cut})
    return root, jobs


def collect_suffix(cfg, env, receiver, student, observation, delay, *, task, cut, seed):
    """Continue from a replayed boundary; there is no forced eight-action prefix."""
    from ..branching.core import execute
    receiver.reset(seed, cfg.sampling)
    receiver.first_call = False
    chunks, contexts, tokens, steps, proposed, applied = [], [], [], [], [], []
    owners = []
    states, flags, eef, joints, grippers = [env.state().copy()], [], [], [], []
    initial_views = {k: np.asarray(observation[k]).copy() for k in ('agentview_image', 'robot0_eye_in_hand_image')}
    pending = delay.snapshot()
    context_seconds, context_calls = 0., 0
    started = time.perf_counter()
    for local_step in range(cfg.horizon - cut):
        command, chunk = receiver.act(observation, task, local_step)
        if chunk is not None:
            # Sharing a decoder does not imply sharing a visual encoder.
            if student is receiver:
                context = chunk.context.copy()
            else:
                student.synchronize()
                begin = time.perf_counter()
                context = student.context(observation, task)[0].cpu().numpy().copy()
                student.synchronize()
                context_seconds += time.perf_counter() - begin
                context_calls += 1
            owners.append(receiver.owners[-1] if hasattr(receiver, 'owners') else 'receiver')
            contexts.append(context); tokens.append(chunk.tokens.copy())
            chunks.append(chunk); steps.append(local_step)
        observation, success, _, _, action = execute(env, delay, command)
        proposed.append(np.asarray(command).copy()); applied.append(action.copy())
        flags.append(bool(success)); states.append(env.state().copy())
        eef.append(np.asarray(observation['robot0_eef_pos']).copy())
        joints.append(np.asarray(observation['robot0_joint_pos']).copy())
        grippers.append(np.asarray(observation['robot0_gripper_qpos']).copy())
        if success:
            break
    arrays = {'chunk_policy_names': np.asarray(owners, dtype='U128'),
              'student_contexts': np.stack(contexts), 'chunk_tokens': np.stack(tokens),
              'chunk_steps': np.asarray(steps, dtype=np.int64),
              'chunk_old_log_probs': np.stack([c.old_log_probs for c in chunks]),
              'chunk_action_predictions': np.stack([c.full_actions for c in chunks]),
              'proposed_actions': np.stack(proposed), 'applied_actions': np.stack(applied),
              'success_flags': np.asarray(flags, bool), 'state_history': np.stack(states),
              'eef_positions': np.stack(eef), 'joint_positions': np.stack(joints),
              'gripper_positions': np.stack(grippers),
              'initial_agentview': initial_views['agentview_image'], 'initial_wristview': initial_views['robot0_eye_in_hand_image'],
              'initial_state': states[0], 'final_state': states[-1],
              'initial_pending': pending, 'final_pending': delay.snapshot()}
    summary = {'record_kind': 'recovery_suffix', 'success': bool(flags[-1]), 'steps': len(flags),
               'end_reason': 'success' if flags[-1] else 'horizon',
               'first_success_local_step': len(flags) if flags[-1] else None,
               'control_hz': cfg.control_hz, 'cut_step': cut,
               'wall_seconds': time.perf_counter() - started, 'policy_calls': len(chunks),
               'policy_seconds': sum(c.inference_seconds for c in chunks),
               'student_context_calls': context_calls, 'student_context_seconds': context_seconds,
               'target_tokens': 'actual receiver-generated complete latent sequences',
               'contexts': 'initial frozen student encoder at the same observation',
               'composed_plan': True}
    return summary, arrays


def read_complete(root, job):
    record_path = root / 'outcomes' / f"{job['job_id']}.json"
    if not record_path.exists():
        return False
    record = read_json(record_path)
    if any(record.get(k) != v for k, v in job.items()):
        raise ValueError('Continuation result belongs to another job')
    with np.load(root / 'suffix_traces' / f"{job['job_id']}.npz", allow_pickle=False) as trace:
        flags = trace['success_flags']
        if flags.dtype != bool or len(flags) != record['steps'] or bool(flags[-1]) != record['success']:
            raise ValueError('Continuation flags differ from result')
        if len(flags) == 0 or flags[:-1].any():
            raise ValueError('A recovery suffix stops at its first success')
        expected_first = len(flags) if bool(flags[-1]) else None
        if record.get('first_success_local_step') != expected_first:
            raise ValueError('First success differs from the saved sequence')
        if len(trace['student_contexts']) != len(trace['chunk_tokens']):
            raise ValueError('Teacher token and student context alignment differs')
        if not np.isfinite(trace['student_contexts']).all():
            raise ValueError('Nonfinite student contexts')
    return True


def worker(path, rank, world_size, gpu):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    spec, cfg, source, root, _ = load_spec(path)
    saved = read_json(root / 'recovery.json')
    if saved['spec'] != spec or saved['experiment'] != cfg.serializable():
        raise ValueError('Collection configuration differs from prepared inputs')
    configure_torch(cfg, spec['seed'])
    from ..assets import load_language
    from ..envs.libero import LiberoEnvironment
    from ..policies.quest import QuestPolicy, compare_decoders
    from ..branching.core import replay_prefix
    embeddings = load_language(cfg)
    student = QuestPolicy(cfg, cfg.checkpoint(spec['student']).path, embeddings)
    teacher = QuestPolicy(cfg, cfg.checkpoint(spec['teacher']).path, embeddings)
    if not compare_decoders(cfg.checkpoint(spec['student']).path, cfg.checkpoint(spec['teacher']).path)['equal']:
        raise ValueError('Token imitation requires the same action codebook and decoder')
    policies = {spec['student']: student, spec['teacher']: teacher}
    for p in policies.values():
        p.model.requires_grad_(False)
    parents = {p['prefix_id']: p for p in read_jsonl(root / 'prefixes.jsonl')}
    env, task = None, None
    try:
        for job in read_jsonl(root / 'plan.jsonl')[rank::world_size]:
            if read_complete(root, job):
                continue
            p = parents[job['prefix_id']]
            if task != p['task_id']:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(cfg, p['task_id']); task = p['task_id']
            record = read_json(source / 'episodes' / f"{p['source_episode']}.json")
            condition = next(c for c in cfg.conditions if c.name == p['condition'])
            try:
                with np.load(source / 'trajectories' / f"{p['source_episode']}.npz", allow_pickle=False) as data:
                    trace = {k: data[k] for k in data.files}
                begin = time.perf_counter()
                obs, _, delay, seen_success = replay_prefix(env, trace, record, condition, p['cut_step'])
                replay_seconds = time.perf_counter() - begin
                if seen_success:
                    raise ValueError('Prepared prefix has already completed by the cut')
                result, arrays = collect_suffix(cfg, env, policies[job['receiver']], student, obs, delay,
                                                task=task, cut=p['cut_step'], seed=job['suffix_seed'])
                result.update({**job, 'parent_episode': p['source_episode'],
                               'source_method': p['source_method'], 'physical_gpu': gpu,
                               'replay_steps': p['cut_step'], 'replay_seconds': replay_seconds,
                               'delay_steps': condition.delay_steps, 'delay_scope': condition.delay_scope,
                               'context_checkpoint': cfg.checkpoint(spec['student']).path})
                atomic_npz(root / 'suffix_traces' / f"{job['job_id']}.npz", **arrays)
                atomic_json(root / 'outcomes' / f"{job['job_id']}.json", result)
                error_path = root / 'errors' / f"{job['job_id']}.json"
                error_path.unlink(missing_ok=True)
                print(job['job_id'], job['receiver'], result['success'], flush=True)
            except Exception:
                atomic_json(root / 'errors' / f"{job['job_id']}.json",
                            {**job, 'traceback': traceback.format_exc()})
                raise
    finally:
        if env is not None:
            env.close()


def launch(path, gpus):
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Use distinct physical GPUs')
    root, jobs = prepare(path)
    if not jobs:
        raise ValueError('No applicable prefixes; inspect not_applicable.jsonl before changing the cut')
    from ..monitor import GPUMonitor
    from ..processes import run_processes
    _, cfg, _, _, _ = load_spec(path)
    commands = [([sys.executable, '-m', 'vla_branch_lab', 'recovery-worker', '--spec', str(Path(path).resolve()),
                  '--gpu', str(gpu), '--rank', str(rank), '--world-size', str(len(gpus))],
                 root / 'logs' / f'worker_{rank}.log') for rank, gpu in enumerate(gpus)]
    with GPUMonitor(root / 'telemetry', gpus, cfg.monitor_interval_seconds):
        run_processes(commands)


def paired_labels(root):
    """Estimate teacher benefit on one repeat partition; fit on the other partition."""
    root = Path(root)
    saved = read_json(root / 'recovery.json')
    spec = saved['spec']
    rows = []
    for job in read_jsonl(root / 'plan.jsonl'):
        row = read_json(root / 'outcomes' / f"{job['job_id']}.json")
        if any(row.get(k) != v for k, v in job.items()) or type(row.get('success')) is not bool:
            raise ValueError('Outcome differs from its saved collection plan')
        rows.append(row)
    parents = read_jsonl(root / 'prefixes.jsonl')
    labels = []
    for parent in parents:
        selected = [r for r in rows if r['prefix_id'] == parent['prefix_id']]
        phases = {phase: [r for r in selected if r['phase'] == phase]
                  for phase in ('estimate', 'demonstrate')}
        if {r['suffix_seed'] for r in phases['estimate']} & {r['suffix_seed'] for r in phases['demonstrate']}:
            raise ValueError('Estimation and demonstration random streams overlap')
        by_receiver = {name: sorted([r for r in phases['estimate'] if r['receiver'] == name],
                                   key=lambda r: r['repeat']) for name in (spec['student'], spec['teacher'])}
        a, b = by_receiver[spec['student']], by_receiver[spec['teacher']]
        if (len(a) != spec['label_repeats'] or len(b) != len(a)
                or [r['suffix_seed'] for r in a] != [r['suffix_seed'] for r in b]):
            raise ValueError('Incomplete paired outcome-estimation repeats')
        gain = float(np.mean([float(y['success']) - float(x['success']) for x, y in zip(a, b)]))
        labels.append({**parent, 'student_rate': float(np.mean([x['success'] for x in a])),
                       'teacher_rate': float(np.mean([x['success'] for x in b])),
                       'estimated_gain': gain, 'weight': max(gain, 0.),
                       'estimation_repeats': len(a)})
    write_csv(root / 'analysis' / 'paired_labels.csv', labels)
    atomic_json(root / 'analysis' / 'learning_signal.json', {
        'parents': len(labels), 'positive_gain_parents': sum(r['weight'] > 0 for r in labels),
        'interpretation': 'finite-repeat empirical weights, not confidence bounds or teacher optimality',
        'all_results_retained': len(rows)})
    return saved, rows, labels
