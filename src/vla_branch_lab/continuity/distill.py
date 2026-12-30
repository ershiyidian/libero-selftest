"""Train a single prior on real teacher continuations and original-policy anchors.

This is outcome-weighted imitation, not an on-policy likelihood-ratio objective.
"""
from __future__ import annotations
from pathlib import Path
import copy
import time
import numpy as np
import yaml
from ..config import experiment_from_dict
from ..io import read_json, read_jsonl, atomic_json, atomic_npz, write_csv
from .recovery import paired_labels


def examples(root):
    root = Path(root).resolve()
    if (root / 'training_cache.json').exists():
        from .cache import read_cache
        return read_cache(root)
    saved, outcomes, labels = paired_labels(root)
    spec = saved['spec']
    label_by_id = {x['prefix_id']: x for x in labels}
    parents = {r['prefix_id']: r for r in read_jsonl(root / 'prefixes.jsonl')}
    trajectories = []
    for outcome in outcomes:
        if (outcome['phase'] != 'demonstrate' or outcome['receiver'] != spec['teacher']
                or not outcome['success']):
            continue  # keep failed records; never imitate them as successful demonstrations
        with np.load(root / 'suffix_traces' / f"{outcome['job_id']}.npz", allow_pickle=False) as z:
            context, tokens = z['student_contexts'].copy(), z['chunk_tokens'].copy()
        if len(context) != len(tokens) or not len(tokens) or not np.isfinite(context).all():
            raise ValueError('Incomplete aligned teacher trajectory')
        parent = parents[outcome['prefix_id']]
        trajectories.append({'prefix_id': outcome['prefix_id'], 'context': context, 'tokens': tokens,
                             'demo_id': outcome['job_id'], 'task_id': parent['task_id'],
                             'state_id': parent['state_id'], 'suite': saved['experiment']['suite'],
                             'condition': parent['condition'],
                             'source_raw': str(root / 'suffix_traces' / f"{outcome['job_id']}.npz"),
                             'weight': label_by_id[outcome['prefix_id']]['weight'],
                             'phase': outcome['phase'], 'suffix_seed': outcome['suffix_seed']})
    source = (root / saved['source_relative']).resolve()
    anchors = []
    for row in read_jsonl(root / 'source_records.jsonl'):
        if row['initial_policy'] != spec['student'] or row['condition'] != 'nominal':
            continue
        with np.load(source / 'trajectories' / f"{row['episode_id']}.npz", allow_pickle=False) as z:
            keep = z['chunk_steps'] < spec['cut_step']
            if not keep.any():
                continue
            anchors.append({'context': z['student_contexts'][keep].copy(),
                            'tokens': z['chunk_tokens'][keep].copy(),
                            'episode_id': row['episode_id'], 'task_id': row['task_id'],
                            'state_id': row['state_id'], 'suite': saved['experiment']['suite']})
    states = {(saved['experiment']['suite'], int(r['task_id']), int(r['state_id']))
              for r in read_jsonl(root / 'source_records.jsonl')}
    return saved, trajectories, anchors, states


def example_weight(row, weighting):
    if weighting == 'uniform':
        return 1.
    if weighting == 'positive_gain':
        return float(row['weight'])
    if weighting == 'positive_uniform':
        return float(row['weight'] > 0)
    raise ValueError(f'Unknown imitation objective: {weighting}')


# Alias retained for existing analysis and cache comparison code.
from .sampling import teacher_schedule, sampling_probabilities, exposure_rows, SAMPLING_UNITS


def truncate_demonstrations(rows, count):
    """Crop tensors and their original identities together, including nested views."""
    from .fragments import _take
    if type(count) is not int or count < 1:
        raise ValueError('max_teacher_chunks must be a positive integer')
    return [_take(r, np.arange(min(count, len(r['tokens'])))) for r in rows]


def trainable_parameters(policy, scope):
    """Reuse the output bias: deployment needs no wrapper or new architecture."""
    policy.model.requires_grad_(False)
    if scope == 'prior':
        policy.prior.requires_grad_(True)
    elif scope == 'output_bias':
        bias = getattr(getattr(policy.prior, 'head', None), 'bias', None)
        if bias is None:
            raise ValueError('output_bias requires an existing prior.head.bias')
        bias.requires_grad_(True)
    else:
        raise ValueError('trainable_scope must be prior or output_bias')
    return {name: p for name,p in policy.prior.named_parameters() if p.requires_grad}


def scheduled_batch(trajectories, indices, weighting):
    rows = [(trajectories[int(i)], int(j)) for i, j in indices]
    return (np.stack([r['context'][j] for r, j in rows]),
            np.stack([r['tokens'][j] for r, j in rows]),
            np.asarray([example_weight(r, weighting) for r, _ in rows], np.float32))


def population(trajectories, anchors, weighting):
    active = [r for r in trajectories if example_weight(r, weighting) > 0]
    return {'successful_demonstrations': len(trajectories),
            'parent_count': len({r['prefix_id'] for r in trajectories}),
            'nonzero_demonstrations': len(active),
            'nonzero_parents': len({r['prefix_id'] for r in active}),
            'state_clusters': len({(r.get('suite'), r.get('task_id'), r.get('state_id'))
                                  for r in trajectories if 'state_id' in r}),
            'nonzero_state_clusters': len({(r.get('suite'), r.get('task_id'), r.get('state_id'))
                                          for r in active if 'state_id' in r}),
            'available_teacher_chunks': sum(len(r['tokens']) for r in trajectories),
            'nonzero_teacher_chunks': sum(len(r['tokens']) for r in active),
            'anchor_trajectories': len(anchors),
            'anchor_contexts': sum(len(r['tokens']) for r in anchors)}


def batch_examples(trajectories, rng, batch_size, weighting):
    """Sample parent -> successful demonstration -> chunk; long rollouts do not dominate."""
    groups = {}
    for item in trajectories:
        groups.setdefault(item['prefix_id'], []).append(item)
    names = sorted(groups)
    if not names:
        raise ValueError('There are no successful teacher demonstrations')
    contexts, tokens, weights = [], [], []
    for _ in range(batch_size):
        group = groups[names[int(rng.integers(len(names)))]]
        row = group[int(rng.integers(len(group)))]
        j = int(rng.integers(len(row['tokens'])))
        contexts.append(row['context'][j]); tokens.append(row['tokens'][j])
        weights.append(example_weight(row, weighting))
    return np.stack(contexts), np.stack(tokens), np.asarray(weights, np.float32)


def batch_anchors(anchors, rng, batch_size):
    contexts, tokens = [], []
    if not anchors:
        raise ValueError('Ordinary nominal student trajectories are required for retention')
    for _ in range(batch_size):
        row = anchors[int(rng.integers(len(anchors)))]
        j = int(rng.integers(len(row['tokens'])))
        contexts.append(row['context'][j]); tokens.append(row['tokens'][j])
    return np.stack(contexts), np.stack(tokens)


def make_objective(policy, reference_prior, batch, anchor_batch, retention, normalizer):
    import torch
    from ..policies.sampling import score_tokens
    contexts, tokens, weights = batch
    ctx = torch.as_tensor(contexts, device=policy.device, dtype=torch.float32)
    tok = torch.as_tensor(tokens, device=policy.device, dtype=torch.long)
    w = torch.as_tensor(weights, device=policy.device)
    selected, _ = score_tokens(policy.prior, ctx, tok, policy.start_token, 1.)
    ce = -selected.mean(-1)
    cloning = (ce * w).mean() / normalizer
    kl = None
    if retention > 0:
        ac, at = anchor_batch
        ac = torch.as_tensor(ac, device=policy.device, dtype=torch.float32)
        at = torch.as_tensor(at, device=policy.device, dtype=torch.long)
        _, new_log = score_tokens(policy.prior, ac, at, policy.start_token, 1.)
        with torch.no_grad():
            _, old_log = score_tokens(reference_prior, ac, at, policy.start_token, 1.)
        kl = (old_log.exp() * (old_log - new_log)).sum(-1).mean()
    loss = cloning if kl is None else cloning + retention * kl
    return loss, cloning, kl


def fit_cached(policy, trajectories, anchors, settings, seed, output, validation=None, resume=False, sampling_unit="parent", trainable_scope="prior"):
    """Production optimizer, also exercised with a small real torch prior in CPU tests."""
    import torch
    from ..training.trainer import save_torch, cpu_state
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / 'latest.pth').exists():
        raise FileExistsError('Fit already exists; use --resume or a new output directory')
    if resume:
        previous = torch.load(output / 'latest.pth', map_location='cpu', weights_only=True)
        if previous.get('trainable_scope', 'prior') != trainable_scope:
            raise ValueError('Resume trainable scope differs')
        if previous.get('sampling_unit', 'parent') != sampling_unit:
            raise ValueError('Resume sampling unit differs')
        if previous.get('sampling_version') != 2:
            raise ValueError('v7 used a mixed random stream; keep it and start v8 in a new output')
    required = {'updates', 'batch_size', 'learning_rate', 'retention', 'weighting', 'grad_clip', 'save_every'}
    if set(settings) != required:
        raise ValueError(f'Training settings must be exactly {sorted(required)}')
    if settings['weighting'] not in ('uniform', 'positive_gain', 'positive_uniform'):
        raise ValueError('Unknown imitation objective')
    for key in ('updates', 'batch_size', 'save_every'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be positive')
    if any(not np.isfinite(settings[k]) or settings[k] < 0 for k in ('retention', 'learning_rate', 'grad_clip')):
        raise ValueError('Invalid optimizer parameters')
    if settings['learning_rate'] == 0 or settings['grad_clip'] == 0:
        raise ValueError('Learning rate and gradient clip must be positive')
    if not trajectories:
        raise ValueError('No successful teacher demonstrations; do not fabricate training examples')
    if settings['retention'] and not anchors:
        raise ValueError('Retention needs ordinary-policy anchors')
    per_parent = {row['prefix_id']: example_weight(row, settings['weighting']) for row in trajectories}
    for row in trajectories:
        if not np.isfinite(row['weight']) or row['weight'] < 0:
            raise ValueError('Teacher weights must be finite and nonnegative')
        if per_parent[row['prefix_id']] != example_weight(row, settings['weighting']):
            raise ValueError('One parent must have one empirical weight')
    if sampling_unit not in SAMPLING_UNITS:
        raise ValueError(f'Unknown sampling unit: {sampling_unit}')
    probabilities = sampling_probabilities(trajectories, sampling_unit)
    normalizer = float(sum(float(p.sum()) * example_weight(r, settings['weighting'])
                           for p,r in zip(probabilities, trajectories)))
    counts = population(trajectories, anchors, settings['weighting'])
    atomic_json(output / 'population.json', counts)
    if normalizer == 0:
        result = {'trained': False, 'reason': 'no_positive_estimated_teacher_gain', 'optimizer_steps': 0}
        atomic_json(output / 'fit_result.json', result)
        return result
    torch.manual_seed(seed)
    schedule = teacher_schedule(trajectories, settings['updates'], settings['batch_size'], seed, sampling_unit)
    # Independent stream: enabling regularization cannot change teacher examples.
    anchor_rng = np.random.default_rng(np.random.SeedSequence([seed, 8101]))
    schedule_meta = [{'index': i, 'demo_id': r.get('demo_id', str(i)),
                      'prefix_id': r['prefix_id'], 'chunks': len(r['tokens'])}
                     for i, r in enumerate(trajectories)]
    for item, row in zip(schedule_meta, trajectories):
        if 'original_chunk_indices' in row:
            item['original_chunk_indices'] = list(row['original_chunk_indices'])
    if resume and (output / 'teacher_schedule.npz').exists():
        with np.load(output / 'teacher_schedule.npz', allow_pickle=False) as old:
            if not np.array_equal(old['indices'], schedule):
                raise ValueError('Resume teacher schedule differs')
        if read_json(output / 'teacher_schedule.json')['demonstrations'] != schedule_meta:
            raise ValueError('Resume demonstration order differs')
    atomic_npz(output / 'teacher_schedule.npz', indices=schedule)
    atomic_json(output / 'teacher_schedule.json', {'format_version': 1, 'seed': seed,
                'demonstrations': schedule_meta, 'sampling_unit': sampling_unit,
                'sampling': {'parent':'uniform parent, demonstration, chunk',
                             'chunk':'uniform unique chunk',
                             'stratum_chunk':'equal task/condition slots, uniform chunk within each',
                             'stratum_state':'equal task/condition slots, uniform state then chunk'}[sampling_unit]})
    reference = copy.deepcopy(policy.prior).eval().requires_grad_(False)
    trainable = trainable_parameters(policy, trainable_scope)
    parameter_count = sum(p.numel() for p in trainable.values())
    atomic_json(output / 'trainable.json', {'scope':trainable_scope, 'parameters':parameter_count,
                'names':list(trainable), 'interpretation':'Frozen base remains observation-conditioned; only the update is restricted.'})
    write_csv(output / 'sampling_exposure.csv', exposure_rows(trajectories, schedule, sampling_unit,
              [example_weight(r, settings['weighting']) for r in trajectories]))
    policy.model.eval()  # fixed pretrained dropout behavior; gradients remain enabled on the prior
    optimizer = torch.optim.Adam(list(trainable.values()), lr=settings['learning_rate'])
    # Detached initial reference is never overwritten by a resumed student checkpoint.
    start = 0
    optimizer_steps = 0
    metrics = []
    final = output / 'latest.pth'
    if resume:
        payload = torch.load(final, map_location='cpu', weights_only=True)
        if payload.get('sampling_unit', 'parent') != sampling_unit:
            raise ValueError('Resume sampling unit differs')
        if payload['settings'] != settings or payload['seed'] != seed:
            raise ValueError('Resume settings differ from the saved fit')
        policy.model.load_state_dict(payload['model'], strict=True)
        reference.load_state_dict(payload['reference_prior'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        if payload.get('sampling_version') != 2:
            raise ValueError('This checkpoint uses the v7 mixed random stream; start the v8 comparison in a new run')
        anchor_rng.bit_generator.state = payload['anchor_rng']
        torch.set_rng_state(payload['torch_rng'])
        if policy.device.type == 'cuda' and payload['cuda_rng'] is not None:
            torch.cuda.set_rng_state(payload['cuda_rng'], policy.device)
        start, optimizer_steps, metrics = payload['round'], payload['optimizer_steps'], payload['metrics']
    started = time.perf_counter()
    for iteration in range(start, settings['updates']):
        batch = scheduled_batch(trajectories, schedule[iteration], settings['weighting'])
        ab = batch_anchors(anchors, anchor_rng, settings['batch_size']) if settings['retention'] else None
        optimizer.zero_grad(set_to_none=True)
        active = bool(np.any(batch[2] > 0) or settings['retention'] > 0)
        if active:
            loss, ce, kl = make_objective(policy, reference, batch, ab, settings['retention'], normalizer)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite continuation-imitation loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(list(trainable.values()), settings['grad_clip'], error_if_nonfinite=True)
            optimizer.step(); optimizer_steps += 1
            record = {'round': iteration + 1, 'ce': float(ce.detach()),
                      'reference_kl': None if kl is None else float(kl.detach()),
                      'preclip_grad_norm': float(grad), 'updated': True}
        else:
            record = {'round': iteration + 1, 'ce': None, 'reference_kl': None,
                      'preclip_grad_norm': None, 'updated': False}
        record['teacher_active'] = bool(np.any(batch[2] > 0))
        record['nonzero_teacher_examples'] = int(np.count_nonzero(batch[2] > 0))
        record['regularizer_only'] = bool(not record['teacher_active'] and settings['retention'] > 0)
        record['sampling_round'] = iteration + 1
        record['optimizer_steps'] = optimizer_steps
        metrics.append(record)
        if (iteration + 1) % settings['save_every'] == 0 or iteration + 1 == settings['updates']:
            payload = {'model': cpu_state(policy.model), 'reference_prior': cpu_state(reference),
                       'optimizer': optimizer.state_dict(), 'round': iteration + 1,
                       'settings': settings, 'seed': seed, 'optimizer_steps': optimizer_steps,
                       'trainable_scope': trainable_scope, 'sampling_version': 2, 'sampling_unit': sampling_unit, 'anchor_rng': anchor_rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                       'cuda_rng': torch.cuda.get_rng_state(policy.device) if policy.device.type == 'cuda' else None,
                       'metrics': metrics}
            numbered = output / f'step_{iteration+1:06d}.pth'
            save_torch(numbered, payload)
            save_torch(final, payload)
            write_csv(output / 'metrics.csv', metrics)
    # Export an ordinary full-model checkpoint: directly readable by QuestPolicy.
    save_torch(output / 'final.pth', {'model': cpu_state(policy.model),
                                    'fit_method': 'verified_continuation_imitation', 'seed': seed,
                                    'updates': settings['updates'], 'trainable_scope': trainable_scope, 'sampling_version': 2, 'sampling_unit': sampling_unit, 'optimizer_settings': settings})
    result = {'trained': True, 'optimizer_steps': optimizer_steps,
              'parent_count': len(per_parent), 'demonstration_count': len(trajectories),
              'anchor_trajectories': len(anchors), 'weight_normalizer': normalizer,
              'wall_seconds_this_session': time.perf_counter() - started,
              'checkpoint': 'final.pth', 'checkpoint_selection': 'fixed final update, no test selection'}
    result.update(counts)
    result['teacher_active_rounds'] = sum(m['teacher_active'] for m in metrics)
    result['regularizer_only_rounds'] = sum(m['regularizer_only'] for m in metrics)
    result['nonzero_teacher_examples_drawn'] = sum(m['nonzero_teacher_examples'] for m in metrics)
    result['sampling_version'] = 2
    result['sampling_unit'] = sampling_unit
    result['trainable_scope'] = trainable_scope
    result['trainable_parameters'] = parameter_count
    deltas = {name:(p.detach().cpu() - reference.state_dict()[name].detach().cpu())
              for name,p in trainable.items()}
    atomic_json(output / 'parameter_changes.json', {name:{'l2':float(d.norm()),
                 'max_abs':float(d.abs().max()),
                 'centered_l2':float((d-d.mean()).norm())} for name,d in deltas.items()})
    if validation:
        # Diagnostic only. Every parent contributes equally, regardless of trajectory length.
        from ..policies.sampling import score_tokens
        vals = {}
        with torch.no_grad():
            for row in validation:
                losses = []
                for begin in range(0, len(row['tokens']), 8):
                    ctx = torch.as_tensor(row['context'][begin:begin+8], device=policy.device)
                    tok = torch.as_tensor(row['tokens'][begin:begin+8], device=policy.device, dtype=torch.long)
                    chosen, _ = score_tokens(policy.prior, ctx, tok, policy.start_token, 1.)
                    losses.extend((-chosen.mean(-1)).cpu().tolist())
                vals.setdefault(row['prefix_id'], []).append(float(np.mean(losses)))
        result['validation_teacher_token_ce'] = float(np.mean([np.mean(v) for v in vals.values()]))
    atomic_json(output / 'fit_result.json', result)
    return result


def train(spec_path, gpu, seed, resume=False):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    path = Path(spec_path).resolve()
    spec = yaml.safe_load(path.read_text())
    training_root = (path.parent / spec['train_root']).resolve()
    validation_root = (path.parent / spec['validation_root']).resolve()
    saved, trajectories, anchors, states = examples(training_root)
    vs, val, _, valstates = examples(validation_root)
    if spec.get('max_teacher_chunks') is not None:
        count = spec['max_teacher_chunks']
        trajectories = truncate_demonstrations(trajectories, count)
        val = truncate_demonstrations(val, count)
    if states & valstates:
        raise ValueError('Training and validation initial states overlap')
    if saved['spec']['student'] != vs['spec']['student'] or saved['experiment']['suite'] != vs['experiment']['suite']:
        raise ValueError('Train and validation must share the same student and suite')
    cfg = experiment_from_dict(saved['experiment'])
    val_cfg = experiment_from_dict(vs['experiment'])
    student_name = saved['spec']['student']
    if cfg.checkpoint(student_name).path != val_cfg.checkpoint(student_name).path:
        raise ValueError('Train/validation contexts come from different encoders')
    output = (Path(cfg.project_root) / spec['output_dir'] / f'seed_{seed:03d}').resolve()
    from .spec import publish_snapshot
    publish_snapshot(output, 'fit.json', {'experiment': cfg.serializable(), 'spec': spec,
                                         'seed': seed, 'source_spec': str(path),
                                         'training_root': str(training_root), 'validation_root': str(validation_root),
                                         **({'training_view':saved['fragment_view'], 'validation_view':vs.get('fragment_view')}
                                            if 'fragment_view' in saved else {})})
    configure_torch(cfg, seed)
    from ..assets import load_language
    from ..policies.quest import QuestPolicy
    policy = QuestPolicy(cfg, cfg.checkpoint(student_name).path, load_language(cfg))
    from ..monitor import GPUMonitor
    with GPUMonitor(output / 'telemetry', [gpu], cfg.monitor_interval_seconds):
        return fit_cached(policy, trajectories, anchors, spec['optimizer'], seed, output, val, resume,
                          sampling_unit=spec.get('sampling_unit','parent'),
                          trainable_scope=spec.get('trainable_scope','prior'))


def evaluation_config(template, fit_root, output, seeds=(0, 1, 2), *, include_baselines=True, evaluation_root=None):
    """Create a fixed-checkpoint full-episode evaluation, not a best-seed evaluation."""
    from .spec import load_switch
    from dataclasses import replace
    from ..config import Checkpoint
    cfg, methods, _, snapshot = load_switch(template)
    fit_root = Path(fit_root).resolve(); output = Path(output).resolve()
    cps = list(cfg.checkpoints)
    additions = []
    for seed in seeds:
        cp = fit_root / f'seed_{seed:03d}' / 'final.pth'
        if not cp.is_file():
            raise FileNotFoundError(cp)
        name = f'distilled_{seed}'
        cps.append(Checkpoint(name, str(cp)))
        additions.append({'name': name, 'initial': name})
    cfg = replace(cfg, checkpoints=tuple(cps))
    data = cfg.serializable()
    config_path = output.with_name(output.stem + '_experiment.yaml')
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    new = {'config': config_path.name, 'output_dir': str(Path(evaluation_root).resolve() if evaluation_root else fit_root / 'full_episode_evaluation'),
           'methods': (snapshot['methods'] if include_baselines else []) + additions, 'deadlines': snapshot['deadlines'],
           'split': snapshot.get('split', 'development')}
    output.write_text(yaml.safe_dump(new, sort_keys=False), encoding='utf-8')
    return output
