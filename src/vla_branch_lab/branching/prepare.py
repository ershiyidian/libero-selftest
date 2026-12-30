"""Prepare matched histories and commands before inspecting suffix outcomes."""
from collections import defaultdict, deque
from pathlib import Path
import time
import numpy as np
from ..config import load_config
from ..io import atomic_json, atomic_npz, read_json, write_jsonl
from ..plan import make_plan, seed_for
from .spec import load_spec
from .assets import source_assets
from .core import replay_prefix, remainder, candidates, visible_inputs, encoded_context, execute, copy_obs, CAMERAS
from .choices import representatives


def parent_order(jobs, seed):
    groups = defaultdict(list)
    for j in jobs:
        groups[(j.task_id, j.condition)].append(j)
    rng = np.random.default_rng(seed); queues = []
    for key in sorted(groups):
        a = groups[key]; queues.append(deque(a[i] for i in rng.permutation(len(a))))
    result = []
    while any(queues):
        for q in queues:
            if q:
                result.append(q.popleft())
    return result


def cuts_for(spec, record):
    if spec.trigger == 'fixed':
        return spec.cuts
    if spec.trigger == 'success':
        return (record['steps'],) if record['success'] else ()
    if spec.event_object is not None and spec.event_object not in record.get('objects_of_interest', []):
        raise ValueError('Configured event object is absent from the task')
    if spec.trigger in {'first_contact', 'paired_contact', 'paired_phase'}:
        if 'contact_events' in record.get('export_omitted_fields', []):
            raise ValueError('Event selection needs original contact records, not the compact export copy')
        values = [x['step'] for x in record.get('contact_events', [])
                  if any(spec.event_object is None or c['object'] == spec.event_object for c in x.get('contacts', []))]
    else:
        values = [x['first_lift_step'] for name, x in record.get('object_events', {}).items()
                  if x.get('first_lift_step') is not None and (spec.event_object is None or name == spec.event_object)]
    return (min(values)+spec.offset,) if values else ()


def boundary_descriptors(spec, record):
    if spec.trigger == 'paired_phase':
        event = cuts_for(spec, record)
        return [(label, cut) for t in event for label, cut in
                (('phase_before', t-spec.phase_gap), ('first_contact', t))]
    if spec.trigger == 'paired_contact':
        fixed = [('fixed', cut) for cut in spec.cuts]
        event = [('first_contact', cut) for cut in cuts_for(spec, record)]
        return fixed+event
    return [(spec.trigger, cut) for cut in cuts_for(spec, record)]


def _prepare(spec_path, gpu=0):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    from ..assets import load_language
    from ..envs.libero import LiberoEnvironment
    from ..policies.quest import QuestPolicy
    spec = load_spec(spec_path); cfg = load_config(spec.config); configure_torch(cfg, spec.seed)
    root = Path(spec.output_dir); root.mkdir(parents=True, exist_ok=True)
    expected = {'version': 4, 'spec': spec.serializable(), 'source_config': cfg.serializable(),
                'source_assets': source_assets(cfg, spec.checkpoint)}
    settings = root/'fork.json'
    if settings.exists():
        from .spec import normalized_spec
        stored = read_json(settings); stored['spec'] = normalized_spec(stored['spec'])
        if stored != expected:
            raise ValueError('Fork configuration changed; choose a new output directory')
    atomic_json(settings, expected)
    source = Path(cfg.output_dir)
    if read_json(source/'experiment.json') != cfg.serializable():
        raise ValueError('Source run differs from configured recording protocol')
    policy = QuestPolicy(cfg, cfg.checkpoint(spec.checkpoint).path, load_language(cfg))
    policy.model.requires_grad_(False)
    jobs = parent_order([j for j in make_plan(cfg) if j.checkpoint == spec.checkpoint and j.condition in spec.conditions], spec.seed)[:spec.prefix_limit]
    env = None; task = None; rows = []; eligibility = []; begin = time.perf_counter()
    proposal_calls = 0; context_calls = 0; preparation_replay_steps = 0; arrival_wait_steps = 0
    try:
        for job in jobs:
            record = read_json(source/'episodes'/(job.episode_id+'.json'))
            with np.load(source/'trajectories'/(job.episode_id+'.npz'), allow_pickle=False) as data:
                trace = {k: data[k] for k in data.files}
            if 'chunk_action_predictions' not in trace or 'state_history' not in trace:
                raise ValueError('Source must contain full plans and boundary states')
            if any(record.get(k) != getattr(job, k) for k in ('checkpoint', 'condition', 'task_id', 'state_id', 'repeat_id', 'policy_seed', 'environment_seed')):
                raise ValueError('Source identity mismatch')
            descriptors = boundary_descriptors(spec, record)
            if not descriptors or (spec.trigger == 'paired_contact' and not cuts_for(spec, record)):
                eligibility.append({'source_episode': job.episode_id, 'trigger_label': 'first_contact' if spec.trigger == 'paired_contact' else spec.trigger,
                                    'included': False, 'reason': 'trigger not observed'})
            for label, cut in descriptors:
                status = {'source_episode': job.episode_id, 'cut': cut, 'task_id': job.task_id,
                          'state_id': job.state_id, 'condition': job.condition, 'trigger_label': label}
                if cut < 1:
                    eligibility.append({**status, 'included': False, 'reason': 'phase control precedes episode'}); continue
                if cut > record['steps'] or (spec.trigger != 'success' and record['success'] and cut >= record['steps']):
                    eligibility.append({**status, 'included': False, 'reason': 'terminated before decision'}); continue
                if spec.trigger != 'success' and cut+max(spec.waits)+8 > cfg.horizon:
                    eligibility.append({**status, 'included': False, 'reason': 'insufficient remaining command budget'}); continue
                try:
                    old, index, offset = remainder(trace, cut, 8+max(spec.waits))
                except ValueError as exc:
                    eligibility.append({**status, 'included': False, 'reason': str(exc)}); continue
                if task != job.task_id:
                    if env is not None:
                        env.close()
                    env = LiberoEnvironment(cfg, job.task_id); task = job.task_id
                condition = next(c for c in cfg.conditions if c.name == job.condition)
                obs, previous, queue, success = replay_prefix(env, trace, record, condition, cut)
                preparation_replay_steps += cut
                if success and spec.trigger != 'success':
                    raise ValueError('Replay met success before a pre-success fork')
                obs, previous = copy_obs(obs), copy_obs(previous)
                cut_state = env.state().copy(); cut_pending = queue.snapshot().copy(); cut_mask = queue.mask.copy()
                representations = {f'context_{view}': encoded_context(policy, obs, previous, task, view)
                                   for view in ('current', 'stale', 'blind')}
                context_calls += 6
                for wait in spec.waits:
                    pid = f'prefix_{len(rows):06d}'; path = root/'prefixes'/pid
                    anchor_cut = cuts_for(spec,record)[0] if spec.trigger=='paired_phase' and spec.phase_common_randomness else cut
                    seed = seed_for(spec.seed, job.index, anchor_cut)
                    extra = {}; arrival_actions = None
                    if 'arrival' in spec.candidates:
                        arrival_obs, _, arrival_queue, _ = replay_prefix(env, trace, record, condition, cut)
                        preparation_replay_steps += cut
                        flags = []
                        for t in range(wait):
                            arrival_obs, ok, _, _, _ = execute(env, arrival_queue, old[t]); flags.append(ok)
                        arrival_wait_steps += wait
                        arrival_actions = policy.propose(arrival_obs, task, seed_for(seed, 0), cfg.sampling)[0]
                        proposal_calls += 1
                        extra = {'arrival_state': env.state().copy(),
                                 'arrival_images': np.stack([arrival_obs[k] for k in CAMERAS]),
                                 'arrival_wait_success_flags': np.asarray(flags, dtype=bool)}
                    plans, fresh, nearest = candidates(policy, obs, task, old[wait:], trace['applied_actions'][:cut],
                        spec.candidates, seed, cfg.sampling, spec.proposals, alignment_steps=wait, arrival_actions=arrival_actions)
                    proposal_calls += spec.proposals
                    images, numeric = visible_inputs(obs, previous, old[wait:], plans, cut_pending,
                        trace['applied_actions'][:cut], cut, cfg.horizon, wait, cut_mask)
                    metadata = {**status, 'prefix_id': pid, 'ordinal': len(rows), 'source_run': cfg.output_dir,
                        'checkpoint': job.checkpoint, 'environment_seed': job.environment_seed,
                        'policy_seed': job.policy_seed, 'repeat_id': job.repeat_id, 'wait': wait,
                        'split': spec.split, 'language': record['language'], 'candidates': list(spec.candidates),
                        'parent_index': job.index, 'plan_index': index, 'plan_offset': offset,
                        'post_success': spec.trigger == 'success', 'replacement_steps': 8,
                        'arrival_observation_is_diagnostic': 'arrival' in spec.candidates}
                    if spec.trigger == 'paired_phase':
                        contact_steps = [x['step'] for x in record.get('contact_events', [])
                            if any(spec.event_object is None or c['object'] == spec.event_object for c in x.get('contacts', []))]
                        metadata.update(chunk_phase=int(cut % cfg.executed_actions_per_chunk),
                            source_first_contact_step=min(contact_steps) if contact_steps else None,
                            contact_observed_by_cut=any(x <= cut for x in contact_steps),
                            phase_gap=spec.phase_gap, sampling_anchor_cut=anchor_cut,
                            actual_first_proposal_seed=seed_for(seed,0),
                            phase_common_randomness=spec.phase_common_randomness, contact_definition='recorded geometric gripper-object contact')
                    metadata['command_semantics']=spec.command_semantics
                    if spec.record_control:
                        from ..envs.commands import command_profile
                        metadata['control_profile']=command_profile(env)
                        if spec.command_semantics=='panda_sign' and metadata['control_profile']['effective_semantics']!='panda_sign':raise ValueError('Requested Panda semantics for another formatter')
                    if spec.deduplicate:
                        metadata['candidate_representatives'] = representatives(plans,semantics=spec.command_semantics).tolist()
                    arrays = dict(images=images, numeric=numeric, plans=plans, old_remainder=old,
                                  pending=cut_pending, pending_mask=cut_mask, expected_state=cut_state,
                                  fresh_plans=fresh, nearest_proposal=np.asarray(nearest), **extra, **representations)
                    if path.with_suffix('.json').exists():
                        if read_json(path.with_suffix('.json')) != metadata:
                            raise ValueError('Prepared prefix metadata changed')
                        with np.load(path.with_suffix('.npz'), allow_pickle=False) as d:
                            if set(d.files) != set(arrays):
                                raise ValueError('Prepared prefix array schema changed')
                            for k, a in arrays.items():
                                if not np.array_equal(d[k], a):
                                    raise ValueError('Prepared visible input or candidate changed: '+k)
                    else:
                        atomic_npz(path.with_suffix('.npz'), **arrays)
                        atomic_json(path.with_suffix('.json'), metadata)
                    rows.append(metadata)
                eligibility.append({**status, 'included': True, 'reason': None})
        if not rows:
            atomic_json(root/'eligibility.json', eligibility)
            raise ValueError('No eligible prefixes; inspect declared triggers and source lengths')
        write_jsonl(root/'prefixes.jsonl', rows); atomic_json(root/'eligibility.json', eligibility)
        plan = []
        for row in rows:
            mapping = row.get('candidate_representatives', list(range(len(spec.candidates))))
            for candidate, representative in enumerate(mapping):
                if candidate != representative:
                    continue
                for repeat in range(spec.repeats):
                    plan.append({'index': len(plan), 'job_id': f'suffix_{len(plan):07d}', 'prefix_id': row['prefix_id'],
                        'candidate': candidate, 'repeat': repeat,
                        'suffix_seed': seed_for(spec.seed, 53, row['parent_index'], row.get('sampling_anchor_cut',row['cut']), repeat)})
        write_jsonl(root/'plan.jsonl', plan)
        atomic_json(root/'preparation.json', {'selected_parents': len(jobs), 'prefixes': len(rows), 'suffixes': len(plan),
            'seconds': time.perf_counter()-begin, 'proposal_calls': proposal_calls, 'context_calls': context_calls,
            'preparation_replay_steps': preparation_replay_steps, 'arrival_wait_steps': arrival_wait_steps,
            'arrival_prediction_cost_not_free': 'arrival' in spec.candidates})
        print(f'{len(rows)} prefixes; {len(plan)} continuations planned: {root}')
    finally:
        if env is not None:
            env.close()


def prepare(spec_path, gpu=0):
    import fcntl
    spec = load_spec(spec_path); root = Path(spec.output_dir); root.mkdir(parents=True, exist_ok=True)
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _prepare(spec_path, gpu)
