"""Extend completed prefixes without changing their physical history or controls.

Component preparation is CPU-only. New proposals use a faithful replay and an
independent proposal seed. Outcome labels are never inspected to generate plans.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import fcntl
import shutil
import time
import numpy as np
import yaml
from ..io import atomic_json, atomic_npz, read_json, read_jsonl, write_jsonl
from ..plan import seed_for
from .components import component_plans, COMPONENT_NAMES
from .choices import representatives
from .spec import ForkSpec


@dataclass(frozen=True)
class ExpansionSpec:
    source_fork: str
    config: str
    output_dir: str
    mode: str = 'components'
    split: str = 'development'
    prefix_ids: tuple[str, ...] = ()
    trigger_label: str = 'first_contact'
    require_paired_label: str | None = 'fixed'
    proposal_ids: tuple[int, ...] = (1, 2)
    seed: int = 918
    record_objects: bool = True
    command_semantics: str = 'raw'
    record_control: bool = False
    selection_note: str = 'All eligible parents; no outcome-dependent selection'

    def serializable(self):
        import json
        return json.loads(json.dumps(asdict(self)))


def load_expansion(path):
    path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError('Expected an expansion specification')
    for key in ('source_fork', 'config', 'output_dir'):
        raw[key] = str((path.parent / Path(raw[key]).expanduser()).resolve())
    for key in ('prefix_ids', 'proposal_ids'):
        if key in raw:
            raw[key] = tuple(raw[key])
    spec = ExpansionSpec(**raw)
    if spec.split not in {'development','train','validation','test'}:
        raise ValueError('Explicit development/train/validation/test role required')
    if spec.mode not in {'components', 'proposals', 'dose'}:
        raise ValueError('Choose components, proposals or dose')
    if Path(spec.source_fork) == Path(spec.output_dir):
        raise ValueError('Expansion must preserve its source run')
    if len(set(spec.prefix_ids)) != len(spec.prefix_ids):
        raise ValueError('Duplicate selected prefix')
    if not spec.proposal_ids or len(set(spec.proposal_ids)) != len(spec.proposal_ids) or any(type(i) is not int or i < 1 for i in spec.proposal_ids):
        raise ValueError('New proposal IDs are distinct positive integers; original proposal is zero')
    if type(spec.seed) is not int or spec.seed < 0 or type(spec.record_objects) is not bool:
        raise ValueError('Invalid proposal seed or recording switch')
    if spec.command_semantics not in {'raw','panda_sign'}:raise ValueError('Unknown command interpretation')
    if spec.command_semantics=='panda_sign' and not spec.record_control:raise ValueError('Record the actual formatter in effective-command runs')
    return spec


def _parent(p):
    return tuple(p[k] for k in ('source_run', 'source_episode', 'checkpoint', 'condition', 'wait'))


def selected_prefixes(spec):
    src = Path(spec.source_fork)
    fork_spec = read_json(src / 'fork.json').get('spec', {}) if (src / 'fork.json').exists() else {}
    default_trig = fork_spec.get('trigger')
    rows = read_jsonl(src / 'prefixes.jsonl')
    ids = {p['prefix_id']: p for p in rows}
    if len(ids) != len(rows):
        raise ValueError('Source contains duplicate prefixes')
    if set(spec.prefix_ids) - ids.keys():
        raise ValueError('Explicit prefix selection contains an unavailable ID')
    def _lbl(p): return p.get('trigger_label') or default_trig
    paired = {_parent(p) for p in rows if _lbl(p) == spec.require_paired_label}
    selected, status = [], []
    for p in rows:
        if spec.prefix_ids and p['prefix_id'] not in spec.prefix_ids:
            continue
        include = _lbl(p) == spec.trigger_label and (spec.require_paired_label is None or _parent(p) in paired)
        status.append({'prefix_id': p['prefix_id'], 'included': include,
                       'reason': 'selected' if include else 'trigger or paired-source requirement not met'})
        if include:
            if p.get('post_success') or p.get('wait', 0) != 0:
                raise ValueError('Component/proposal study uses pre-success prefixes without extra decision wait')
            selected.append(p)
    if not selected or (spec.prefix_ids and len(selected) != len(spec.prefix_ids)):
        raise ValueError('No eligible prefixes, or an explicit prefix is ineligible')
    return selected, status


def _source_seeds(root, prefix, repeats):
    jobs = [j for j in read_jsonl(root/'plan.jsonl') if j['prefix_id'] == prefix['prefix_id']]
    seeds = {}
    for j in jobs:
        old = seeds.setdefault(j['repeat'], j['suffix_seed'])
        if old != j['suffix_seed']:
            raise ValueError('Source candidates use different continuation seeds')
    if set(seeds) != set(range(repeats)):
        raise ValueError('Incomplete source continuation-seed schedule')
    if len(set(seeds.values())) != repeats:
        raise ValueError('Source repeat IDs duplicate continuation seeds')
    return [seeds[r] for r in range(repeats)]


def _arrays(root, prefix):
    with np.load(root/'prefixes'/(prefix['prefix_id']+'.npz'), allow_pickle=False) as d:
        a = {k: d[k].copy() for k in d.files}
    for v in a.values():
        if v.dtype.kind in 'fc' and not np.isfinite(v).all():
            raise ValueError('Nonfinite source prefix')
    if a['plans'].shape != (len(prefix['candidates']), 8, 7) or a['numeric'].shape[0] != len(a['plans']):
        raise ValueError('Source plan/feature contract differs')
    if not np.array_equal(a['numeric'][:, -56:], a['plans'].reshape(len(a['plans']), 56)):
        raise ValueError('Source visible features do not describe its executed commands')
    return a


def expand(path, gpu=0):
    spec = load_expansion(path)
    root = Path(spec.output_dir); root.mkdir(parents=True, exist_ok=True)
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _expand(spec, gpu)


def _expand(spec, gpu):
    source, root = Path(spec.source_fork), Path(spec.output_dir)
    original = read_json(source/'fork.json')
    chosen, eligible = selected_prefixes(spec)
    for p in chosen:
        if spec.split!='development' and p.get('split')!=spec.split:
            raise ValueError('Preserve the original data split when extending training or evaluation prefixes')
        if not {'continue', 'replan'} <= set(p['candidates']):
            raise ValueError('Source needs both original continue and original replan')
    import os
    settings = {'version': 6, 'source_relative': os.path.relpath(source,root), 'spec': spec.serializable(),
                'source_spec': original['spec'], 'source_assets': original['source_assets'],
                'source_config': original['source_config']}
    if (root/'extension.json').exists() and read_json(root/'extension.json') != settings:
        raise ValueError('Expansion settings changed; use a new output directory')
    atomic_json(root/'extension.json', settings)
    from ..envs.commands import DOSE_NAMES
    names = COMPONENT_NAMES if spec.mode == 'components' else DOSE_NAMES if spec.mode=='dose' else ('continue','replan')
    fork = ForkSpec(config=spec.config, output_dir=str(root), checkpoint=original['spec']['checkpoint'],
                    repeats=original['spec']['repeats'], candidates=tuple(names),
                    conditions=tuple(original['spec']['conditions']), split=spec.split,
                    seed=spec.seed, prefix_limit=len(chosen), deduplicate=True,
                    record_objects=spec.record_objects, command_semantics=spec.command_semantics, record_control=spec.record_control)
    # The command is ready for the existing runner; no second physical engine.
    run_spec = fork.serializable()
    (root/'run.yaml').write_text(yaml.safe_dump(run_spec, sort_keys=False))
    rows, jobs = [], []; calls = replay_steps = 0; start = time.perf_counter()
    cfg = policy = env = None; task = None
    try:
        if spec.mode == 'proposals':
            from ..runtime import select_gpu, configure_torch
            select_gpu(gpu)
            from ..config import load_config
            from ..assets import load_language
            from ..policies.quest import QuestPolicy
            from ..envs.libero import LiberoEnvironment
            from .assets import current_assets
            cfg = load_config(spec.config); configure_torch(cfg, spec.seed)
            if cfg.serializable() != original['source_config'] or current_assets(cfg, fork.checkpoint) != original['source_assets']:
                raise ValueError('Proposal generation must use the original source model and experiment')
            policy = QuestPolicy(cfg, cfg.checkpoint(fork.checkpoint).path, load_language(cfg))
            policy.model.requires_grad_(False)
        for p in chosen:
            a = _arrays(source, p); seeds = _source_seeds(source, p, fork.repeats)
            ref = a['plans'][p['candidates'].index('continue')]
            variants = (0,) if spec.mode in {'components','dose'} else spec.proposal_ids
            obs = None
            for proposal_id in variants:
                pid = f'prefix_{len(rows):06d}'
                proposal_seed = seed_for(spec.seed, p['parent_index'], p['cut'], proposal_id, 571)
                origin = {'run': str(source), 'prefix_id': p['prefix_id']}
                meta = {**p, 'prefix_id': pid, 'ordinal': len(rows), 'split': spec.split,
                        'candidates': list(names), 'origin_prefix': origin,
                        'matched_parent_id': p['prefix_id'], 'proposal_id': proposal_id,
                        'proposal_seed': proposal_seed if proposal_id else seed_for(seed_for(original['spec']['seed'], p['parent_index'], p['cut']),0),
                        'original_proposal_seed': seed_for(seed_for(original['spec']['seed'], p['parent_index'], p['cut']),0),
                        'continuation_seeds': seeds, 'expansion_mode': spec.mode,
                        'selection_note': spec.selection_note, 'command_semantics':spec.command_semantics}
                old_path = root/'prefixes'/(pid+'.json')
                if old_path.exists():
                    stored = read_json(old_path)
                    if any(stored.get(k) != v for k, v in meta.items() if k != 'candidate_representatives'):
                        raise ValueError('Prepared expansion prefix identity changed')
                    b = _arrays(root, stored)
                    for k in ('expected_state', 'pending', 'pending_mask', 'images', 'old_remainder', 'context_current', 'context_stale', 'context_blind'):
                        if not np.array_equal(a[k], b[k]):
                            raise ValueError('Source changed after expansion preparation')
                    if not np.array_equal(a['numeric'][0, :-56], b['numeric'][0, :-56]):
                        raise ValueError('Source features changed after preparation')
                    plans = b['plans']; meta = stored
                else:
                    b = dict(a)
                    if spec.mode in {'components','dose'}:
                        fresh = a['plans'][p['candidates'].index('replan')]
                        from ..envs.commands import amplitude_plans
                        plans = component_plans(ref, fresh) if spec.mode=='components' else amplitude_plans(ref,fresh)
                    else:
                        if obs is None:
                            from .core import replay_prefix, CAMERAS
                            if task != p['task_id']:
                                if env is not None: env.close()
                                env = LiberoEnvironment(cfg, p['task_id']); task = p['task_id']
                            sr = Path(p['source_run'])
                            record = read_json(sr/'episodes'/(p['source_episode']+'.json'))
                            with np.load(sr/'trajectories'/(p['source_episode']+'.npz'), allow_pickle=False) as d:
                                trace = {k:d[k] for k in d.files}
                            condition = next(c for c in cfg.conditions if c.name == p['condition'])
                            obs, _, queue, _ = replay_prefix(env, trace, record, condition, p['cut']); replay_steps += p['cut']
                            if not np.array_equal(queue.snapshot(), a['pending']) or not np.allclose(env.state(), a['expected_state'], atol=1e-7, rtol=0):
                                raise ValueError('Expanded prefix physical history differs')
                            if not np.array_equal(np.stack([obs[k] for k in CAMERAS]), a['images'][2:]):
                                raise ValueError('Expanded prefix current images differ')
                        fresh = np.clip(policy.propose(obs, task, proposal_seed, cfg.sampling)[0], -1, 1).astype(np.float32)
                        calls += 1
                        if fresh.shape != (32, 7) or not np.isfinite(fresh).all():
                            raise ValueError('Unexpected new proposal shape or values')
                        plans = np.stack([ref, fresh[:8]])
                        b['fresh_plans'] = fresh[None]; b['nearest_proposal'] = np.asarray(0)
                    b['plans'] = plans.astype(np.float32)
                    b['numeric'] = np.concatenate([np.repeat(a['numeric'][0:1, :-56], len(plans), axis=0), plans.reshape(len(plans), 56)], axis=1).astype(np.float32)
                    meta['candidate_representatives'] = representatives(plans,semantics=spec.command_semantics).tolist()
                    meta['chunk_phase'] = p['cut'] % 8
                    atomic_npz(root/'prefixes'/(pid+'.npz'), **b)
                    atomic_json(old_path, meta)
                rows.append(meta)
                for c, representative in enumerate(meta['candidate_representatives']):
                    if c != representative: continue
                    for r, continuation_seed in enumerate(seeds):
                        jobs.append({'index':len(jobs), 'job_id':f'suffix_{len(jobs):07d}',
                                     'prefix_id':pid, 'candidate':c, 'repeat':r,
                                     'suffix_seed':continuation_seed, 'proposal_id':proposal_id})
        atomic_json(root/'fork.json', {'version':5, 'spec':run_spec, 'source_config':original['source_config'], 'source_assets':original['source_assets']})
        write_jsonl(root/'prefixes.jsonl', rows); write_jsonl(root/'plan.jsonl', jobs)
        atomic_json(root/'eligibility.json', eligible)
        atomic_json(root/'preparation.json', {'prefixes':len(rows), 'parents':len(chosen), 'planned_suffix_records':len(jobs),
                    'new_proposal_calls_this_invocation':calls, 'replay_steps_this_invocation':replay_steps,
                    'wall_seconds_this_invocation':time.perf_counter()-start,
                    'note':'Proposal IDs and continuation seeds are separate axes. Repeated controls are shared evidence.'})
    finally:
        if env is not None: env.close()
    return root/'run.yaml'


def import_controls(root, source_root=None):
    root = Path(root).resolve()
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _import_controls(root,source_root)


def _import_controls(root, source_root=None):
    """Reuse only exact old executions, including aliases; inspect all before writing."""
    from .runner import check_result
    root = Path(root).resolve(); settings = read_json(root/'extension.json')
    from .paths import source_path
    source = source_path(root,settings,source_root)
    if read_json(source/'fork.json')['source_assets'] != settings['source_assets']:
        raise ValueError('Source assets changed')
    source_jobs = read_jsonl(source/'plan.jsonl')
    index = {(j['prefix_id'],j['candidate'],j['repeat']):j for j in source_jobs}
    if len(index) != len(source_jobs): raise ValueError('Duplicate original continuation identity')
    transfers = []
    for p in read_jsonl(root/'prefixes.jsonl'):
        origin = read_json(source/'prefixes'/(p['origin_prefix']['prefix_id']+'.json'))
        a, b = _arrays(source, origin), _arrays(root, p)
        for k in ('expected_state','pending','pending_mask','images','old_remainder'):
            if not np.array_equal(a[k],b[k]):raise ValueError('Control physical prefix changed')
        source_mapping = origin.get('candidate_representatives', list(range(len(a['plans']))))
        for job in (j for j in read_jsonl(root/'plan.jsonl') if j['prefix_id']==p['prefix_id']):
            matches = [i for i,plan in enumerate(a['plans']) if np.array_equal(plan,b['plans'][job['candidate']])]
            if not matches:continue
            original_job = index[(origin['prefix_id'],source_mapping[matches[0]],job['repeat'])]
            if original_job['suffix_seed'] != job['suffix_seed']:raise ValueError('Control continuation seed changed')
            if not check_result(source,original_job):raise FileNotFoundError('Original control is incomplete; explicitly collect fresh controls instead')
            row=read_json(source/'outcomes'/(original_job['job_id']+'.json'))
            transfers.append((p,job,original_job,row))
    imported=0
    for p,job,old,row in transfers:
        if check_result(root,job):continue
        src=source/'suffix_traces'/(old['job_id']+'.npz')
        target=root/'suffix_traces'/(job['job_id']+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.npz.part');shutil.copyfile(src,temp);temp.replace(target)
        row={**row,**job,'candidate_name':p['candidates'][job['candidate']],
             'reused_from':{'run':str(source),'job_id':old['job_id'],'prefix_id':old['prefix_id']},
             'new_environment_interactions':0,'proposal_id':p['proposal_id'],
             'reuse_scope':'exact command plan, prefix, queue and continuation seed'}
        atomic_json(root/'outcomes'/(job['job_id']+'.json'),row);imported+=1
    atomic_json(root/'control_reuse.json',{'available_exact_controls':len(transfers),'imported_this_invocation':imported,
                 'planned_new_suffixes_when_reusing_all_exact_controls':len(read_jsonl(root/'plan.jsonl'))-len(transfers),
                 'note':'Reused control records are not independent new simulations.'})
    return root/'control_reuse.json'
