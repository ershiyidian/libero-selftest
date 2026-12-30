"""Cross a local proposal generator with its downstream receiver.

The eight newly issued commands are fixed before measuring any outcome. Every
cell preserves the same pending queue. Receiver reset follows the same suffix
protocol used in ordinary forks; this is not a claim of native-policy identity.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import os
import time
import json
import numpy as np
import yaml
from ..io import read_json, read_jsonl, atomic_json, atomic_npz, write_jsonl, write_csv
from ..plan import seed_for
from .spec import ForkSpec
from .expansion import ExpansionSpec, selected_prefixes, _arrays
from .paths import source_path


@dataclass(frozen=True)
class HandoffSpec:
    source_fork: str
    config: str
    output_dir: str
    models: dict[str, str]
    repeats: int = 3
    seed: int = 619
    prefix_limit: int = 16
    trigger_label: str = 'first_contact'
    require_paired_label: str | None = 'fixed'
    prefix_ids: tuple[str, ...] = ()
    split: str = 'development'
    command_semantics: str = 'panda_sign'

    def serializable(self):
        return json.loads(json.dumps(asdict(self)))


def load_handoff(path):
    p=Path(path).expanduser().resolve(); d=yaml.safe_load(p.read_text())
    for k in ('source_fork','config','output_dir'):
        d[k]=str((p.parent/Path(d[k]).expanduser()).resolve())
    d['models']={k:str((p.parent/Path(v).expanduser()).resolve()) for k,v in d['models'].items()}
    if 'prefix_ids' in d:d['prefix_ids']=tuple(d['prefix_ids'])
    s=HandoffSpec(**d)
    if set(s.models)!={'sft','ript'}:raise ValueError('This factorial compares SFT and RIPT model files')
    if s.repeats<2 or s.prefix_limit<1 or s.split not in {'development','train','validation','test'}:
        raise ValueError('Positive prefix count, repeated suffixes and explicit split required')
    if s.command_semantics not in {'raw','panda_sign'}:raise ValueError('Unknown command interpretation')
    if s.source_fork==s.output_dir:raise ValueError('Use a separate result directory')
    return s


def paired_model_plans(policies, obs, task, proposal_seed, sampling):
    """Identical proposal-seed rule for both donors; does not touch live queues."""
    from .stream import snapshot, equal
    plans=[]; full=[]
    for name in ('sft','ript'):
        policy=policies[name]; before=snapshot(policy)
        a=np.asarray(policy.propose(obs,task,proposal_seed,sampling)[0],dtype=np.float32)
        if a.shape!=(32,7) or not np.isfinite(a).all():raise ValueError('Expected finite QueST proposal')
        if not equal(before,snapshot(policy)):raise ValueError('Proposal sampling changed the live policy stream')
        full.append(np.clip(a,-1,1));plans.append(full[-1][:8])
    return np.stack(plans),np.stack(full)


def _prepare_handoff(path,gpu=0):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    from ..config import load_config
    from ..assets import load_language
    from ..policies.quest import QuestPolicy, compare_decoders
    from ..envs.libero import LiberoEnvironment
    from ..envs.commands import command_profile
    from .core import replay_prefix,CAMERAS
    from .assets import current_assets,file_record
    s=load_handoff(path);root=Path(s.output_dir);src=Path(s.source_fork)
    cfg=load_config(s.config);original=read_json(src/'fork.json')
    if cfg.serializable()!=original['source_config'] or current_assets(cfg,original['spec']['checkpoint'])!=original['source_assets']:
        raise ValueError('Use the unchanged source configuration and weights')
    # Comparing complete generators; decoder sharing is recorded, not assumed.
    decoder_comparison=compare_decoders(s.models['sft'],s.models['ript'])
    model_files={k:file_record(v) for k,v in s.models.items()}
    settings={'spec':s.serializable(),'source_relative':os.path.relpath(src,root),
              'model_files':model_files,'decoder_comparison':decoder_comparison}
    root.mkdir(parents=True,exist_ok=True)
    if (root/'handoff.json').exists() and read_json(root/'handoff.json')!=settings:
        raise ValueError('Use a separate directory for another factorial design')
    selected,_=selected_prefixes(ExpansionSpec(s.source_fork,s.config,s.output_dir,
        trigger_label=s.trigger_label,require_paired_label=s.require_paired_label,prefix_ids=s.prefix_ids))
    selected=selected[:s.prefix_limit]
    fork=ForkSpec(config=s.config,output_dir=str(root),checkpoint=original['spec']['checkpoint'],
        candidates=('proposal_sft','proposal_ript'),conditions=tuple(original['spec']['conditions']),
        repeats=s.repeats,seed=s.seed,split=s.split,record_objects=True,record_control=True,
        command_semantics=s.command_semantics,prefix_limit=len(selected)*2)
    configure_torch(cfg,s.seed);language=load_language(cfg)
    policies={k:QuestPolicy(cfg,v,language) for k,v in s.models.items()}
    for policy in policies.values():policy.model.requires_grad_(False)
    rows=[];jobs=[];env=None;task=None;replayed=0;calls=0;started=time.perf_counter()
    try:
        for parent in selected:
            a=_arrays(src,parent)
            if task!=parent['task_id']:
                if env is not None:env.close()
                env=LiberoEnvironment(cfg,parent['task_id']);task=parent['task_id']
            profile=command_profile(env)
            if s.command_semantics=='panda_sign' and profile['effective_semantics']!='panda_sign':
                raise ValueError('Panda sign interpretation does not match this runtime')
            sr=Path(parent['source_run']);record=read_json(sr/'episodes'/(parent['source_episode']+'.json'))
            with np.load(sr/'trajectories'/(parent['source_episode']+'.npz'),allow_pickle=False) as d:
                source={k:d[k] for k in d.files}
            condition=next(c for c in cfg.conditions if c.name==parent['condition'])
            obs,_,queue,_=replay_prefix(env,source,record,condition,parent['cut']);replayed+=parent['cut']
            if not np.array_equal(queue.snapshot(),a['pending']) or not np.array_equal(np.stack([obs[k] for k in CAMERAS]),a['images'][2:]):
                raise ValueError('Handoff source observation or pending commands differ')
            proposal_seed=seed_for(s.seed,parent['parent_index'],parent['cut'],211)
            plans,full=paired_model_plans(policies,obs,task,proposal_seed,cfg.sampling);calls+=2
            for receiver in ('sft','ript'):
                pid=f'prefix_{len(rows):06d}'
                meta={**parent,'prefix_id':pid,'ordinal':len(rows),'split':s.split,
                      'candidates':list(fork.candidates),
                      'matched_parent_id':parent['prefix_id'],'origin_prefix':{'run':str(src),'prefix_id':parent['prefix_id']},
                      'continuation_checkpoint':receiver,'proposal_seed':proposal_seed,
                      'command_semantics':s.command_semantics,'control_profile':profile,
                      'handoff_boundary':'receiver first proposes after eight newly issued commands; FIFO preserved'}
                from .choices import representatives
                meta['candidate_representatives']=representatives(plans,semantics=s.command_semantics).tolist()
                b={**a,'plans':plans,'fresh_plans':full,'nearest_proposal':np.asarray(0)}
                b['numeric']=np.concatenate([np.repeat(a['numeric'][0:1,:-56],2,axis=0),plans.reshape(2,56)],axis=1).astype(np.float32)
                atomic_npz(root/'prefixes'/(pid+'.npz'),**b);atomic_json(root/'prefixes'/(pid+'.json'),meta)
                rows.append(meta)
                for c,donor in enumerate(('sft','ript')):
                    if meta['candidate_representatives'][c]!=c:continue
                    for repeat in range(s.repeats):
                        seed=seed_for(s.seed,parent['parent_index'],parent['cut'],repeat,977)
                        jobs.append({'index':len(jobs),'job_id':f'suffix_{len(jobs):07d}',
                            'prefix_id':pid,'candidate':c,'repeat':repeat,'suffix_seed':seed,
                            'proposal_checkpoint':donor,'continuation_checkpoint':receiver})
        atomic_json(root/'handoff.json',settings)
        atomic_json(root/'fork.json',{'version':6,'spec':fork.serializable(),
            'source_assets':original['source_assets'],'source_config':original['source_config']})
        write_jsonl(root/'prefixes.jsonl',rows);write_jsonl(root/'plan.jsonl',jobs)
        (root/'run.yaml').write_text(yaml.safe_dump(fork.serializable(),sort_keys=False))
        atomic_json(root/'preparation.json',{'parents':len(selected),'planned_suffix_records':len(jobs),
            'new_proposal_calls_this_invocation':calls,'replay_steps_this_invocation':replayed,
            'wall_seconds_this_invocation':time.perf_counter()-started,
            'self_cells':'same reset schedule for all cells; self handoff is NOT native sham'})
    finally:
        if env is not None:env.close()
    return root/'run.yaml'


def handoff_arrays(root):
    from .analysis import dataset
    prefixes,names,y,costs=dataset(root)
    groups={}
    for i,p in enumerate(prefixes):
        groups.setdefault(p['matched_parent_id'],{})[p['continuation_checkpoint']]=i
    parents=[];values=[]
    for key,g in groups.items():
        if set(g)!={'sft','ript'}:raise ValueError('Incomplete receiver factorial')
        a,b=prefixes[g['sft']],prefixes[g['ript']]
        for k in ('task_id','state_id','condition','cut','wait','proposal_seed'):
            if a[k]!=b[k]:raise ValueError('Receiver cells do not share a physical source')
        with np.load(Path(root)/'prefixes'/(a['prefix_id']+'.npz')) as da, np.load(Path(root)/'prefixes'/(b['prefix_id']+'.npz')) as db:
            for k in ('plans','expected_state','pending'):
                if not np.array_equal(da[k],db[k]):raise ValueError('Receiver cells changed the fixed proposal or state')
        parents.append(a)
        values.append(np.stack([y[g['sft']],y[g['ript']]],axis=1))
    return parents,np.stack(values),costs  # parent, donor, receiver, continuation


def handoff_report(root,output=None,samples=10000):
    from .analysis import clustered_interval
    p,y,costs=handoff_arrays(root);out=Path(output) if output else Path(root)/'handoff_analysis'
    effects={
        'donor_ript_minus_sft':(y[:,1]-y[:,0]).mean(1),
        'receiver_ript_minus_sft':(y[:,:,1]-y[:,:,0]).mean(1),
        'interaction':y[:,1,1]-y[:,0,1]-y[:,1,0]+y[:,0,0],
    }
    rows=[]
    for effect,d in effects.items():
        rows.append({'effect':effect,'micro_mean':float(d.mean()),**clustered_interval(d.mean(1),p,samples=samples)})
    write_csv(out/'effects.csv',rows)
    conditional=[]
    for condition in sorted({a['condition'] for a in p}):
        ids=[i for i,a in enumerate(p) if a['condition']==condition]
        for effect,d in effects.items():
            conditional.append({'condition':condition,'effect':effect,
                'micro_mean':float(d[ids].mean()),
                **clustered_interval(d[ids].mean(1),[p[i] for i in ids],samples=samples)})
    write_csv(out/'per_condition.csv',conditional)
    write_csv(out/'per_parent.csv',[{'parent':a['matched_parent_id'],'task_id':a['task_id'],'state_id':a['state_id'],'condition':a['condition'],
        **{f'{d}_to_{r}':float(y[i,di,ri].mean()) for di,d in enumerate(('sft','ript')) for ri,r in enumerate(('sft','ript'))}} for i,a in enumerate(p)])
    atomic_json(out/'design.json',{'parents':len(p),'records':len(costs),'repeats':y.shape[-1],
        'scope':'Complete donor generator versus complete receiving policy after a fixed command segment; not decoder causality',
        'measurements':'Success starts from a saved mid-episode physical history, not a normal-start method result'})
    return out


def prepare_handoff(path,gpu=0):
    import fcntl
    s=load_handoff(path);root=Path(s.output_dir);root.mkdir(parents=True,exist_ok=True)
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _prepare_handoff(path,gpu)
