"""Direct objective comparisons across runs with one shared control panel."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import yaml
from ..io import read_json, read_jsonl, atomic_json, write_csv
from .deadlines import outcome_at

KEY = ('task_id','state_id','condition','repeat_id','environment_seed','policy_seed')
PHYSICS = ('suite','task_ids','state_ids','conditions','repeats','seed','horizon','settle_steps',
           'control_hz','sampling','executed_actions_per_chunk','image_size','warmup_chunks')


def read_group(root, methods):
    root = Path(root).resolve()
    saved = read_json(root / 'switch.json')
    groups = {m:{} for m in sorted(methods)}
    for job in read_jsonl(root / 'plan.jsonl'):
        if job['method'] not in groups:
            continue
        row = read_json(root / 'episodes' / (job['episode_id'] + '.json'))
        if any(row.get(k) != v for k,v in job.items()):
            raise ValueError('Saved episode differs from plan')
        key = tuple(row[k] for k in KEY)
        if key in groups[job['method']]:
            raise ValueError('Duplicate method/panel identity')
        groups[job['method']][key] = row
    first = next(iter(groups.values()))
    if not first or any(set(g) != set(first) for g in groups.values()):
        raise ValueError('Incomplete paired method panel')
    return saved, groups


def contrast(values, keys, coefficients, draws, seed=819, paired_seeds=True):
    """Task-fixed bootstrap, shared state resampling, optionally paired fit seeds.

    values[group] has shape (training_seed, evaluation_case). One-seed controls
    are never replicated as independent baseline observations.
    """
    if draws < 1:
        raise ValueError('Positive bootstrap count required')
    names = list(coefficients)
    arrays = [np.asarray(values[n],float) for n in names]
    if any(a.ndim != 2 or a.shape[1] != len(keys) or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Expected finite seed-by-case matrices')
    nseeds = {a.shape[0] for a in arrays if a.shape[0] > 1}
    if paired_seeds and len(nseeds) > 1:
        raise ValueError('Paired training comparisons need the same number of seeds')
    state_keys = sorted(set((k[0],k[1]) for k in keys))
    tasks = sorted(set(k[0] for k in state_keys))
    state_by_task = {t:[i for i,k in enumerate(state_keys) if k[0]==t] for t in tasks}
    mats = {n:np.stack([values[n][:,[i for i,k in enumerate(keys) if (k[0],k[1])==s]].mean(1)
                        for s in state_keys],axis=1) for n in names}
    effect = sum(coefficients[n] * mats[n].mean(0) for n in names)
    point = float(np.mean([effect[idx].mean() for idx in state_by_task.values()]))
    rng=np.random.default_rng(seed)
    boots=[]
    for _ in range(draws):
        common = rng.integers(next(iter(nseeds)),size=next(iter(nseeds))) if nseeds and paired_seeds else None
        by_state = np.zeros(len(state_keys))
        for name in names:
            a=mats[name]
            ids = np.zeros(1,int) if len(a)==1 else common if common is not None else rng.integers(len(a),size=len(a))
            by_state += coefficients[name] * a[ids].mean(0)
        boots.append(np.mean([by_state[rng.choice(idx,size=len(idx),replace=True)].mean()
                              for idx in state_by_task.values()]))
    micro=float(sum(coefficients[n]*np.mean(values[n]) for n in names))
    lo,hi=np.quantile(boots,[.025,.975])
    return {'micro':micro,'macro':point,'ci_low':float(lo),'ci_high':float(hi),
            'state_clusters':len(state_keys),'tasks':len(tasks),'evaluation_cases':len(keys),
            'training_seed_counts':','.join(f'{n}:{len(values[n])}' for n in names),
            'seed_pairing':'matched' if paired_seeds else 'independent',
            'uncertainty_scope':'training seeds and evaluation states; fixed collected training dataset'}


def report(spec_path, draws=4000):
    path=Path(spec_path).resolve(); spec=yaml.safe_load(path.read_text())
    root=(path.parent/spec['output_dir']).resolve(); root.mkdir(parents=True,exist_ok=True)
    loaded={}; first_cfg=None; first_keys=None
    for name,item in spec['groups'].items():
        saved,groups=read_group((path.parent/item['root']).resolve(),item['methods'])
        cfg={k:saved['experiment'].get(k) for k in PHYSICS}
        keys=set(next(iter(groups.values())))
        if first_cfg is None:
            first_cfg,first_keys=cfg,keys
        if cfg != first_cfg or keys != first_keys:
            raise ValueError(f'{name} uses a different physical/seed evaluation panel; do not merge it')
        loaded[name]=groups
    contrasts={}
    baseline=spec.get('baseline','native_ript')
    if baseline not in loaded:
        raise ValueError('Missing shared baseline group')
    for name in loaded:
        if name!=baseline:contrasts[f'{name}-vs-{baseline}']={name:1.,baseline:-1.}
    for a,b in spec.get('pairs',[]):
        if a not in loaded or b not in loaded:raise ValueError(f'Comparison requires {a} and {b}')
        contrasts[f'{a}-vs-{b}']={a:1.,b:-1.}
    for name,terms in spec.get('contrasts',{}).items():
        if not set(terms)<=set(loaded):raise ValueError(f'Incomplete contrast: {name}')
        contrasts[name]=terms
    all_effects,cells,bytask,bycase=[],[],[],[]
    for condition in sorted(set(k[2] for k in first_keys)):
        keys=sorted(k for k in first_keys if k[2]==condition)
        for budget in spec['deadlines']:
            values={name:np.asarray([[outcome_at(group[k],budget)[0] for k in keys]
                                    for group in groups.values()]) for name,groups in loaded.items()}
            for name,v in values.items():
                cell=contrast({name:v},keys,{name:1},draws,paired_seeds=True)
                cells.append({'group':name,'condition':condition,'deadline_steps':budget,**cell})
                for t in sorted(set(k[0] for k in keys)):
                    idx=[i for i,k in enumerate(keys) if k[0]==t]
                    bytask.append({'group':name,'task_id':t,'condition':condition,'deadline_steps':budget,
                                   'mean':float(v[:,idx].mean()),'cases':len(idx),'training_seeds':len(v)})
                for i,k in enumerate(keys):
                    bycase.append({'group':name,**dict(zip(KEY,k)),'deadline_steps':budget,
                                   'seed_mean_success':float(v[:,i].mean())})
            for name,coef in contrasts.items():
                stat=contrast(values,keys,coef,draws,paired_seeds=spec.get('seed_pairing','matched')=='matched')
                all_effects.append({'comparison':name,'condition':condition,'deadline_steps':budget,**stat})
    write_csv(root/'group_curves.csv',cells);write_csv(root/'direct_effects.csv',all_effects)
    write_csv(root/'by_task.csv',bytask);write_csv(root/'by_case.csv',bycase)
    atomic_json(root/'analysis_spec.json',{'spec':spec,'bootstrap_draws':draws,
        'notes':'Pointwise intervals; zero average difference is not equivalence. Historical v7 is a separate experiment.'})
    return all_effects


def reuse_switch_controls(source, target_spec):
    """Reuse the four unchanged physical controls, never a trained model under a new name."""
    import os
    import shutil
    from .runtime import prepare, is_complete
    from ..io import atomic_json
    source=Path(source).resolve()
    cfg,methods,target,jobs,new=prepare(target_spec)
    old=read_json(source/'switch.json')
    for field in PHYSICS:
        if old['experiment'].get(field) != new['experiment'].get(field):
            raise ValueError(f'Control panel changed: {field}')
    old_methods={m['name']:m for m in old['methods']}
    old_cps={c['name']:c['path'] for c in old['experiment']['checkpoints']}
    new_cps={c['name']:c['path'] for c in new['experiment']['checkpoints']}
    for m in new['methods']:
        if old_methods.get(m['name']) != m:
            raise ValueError('Control method definition differs')
        for role in ('initial','receiver'):
            name=m.get(role)
            if name is not None and old_cps.get(name)!=new_cps.get(name):
                raise ValueError('Control checkpoint source differs')
    key=lambda j:(j['method'],)+tuple(j[k] for k in KEY)
    original={key(j):j for j in read_jsonl(source/'plan.jsonl')}
    transfers=[]
    for job in jobs:
        old_job=original.get(key(job))
        if old_job is None or not is_complete(source,old_job):
            raise FileNotFoundError('A complete same-condition control trajectory is unavailable')
        transfers.append((old_job,job))
    for old_job,job in transfers:
        if is_complete(target,job):continue
        src=source/'trajectories'/(old_job['episode_id']+'.npz')
        dst=target/'trajectories'/(job['episode_id']+'.npz')
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_suffix('.npz.tmp');shutil.copyfile(src,tmp);os.replace(tmp,dst)
        row=read_json(source/'episodes'/(old_job['episode_id']+'.json'))
        row.update({**job,'reused_from':{'root':str(source),'episode_id':old_job['episode_id']},
                    'new_environment_interactions':0})
        atomic_json(target/'episodes'/(job['episode_id']+'.json'),row)
    atomic_json(target/'reuse.json',{'source':str(source),'control_records':len(transfers),
                'new_sampling':0,'note':'Same physical configuration, checkpoints, method and random seeds'})
    return len(transfers)
