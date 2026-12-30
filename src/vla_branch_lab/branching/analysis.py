"""Complete-plan reading, matched contrasts and held-out candidate selection."""
from pathlib import Path
import numpy as np
from ..io import read_json,read_jsonl,write_csv,atomic_json


def dataset(root):
    root=Path(root).expanduser().resolve()
    prefixes=read_jsonl(root/'prefixes.jsonl');jobs=read_jsonl(root/'plan.jsonl')
    settings=read_json(root/'fork.json')['spec']
    names=settings['candidates'];repeats=settings['repeats']
    if not prefixes or not jobs:raise ValueError('No eligible prepared prefixes or planned outcomes')
    ids={x['prefix_id']:i for i,x in enumerate(prefixes)}
    if len(ids)!=len(prefixes):raise ValueError('Duplicate prefix ID')
    values=np.full((len(prefixes),len(names),repeats),np.nan)
    costs=[]; seed_by_repeat={}
    for job in jobs:
        row=read_json(root/'outcomes'/(job['job_id']+'.json'))
        if any(row.get(k)!=v for k,v in job.items()):raise ValueError('Continuation identity differs from plan')
        if job['prefix_id'] not in ids:raise ValueError('Unknown prefix in continuation plan')
        i=ids[job['prefix_id']];c=job['candidate'];r=job['repeat']
        if not (0 <= c < len(names) and 0 <= r < repeats):raise ValueError('Continuation index out of range')
        if 'suffix_seed' in job:
            key=(i,r);previous=seed_by_repeat.setdefault(key,job['suffix_seed'])
            if previous!=job['suffix_seed']:raise ValueError('Candidates do not share the planned continuation seed')
        if np.isfinite(values[i,c,r]):raise ValueError('Duplicate continuation identity')
        if type(row.get('success')) is not bool:raise ValueError('Success is not a measured boolean')
        values[i,c,r]=float(row['success']);costs.append(row)
    for i in range(len(prefixes)):
        seeds=[seed_by_repeat[(i,r)] for r in range(repeats) if (i,r) in seed_by_repeat]
        if seeds and len(set(seeds))!=len(seeds):raise ValueError('Repeated continuation seeds are not independent repeat IDs')
    for i,p in enumerate(prefixes):
        mapping=p.get('candidate_representatives',list(range(len(names))))
        if len(mapping)!=len(names):raise ValueError('Invalid candidate aliases')
        for c,ref in enumerate(mapping):
            if not 0<=ref<=c:raise ValueError('Invalid candidate alias index')
            if c!=ref:
                if np.isfinite(values[i,c]).any() and not np.array_equal(values[i,c],values[i,ref]):
                    raise ValueError('Duplicate command outcomes differ')
                values[i,c]=values[i,ref]
    if not np.isfinite(values).all():raise ValueError('Missing planned continuation; do not fill missing with failure')
    return prefixes,names,values,costs


def clustered_interval(values,prefixes,seed=917,samples=2000):
    values=np.asarray(values,float)
    if values.shape!=(len(prefixes),) or not np.isfinite(values).all():raise ValueError('Invalid matched values')
    tasks=sorted({x['task_id'] for x in prefixes});means=[]
    for task in tasks:
        states=sorted({x['state_id'] for x in prefixes if x['task_id']==task})
        means.append(np.asarray([values[[i for i,x in enumerate(prefixes) if x['task_id']==task and x['state_id']==state]].mean() for state in states]))
    rng=np.random.default_rng(seed);draws=np.zeros(samples)
    for a in means:draws+=a[rng.integers(0,len(a),size=(samples,len(a)))].mean(1)/len(means)
    return {'mean':float(np.mean([a.mean() for a in means])),
            'ci_low':float(np.quantile(draws,.025)),'ci_high':float(np.quantile(draws,.975)),
            'tasks':len(tasks),'task_state_clusters':sum(map(len,means)),'prefixes':len(prefixes)}


def crossfit_candidate_value(rewards):
    """Choose on one set of repetitions, evaluate on the other; never a same-sample max."""
    r=np.asarray(rewards,float)
    if r.ndim!=3 or r.shape[2]<2 or not np.isfinite(r).all():raise ValueError('At least two complete repetitions required')
    values=[]
    for parity in (0,1):
        choose=np.arange(r.shape[2])%2==parity;test=~choose
        selected=r[:,:,choose].mean(-1).argmax(1)
        values.append(r[np.arange(len(r)),selected][:,test].mean(1))
    return np.mean(values,axis=0)


def report(root,output=None,weights=None,samples=2000):
    root=Path(root).resolve();out=Path(output).resolve() if output else root/'analysis'
    prefixes,names,rewards,costs=dataset(root);rows=[];base=names.index('continue') if 'continue' in names else 0
    values={name:rewards[:,i].mean(1) for i,name in enumerate(names)}
    from .choices import run_representatives,unique_weights,verify_alias_rewards
    mapping=run_representatives(root,prefixes,names);w=unique_weights(mapping)
    verify_alias_rewards(rewards,mapping)
    values['uniform_candidates']=(rewards.mean(2)*w).sum(1)
    if rewards.shape[2]>=2:values['split_repeat_selection']=crossfit_candidate_value(rewards)
    if weights:
        from .learning import predict
        choice,scores,meta=predict(weights,root,require_holdout=True)
        values['learned']=rewards[np.arange(len(rewards)),choice].mean(1)
        write_csv(out/'choices.csv',[{**p,'chosen':names[int(c)],'scores':s.tolist()} for p,c,s in zip(prefixes,choice,scores)])
    for name,a in values.items():
        rows.append({'method':name,**clustered_interval(a,prefixes,samples=samples),
                     **{'difference_'+k:v for k,v in clustered_interval(a-values[names[base]],prefixes,samples=samples).items() if k in {'mean','ci_low','ci_high'}}})
    write_csv(out/'methods.csv',rows)
    write_csv(out/'per_prefix.csv',[{**p,**{name:float(a[i]) for name,a in values.items()}} for i,p in enumerate(prefixes)])
    slices=[]
    for condition,wait in sorted({(str(p.get('condition','unknown')),int(p.get('wait',0))) for p in prefixes}):
        ids=[i for i,p in enumerate(prefixes) if str(p.get('condition','unknown'))==condition and int(p.get('wait',0))==wait]
        subset=[prefixes[i] for i in ids]
        for name,a in values.items():
            estimate=clustered_interval(a[ids],subset,samples=samples)
            delta=clustered_interval((a-values[names[base]])[ids],subset,samples=samples)
            slices.append({'condition':condition,'wait_steps':wait,'method':name,**estimate,
                           **{'difference_'+k:v for k,v in delta.items() if k in {'mean','ci_low','ci_high'}}})
    write_csv(out/'per_condition.csv',slices)
    atomic_json(out/'sampling.json',{'prefixes':len(prefixes),'candidate_count':len(names),'unique_candidates_mean':float((w>0).sum(1).mean()),'suffix_records':len(costs),'actual_suffix_executions':sum('reused_from' not in x for x in costs),'repeats':rewards.shape[2],
             'all_success_prefixes':int(np.all(rewards==1,axis=(1,2)).sum()),
             'all_failure_prefixes':int(np.all(rewards==0,axis=(1,2)).sum()),
             'mixed_prefixes':int((np.max(rewards,axis=(1,2))!=np.min(rewards,axis=(1,2))).sum()),
             'suffix_steps':sum(x['steps'] for x in costs),'replay_steps':sum(x['prefix_replay_steps'] for x in costs),
             'reused_executions':sum('reused_from' in x for x in costs),
             'new_suffix_executions':sum('reused_from' not in x for x in costs),
             'new_suffix_steps':sum(x['steps'] for x in costs if 'reused_from' not in x),
             'new_prefix_replay_steps':sum(x['prefix_replay_steps'] for x in costs if 'reused_from' not in x),
             'note':'Fixed tasks, resampled initial states. Post-success follow-ups and task completion use separate datasets. Split-repeat selection is an estimate, not an attainable oracle bound.'})
    if prefixes and all(p.get('post_success',False) for p in prefixes):
        from .persistence import report_persistence
        report_persistence(root,out/'persistence')
    print(out)
