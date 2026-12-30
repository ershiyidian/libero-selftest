"""Factorial command effects and separate proposal/continuation sampling axes."""
from pathlib import Path
import numpy as np
from ..io import read_json, read_jsonl, write_csv, atomic_json
from .analysis import dataset, clustered_interval
from .components import COMPONENT_NAMES, component_effects
from .diagnostics import correlation


def factorial_report(root, output=None, samples=10000):
    root=Path(root).resolve(); out=Path(output).resolve() if output else root/'mechanisms'
    prefixes,names,y,costs=dataset(root)
    if set(names)!=set(COMPONENT_NAMES):raise ValueError('Factorial report needs all four component cells')
    effects=component_effects(y.transpose(0,2,1),names)
    rows=[];summary=[]
    for effect,a in effects.items():
        summary.append({'effect':effect,**clustered_interval(a.mean(1),prefixes,samples=samples)})
    for i,p in enumerate(prefixes):
        for r in range(y.shape[2]):
            rows.append({**{k:p.get(k) for k in ('prefix_id','matched_parent_id','task_id','state_id','condition','cut','proposal_id')},
                         'continuation_repeat':r,**{n:float(y[i,j,r]) for j,n in enumerate(names)},
                         **{name:float(a[i,r]) for name,a in effects.items()}})
    write_csv(out/'factorial_effects.csv',summary);write_csv(out/'factorial_trials.csv',rows)
    condition_rows=[]
    for condition in sorted({p['condition'] for p in prefixes}):
        idx=[i for i,p in enumerate(prefixes) if p['condition']==condition]
        for effect,a in effects.items():
            condition_rows.append({'condition':condition,'effect':effect,
                **clustered_interval(a[idx].mean(1),[prefixes[i] for i in idx],samples=samples)})
    write_csv(out/'factorial_per_condition.csv',condition_rows)
    alias_rows=[]
    for p in prefixes:
        with np.load(root/'prefixes'/(p['prefix_id']+'.npz'),allow_pickle=False) as d:
            plans=d['plans']
        for i,name in enumerate(names):
            ref=p.get('candidate_representatives',list(range(len(names))))[i]
            alias_rows.append({'prefix_id':p['prefix_id'],'candidate':name,'canonical':names[ref],
                              'arm_command_rms_change':float(np.sqrt(np.mean((plans[i,:,:6]-plans[names.index('continue'),:,:6])**2))),
                              'gripper_command_rms_change':float(np.sqrt(np.mean((plans[i,:,6]-plans[names.index('continue'),:,6])**2)))})
    write_csv(out/'component_commands.csv',alias_rows)
    atomic_json(out/'design.json',{'parents':len(prefixes),'repeats_per_cell':y.shape[2],
        'new_suffix_records':sum('reused_from' not in x for x in costs),
        'reused_control_records':sum('reused_from' in x for x in costs),
        'selection_notes':sorted({p.get('selection_note','unspecified') for p in prefixes}),
        'units':'Normalized controller commands; RMS is not meters or radians.',
        'estimand':'Two-component main effects and interaction, not safe independent actuator controls.'})
    return out


def crossed_variance(matrix):
    """Descriptive decomposition and untruncated two-way method-of-moments estimates.

    Rows: independently proposed plans. Columns: common continuation seeds.
    Common columns are retained; replicating one shared baseline is not extra data.
    """
    a=np.asarray(matrix,float)
    if a.ndim!=2 or min(a.shape)<2 or not np.isfinite(a).all():raise ValueError('Need at least two proposals and continuations')
    p,r=a.shape; grand=a.mean(); pm=a.mean(1); rm=a.mean(0)
    residual=a-pm[:,None]-rm[None,:]+grand
    ms_p=float(r*np.sum((pm-grand)**2)/(p-1)); ms_r=float(p*np.sum((rm-grand)**2)/(r-1))
    ms_i=float(np.sum(residual**2)/((p-1)*(r-1)))
    return {'proposal_mean_variance_descriptive':float(pm.var()),
            'within_proposal_variance_descriptive':float(a.var(1).mean()),
            'total_variance_descriptive':float(a.var()),
            'proposal_component_untruncated':(ms_p-ms_i)/r,
            'continuation_component_untruncated':(ms_r-ms_i)/p,
            'interaction_component':ms_i}


def proposal_arrays(root, source_root=None):
    root=Path(root).resolve(); extension=read_json(root/'extension.json')
    if extension['spec']['mode']!='proposals':raise ValueError('This report requires independent proposal expansion')
    from .paths import source_path
    source=source_path(root,extension,source_root)
    new,names,y,costs=dataset(root); old,on,oy,_=dataset(source)
    oi={p['prefix_id']:i for i,p in enumerate(old)}
    group={}
    for i,p in enumerate(new):
        key=p['origin_prefix']['prefix_id']; group.setdefault(key,[]).append((p['proposal_id'],i))
    if len({tuple(sorted(j for j,_ in x)) for x in group.values()})!=1:raise ValueError('Unbalanced proposal axis')
    parents=[];values=[];baseline=[];seeds=[]
    for key,pairs in group.items():
        op=old[oi[key]]; base=oy[oi[key],on.index('continue')]
        matrix=[oy[oi[key],on.index('replan')]]
        for proposal_id,i in sorted(pairs):
            if not np.array_equal(y[i,names.index('continue')],base):raise ValueError('Shared continue outcomes differ')
            if y.shape[2]!=oy.shape[2]:raise ValueError('Continuation repetition count changed')
            # Compare actual planned seed schedules, not just repeat labels.
            expected={j['repeat']:j['suffix_seed'] for j in read_jsonl(source/'plan.jsonl') if j['prefix_id']==key}
            if new[i]['continuation_seeds']!=[expected[r] for r in range(y.shape[2])]:raise ValueError('Shared continuation seed schedule differs')
            matrix.append(y[i,names.index('replan')])
        parents.append(op);values.append(matrix);baseline.append(base)
        seeds.append([0]+[j for j,_ in sorted(pairs)])
    return parents,np.asarray(values),np.asarray(baseline),seeds,costs


def hierarchical_interval(delta,parents,samples=10000,seed=918):
    """State clusters outermost; proposal and continuation axes paired within parent."""
    d=np.asarray(delta,float)
    tasks=sorted({p['task_id'] for p in parents})
    groups=[[[i for i,p in enumerate(parents) if p['task_id']==task and p['state_id']==s]
             for s in sorted({p['state_id'] for p in parents if p['task_id']==task})] for task in tasks]
    rng=np.random.default_rng(seed);draws=np.empty(samples)
    for b in range(samples):
        tv=[]
        for group in groups:
            sv=[]
            for k in rng.integers(0,len(group),len(group)):
                vals=[]
                for i in group[k]:
                    ps=rng.integers(0,d.shape[1],d.shape[1]);rs=rng.integers(0,d.shape[2],d.shape[2])
                    vals.append(d[i][np.ix_(ps,rs)].mean())
                sv.append(np.mean(vals))
            tv.append(np.mean(sv))
        draws[b]=np.mean(tv)
    return {'ci_low':float(np.quantile(draws,.025)),'ci_high':float(np.quantile(draws,.975)),
            'note':'Finite-sample hierarchical bootstrap; few proposals do not establish asymptotic reliability.'}


def proposal_report(root, output=None, samples=10000, source_root=None):
    root=Path(root).resolve();out=Path(output).resolve() if output else root/'mechanisms'
    parents,y,base,ids,costs=proposal_arrays(root,source_root);delta=y-base[:,None,:]
    rows=[];by_parent=[]
    for i,p in enumerate(parents):
        effects=delta[i].mean(1)
        halves=[delta[i,:,r::2].mean(1) for r in (0,1)]
        by_parent.append({**{k:p[k] for k in ('prefix_id','task_id','state_id','condition','cut')},
            'mean_rewrite_effect':float(effects.mean()),'positive_proposal_means':int((effects>0).sum()),
            'negative_proposal_means':int((effects<0).sum()),'zero_proposal_means':int((effects==0).sum()),
            'repeat_halves_correlation':correlation(*halves),**crossed_variance(delta[i])})
        for j,proposal_id in enumerate(ids[i]):
            for r in range(y.shape[2]):
                rows.append({'parent':p['prefix_id'],'task_id':p['task_id'],'state_id':p['state_id'],
                             'proposal_id':proposal_id,'continuation_repeat':r,'success':float(y[i,j,r]),
                             'shared_continue':float(base[i,r]),'paired_difference':float(delta[i,j,r])})
    # Selection uses disjoint continuation repetitions. Includes continue as a real option.
    support=np.concatenate([base[:,None,:],y],axis=1);split=[]
    for parity in (0,1):
        select=np.arange(y.shape[2])%2==parity;evaluate=~select
        choice=support[:,:,select].mean(2).argmax(1)
        split.append(support[np.arange(len(parents)),choice][:,evaluate].mean(1)-base[:,evaluate].mean(1))
    estimates={'mean_rewrite':clustered_interval(delta.mean((1,2)),parents,samples=samples),
        'split_continuation_selection':clustered_interval(np.mean(split,axis=0),parents,samples=samples),
        'same_sample_selected':clustered_interval(support.mean(2).max(1)-base.mean(1),parents,samples=samples),
        'proposal_continuation_interval':hierarchical_interval(delta,parents,samples=samples),
        'parents':len(parents),'proposal_count_including_original':y.shape[1], 'continuations':y.shape[2],
        'new_suffix_records':sum('reused_from' not in x for x in costs),
        'reused_control_records':sum('reused_from' in x for x in costs),
        'variance_interpretation':'Descriptive finite matrices plus untruncated crossed random-effect moments. Negative component estimates are sampling uncertainty, not clipped evidence of zero.',
        'selection_interpretation':'Split-repeat estimator is not the perfect oracle upper bound. Proposal means are noisy empirical outcomes.'}
    condition_rows=[]
    for condition in sorted({p['condition'] for p in parents}):
        idx=[i for i,p in enumerate(parents) if p['condition']==condition]
        condition_rows.append({'condition':condition,
            **clustered_interval(delta[idx].mean((1,2)),[parents[i] for i in idx],samples=samples)})
    write_csv(out/'proposal_per_condition.csv',condition_rows)
    write_csv(out/'proposal_trials.csv',rows);write_csv(out/'proposal_parents.csv',by_parent)
    atomic_json(out/'proposal_summary.json',estimates)
    return out
