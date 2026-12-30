"""Does an intermediate arm correction beat selecting an endpoint?

Best amplitudes are selected and evaluated on disjoint continuation repeats.
The same-repeat maximum is reported only as a descriptive, optimistic statistic.
"""
from pathlib import Path
import numpy as np
from ..io import write_csv, atomic_json
from ..envs.commands import DOSE_NAMES
from .analysis import dataset, clustered_interval


def split_dose_values(y):
    y=np.asarray(y,float)
    if y.ndim!=3 or y.shape[1]!=4 or y.shape[2]<2 or not np.isfinite(y).all():
        raise ValueError('Four amplitudes and at least two repetitions required')
    all_values=[];endpoint_values=[]
    for parity in (0,1):
        select=np.arange(y.shape[2])%2==parity; evaluate=~select
        scores=y[:,:,select].mean(-1)
        a=scores.argmax(1)
        endpoint=np.where(scores[:,3]>scores[:,0],3,0)
        all_values.append(y[np.arange(len(y)),a][:,evaluate].mean(-1))
        endpoint_values.append(y[np.arange(len(y)),endpoint][:,evaluate].mean(-1))
    return np.mean(all_values,axis=0),np.mean(endpoint_values,axis=0)


def dose_report(root,output=None,samples=10000):
    root=Path(root).resolve();out=Path(output) if output else root/'dose_analysis'
    parents,names,y,costs=dataset(root)
    if set(names)!=set(DOSE_NAMES):raise ValueError('Use the four old-gripper arm-dose conditions')
    y=y[:,[names.index(n) for n in DOSE_NAMES]]
    chosen,endpoint=split_dose_values(y)
    values={n:y[:,i].mean(1) for i,n in enumerate(DOSE_NAMES)}
    values.update(split_repeat_amplitude=chosen,split_repeat_endpoint=endpoint)
    rows=[]
    for name,v in values.items():
        d=v-values['continue']
        rows.append({'method':name,'micro_mean':float(v.mean()),'micro_gain':float(d.mean()),
            **clustered_interval(v,parents,samples=samples),
            **{'gain_'+k:x for k,x in clustered_interval(d,parents,samples=samples).items() if k in ('mean','ci_low','ci_high')}})
    write_csv(out/'methods.csv',rows)
    conditional=[]
    for condition in sorted({p['condition'] for p in parents}):
        ids=[i for i,p in enumerate(parents) if p['condition']==condition]
        group=[parents[i] for i in ids]
        for name,v in values.items():
            conditional.append({'condition':condition,'method':name,
                'micro_mean':float(v[ids].mean()),
                **clustered_interval(v[ids],group,samples=samples),
                **{'gain_'+k:x for k,x in clustered_interval((v-values['continue'])[ids],group,samples=samples).items() if k in ('mean','ci_low','ci_high')}})
    write_csv(out/'per_condition.csv',conditional)
    write_csv(out/'per_parent.csv',[{**{k:p.get(k) for k in ('prefix_id','task_id','state_id','condition','cut','matched_parent_id')},
        **{name:float(v[i]) for name,v in values.items()},
        'optimistic_interior_minus_best_endpoint':float(max(y[i,1].mean(),y[i,2].mean())-max(y[i,0].mean(),y[i,3].mean()))}
        for i,p in enumerate(parents)])
    atomic_json(out/'selection_effect.json',{
        **clustered_interval(chosen-endpoint,parents,samples=samples),
        'micro_mean':float((chosen-endpoint).mean()),
        'estimand':'Choose amplitude versus choose endpoint on one repeat half; evaluate both on the other half',
        'not_an_oracle_bound':True,
        'new_suffix_records':sum('reused_from' not in r for r in costs),
        'reused_records':sum('reused_from' in r for r in costs),
        'original_gripper_retained':True})
    return out
