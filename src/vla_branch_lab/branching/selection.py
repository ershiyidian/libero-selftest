"""A small explicit utility rule: predicted benefit minus component-edit cost.

This is a tunable decision rule, not a confidence interval or safety guarantee.
"""
from pathlib import Path
import numpy as np
from ..io import atomic_json,write_csv
from .analysis import clustered_interval
from .choices import representatives


def edit_cost(plans,base):
    p=np.asarray(plans,float)
    if p.ndim==3:p=p[None]
    if p.ndim!=4 or p.shape[-2:]!=(8,7) or not np.isfinite(p).all():raise ValueError('Expected finite candidate 8 x 7 commands')
    different=p!=p[:,base:base+1]
    return .5*different[...,:6].any(axis=(-2,-1))+.5*different[...,6].any(axis=-1)


def choose_edit(scores,plans,names,objective,minimum_advantage=0.,edit_penalty=0.,semantics='raw'):
    from .learning import choose_scores
    if not np.isfinite([minimum_advantage,edit_penalty]).all() or min(minimum_advantage,edit_penalty)<0 or max(minimum_advantage,edit_penalty)>1:
        raise ValueError('Utility parameters must be finite values in [0,1]')
    if 'continue' not in names:raise ValueError('Edit utility requires a continue reference')
    from ..envs.commands import effective_commands
    a=np.asarray(scores,float);p=effective_commands(plans,semantics)
    if a.ndim==1:a=a[None]
    if p.ndim==3:p=p[None]
    if a.shape!=p.shape[:2]:raise ValueError('Plan and score candidate axes differ')
    base=names.index('continue');mapping=np.stack([representatives(x) for x in p]);cost=edit_cost(p,base)
    if minimum_advantage==0 and edit_penalty==0:
        return choose_scores(a,names,mapping),cost
    if objective=='absolute_bce':
        prob=1/(1+np.exp(-np.clip(a,-80,80)));advantage=prob-prob[:,base:base+1]
    elif objective=='paired_mse':advantage=a-a[:,base:base+1]
    else:raise ValueError('Unknown objective for edit utility')
    utility=advantage-edit_penalty*cost
    selected=choose_scores(utility,names,mapping)
    for i,c in enumerate(selected):
        if utility[i,c]<=minimum_advantage:selected[i]=mapping[i,base]
    return selected,cost


def policy_report(root,weights,output=None,minimum_advantage=0.,edit_penalty=0.,validation=False,samples=10000):
    from .learning import features_for_run,load_model,decision_scores,state_keys
    from .assets import prepared_assets
    root=Path(root).resolve();out=Path(output).resolve() if output else root/'selection_policy'
    p,names,x,y=features_for_run(root,'current')
    model,mean,scale,meta=load_model(weights)
    if meta['view']!='current':p,names,x,y=features_for_run(root,meta['view'])
    if meta['source_assets']!=prepared_assets(root) or names!=meta['candidates']:raise ValueError('Score policy feature contract differs')
    keys=state_keys(p);training={tuple(k) for k in meta['train_states']};val={tuple(k) for k in meta['validation_states']}
    if validation:
        if keys!=val or {a['split'] for a in p}!={'validation'}:raise ValueError('Validation mode requires exactly the saved validation state panel')
    elif keys & (training|val):raise ValueError('Evaluation overlaps fitting/validation states')
    scores=decision_scores(model,x,mean,scale,meta)
    plans=[]
    for a in p:
        with np.load(root/'prefixes'/(a['prefix_id']+'.npz'),allow_pickle=False) as d:plans.append(d['plans'])
    selected,cost=choose_edit(scores,np.stack(plans),names,meta.get('objective','absolute_bce'),minimum_advantage,edit_penalty,meta.get('candidate_semantics') or 'raw')
    base=names.index('continue');values=y[np.arange(len(y)),selected].mean(1);delta=values-y[:,base].mean(1)
    result={'success':clustered_interval(values,p,samples=samples),'gain':clustered_interval(delta,p,samples=samples),
            'minimum_advantage':minimum_advantage,'edit_penalty':edit_penalty,'validation_only':validation,
            'changed_plan_fraction':float((cost[np.arange(len(p)),selected]>0).mean()),
            'rule':'estimated probability gain minus normalized count of changed arm/gripper blocks; not a safety bound'}
    rows=[{**a,'chosen':names[int(c)],'normalized_component_edit_cost':float(cost[i,c]),
           'success_mean':float(values[i]),'gain':float(delta[i])} for i,(a,c) in enumerate(zip(p,selected))]
    write_csv(out/'choices.csv',rows);atomic_json(out/'policy.json',result)
    return out
