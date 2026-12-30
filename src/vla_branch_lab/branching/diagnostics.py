"""Separate state risk, reproducible action effects and candidate identity."""
from pathlib import Path
import numpy as np
from ..io import atomic_json, write_csv
from .analysis import dataset, clustered_interval, crossfit_candidate_value
from .choices import run_representatives, unique_weights, verify_alias_rewards


def correlation(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if len(a) != len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid paired correlation data')
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def diagnostics(root, output=None, weights=None, samples=2000):
    root = Path(root).resolve(); out = Path(output).resolve() if output else root/'diagnostics_v4'
    prefixes, names, r, costs = dataset(root)
    m = run_representatives(root, prefixes, names); w = unique_weights(m)
    verify_alias_rewards(r, m)
    base = names.index('continue') if 'continue' in names else 0
    y = r.mean(2); delta = y-y[:, base:base+1]
    per = []; groups = {'all': np.arange(len(prefixes))}
    for label in sorted({p.get('trigger_label', 'unspecified') for p in prefixes}):
        groups['trigger:'+label] = np.asarray([i for i,p in enumerate(prefixes) if p.get('trigger_label','unspecified') == label])
    estimates = []
    for label, ids in groups.items():
        subset = [prefixes[i] for i in ids]
        if r.shape[2] >= 2:
            split = crossfit_candidate_value(r[ids])
            for name, vals in [('same_sample_max_gain', y[ids].max(1)-y[ids, base]),
                               ('split_repeat_selection_gain', split-y[ids, base])]:
                estimates.append({'slice': label, 'metric': name, **clustered_interval(vals, subset, samples=samples)})
        for c, name in enumerate(names):
            effect = delta[ids, c]
            if r.shape[2] >= 2:
                half0 = (r[ids,c,::2]-r[ids,base,::2]).mean(1)
                half1 = (r[ids,c,1::2]-r[ids,base,1::2]).mean(1)
                stability = correlation(half0, half1)
            else:
                stability = None
            estimates.append({'slice': label, 'metric': name+'-continue',
                              'repeat_half_correlation': stability,
                              **clustered_interval(effect, subset, samples=samples)})
    for i,p in enumerate(prefixes):
        for c,name in enumerate(names):
            per.append({**p, 'candidate_name': name, 'canonical_candidate': names[int(m[i,c])],
                        'success_mean': float(y[i,c]), 'paired_difference': float(delta[i,c]),
                        'paired_difference_variance': float(np.var(r[i,c]-r[i,base],ddof=1)) if r.shape[2]>1 else None})
    write_csv(out/'per_prefix_candidate.csv', per); write_csv(out/'effects.csv', estimates)
    result = {'zero_advantage_paired_mse': float((delta**2*w).sum(1).mean()),
              'always_continue_success': clustered_interval(y[:,base],prefixes,samples=samples),
              'undefined_correlation_is_not_zero': True,
              'prefixes': len(prefixes), 'physical_outcomes': len(costs),
              'repeats': r.shape[2], 'unique_candidates_mean': float((w>0).sum(1).mean()),
              'same_sample_max_is_not_a_confirmed_achievable_gain': True,
              'split_repeat_selection_is_not_an_upper_bound': True,
              'scope': 'Descriptive diagnosis; tasks fixed, initial states resampled. Prefixes from the same state are related.'}
    if weights:
        from .learning import predict, load_model, features_for_run
        choices, scores, meta = predict(weights, root, require_holdout=True)
        if meta.get('objective') == 'paired_mse':
            predicted_delta = scores
            risk_correlation = None
        else:
            p = 1/(1+np.exp(-np.clip(scores,-80,80)))
            predicted_delta = p-p[:,base:base+1]
            risk_correlation = correlation((p*w).sum(1), (y*w).sum(1))
        unique = w>0; unique[:,base] = False
        result.update({'objective': meta.get('objective','absolute_bce'), 'risk_correlation': risk_correlation,
                       'within_prefix_difference_correlation': correlation(predicted_delta[unique], delta[unique]),
                       'unique_paired_difference_mse': float(((predicted_delta-delta)**2*w).sum(1).mean()),
                       'selected_gain': clustered_interval(y[np.arange(len(y)),choices]-y[:,base],prefixes,samples=samples)})
    atomic_json(out/'diagnosis.json', result)
    if {'fixed','first_contact'}.issubset({p.get('trigger_label') for p in prefixes}):
        matched_event_comparison(prefixes,names,r,out,samples)
    if {'phase_before','first_contact'}.issubset({p.get('trigger_label') for p in prefixes}):
        matched_event_comparison(prefixes,names,r,out/'phase',samples,control_label='phase_before')
    return result


def matched_event_comparison(prefixes,names,rewards,output,samples=2000,control_label='fixed'):
    """Compare trigger rules only on shared parents; retain unmatched eligibility counts."""
    from collections import defaultdict
    groups=defaultdict(dict)
    for i,p in enumerate(prefixes):
        label=p.get('trigger_label')
        if label not in {control_label,'first_contact'}:continue
        key=(p.get('source_run'),p.get('source_episode'),p['checkpoint'],p['condition'],
             p['task_id'],p['state_id'],p.get('repeat_id'),p.get('wait',0))
        if label in groups[key]:raise ValueError('Multiple cuts of one rule for a parent: define one fixed cut for paired event analysis')
        groups[key][label]=i
    paired=[g for g in groups.values() if set(g)=={control_label,'first_contact'}]
    if not paired:
        atomic_json(Path(output)/'matched_events.json',{'matched_parents':0,'all_parents':len(groups)})
        return
    fixed=np.asarray([g[control_label] for g in paired]);contact=np.asarray([g['first_contact'] for g in paired])
    identity=[prefixes[i] for i in fixed];base=names.index('continue')
    rows=[];summaries=[]
    for c,name in enumerate(names):
        a=rewards[fixed,c]-rewards[fixed,base];b=rewards[contact,c]-rewards[contact,base]
        for k,p in enumerate(identity):
            rows.append({'source_episode':p.get('source_episode'),'task_id':p['task_id'],
                'state_id':p['state_id'],'condition':p['condition'],'candidate':name,
                'control_rule': control_label, 'control_contact_observed':prefixes[fixed[k]].get('contact_observed_by_cut'),
                'control_chunk_phase':prefixes[fixed[k]]['cut']%8,'contact_chunk_phase':prefixes[contact[k]]['cut']%8,
                'fixed_cut':prefixes[fixed[k]]['cut'],'contact_cut':prefixes[contact[k]]['cut'],
                'fixed_effect':float(a[k].mean()),'contact_effect':float(b[k].mean())})
        for label,values in [(control_label,a),('first_contact',b)]:
            corr=correlation(values[:,::2].mean(1),values[:,1::2].mean(1)) if values.shape[1]>=2 else None
            summaries.append({'rule':label,'candidate':name,'repeat_half_correlation':corr,
                              **clustered_interval(values.mean(1),identity,samples=samples)})
        summaries.append({'rule':'first_contact-minus-'+control_label,'candidate':name,
                          **clustered_interval((b-a).mean(1),identity,samples=samples)})
    write_csv(Path(output)/'matched_event_parents.csv',rows)
    write_csv(Path(output)/'matched_event_effects.csv',summaries)
    atomic_json(Path(output)/'matched_events.json',{'all_parents':len(groups),'matched_parents':len(paired),
       'unmatched_parents':len(groups)-len(paired),
       'coincident_cut_parents':sum(prefixes[i]['cut']==prefixes[j]['cut'] for i,j in zip(fixed,contact)),
       'interpretation':'Conditional on both boundaries being eligible. Coincident cuts are not independent evidence; unobserved contacts are not replaced.'})
