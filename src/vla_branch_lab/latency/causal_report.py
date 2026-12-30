from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest, norm
from statsmodels.stats.multitest import multipletests
from ..io import atomic_json
from .causal_plan import build_causal
from .mechanism_report import interval
from .mechanism_prepare import write_csv
from .study_report import completion, restricted_time, paired_interval


def paired_summary(left, right, deadline):
    shared=sorted(set(left)&set(right))
    if not shared:
        return None
    differences=np.array([int(completion(left[k],deadline))-int(completion(right[k],deadline)) for k in shared])
    both=[k for k in shared if completion(left[k],deadline) and completion(right[k],deadline)]
    times=[left[k]['first_success_step']-right[k]['first_success_step'] for k in both]
    discordant=int(np.count_nonzero(differences))
    return {'n':len(shared),'difference':float(differences.mean()),'ci95':interval(differences),
            'left_only':int((differences==1).sum()),'right_only':int((differences==-1).sum()),
            'p_exact':float(binomtest(int((differences==1).sum()),discordant).pvalue) if discordant else 1.,
            'rmst_difference':float(np.mean([restricted_time(left[k],deadline)-restricted_time(right[k],deadline) for k in shared])),
            'both_success_count':len(both),'both_success_mean_time_difference':float(np.mean(times)) if times else None,
            'conditional_time_not_population_effect':True}


def planning_power(values, effects=(.10,.15,.20), sizes=(32,64,96,192), alpha=.05):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Power planning requires at least two genuine paired outcomes')
    variance=float(values.var(ddof=1))
    result=[]
    for n in sizes:
        for effect in effects:
            shift=effect*np.sqrt(n/variance) if variance else None
            power=(float(norm.cdf(-norm.ppf(1-alpha/2)-shift)+
                         norm.sf(norm.ppf(1-alpha/2)-shift)) if shift is not None else None)
            result.append({'n':n,'effect':effect,'pilot_variance':variance,'normal_approximate_power':power,
                           'zero_pilot_variance_is_not_certainty':variance==0})
    return result


def report(cfg, stages):
    jobs={j['case_id']:j for stage in stages for j in build_causal(cfg,stage)}
    root=Path(cfg['output_root']);rows=[];missing=[]
    for cid,job in jobs.items():
        p=root/'runs/raw'/f'{cid}.json'
        if not p.is_file():
            missing.append(cid);continue
        row=json.loads(p.read_text())
        recorded={k:v for k,v in job.items() if k!='phase'}
        if row['specification']['job']!=recorded:
            raise ValueError(f'Experiment definition differs: {cid}')
        if not (root/'runs/trajectories'/f'{cid}.npz').is_file():
            raise FileNotFoundError(cid)
        rows.append(row)
    dest=root/'reports'/('_'.join(stages));dest.mkdir(parents=True,exist_ok=True)
    coverage={'expected':len(jobs),'completed':len(rows),'missing':missing,
              'complete':not missing,'task_successes':sum(r['success'] for r in rows)}
    atomic_json(dest/'coverage.json',coverage)
    groups=defaultdict(dict)
    for r in rows:
        key=(r['suite'],r['task_id'],r['policy_name'],r['condition_name'],r['delay_steps'])
        unit=(r['initial_state_id'],r['repeat'])
        if unit in groups[key]:
            raise ValueError('Duplicate independent unit in a condition')
        groups[key][unit]=r
    curves=[];pairs=[];interactions=[]
    for key,group in sorted(groups.items()):
        for deadline in (128,220,300,600):
            if deadline>cfg['horizon']:
                continue
            data=list(group.values())
            curves.append(dict(zip(('suite','task_id','policy','control','delay'),key),
                deadline=deadline,n=len(data),successes=sum(completion(r,deadline) for r in data),
                rmst_steps=float(np.mean([restricted_time(r,deadline) for r in data]))))
    blocks=sorted({(k[0],k[1],k[2]) for k in groups})
    for suite,task,policy in blocks:
        for d in (0,2,4):
            for left,right in (('C1','C8u'),('C1','R0'),('C2','R0'),('C8u','R0')):
                a=groups.get((suite,task,policy,left,d),{})
                b=groups.get((suite,task,policy,right,d),{})
                for deadline in (220,300,600):
                    result=paired_summary(a,b,deadline) if deadline<=cfg['horizon'] else None
                    if result:
                        pairs.append(dict(suite=suite,task_id=task,policy=policy,left=left,right=right,
                                          delay=d,deadline=deadline,**result))
        for deadline in (220,300,600):
            cells=[groups.get((suite,task,policy,c,d),{}) for c,d in
                   [('C1',4),('C8u',4),('C1',0),('C8u',0)]]
            common=sorted(set.intersection(*(set(c) for c in cells)))
            if common and deadline<=cfg['horizon']:
                values=np.array([sum(sign*int(completion(cell[k],deadline)) for sign,cell in
                                     zip((1,-1,-1,1),cells)) for k in common])
                interactions.append({'suite':suite,'task_id':task,'policy':policy,'deadline':deadline,
                    'contrast':'(C1-C8u)d4-(C1-C8u)d0','estimate':float(values.mean()),
                    'descriptive_paired_bootstrap':paired_interval(values),
                    'no_equivalence_claim_from_zero_bootstrap_width':True})
    if pairs:
        adjusted=multipletests([r['p_exact'] for r in pairs],method='holm')[1]
        for row,pvalue in zip(pairs,adjusted):
            row['holm_p_this_report_family']=float(pvalue)
    atomic_json(dest/'paired.json',pairs);atomic_json(dest/'interactions.json',interactions)
    model_interactions=[]
    for suite,task,policy in blocks:
        if policy=='sft':continue
        definitions=[(policy,'C1',4),(policy,'C8u',4),(policy,'C1',0),(policy,'C8u',0),
                     ('sft','C1',4),('sft','C8u',4),('sft','C1',0),('sft','C8u',0)]
        cells=[groups.get((suite,task,*definition),{}) for definition in definitions]
        common=sorted(set.intersection(*(set(c) for c in cells)))
        if not common:continue
        for deadline in (220,300,600):
            if deadline>cfg['horizon']:continue
            values=[sum(sign*int(completion(cell[k],deadline)) for sign,cell in
                        zip((1,-1,-1,1,-1,1,1,-1),cells)) for k in common]
            model_interactions.append({'suite':suite,'task_id':task,'policy':policy,'reference':'sft',
                'deadline':deadline,'contrast':'rotation_gain_x_delay_x_policy',
                'descriptive_paired_bootstrap':paired_interval(values),
                'not_inferred_from_one_significant_and_one_nonsignificant_test':True})
    atomic_json(dest/'model_rotation_interactions.json',model_interactions)
    ridge=[]
    for suite,task,policy in blocks:
        cells={(k,m):groups.get((suite,task,policy,f'X_k{k}_m{m}',4),{}) for k in (0,2,4) for m in (0,2,4)}
        common=sorted(set.intersection(*(set(c) for c in cells.values())))
        if not common:
            continue
        for deadline in (220,600):
            if deadline>cfg['horizon']:continue
            values=[]
            for unit in common:
                on=[completion(cells[k,m][unit],deadline) for k,m in cells if k+m==4]
                off=[completion(cells[k,m][unit],deadline) for k,m in cells if k+m!=4]
                values.append(float(np.mean(on)-np.mean(off)))
            ridge.append({'suite':suite,'task_id':task,'policy':policy,'deadline':deadline,
                          'contrast':'mean(k+m=4)-mean(k+m!=4)','result':paired_interval(values),
                          'scope':'approximate ridge test; no identity or unique mechanism is assumed'})
    atomic_json(dest/'ridge.json',ridge)
    if 'd0' in stages:
        from .d0_report import d0_summary,trend
        d0_summary(cfg,rows,dest)
        trend(cfg,rows,dest)
    write_csv(dest/'curves.csv',curves)
    # Each stage saves only observed cells; missing conditions remain in coverage and are not imputed as failures.
    text=['# Execution Results','',f"Expected {len(jobs)}; completed {len(rows)}; missing {len(missing)}.",'',
          '|Task|Model|Control|Delay Steps|Horizon|Success/Runs|RMST Steps|','|---|---|---|---:|---:|---:|---:|']
    text.extend(f"|{r['suite']} {r['task_id']}|{r['policy']}|{r['control']}|{r['delay']}|{r['deadline']}|{r['successes']}/{r['n']}|{r['rmst_steps']:.2f}|" for r in curves)
    text+=['','RMST is the mean time until completion truncated at the common horizon, equal to mean min(first_success, horizon).',
           'Completion-time differences conditioned on joint success are descriptive; weight interpolation and public checkpoint differences do not establish training causality.']
    (dest/'Summary.md').write_text('\n'.join(text)+'\n')
    return coverage
