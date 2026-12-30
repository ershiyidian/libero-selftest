from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..io import atomic_json
from .study_report import completion,paired_interval
from .mechanism_report import interval


def d0_summary(cfg,rows,destination):
    catalog=json.loads((Path(cfg['output_root'])/'checkpoint_catalog.json').read_text())
    roles={r['role']:r for r in catalog['checkpoints']}
    indexed={}
    for row in rows:
        key=(row['task_id'],row['initial_state_id'],row['policy_name'],row['condition_name'],row['delay_steps'])
        if key in indexed:raise ValueError('Duplicate D0 observation')
        indexed[key]=row
    summaries=[];native=[]
    for seed in cfg['d0_seeds']:
        role=f'd0_s{seed:03d}_u030'
        task_differences=[];public_differences=[];counts=[]
        for task in range(10):
            ids=sorted({k[1] for k in indexed if k[0]==task and k[2]==role and k[3:] == ('R0',0)
                        and k[1]<cfg['screen_count']+cfg['native_suite_states']})
            complete_ids=[i for i in ids if all((task,i,r,'R0',0) in indexed for r in (role,'sft','ript'))]
            if len(complete_ids)!=cfg['native_suite_states']:
                counts.append({'task':task,'paired_states':len(complete_ids),'complete':False});continue
            local=np.array([completion(indexed[task,i,role,'R0',0],600) for i in complete_ids],dtype=float)
            base=np.array([completion(indexed[task,i,'sft','R0',0],600) for i in complete_ids],dtype=float)
            public=np.array([completion(indexed[task,i,'ript','R0',0],600) for i in complete_ids],dtype=float)
            task_differences.extend((local-base).tolist());public_differences.extend((public-base).tolist())
            counts.append({'task':task,'paired_states':len(complete_ids),'complete':True,
                           'sft_success':int(base.sum()),'public_success':int(public.sum()),'d0_success':int(local.sum())})
        status='incomplete_native_panel'
        if all(c['complete'] for c in counts) and len(counts)==10:
            difference=float(np.mean(task_differences));reference=float(np.mean(public_differences))
            margin=cfg['native_tolerance_pp']/100
            status=('native_gain_not_established_for_public_endpoint' if reference<=0 or interval(public_differences)[0]<=0 else
                    'native_gain_contrast_below_reference_tolerance' if difference<reference-margin else
                    'native_point_gain_within_declared_reference_tolerance')
        native.append({'seed':seed,'tasks':counts,'interpretation':status,
            'public_gain_ci95':interval(public_differences) if public_differences else None,
            'd0_gain_ci95':interval(task_differences) if task_differences else None,
            'not_a_license_to_discard_latency_results':True,'no_restart_until_preferred_score':True})
        for update in cfg['d0_updates']:
            current='sft' if update==0 else f'd0_s{seed:03d}_u{update:03d}'
            for task in (0,2):
                for d in (2,4):
                    keys=[(current,'R0',0),(current,'R0',d),('sft','R0',0),('sft','R0',d)]
                    ids=sorted(set.intersection(*({k[1] for k in indexed if k[0]==task and k[2:]==key} for key in keys)))
                    if not ids:continue
                    values=[sum(s*int(completion(indexed[(task,i)+key],600)) for s,key in zip((1,-1,-1,1),keys)) for i in ids]
                    summaries.append({'seed':seed,'update':update,'task':task,'delay':d,'paired_states':len(ids),
                        'P':float(np.mean(values)),'descriptive_interval':paired_interval(values),
                        'initial_SFT_shared_across_seeds':True})
    atomic_json(destination/'d0_native_calibration.json',native)
    atomic_json(destination/'d0_checkpoint_effects.json',summaries)
    return {'native_calibration':native,'effect_rows':len(summaries)}


def trend(cfg,rows,destination):
    import statsmodels.api as sm
    from statsmodels.genmod.cov_struct import Independence
    results=[]
    for seed in cfg['d0_seeds']:
        roles={'sft':0,**{f'd0_s{seed:03d}_u{u:03d}':u for u in cfg['d0_updates'] if u}}
        chosen=[r for r in rows if r['policy_name'] in roles and r['task_id'] in (0,2)
                and r['condition_name']=='R0' and r['initial_state_id']<cfg['screen_count']+cfg['d0_small_states']]
        data=pd.DataFrame([dict(success=int(r['success']),task=r['task_id'],delay=r['delay_steps'],
            update=roles[r['policy_name']]/30,cluster=f"{r['task_id']}:{r['initial_state_id']}") for r in chosen])
        expected=2*cfg['d0_small_states']*len(cfg['d0_updates'])*3
        if len(data)!=expected or data['success'].nunique()<2:
            results.append({'seed':seed,'estimable':False,'reason':'Incomplete panel or constant outcomes','rows':len(data)});continue
        model=sm.GEE.from_formula('success ~ C(task) + update * C(delay)',groups='cluster',
            data=data,family=sm.families.Binomial(),cov_struct=Independence())
        fit=model.fit()
        finite=bool(np.isfinite(fit.params).all() and np.isfinite(fit.bse).all())
        results.append({'seed':seed,'estimable':finite and bool(fit.converged),'converged':bool(fit.converged),
            'parameters':fit.params.to_dict() if finite else None,
            'standard_errors':fit.bse.to_dict() if finite else None,
            'rows':len(data),'clusters':int(data['cluster'].nunique()),
            'scope':'Supplementary within-seed linear-logit trend on common initial states; not a replacement for raw curves'})
    atomic_json(destination/'d0_trend.json',results)
    return results
