"""Portable complete-task analysis from saved protocol and measured outcomes."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from ..io import read_json, write_csv, atomic_json
from ..config import experiment_from_dict
from ..plan import make_plan
from ..analysis.crossed import crossed_interval
from .analysis import clustered_interval


def deployment_report(root,output=None):
    root=Path(root).resolve();out=Path(output).resolve() if output else root/'analysis'
    settings=read_json(root/'deployment.json');cfg=experiment_from_dict(settings['experiment'])
    methods=settings['spec']['methods'];jobs=make_plan(cfg)
    records={m['name']:[] for m in methods}
    for i,job in enumerate(jobs):
        for m,method in enumerate(methods):
            index=i*len(methods)+m;row=read_json(root/'episodes'/f'episode_{index:07d}.json')
            if row['index']!=index or row['method']!=method['name']:raise ValueError('Deployment identity mismatch')
            if any(row.get(k)!=getattr(job,k) for k in ('task_id','state_id','repeat_id','environment_seed','policy_seed','condition','checkpoint')):
                raise ValueError('Deployment case differs from saved experiment')
            if type(row.get('success')) is not bool:raise ValueError('Unmeasured deployment outcome')
            records[method['name']].append(row)
    baseline_name=next((m['name'] for m in methods if m['mode']=='native'),methods[0]['name'])
    baseline=np.asarray([r['success'] for r in records[baseline_name]],float)
    identity=[{'task_id':j.task_id,'state_id':j.state_id} for j in jobs]
    slices={'all':np.arange(len(jobs))}
    slices.update({c.name:np.asarray([i for i,j in enumerate(jobs) if j.condition==c.name]) for c in cfg.conditions})
    all_rows=[]
    for condition,indices in slices.items():
        ids=[identity[i] for i in indices]
        for name,rows in records.items():
            selected=[rows[i] for i in indices];values=np.asarray([r['success'] for r in selected],float)
            delta=clustered_interval(values-baseline[indices],ids)
            item={'condition':condition,'method':name,**clustered_interval(values,ids),
                  **{'difference_'+k:delta[k] for k in ('mean','ci_low','ci_high')},'baseline_method':baseline_name,
                  'mean_full_policy_forward_calls':float(np.mean([r['candidate_proposal_calls']+r['native_chunk_calls'] for r in selected])),
                  'mean_context_forward_calls':(float(np.mean([r['selection_context_calls'] for r in selected]))
                      if all(r.get('selection_context_calls') is not None for r in selected) else None)}
            for key in ('wall_seconds','total_decision_seconds','candidate_generation_seconds',
                        'selection_context_seconds','scorer_seconds','native_policy_seconds','environment_seconds'):
                values_cost=[r.get(key) for r in selected]
                if any(v is not None and (not isinstance(v,(int,float)) or not np.isfinite(v) or v<0) for v in values_cost):
                    raise ValueError('Invalid measured deployment cost: '+key)
                item['mean_'+key]=float(np.mean(values_cost)) if all(v is not None for v in values_cost) else None
            all_rows.append(item)
    write_csv(out/'methods.csv',[r for r in all_rows if r['condition']=='all'])
    write_csv(out/'per_condition.csv',[r for r in all_rows if r['condition']!='all'])
    groups=defaultdict(dict)
    for name,rows in records.items():
        meta=rows[0].get('scorer')
        if meta is None:continue
        if any(r.get('scorer')!=meta for r in rows):raise ValueError('Scorer metadata changed within a deployed method')
        group=tuple(meta.get(k) for k in ('objective','view','architecture','hidden')) + (
            rows[0].get('minimum_advantage',0.), rows[0].get('edit_penalty',0.),
            rows[0].get('preserve_native_schedule',False), tuple(rows[0].get('candidate_names',[])),meta.get('feature_semantics','raw'),meta.get('candidate_semantics'))
        seed=meta['seed']
        if seed in groups[group]:raise ValueError('Duplicate training seed in one scorer cohort')
        groups[group][seed]=name
    combined=[];state_rows=[]
    for group,models in groups.items():
        if len(models)<2:continue
        for condition,indices in slices.items():
            matrices=[];tasks=sorted({jobs[i].task_id for i in indices})
            for task in tasks:
                states=sorted({jobs[i].state_id for i in indices if jobs[i].task_id==task});matrix=[]
                for seed,name in sorted(models.items()):
                    effect=np.asarray([r['success'] for r in records[name]],float)-baseline
                    means=[]
                    for state in states:
                        pos=[i for i in indices if jobs[i].task_id==task and jobs[i].state_id==state]
                        value=float(effect[pos].mean());means.append(value)
                        state_rows.append({'objective':group[0],'view':group[1],'architecture':group[2],'hidden':group[3],
                            'minimum_advantage':group[4],'edit_penalty':group[5],'preserve_native_schedule':group[6],
                            'feature_semantics':group[8],'candidate_semantics':group[9],'condition':condition,'training_seed':seed,'task_id':task,'state_id':state,'effect':value})
                    matrix.append(means)
                matrices.append(np.asarray(matrix))
            combined.append({'objective':group[0],'view':group[1],'architecture':group[2],'hidden':group[3],
                'minimum_advantage':group[4],'edit_penalty':group[5],'preserve_native_schedule':group[6],
                'feature_semantics':group[8],'candidate_semantics':group[9],'condition':condition,**crossed_interval(matrices), 'baseline_method':baseline_name})
    write_csv(out/'objective_seed_summary.csv',combined)
    write_csv(out/'objective_seed_state_effects.csv',state_rows)
    atomic_json(out/'analysis_protocol.json',{'read_from_saved_snapshot':True,'baseline':baseline_name,
          'episodes_per_method':len(jobs),'methods':len(methods),'run_records':len(jobs)*len(methods),
          'context_and_full_forward_are_distinct_cost_units':True,
          'old_missing_costs_remain_null':True,'seed_summary_available':bool(combined)})
    return out
