from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from ..io import atomic_json
from .mechanism_config import build_mechanism, unique_jobs
from .mechanism_prepare import write_csv, native_deadline


COMPARISONS = [('C1','R0'),('C2','R0'),('C3','C1'),('C3','C2'),('C4','C2'),
               ('C5','C2'),('C5','C3'),('C5','C1'),('C6','C8'),('C6','C9'),
               ('C7','C2'),('C1','C8'),('C5','C10'),('C10','C3'),('C10','C2')]


def interval(values, confidence=.95):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return None
    if not np.isin(values,[-1.,0.,1.]).all():
        raise ValueError('Paired success intervals require differences in {-1,0,1}')
    # Bonferroni joint bound for two mutually exclusive win/loss probabilities to avoid zero-width intervals on identical outcomes.
    level=1-(1-confidence)/2
    wins=binomtest(int((values==1).sum()),len(values)).proportion_ci(level,method='exact')
    losses=binomtest(int((values==-1).sum()),len(values)).proportion_ci(level,method='exact')
    return [max(-1.,float(wins.low-losses.high)), min(1.,float(wins.high-losses.low))]


def report(cfg, stages):
    root=Path(cfg['output_root'])
    jobs=unique_jobs(cfg,stages)
    expected={j['case_id']:j for j in jobs}
    rows=[]
    missing=[]
    for cid,job in expected.items():
        path=root/'runs/raw'/(cid+'.json')
        if not path.exists():
            missing.append(cid)
            continue
        row=json.loads(path.read_text())
        if not (root/'runs/trajectories'/(cid+'.npz')).exists():
            raise FileNotFoundError(cid)
        saved=row['specification']
        if saved['study']!=cfg or saved['job']!=job:
            raise ValueError(f'Completed result has a different definition: {cid}')
        rows.append({**row,'condition':job['condition_name'],
                     'arm_index':job['arm_prediction_start'],
                     'gripper_index':job['gripper_prediction_start']})
    destination=root/'reports'/('_'.join(stages))
    destination.mkdir(parents=True,exist_ok=True)
    coverage=[{'stage':s,'expected':len(build_mechanism(cfg,s)),
               'completed':sum((root/'runs/raw'/(j['case_id']+'.json')).exists()
                               for j in build_mechanism(cfg,s))} for s in stages]
    atomic_json(destination/'coverage.json',{'logical_stages':coverage,'unique_expected':len(jobs),
                'unique_completed':len(rows),'missing':missing})
    group=defaultdict(list)
    keys=['suite','task_id','policy_name','condition','delay_steps','arm_index','gripper_index']
    for row in rows:
        group[tuple(row[k] for k in keys)].append(row)
    summaries=[]
    for key,rs in sorted(group.items()):
        horizon=rs[0]['horizon']
        for deadline in sorted({horizon,*[d for d in (128,220,256,300,512,520,600) if d<=horizon]}):
            successes=sum(r['first_success_step'] is not None and r['first_success_step']<=deadline for r in rs)
            restricted=[min(r['first_success_step'],deadline) if r['first_success_step'] is not None else deadline for r in rs]
            summaries.append(dict(zip(keys,key))|{'deadline':deadline,'attempts':len(rs),
                'successes':successes,'failures':len(rs)-successes,'success_rate':successes/len(rs),
                'restricted_mean_steps':float(np.mean(restricted)),
                'policy_seconds':sum(r['policy_seconds'] for r in rs),
                'environment_seconds':sum(r['environment_seconds'] for r in rs)})
    write_csv(destination/'conditions.csv',summaries)
    paired=[]
    groups=defaultdict(dict)
    for row in rows:
        k=(row['suite'],row['task_id'],row['policy_name'],row['delay_steps'])
        name=row['condition']+f"_a{row['arm_index']}_g{row['gripper_index']}"
        groups[k].setdefault(name,{})[row['initial_state_id']]=row
    for key,conditions in sorted(groups.items()):
        pairs=[(a+'_a0_g0',b+'_a0_g0') for a,b in COMPARISONS]
        for name in ('R0','C2'):
            pairs.extend((name+suffix,name+'_a0_g0') for suffix in ('_a4_g0','_a0_g4','_a4_g4'))
        for left,right in pairs:
            if left not in conditions or right not in conditions:
                continue
            aa,bb=conditions[left],conditions[right]
            common=sorted(set(aa)&set(bb))
            if not common:
                continue
            for deadline in sorted({cfg['horizon'],min(cfg['horizon'],cfg.get('native_deadline',native_deadline(key[0],cfg['horizon'])))}):
                a=np.array([aa[i]['first_success_step'] is not None and aa[i]['first_success_step']<=deadline for i in common],int)
                b=np.array([bb[i]['first_success_step'] is not None and bb[i]['first_success_step']<=deadline for i in common],int)
                diff=a-b
                wins=int((diff==1).sum()); losses=int((diff==-1).sum())
                p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
                ci=interval(diff,.95); equivalence=interval(diff,.9)
                paired.append(dict(zip(['suite','task_id','policy','delay'],key))|
                    {'left':left,'right':right,'deadline':deadline,'paired_initial_states':len(common),
                     'missing_left':len(set(bb)-set(aa)),'missing_right':len(set(aa)-set(bb)),
                     'difference':float(diff.mean()),'ci95_low':ci[0],'ci95_high':ci[1],
                     'ci90_low':equivalence[0],'ci90_high':equivalence[1],
                     'interval_method':'exact_binomial_marginal_bounds_bonferroni',
                     'within_8pp_by_interval':equivalence[0]>-.08 and equivalence[1]<.08,
                     'left_only':wins,'right_only':losses,'paired_exact_p':p})
    if paired:
        adjusted=multipletests([r['paired_exact_p'] for r in paired],method='holm')[1]
        for row,p in zip(paired,adjusted):
            row['holm_p_for_report_family']=float(p)
    write_csv(destination/'paired.csv',paired)
    worker=[]
    for path in sorted((root/'execution').glob('*/completion.json')):
        d=json.loads(path.read_text())
        worker.append({'operation':d['operation'],'jobs':d['jobs'],'workers':d['workers'],
                       'elapsed_seconds':d['end_time']-d['start_time']})
    write_csv(destination/'execution.csv',worker)
    from .mechanism_models import model_tables
    model_summary=model_tables(rows,destination,cfg['horizon'])
    result={'expected':len(jobs),'completed':len(rows),'missing':len(missing),
            'task_successes':sum(r['success'] for r in rows),'task_failures':sum(not r['success'] for r in rows),
            'deadline_curves':'conditions.csv','paired_comparisons':'paired.csv',
            'metadata':'Contact labels are privileged diagnostics; parameter interpolation is not a training path.',
            **model_summary}
    atomic_json(destination/'summary.json',result)
    (destination/'Summary.md').write_text('# Run Results\n\n'+
        f"Expected {result['expected']}, completed {result['completed']}, missing {result['missing']}.\n\n"+
        f"Task successes: {result['task_successes']}, incomplete: {result['task_failures']}.\n\n"+
        'Per-task, condition, and horizon results are in conditions.csv; paired comparisons are in paired.csv.\n'+
        'Parameter interpolation does not represent actual training trajectories; oracle contact schemes are not deployable controllers.\n')
    return result
