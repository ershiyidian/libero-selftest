from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from .study_config import build_grid


def completion(row, deadline):
    first=row['first_success_step']
    return bool(first is not None and first<=deadline)


def restricted_time(row,deadline):
    first=row['first_success_step']
    return min(first,deadline) if first is not None else deadline


def paired_interval(values, draws=10000, seed=20260925, level=.95):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Paired values must be a nonempty finite vector")
    if draws<1 or not 0<level<1:
        raise ValueError("Invalid interval settings")
    rng=np.random.default_rng(seed)
    samples=values[rng.integers(0,len(values),size=(draws,len(values)))].mean(axis=1)
    low,high=np.quantile(samples,[(1-level)/2,1-(1-level)/2])
    return {'mean':float(values.mean()),'low':float(low),'high':float(high),
            'clusters':len(values),'confidence':level}


def motion_summary(positions, contact, control_hz=20):
    positions=np.asarray(positions,dtype=float)
    if positions.ndim!=2 or positions.shape[1]!=3 or not np.isfinite(positions).all():
        raise ValueError('Expected finite measured end-effector positions')
    increments=np.diff(positions,axis=0)
    velocity=increments*control_hz
    speed=np.linalg.norm(velocity,axis=1)
    moving=(speed[:-1]>.02)&(speed[1:]>.02)
    reverse=(np.sum(velocity[:-1]*velocity[1:],axis=1)<0)&moving
    acceleration=np.diff(velocity,axis=0)*control_hz
    events=np.flatnonzero(np.asarray(contact,dtype=bool))
    return {'observed_steps':len(increments),
            'path_length_m':float(np.linalg.norm(increments,axis=1).sum()),
            'mean_speed_m_s':float(speed.mean()) if len(speed) else None,
            'mean_acceleration_m_s2':float(np.linalg.norm(acceleration,axis=1).mean()) if len(acceleration) else None,
            'direction_reversals':int(reverse.sum()),
            'moving_velocity_pairs':int(moving.sum()),
            'first_gripper_contact_boundary':int(events[0]) if len(events) else None}


def read_stage(cfg,stage):
    root=Path(cfg['output_root'])/stage
    rows=[json.loads(p.read_text()) for p in sorted((root/'raw').glob('*.json'))]
    if len({r['case_id'] for r in rows})!=len(rows):
        raise ValueError("Duplicate raw identity")
    for row in rows:
        if row['specification']['study'] != cfg or row['stage'] != stage:
            raise ValueError("Result belongs to a different study definition")
    return rows


def selection(cfg):
    from ..io import atomic_json
    rows=read_stage(cfg,'P1')
    expected={j['case_id'] for j in build_grid(cfg,'P1')}
    actual={r['case_id'] for r in rows}
    if expected!=actual:
        raise ValueError(f"P1 not complete: missing={len(expected-actual)}, extra={len(actual-expected)}")
    table=[]
    groups=defaultdict(list)
    for row in rows:
        if row['task_role']=='primary' and row['interface']=='relative' and row['prediction_start']==0:
            groups[(row['suite'],row['task_id'],row['policy_name'],row['arm_gain'],row['delay_steps'])].append(row)
    units=sorted({k[:3] for k in groups})
    required_units={(t['suite'],t['task_id'],p) for t in cfg['tasks']
                    if t['role']=='primary' for p in ('ript','sft')}
    if set(units)!=required_units:
        raise ValueError("Every primary task and model must have actual screen results")
    deadline=cfg['horizon']
    for gain in [1.,.8,.6,.4]:
        native=[]; change=[]; stress=[]; times=[]
        for unit in units:
            here=groups[(*unit,gain,0)]
            base=groups[(*unit,1.,0)]
            native.append(np.mean([completion(r,deadline) for r in here]))
            change.append(native[-1]-np.mean([completion(r,deadline) for r in base]))
            for delay in [2,4]:
                values=groups[(*unit,gain,delay)]
                stress.append(np.mean([completion(r,deadline) for r in values]))
                times.append(np.mean([restricted_time(r,deadline) for r in values]))
        table.append({'alpha':gain,'native_macro':float(np.mean(native)),
                      'native_change':float(np.mean(change)),
                      'stress_macro':float(np.mean(stress)),
                      'restricted_steps':float(np.mean(times)),
                      'eligible':bool(np.mean(change)>=-.05-1e-12)})
    eligible=[r for r in table if r['eligible']]
    best=sorted(eligible,key=lambda r:(-r['stress_macro'],r['restricted_steps'],-r['alpha']))[0]
    result={'study_name':cfg['name'],'alpha':best['alpha'],'grid':table,
            'rule':'shared alpha; d0 macro drop<=5pp; maximize d2/d4 macro; time then larger alpha',
            'source_stage':'P1','source_cases':len(rows),'deadline':deadline,'study_definition':cfg}
    path=Path(cfg['output_root'])/'selection.json'
    if path.exists() and json.loads(path.read_text())!=result:
        raise ValueError("Selection is already recorded and differs; do not retune using confirmation")
    atomic_json(path,result)
    return result


def report(cfg,stages,draws=10000):
    from ..io import atomic_json
    rows=[r for stage in stages for r in read_stage(cfg,stage)]
    if len({r['case_id'] for r in rows})!=len(rows):
        raise ValueError("A case was included twice")
    root=Path(cfg['output_root'])/'reports'/('_'.join(stages))
    root.mkdir(parents=True,exist_ok=True)
    coverage=[]
    selection_path=Path(cfg['output_root'])/'selection.json'
    chosen=json.loads(selection_path.read_text()) if selection_path.exists() else None
    for stage in stages:
        expected={j['case_id'] for j in build_grid(cfg,stage,chosen)}
        actual={r['case_id'] for r in rows if r['stage']==stage}
        coverage.append({'stage':stage,'expected':len(expected),'actual':len(actual),
                         'missing':sorted(expected-actual),'extra':sorted(actual-expected)})
    atomic_json(root/'coverage.json',coverage)
    initial_coverage=[]
    from .study_config import manifest_path
    for task in cfg['tasks']:
        path=manifest_path(cfg,task)
        if cfg['family']=='quest' and path.exists():
            manifest=json.loads(path.read_text())
            for part in ('screen','confirm'):
                attempts=[r for r in manifest['attempts'] if r['split']==part]
                initial_coverage.append({'suite':task['suite'],'task_id':task['task_id'],
                    'split':part,'attempted':len(attempts),
                    'ready':sum(r['status']=='ready' for r in attempts),
                    'excluded':[r for r in attempts if r['status']!='ready']})
    atomic_json(root/'initial_state_coverage.json',initial_coverage)
    deadlines=sorted(set([128,220,256,280,300,400,512,520,600,cfg['horizon']]))
    deadlines=[d for d in deadlines if d<=cfg['horizon']]
    fields=['family','study_name','suite','task_id','split','state_origin',
            'protocol','interface','arm_gain','delay_steps','prediction_start','lead_steps','policy_name']
    cells=defaultdict(list)
    for row in rows:
        cells[tuple(row[k] for k in fields)].append(row)
    counts=[]
    for key,values in sorted(cells.items()):
        for deadline in deadlines:
            counts.append({**dict(zip(fields,key)),'deadline':deadline,'attempts':len(values),
                           'successes':sum(completion(r,deadline) for r in values),
                           'success_rate':float(np.mean([completion(r,deadline) for r in values])),
                           'restricted_steps':float(np.mean([restricted_time(r,deadline) for r in values]))})
    pd.DataFrame(counts).to_csv(root/'conditions.csv',index=False)
    # Keep all sources, repeats, and policies sharing an initial state inside one paired unit.
    base_fields=['family','study_name','suite','task_id','split','state_origin','protocol']
    bycondition=defaultdict(list)
    for row in rows:
        key=tuple(row[k] for k in base_fields)+(row['interface'],row['arm_gain'],
            row['delay_steps'],row['prediction_start'],row['lead_steps'])
        bycondition[key].append(row)
    contrasts=[]; missing=[]
    for condition,values in sorted(bycondition.items()):
        family,name,suite,task,split,origin,protocol,interface,gain,delay,index,lead=condition
        if protocol=='async_wallclock' or delay==0:
            continue
        baseline=tuple(condition[:7])+(interface,gain,0,0,lead)
        base=bycondition.get(baseline,[])
        lookup={(r['initial_state_id'],r['repeat'],r['policy_name']):r for r in values}
        base_lookup={(r['initial_state_id'],r['repeat'],r['policy_name']):r for r in base}
        common=sorted({(r['initial_state_id'],r['repeat']) for r in values})
        complete=[u for u in common if all((*u,p) in lookup and (*u,p) in base_lookup
                                          for p in ('ript','sft'))]
        if len(complete)!=len(common):
            missing.append({'condition':condition,'incomplete_units':len(common)-len(complete)})
        if not complete:
            continue
        for deadline in deadlines:
            unitvalues=defaultdict(list)
            for unit in complete:
                dropR=int(completion(base_lookup[(*unit,'ript')],deadline))-int(completion(lookup[(*unit,'ript')],deadline))
                dropS=int(completion(base_lookup[(*unit,'sft')],deadline))-int(completion(lookup[(*unit,'sft')],deadline))
                unitvalues[unit[0]].append(dropR-dropS)
            v=[np.mean(v) for v in unitvalues.values()]
            ci=paired_interval(v,draws,cfg['seed'])
            eq=paired_interval(v,draws,cfg['seed'],.90)
            contrasts.append({'family':family,'study_name':name,'suite':suite,'task_id':task,
                'split':split,'state_origin':origin,'protocol':protocol,'interface':interface,
                'arm_gain':gain,'delay_steps':delay,'prediction_start':index,'lead_steps':lead,
                'deadline':deadline,'P_pp':100*ci['mean'],'low95_pp':100*ci['low'],
                'high95_pp':100*ci['high'],'low90_pp':100*eq['low'],'high90_pp':100*eq['high'],
                'P_within_10pp':eq['low']>-.10 and eq['high']<.10,
                'initial_state_clusters':len(v)})
    pd.DataFrame(contrasts).to_csv(root/'paired_penalty.csv',index=False)
    improvements=[]
    for condition,values in sorted(bycondition.items()):
        family,name,suite,task,split,origin,protocol,interface,gain,delay,index,lead=condition
        reference=tuple(condition[:7])+('relative',1.,delay,0,lead)
        base=bycondition.get(reference,[])
        baseline={(r['initial_state_id'],r['repeat'],r['policy_name']):r for r in base}
        for policy in ('ript','sft'):
            candidates=[r for r in values if r['policy_name']==policy]
            paired=[r for r in values if r['policy_name']==policy and
                    (r['initial_state_id'],r['repeat'],policy) in baseline]
            if len(paired)!=len(candidates):
                missing.append({'kind':'improvement','condition':condition,'policy':policy,
                                'incomplete_units':len(candidates)-len(paired)})
            if not paired:
                continue
            for deadline in deadlines:
                bystate=defaultdict(list)
                for row in paired:
                    other=baseline[(row['initial_state_id'],row['repeat'],policy)]
                    bystate[row['initial_state_id']].append(
                        int(completion(row,deadline))-int(completion(other,deadline)))
                ci=paired_interval([np.mean(x) for x in bystate.values()],draws,cfg['seed'])
                improvements.append({'suite':suite,'task_id':task,'split':split,
                    'policy_name':policy,'protocol':protocol,'interface':interface,
                    'arm_gain':gain,'delay_steps':delay,'prediction_start':index,
                    'lead_steps':lead,'deadline':deadline,'gain_pp':100*ci['mean'],
                    'low95_pp':100*ci['low'],'high95_pp':100*ci['high'],
                    'initial_state_clusters':len(bystate)})
    pd.DataFrame(improvements).to_csv(root/'paired_improvements.csv',index=False)
    atomic_json(root/'missing_contrasts.json',missing)
    costs=[{k:r.get(k) for k in ('case_id','stage','suite','task_id','protocol','total_steps',
            'policy_calls','policy_seconds','environment_seconds','reset_seconds','episode_wall_seconds',
            'underrun_steps','late_control_cycles')} for r in rows]
    pd.DataFrame(costs).to_csv(root/'costs.csv',index=False)
    motion=[]
    for row in rows:
        path=Path(cfg['output_root'])/row['stage']/'trajectories'/(row['case_id']+'.npz')
        with np.load(path,allow_pickle=False) as trajectory:
            positions=trajectory['eef_history']
            contact=trajectory['target_contact_history']
            for window,stop in [('complete',len(positions)),('first64',min(65,len(positions)))]:
                motion.append({**{k:row[k] for k in fields},'case_id':row['case_id'],
                    'initial_state_id':row['initial_state_id'],'window':window,
                    **motion_summary(positions[:stop],contact[:stop])})
    pd.DataFrame(motion).to_csv(root/'motion.csv',index=False)
    execution_summary={'records':len(rows),'steps':sum(r['total_steps'] for r in rows),
        'policy_calls':sum(r['policy_calls'] for r in rows),
        'policy_seconds':sum(r['policy_seconds'] for r in rows),
        'environment_seconds':sum(r['environment_seconds'] for r in rows),
        'episode_wall_seconds_sum':sum(r['episode_wall_seconds'] for r in rows),
        'late_control_cycles':sum(r.get('late_control_cycles',0) for r in rows),
        'late_episodes':sum(r.get('late_control_cycles',0)>0 for r in rows),
        'underrun_steps':sum(r.get('underrun_steps',0) for r in rows),
        'wall_sum_is_not_parallel_elapsed':True}
    runs=[]
    for path in sorted((Path(cfg['output_root'])/'execution').glob('*/completion.json')):
        execution=json.loads(path.read_text())
        if execution['operation'] in stages:
            runs.append({**execution,'directory':str(path.parent),
                         'elapsed_seconds':execution['end_time']-execution['start_time']})
    execution_summary['completed_worker_batches']=runs
    execution_summary['sequential_completed_batch_seconds']=sum(r['elapsed_seconds'] for r in runs)
    atomic_json(root/'execution_summary.json',execution_summary)
    header=fields+['deadline','successes','attempts','success_rate','restricted_steps']
    lines=['# Results','',f"Records: {len(rows)}. The table below is generated directly from raw records.",
           '','| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']
    for row in counts:
        if row['deadline'] in (220,300,512,520,600,cfg['horizon']):
            lines.append('| '+' | '.join(str(row[k]) for k in header)+' |')
    lines+=['','P denotes relative degradation. Values near zero can occur when both models fail; always interpret alongside per-cell success rates.',
            'When async runs lack a matched-lead sync reference, P is omitted for that condition. Missing records are not imputed as failures.']
    (root/'Summary.md').write_text('\n'.join(lines)+'\n')
    return {'records':len(rows),'conditions':len(cells),'coverage':coverage,'report_root':str(root)}
