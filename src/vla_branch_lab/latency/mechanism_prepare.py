from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from ..io import atomic_json
from .study_config import task_key
from .study_runtime import model_spec


def native_deadline(suite, horizon):
    return min(horizon, {'libero_spatial':220, 'libero_goal':300, 'libero_10':520}[suite])


def write_csv(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calibrate(cfg, root='outputs/latency_next/quest/P4'):
    root=Path(root)
    rows=[]
    all_records=[]
    for path in sorted((root/'raw').glob('*.json')):
        row=json.loads(path.read_text())
        all_records.append(row)
        if row['interface']!='issued_goal' or row['arm_gain']!=1 or row['delay_steps'] not in (2,4):
            continue
        delay=row['delay_steps']
        with np.load(root/'trajectories'/(path.stem+'.npz'),allow_pickle=False) as z:
            reference=z['controller_reference_pos_history'][:-1]
            requested=z['issued_goal_history'][:,:3]
            q=requested-reference
            delayed=np.zeros_like(q)
            delayed[delay:]=q[:-delay]
            error=z['applied_goal_history'][:,:3]-reference
            contact=z['target_contact_history'][:-1].astype(bool)
            index=np.arange(len(q))
            found=np.flatnonzero(contact)
            first=int(found[0]) if len(found) else len(q)
            valid=(index>=delay+4)&(np.linalg.norm(delayed,axis=1)>1e-4)&np.isfinite(error).all(axis=1)
            for phase,mask in [('free',index<first),('contact',contact)]:
                selected=valid&mask
                values={'suite':row['suite'],'task_id':row['task_id'],
                    'policy':row['policy_name'],'state':row['initial_state_id'],
                    'delay':delay,'phase':phase,'source':str(path),'samples':int(selected.sum())}
                if selected.sum()<5:
                    rows.append({**values,'status':'insufficient_phase'})
                    continue
                a,b=delayed[selected],error[selected]
                norm=np.linalg.norm(a,axis=1)
                ratio=np.linalg.norm(b,axis=1)/norm
                projection=np.einsum('ij,ij->i',a,b)/(norm**2)
                rows.append({**values,'status':'measured',
                    'ratio_median':float(np.median(ratio)),
                    'projection_median':float(np.median(projection)),
                    'saturation_fraction':float(np.mean(np.abs(z['applied_actions'][selected,:6])>=.999))})
    if not rows:
        raise FileNotFoundError(f'No suitable raw trajectories in {root}')
    grouped=defaultdict(list)
    for r in rows:
        if r['status']=='measured' and r['delay']==4:
            grouped[(r['suite'],r['task_id'],r['policy'],r['phase'])].append(r['ratio_median'])
    parameters={}
    for suite,task in sorted({(r['suite'],r['task_id']) for r in rows}):
        phases={}
        for phase in ('free','contact'):
            model_values=[]
            for model in ('ript','sft'):
                values=grouped[(suite,task,model,phase)]
                if not values:
                    raise ValueError(f'No calibration observations for {(suite,task,model,phase)}')
                model_values.append(float(np.median(values)))
            phases[phase]=float(np.mean(model_values))
            phases[phase+'_model_medians']=model_values
        parameters[task_key({'suite':suite,'task_id':task})]=phases
    result={'source_root':str(root),'derivation':'per-episode median, then model medians with equal weights',
            'delay_used':4,'parameters':parameters,'episode_statistics':rows,
            'not_independent_confirmation':True}
    atomic_json(Path(cfg['calibration_file']),result)
    write_csv(Path(cfg['output_root'])/'analysis/calibration_episodes.csv',rows)
    counts=defaultdict(list)
    for r in all_records:
        counts[(r['suite'],r['task_id'],r['policy_name'],r['interface'],r['arm_gain'],r['delay_steps'])].append(r)
    curves=[]
    for key,group in sorted(counts.items()):
        for deadline in (128,220,256,300,512,520,600):
            curves.append(dict(zip(['suite','task','policy','interface','gain','delay'],key))|
                {'deadline':deadline,'n':len(group),
                 'successes':sum(r['first_success_step'] is not None and r['first_success_step']<=deadline for r in group),
                 'restricted_mean':float(np.mean([min(r['first_success_step'],deadline)
                    if r['first_success_step'] is not None else deadline for r in group]))})
    write_csv(Path(cfg['output_root'])/'analysis/previous_completion_curves.csv',curves)
    return {'calibration':cfg['calibration_file'],'episodes':len(all_records),'phase_records':len(rows),
            'parameters':parameters}


def prepare_models(cfg):
    import torch
    from ..policies.quest import model_state, read_checkpoint
    if cfg['family']!='quest':
        raise ValueError('Prior interpolation is defined for the matching QueST checkpoints')
    generated=[]
    for suite in sorted({t['suite'] for t in cfg['tasks']}):
        task=next(t for t in cfg['tasks'] if t['suite']==suite)
        left=model_state(read_checkpoint(model_spec(cfg,task,'sft')['checkpoint']))
        right=model_state(read_checkpoint(model_spec(cfg,task,'ript')['checkpoint']))
        if left.keys()!=right.keys():
            raise ValueError('The two model structures differ')
        for key in left:
            if not key.startswith('policy_prior.') and not torch.equal(left[key],right[key]):
                raise ValueError(f'Non-prior tensor differs: {key}')
        for weight in (25,50,75):
            destination=Path(model_spec(cfg,task,f'mix{weight:03d}')['checkpoint'])
            alpha=weight/100
            definition={'sft':model_spec(cfg,task,'sft'),'ript':model_spec(cfg,task,'ript'),
                        'ript_weight_fraction':alpha,'actual_training_path':False}
            meta=destination.with_suffix('.json')
            if destination.exists():
                if not meta.exists() or json.loads(meta.read_text())!=definition:
                    raise ValueError(f'Existing interpolation has another definition: {destination}')
            else:
                state={key:((1-alpha)*value+alpha*right[key]).to(value.dtype)
                       if key.startswith('policy_prior.') and value.is_floating_point() else value
                       for key,value in left.items()}
                destination.parent.mkdir(parents=True,exist_ok=True)
                torch.save({'model':state},destination)
                atomic_json(meta,definition)
            generated.append(str(destination))
    local=[]
    spatial=next((t for t in cfg['tasks'] if t['suite']=='libero_spatial'),None)
    if spatial is None:
        return {'generated':generated,'local_models':[],
                'local_scope':'No Spatial task in this configuration'}
    parent=Path(model_spec(cfg,spatial,'sft')['checkpoint']).resolve()
    for index in range(4):
        root=Path(f'outputs/local_training/seed_{index:03d}')
        saved=json.loads((root/'training_config.json').read_text())['experiment']
        parents=[Path(x['path']).resolve() for x in saved['checkpoints'] if x['name']=='sft']
        if saved['suite']!='libero_spatial' or parents!=[parent] or set(saved['task_ids'])!={0,2}:
            raise ValueError(f'Local model lineage differs at {root}')
        checkpoint=Path(model_spec(cfg,spatial,f'local{index:03d}')['checkpoint'])
        model_state(read_checkpoint(checkpoint))
        local.append({'seed':index,'checkpoint':str(checkpoint),'parent':str(parent),
                      'basis':'saved training configuration; no claim to reconstruct unrecorded history'})
    result={'interpolations':generated,'local_models':local}
    atomic_json(Path(cfg['output_root'])/'model_preparation.json',result)
    return result
