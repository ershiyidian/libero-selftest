from pathlib import Path
from itertools import combinations
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ..io import atomic_json, atomic_npz
from .causal_plan import load_causal
from .resources import prepare_runtime


def cosine(a,b):
    a=np.asarray(a,dtype=np.float64).ravel();b=np.asarray(b,dtype=np.float64).ravel()
    scale=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/scale) if scale else None


def checkpoints(cfg):
    return {'sft':cfg['models']['sft']['checkpoint'].format(suite_upper='SPATIAL'),
            'ript':cfg['models']['ript']['checkpoint'].format(suite_upper='SPATIAL'),
            **{f'local{i:03d}':f'outputs/local_training/seed_{i:03d}/checkpoints/latest.pth' for i in range(4)}}


def make_interpolations(cfg):
    import torch
    from ..policies.quest import read_checkpoint,model_state
    a=model_state(read_checkpoint(checkpoints(cfg)['sft']))
    b=model_state(read_checkpoint(checkpoints(cfg)['ript']))
    if a.keys()!=b.keys():
        raise ValueError('Public checkpoint structures differ')
    for key in a:
        if not key.startswith('policy_prior.') and not torch.equal(a[key],b[key]):
            raise ValueError(f'Frozen component differs: {key}')
    output=Path(cfg['output_root'])/'models';output.mkdir(parents=True,exist_ok=True)
    result=[]
    for fraction in (25,50,75):
        target=output/f'libero_spatial_mix{fraction:03d}.pth'
        meta={'parents':[checkpoints(cfg)['sft'],checkpoints(cfg)['ript']], 'ript_fraction':fraction/100,
              'interpretation':'parameter interpolation, not an RL training checkpoint'}
        if target.exists():
            saved=read_checkpoint(target)
            if saved.get('causal_interpolation')!=meta:
                raise ValueError(f'Existing model has different parents: {target}')
            expected={k:(a[k]+fraction/100*(b[k]-a[k]) if k.startswith('policy_prior.') and a[k].is_floating_point() else a[k]) for k in a}
            if any(not torch.equal(expected[k],model_state(saved)[k]) for k in a):
                raise ValueError(f'Existing interpolation differs: {target}')
        else:
            state={k:(a[k]+fraction/100*(b[k]-a[k]) if k.startswith('policy_prior.') and a[k].is_floating_point() else a[k].clone()) for k in a}
            temporary=target.with_suffix('.tmp')
            torch.save({'model':state,'causal_interpolation':meta},temporary)
            temporary.replace(target)
        result.append({'fraction':fraction/100,'path':str(target)})
    return result


def weight_analysis(cfg,output):
    import torch
    from ..policies.quest import read_checkpoint,model_state
    paths=checkpoints(cfg);base=model_state(read_checkpoint(paths['sft']))
    changes={};per_tensor=[]
    for role,path in paths.items():
        if role=='sft':continue
        state=model_state(read_checkpoint(path))
        if state.keys()!=base.keys():raise ValueError(f'Structure mismatch: {path}')
        for key in base:
            if not key.startswith('policy_prior.') and not torch.equal(base[key],state[key]):
                raise ValueError(f'Unexpected non-prior change: {role}:{key}')
        changes[role]={key:(state[key].double()-base[key].double()).numpy().ravel()
                       for key in base if key.startswith('policy_prior.') and base[key].is_floating_point()}
    totals={role:np.concatenate(list(change.values())) for role,change in changes.items()}
    global_rows=[]
    for left,right in combinations(totals,2):
        global_rows.append({'left':left,'right':right,'cosine':cosine(totals[left],totals[right]),
                           'left_norm':float(np.linalg.norm(totals[left])),
                           'right_norm':float(np.linalg.norm(totals[right]))})
        for key in changes[left]:
            a,b=changes[left][key],changes[right][key]
            per_tensor.append({'left':left,'right':right,'tensor':key,'cosine':cosine(a,b),
                               'left_norm':float(np.linalg.norm(a)),'right_norm':float(np.linalg.norm(b))})
    result={'checkpoint_paths':paths,'global_pairs':global_rows,'tensor_pairs':per_tensor,
            'inference':'Parameter geometry only; no claim about functional direction or training length'}
    atomic_json(output/'weights.json',result)
    return {'global_pairs':len(global_rows),'tensor_pairs':len(per_tensor),'output':str(output/'weights.json')}


def common_pool(source,output,parents_per_cell=4,chunks_per_parent=4):
    root=Path(source);contexts=[];tokens=[];ids=[]
    for task in (0,2):
        for source_policy in ('sft','ript'):
            for delay in (0,4):
                paths=sorted((root/'runs/raw').glob(f'*_libero_spatial_t{task:02d}_screen_*_{source_policy}_R0_d{delay}_a0_g0.json'))[:parents_per_cell]
                if not paths:raise FileNotFoundError((root,task,source_policy,delay))
                for p in paths:
                    row=json.loads(p.read_text())
                    with np.load(root/'runs/trajectories'/(p.stem+'.npz'),allow_pickle=False) as z:
                        valid=np.flatnonzero(z['chunk_steps']<128)[:chunks_per_parent]
                        for j in valid:
                            contexts.append(z['chunk_contexts'][j]);tokens.append(z['chunk_tokens'][j])
                            ids.append({'source':str(p),'state':row['initial_state_id'],'task':task,
                                'source_policy':source_policy,'delay':delay,'boundary':int(z['chunk_steps'][j])})
    atomic_npz(output/'common_pool.npz',contexts=np.stack(contexts),tokens=np.stack(tokens))
    atomic_json(output/'common_pool.json',{'examples':ids,'sampling':'First predefined parents and chunks before step128; no outcome filter',
        'prefix':'The identical recorded token prefix is used for every model at each observation'})
    return np.stack(contexts),np.stack(tokens),ids


def functional_analysis(cfg,source,output,gpu,parents_per_cell=4):
    from ..runtime import select_gpu,configure_torch
    select_gpu(gpu)
    import torch
    from ..policies.quest import QuestPolicy,read_checkpoint,model_state
    from ..assets import load_language
    from ..feedback.revision_objectives import reference_logits
    from .initial_states import environment_config
    contexts,tokens,ids=common_pool(source,output,parents_per_cell)
    task=next(t for t in cfg['tasks'] if t['task_id']==0)
    ecfg=environment_config(cfg,task);configure_torch(ecfg,cfg['seed'])
    paths=checkpoints(cfg)
    policy=QuestPolicy(ecfg,paths['sft'],load_language(ecfg),device='cuda:0')
    values={}
    for name,path in paths.items():
        policy.model.load_state_dict(model_state(read_checkpoint(path)),strict=True)
        policy.model.eval().requires_grad_(False)
        parts=[]
        for start in range(0,len(tokens),8):
            c=torch.as_tensor(contexts[start:start+8],device=policy.device)
            t=torch.as_tensor(tokens[start:start+8],dtype=torch.long,device=policy.device)
            logits=reference_logits(policy.prior,c,t,policy.start_token)
            parts.append((logits-logits.mean(dim=-1,keepdim=True)).cpu().numpy())
        values[name]=np.concatenate(parts)
    differences={name:value-values['sft'] for name,value in values.items() if name!='sft'}
    result=[]
    for name,value in differences.items():
        flat=value.ravel().astype(float);public=differences['ript'].ravel().astype(float)
        pearson=float(np.corrcoef(flat,public)[0,1]) if flat.std() and public.std() else None
        result.append({'model':name,'centered_logit_delta_cosine_to_public':cosine(flat,public),
                       'pearson_to_public':pearson,'delta_norm':float(np.linalg.norm(flat))})
    atomic_npz(output/'functional_logits.npz',**values)
    atomic_json(output/'functional.json',{'observations':len(ids),'pairs':result,
        'shared_contexts_and_prefixes':True,'scope':'Observed-state descriptive function differences; not rollout equivalence'})
    return {'observations':len(ids),'results':result}


def rotation_analysis(source,output,limit=64):
    root=Path(source);rows=[];paired=[]
    for role in ('ript','sft'):
        for task in (0,2):
            paths=sorted((root/'runs/raw').glob(f'*_libero_spatial_t{task:02d}_screen_*_{role}_R0_d0_a0_g0.json'))[:limit]
            for p in paths:
                row=json.loads(p.read_text())
                with np.load(root/'runs/trajectories'/(p.stem+'.npz'),allow_pickle=False) as z:
                    hits=np.flatnonzero(z['target_contact_history'])
                    stop=min(128,int(hits[0]) if len(hits) else len(z['applied_actions']),len(z['applied_actions']))
                    if stop<=8:continue
                    commands=z['applied_actions'][8:stop,3:6]
                    rotations=z['eef_rotation_history'][8:stop+1]
                    angular=Rotation.from_matrix(rotations[1:]@np.transpose(rotations[:-1],(0,2,1))).as_rotvec()
                    norm=np.linalg.norm(commands,axis=1)
                    flips=(np.sum(commands[1:]*commands[:-1],axis=1)<0)&(norm[1:]>.005)&(norm[:-1]>.005)
                    rows.append({'source':str(p),'task':task,'policy':role,'state':row['initial_state_id'],
                        'window':[8,stop],'median':float(np.median(norm)),'p90':float(np.quantile(norm,.9)),
                        'p95':float(np.quantile(norm,.95)),'direction_reversals':int(flips.sum()),
                        'measured_angular_path_rad':float(np.linalg.norm(angular,axis=1).sum()),
                        'measured_final_drift_rad':float(Rotation.from_matrix(rotations[-1]@rotations[0].T).magnitude())})
    paths=sorted((root/'runs/raw').glob('*_libero_spatial_t00_screen_*_ript_C1_d4_a0_g0.json'))[:limit]
    for p in paths:
        q=p.with_name(p.name.replace('_C1_','_C8_'))
        if not q.is_file():raise FileNotFoundError(q)
        a=json.loads(p.read_text());b=json.loads(q.read_text())
        with np.load(root/'runs/trajectories'/(p.stem+'.npz'),allow_pickle=False) as az, np.load(root/'runs/trajectories'/(q.stem+'.npz'),allow_pickle=False) as bz:
            n=min(len(az['eef_history']),len(bz['eef_history']))
            distance=np.linalg.norm(az['eef_history'][:n]-bz['eef_history'][:n],axis=1)
            angular=Rotation.from_matrix(az['eef_rotation_history'][:n]@np.transpose(bz['eef_rotation_history'][:n],(0,2,1))).magnitude()
            indices=np.flatnonzero((distance>.001)|(angular>np.deg2rad(1)))
            paired.append({'state':a['initial_state_id'],'c1_success':a['success'],'c8_success':b['success'],
                'first_1mm_or_1degree_divergence':int(indices[0]) if len(indices) else None,
                'outcome_selected_C1_only':bool(a['success'] and not b['success'])})
    result={'episodes':rows,'all_matched_pairs':paired,
        'limitations':'No invented desired yaw or grasp labels; divergence is descriptive; C1-only subgroup is selected by outcome'}
    atomic_json(output/'rotation.json',result)
    return {'episodes':len(rows),'pairs':len(paired),'c1_only':sum(r['outcome_selected_C1_only'] for r in paired)}


def power_analysis(source,output):
    from .causal_report import planning_power
    root=Path(source);results=[]
    for task in (0,2):
        cells={}
        for role in ('ript','sft'):
            for delay in (0,4):
                data={}
                for p in (root/'runs/raw').glob(f'*_libero_spatial_t{task:02d}_screen_*_{role}_R0_d{delay}_a0_g0.json'):
                    row=json.loads(p.read_text());data[row['initial_state_id']]=int(row['success'])
                cells[role,delay]=data
        shared=sorted(set.intersection(*(set(v) for v in cells.values())))
        values=[cells['ript',0][s]-cells['ript',4][s]-cells['sft',0][s]+cells['sft',4][s] for s in shared]
        results.append({'task':task,'observed_n':len(shared),'observed_P':float(np.mean(values)),
                        'planning':planning_power(values)})
    atomic_json(output/'power.json',{'tasks':results,'scope':'Planning approximation using old development covariance; no post-hoc sample-size escalation'})
    return results


def main():
    p=argparse.ArgumentParser(description='Shared-parent parameters, common-prefix function, true pose, and power analysis')
    p.add_argument('--config',default='configs/latency_causal/quest.yaml')
    p.add_argument('--source',default='outputs/latency_mechanism/study_m1')
    p.add_argument('--output',default='outputs/latency_causal/analysis')
    p.add_argument('--mode',choices=['weights','functional','rotation','power','cpu'],required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--parents-per-cell',type=int,default=4)
    p.add_argument('--limit',type=int,default=64)
    a=p.parse_args();prepare_runtime();cfg=load_causal(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    results={}
    if a.mode in ('weights','cpu'):results['weights']=weight_analysis(cfg,out)
    if a.mode in ('rotation','cpu'):results['rotation']=rotation_analysis(a.source,out,a.limit)
    if a.mode in ('power','cpu'):results['power']=power_analysis(a.source,out)
    if a.mode=='functional':results['functional']=functional_analysis(cfg,a.source,out,a.gpu,a.parents_per_cell)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
