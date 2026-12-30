"""Compare raw and sign-equivalent commands on exactly replayed histories.

No policy inference, generated labels or controller mutation wrappers are used.
Each branch replays the same applied source and then the same recorded suffix.
"""
from pathlib import Path
import time
import numpy as np
from ..config import experiment_from_dict
from ..io import read_json,read_jsonl,atomic_json,atomic_npz
from ..envs.commands import ControlTrace,effective_commands
from .core import replay_prefix


def probe(root,gpu=0,limit=4,output=None):
    from ..runtime import select_gpu
    select_gpu(gpu)
    from ..envs.libero import LiberoEnvironment
    root=Path(root).resolve();out=Path(output) if output else root/'control_probe'
    cfg=experiment_from_dict(read_json(root/'fork.json')['source_config'])
    if type(limit) is not int or limit<1:raise ValueError('Positive prefix count required')
    # First available canonical suffix per parent. Selection does not inspect success.
    selected=[];seen=set()
    for job in read_jsonl(root/'plan.jsonl'):
        if job['prefix_id'] in seen:continue
        seen.add(job['prefix_id']);selected.append(job)
        if len(selected)==limit:break
    rows=[];env=None;task=None;started=time.perf_counter()
    try:
        for job in selected:
            p=read_json(root/'prefixes'/(job['prefix_id']+'.json'))
            sr=Path(p['source_run']);record=read_json(sr/'episodes'/(p['source_episode']+'.json'))
            with np.load(sr/'trajectories'/(p['source_episode']+'.npz'),allow_pickle=False) as d:source={k:d[k] for k in d.files}
            with np.load(root/'suffix_traces'/(job['job_id']+'.npz'),allow_pickle=False) as d:trace={k:d[k] for k in d.files}
            if task!=p['task_id']:
                if env is not None:env.close()
                env=LiberoEnvironment(cfg,p['task_id']);task=p['task_id']
            cond=next(c for c in cfg.conditions if c.name==p['condition'])
            branches=[]
            for mode in ('raw','panda_sign'):
                replay_prefix(env,source,record,cond,p['cut'])
                ctl=ControlTrace(env,'panda_sign')
                states=[env.state().copy()];flags=[]
                commands=effective_commands(trace['applied_actions'],mode)
                for command in commands:
                    _,success,_=env.step(command)  # Already applied, never delay again.
                    states.append(env.state().copy());flags.append(success);ctl.update()
                branches.append({**ctl.arrays(),'states':np.stack(states),'flags':np.asarray(flags,bool)})
            a,b=branches
            if not np.allclose(a['states'],trace['state_history'],atol=1e-7,rtol=0) or not np.array_equal(a['flags'],trace['success_flags']):
                raise ValueError('The raw replay differs from its source; do not interpret the sign comparison')
            errors={k:float(np.max(np.abs(a[k].astype(float)-b[k].astype(float)))) for k in a}
            passed=all(v==0 for k,v in errors.items() if k!='states') and errors['states']<=1e-7
            arrays={f'{mode}_{k}':v for mode,vals in zip(('raw','sign'),branches) for k,v in vals.items()}
            atomic_npz(out/(job['job_id']+'.npz'),**arrays)
            rows.append({'job':job,'parent_prefix':p['prefix_id'],'max_abs_difference':errors,
                         'same_effective_execution':passed,'suffix_steps':len(trace['applied_actions']),
                         'replayed_environment_steps':2*(p['cut']+len(trace['applied_actions'])),
                         'control_profile':ctl.profile})
            if not passed:
                atomic_json(out/'result.json',{'cases':rows,'all_same':False})
                raise ValueError('Runtime sign-equivalence failed; leave this platform on raw semantics')
    finally:
        if env is not None:env.close()
    atomic_json(out/'result.json',{'cases':rows,'all_same':all(r['same_effective_execution'] for r in rows),
        'new_policy_samples':0,'wall_seconds':time.perf_counter()-started,
        'scope':'Matched histories only; not a guarantee across other grippers or models'})
    return out
