"""Explicit reuse of measured controls after matching physical and sampling inputs.

No outcome is inferred and no file is matched merely by its episode number.
A reused control retains its original cost and source path; it is not a new rollout.
"""
from pathlib import Path
import numpy as np
from ..io import read_json, read_jsonl, atomic_json, atomic_npz
from .assets import prepared_assets
from .runner import check_result

IDENTITY = ('checkpoint','task_id','state_id','repeat_id','environment_seed','policy_seed',
            'condition','cut','wait','post_success')
ARRAYS = ('expected_state','pending','pending_mask','old_remainder','images')


def key(row):
    return tuple(row[k] for k in IDENTITY)


def reuse_controls(target, source, names=('continue','replan'), matched_only=False):
    import fcntl
    target=Path(target).resolve()
    with (target/'continuations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _reuse_controls(target,source,names,matched_only)


def _reuse_controls(target, source, names, matched_only):
    target, source = Path(target).resolve(), Path(source).resolve()
    if target == source:
        raise ValueError('Source and target runs must be distinct')
    if prepared_assets(target) != prepared_assets(source):
        raise ValueError('Control feature/model assets differ')
    tsettings, ssettings = read_json(target/'fork.json'), read_json(source/'fork.json')
    if tsettings['source_config'] != ssettings['source_config']:
        raise ValueError('Control source experiment snapshots differ')
    for field, default in [('followup_steps',None)]:
        if tsettings['spec'].get(field,default) != ssettings['spec'].get(field,default):
            raise ValueError('Control follow-up protocol differs')
    if {'dwell_hold','dwell_hold_target'} & set(names):
        if tsettings['spec'].get('dwell_steps',5)!=ssettings['spec'].get('dwell_steps',5):
            raise ValueError('Dwell controls use different consecutive-success thresholds')
    tp=read_jsonl(target/'prefixes.jsonl');sp=read_jsonl(source/'prefixes.jsonl')
    parents={}
    for p in sp:
        if key(p) in parents:
            raise ValueError('Source has ambiguous matching physical prefix')
        parents[key(p)]=p
    source_jobs={(j['prefix_id'],j['candidate'],j['repeat']):j for j in read_jsonl(source/'plan.jsonl')}
    jobs=read_jsonl(target/'plan.jsonl');target_parents={p['prefix_id']:p for p in tp}
    plan=[];unmatched=[]
    for job in jobs:
        p=target_parents[job['prefix_id']];name=tsettings['spec']['candidates'][job['candidate']]
        if name not in names:
            continue
        if key(p) not in parents:
            if matched_only:
                unmatched.append(job['job_id']);continue
            raise ValueError('No exact source prefix for '+str(key(p)))
        old=parents[key(p)]
        if name not in ssettings['spec']['candidates']:
            raise ValueError('Source lacks requested candidate '+name)
        c=ssettings['spec']['candidates'].index(name)
        canonical=old.get('candidate_representatives',list(range(len(ssettings['spec']['candidates']))))[c]
        oldjob=source_jobs.get((old['prefix_id'],canonical,job['repeat']))
        if oldjob is None or oldjob['suffix_seed'] != job['suffix_seed']:
            raise ValueError('No matched suffix random seed')
        with np.load(target/'prefixes'/(p['prefix_id']+'.npz'),allow_pickle=False) as a, \
             np.load(source/'prefixes'/(old['prefix_id']+'.npz'),allow_pickle=False) as b:
            for field in ARRAYS:
                if not np.array_equal(a[field],b[field]):
                    raise ValueError('Control input differs: '+field)
            if not np.array_equal(a['plans'][job['candidate']],b['plans'][c]):
                raise ValueError('Control executable commands differ')
        if not check_result(source,oldjob):
            raise FileNotFoundError('Original control outcome/trace must exist')
        if check_result(target,job):
            continue
        row=read_json(source/'outcomes'/(oldjob['job_id']+'.json'))
        plan.append((job,oldjob,row,name,p))
    # All matching sources have been checked before publishing any record.
    reused=[]
    for job,oldjob,row,name,p in plan:
        if check_result(target,job):
            continue
        with np.load(source/'suffix_traces'/(oldjob['job_id']+'.npz'),allow_pickle=False) as data:
            arrays={k:data[k] for k in data.files}
        result={**row,**job,'candidate_name':name,'task_id':p['task_id'],'state_id':p['state_id'],
                'reused_from':{'run':str(source),'job_id':oldjob['job_id'],
                               'prefix_id':oldjob['prefix_id'],'candidate_name':name},
                'new_environment_interactions':0}
        atomic_npz(target/'suffix_traces'/(job['job_id']+'.npz'),**arrays)
        atomic_json(target/'outcomes'/(job['job_id']+'.json'),result)
        reused.append({'job_id':job['job_id'],'source_job':oldjob['job_id'],'candidate':name})
    summary={'source_run':str(source),'target_run':str(target),'copied_this_invocation':len(reused),
             'records':reused,'matched_only':matched_only,'unmatched_target_jobs':unmatched,
             'total_reused_records':sum('reused_from' in read_json(target/'outcomes'/(j['job_id']+'.json'))
                for j in jobs if (target/'outcomes'/(j['job_id']+'.json')).is_file()),
             'note':'Matched controls retain source costs; no new physical execution.'}
    atomic_json(target/'control_reuse.json',summary)
    return summary
