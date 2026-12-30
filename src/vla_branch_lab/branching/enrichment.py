"""Measure old controls by replay, without resampling policy or relabelling outcomes."""
from dataclasses import replace
from pathlib import Path
import fcntl
import time
import numpy as np
from ..config import experiment_from_dict
from ..io import read_json,read_jsonl,atomic_json,atomic_npz
from .core import replay_prefix
from .recording import SuffixRecorder
from .runner import check_result


def measure_applied_trace(env, trace, settings, control_hz, record_control=False):
    if not np.allclose(env.state(),trace['state_history'][0],atol=1e-7,rtol=0):
        raise ValueError('Enrichment starts at a different physical state')
    recorder=SuffixRecorder(env,settings,control_hz)
    controls=None
    if record_control:
        from ..envs.commands import ControlTrace
        controls=ControlTrace(env)
    for t,applied in enumerate(trace['applied_actions']):
        observation,success,_=env.step(applied)  # already passed the original FIFO
        if bool(success)!=bool(trace['success_flags'][t]):
            raise ValueError('Replayed predicate sequence differs; retain original outcome and investigate')
        if not np.allclose(env.state(),trace['state_history'][t+1],atol=1e-7,rtol=0):
            raise ValueError('Replayed suffix state differs; do not attach measurements from another trajectory')
        recorder.update(observation)
        if controls is not None:controls.update()
    summary, arrays=recorder.summary(),recorder.arrays()
    if controls is not None:
        summary['control_profile']=controls.profile; arrays.update(controls.arrays())
    return summary,arrays


def enrich(root,gpu=0,only_reused=True, record_control=False):
    from ..runtime import select_gpu
    select_gpu(gpu)
    from ..envs.libero import LiberoEnvironment
    root=Path(root).expanduser().resolve();cfg=experiment_from_dict(read_json(root/'fork.json')['source_config'])
    # Only instrumentation changes; control/observation/physics remain from the saved snapshot.
    cfg=replace(cfg,recording=replace(cfg.recording,objects=True,contact_forces=True))
    jobs=read_jsonl(root/'plan.jsonl');env=None;task=None;rows=[];start=time.perf_counter()
    with (root/'continuations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for job in jobs:
                if not check_result(root,job):raise FileNotFoundError('Complete selected suffixes before enriching their recorded actions')
                row=read_json(root/'outcomes'/(job['job_id']+'.json'))
                if only_reused and 'reused_from' not in row:continue
                suffix='_control' if record_control else ''
                path=root/('enrichment'+suffix)/(job['job_id']+'.json')
                if path.exists():
                    saved=read_json(path)
                    if saved['job']!=job:raise ValueError('Enrichment identity differs')
                    with np.load(root/('enriched_traces'+suffix)/(job['job_id']+'.npz'),allow_pickle=False) as d:
                        if d['object_poses'].shape[0]!=row['steps']+1:raise ValueError('Incomplete enriched object history')
                    rows.append({**saved['cost'],'reused_enrichment':True});continue
                p=read_json(root/'prefixes'/(job['prefix_id']+'.json'));source=Path(p['source_run'])
                record=read_json(source/'episodes'/(p['source_episode']+'.json'))
                with np.load(source/'trajectories'/(p['source_episode']+'.npz'),allow_pickle=False) as d:parent={k:d[k] for k in d.files}
                with np.load(root/'suffix_traces'/(job['job_id']+'.npz'),allow_pickle=False) as d:trace={k:d[k] for k in d.files}
                if task!=p['task_id']:
                    if env is not None:env.close()
                    env=LiberoEnvironment(cfg,p['task_id']);task=p['task_id']
                begin=time.perf_counter();condition=next(c for c in cfg.conditions if c.name==p['condition'])
                _,_,queue,_=replay_prefix(env,parent,record,condition,p['cut'])
                if not np.array_equal(queue.snapshot(),trace['pending_at_start']):raise ValueError('Enrichment queue differs')
                summary,arrays=measure_applied_trace(env,trace,cfg.recording,cfg.control_hz,record_control)
                cost={'job_id':job['job_id'],'prefix_replay_steps':p['cut'],'suffix_replay_steps':row['steps'],
                      'wall_seconds':time.perf_counter()-begin,'policy_forward_calls':0}
                atomic_npz(root/('enriched_traces'+suffix)/(job['job_id']+'.npz'),**arrays)
                atomic_json(path,{'record_kind':'read_only_action_replay','job':job,'original_success':row['success'],
                    'source_outcome':str(root/'outcomes'/(job['job_id']+'.json')),
                    'all_recorded_states_and_flags_matched':True,'cost':cost,**summary})
                rows.append({**cost,'reused_enrichment':False})
        finally:
            if env is not None:env.close()
        atomic_json(root/('enrichment_control_costs.json' if record_control else 'enrichment_costs.json'),{'records':rows,'new_replay_steps':sum(x['prefix_replay_steps']+x['suffix_replay_steps'] for x in rows if not x['reused_enrichment']),
            'wall_seconds_this_invocation':time.perf_counter()-start,'original_outcomes_modified':False})
    return root/('enrichment_control_costs.json' if record_control else 'enrichment_costs.json')
