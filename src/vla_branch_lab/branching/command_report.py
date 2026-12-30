"""Derived effective-action views; source arrays and result labels stay intact."""
from pathlib import Path
import numpy as np
from ..io import read_json, read_jsonl, write_csv, atomic_json
from ..envs.commands import effective_commands
from .choices import representatives


def report(root,output=None,semantics='panda_sign'):
    root=Path(root).resolve();out=Path(output) if output else root/'command_analysis'
    ps=read_jsonl(root/'prefixes.jsonl');rows=[]
    for p in ps:
        with np.load(root/'prefixes'/(p['prefix_id']+'.npz'),allow_pickle=False) as d:
            plans=d['plans'].copy()
        raw=representatives(plans); effective=representatives(plans,semantics=semantics)
        base=p['candidates'].index('continue') if 'continue' in p['candidates'] else 0
        e=effective_commands(plans,semantics)
        for i,name in enumerate(p['candidates']):
            rows.append({'prefix_id':p['prefix_id'],'task_id':p['task_id'],'state_id':p['state_id'],
                         'candidate':name,'raw_canonical':p['candidates'][raw[i]],
                         'effective_canonical':p['candidates'][effective[i]],
                         'raw_gripper_changed':bool(np.any(plans[i,:,6]!=plans[base,:,6])),
                         'effective_gripper_changed':bool(np.any(e[i,:,6]!=e[base,:,6])),
                         'arm_rms_delta':float(np.sqrt(np.mean((e[i,:,:6]-e[base,:,:6])**2)))})
    write_csv(out/'candidates.csv',rows)
    from .analysis import dataset
    prefixes,names,values,costs=dataset(root)
    profiles=[r['control_profile'] for r in costs if r.get('control_profile')]
    records={(r['prefix_id'],r['candidate'],r['repeat']):r for r in costs}
    summaries=[]
    for c,name in enumerate(names):
        final=[];continuous=[]
        for p in prefixes:
            canonical=p.get('candidate_representatives',list(range(len(names))))[c]
            for repeat in range(values.shape[-1]):
                r=records[(p['prefix_id'],canonical,repeat)]
                final.append(r['final_success'])
                continuous.append(r['all_observed_steps_successful'])
        summaries.append({'candidate':name,'matched_prefixes':len(prefixes),
            'logical_attempts_with_aliases':len(final),
            'physical_records_for_this_name':sum(r['candidate']==c for r in costs),
            'final_success_micro':float(np.mean(final)),
            'continuous_success_micro':float(np.mean(continuous))})
    write_csv(out/'outcome_means.csv',summaries)
    atomic_json(out/'interpretation.json',{'requested_semantics':semantics,'runtime_profiles':profiles[:1],
        'runtime_measured_records':len(profiles),'prefixes':len(ps),
        'raw_records_unchanged':True,
        'assumption':'Equal initial gripper target, command timing and sign history; arm commands compared exactly. No saturation-based merging.',
        'clock':'Formatter is invoked in inner robot control steps. Boundary target/ctrl/qpos are measured, not inferred from 20 Hz.'})
    return out
