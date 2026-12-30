"""Check that diagnostic computation leaves native commands and timing unchanged."""
from pathlib import Path
import numpy as np
from ..io import read_json, atomic_json
from ..config import experiment_from_dict
from ..plan import make_plan


def compare_sham(root, output=None):
    root = Path(root).resolve(); settings = read_json(root/'deployment.json')
    cfg = experiment_from_dict(settings['experiment']); methods = settings['spec']['methods']
    natives = [i for i,m in enumerate(methods) if m['mode']=='native']
    shams = [i for i,m in enumerate(methods) if m['mode']=='sham']
    if len(natives)!=1 or not shams:
        raise ValueError('Declare one native and at least one sham method')
    comparisons=[]
    for i,job in enumerate(make_plan(cfg)):
        native_id=f'episode_{i*len(methods)+natives[0]:07d}'
        baseline=read_json(root/'episodes'/(native_id+'.json'))
        with np.load(root/'trajectories'/(native_id+'.npz'),allow_pickle=False) as d:
            reference={k:d[k] for k in d.files}
        for m in shams:
            jid=f'episode_{i*len(methods)+m:07d}';row=read_json(root/'episodes'/(jid+'.json'))
            if any(row.get(k)!=getattr(job,k) or baseline.get(k)!=getattr(job,k) for k in
                   ('task_id','state_id','repeat_id','policy_seed','environment_seed','condition','checkpoint')):
                raise ValueError('Sham/native identities do not match')
            if row['success']!=baseline['success'] or row['steps']!=baseline['steps']:
                raise ValueError('Sham changed task completion')
            with np.load(root/'trajectories'/(jid+'.npz'),allow_pickle=False) as d:
                for key in ('proposed_actions','applied_actions','success_flags','eef_positions',
                            'initial_state','initial_images','final_state','native_chunk_steps'):
                    if key not in reference or key not in d:
                        raise ValueError('Missing exact-comparison trace field: '+key)
                    if not np.array_equal(reference[key],d[key]):
                        raise ValueError('Sham changed '+key+' for '+jid)
            if not all(x.get('sham_state_unchanged') for x in row['decisions']):
                raise ValueError('Sham stream check was not performed')
            comparisons.append({'task_id':job.task_id,'state_id':job.state_id,'condition':job.condition,
                                'native_episode':native_id,'sham_episode':jid,'equal':True,
                                'decisions':len(row['decisions'])})
    result={'compared_cases':len(comparisons),'all_equal':True,
            'cases_with_actual_sham_decisions':sum(x['decisions']>0 for x in comparisons),'comparisons':comparisons,
            'interpretation':'Exact sampled-command and recorded physical equality, not equal computational cost.'}
    if not result['cases_with_actual_sham_decisions']:
        raise ValueError('All episodes ended before the first sham decision; path not covered')
    atomic_json(Path(output) if output else root/'sham_comparison.json',result)
    return result
