"""Across-seed uncertainty for the *same* frozen evaluation panel."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import read_json, read_jsonl, write_csv
from .deadlines import outcome_at


def seed_report(root, prefix='distilled_', baseline='native_ript', draws=4000, seed=719):
    root=Path(root)
    saved=read_json(root/'switch.json')
    cfg=saved['experiment']
    if type(draws) is not int or draws<1:raise ValueError('Bootstrap draws must be positive')
    records=[read_json(root/'episodes'/f"{j['episode_id']}.json") for j in read_jsonl(root/'plan.jsonl')]
    methods=sorted({r['method'] for r in records if r['method'].startswith(prefix)})
    if not methods:raise ValueError('No independently trained methods match the prefix')
    keys=['task_id','state_id','repeat_id','environment_seed','policy_seed']
    results=[]
    for condition in cfg['conditions']:
        name=condition['name']
        for budget in saved['deadlines']:
            rows=[{**r,'completion':outcome_at(r,budget)[0]} for r in records if r['condition']==name]
            frame=pd.DataFrame(rows)
            ref=frame[frame.method==baseline][keys+['completion']]
            if ref.duplicated(keys).any() or ref.empty:raise ValueError('Baseline identity is not unique')
            diffs=[]
            for method in methods:
                left=frame[frame.method==method][keys+['completion']]
                if set(map(tuple,left[keys].to_numpy()))!=set(map(tuple,ref[keys].to_numpy())):
                    raise ValueError('Seed methods must use the same baseline panel')
                paired=left.merge(ref,on=keys,validate='one_to_one',suffixes=('_new','_ref'))
                paired['effect']=paired.completion_new-paired.completion_ref
                state=paired.groupby(['task_id','state_id']).effect.mean().sort_index()
                diffs.append(state)
            matrix=np.stack([s.to_numpy() for s in diffs])
            index=diffs[0].index
            positions=[np.flatnonzero(index.get_level_values(0)==t) for t in sorted(index.get_level_values(0).unique())]
            point=float(np.mean([matrix[:,ix].mean() for ix in positions]))
            rng=np.random.default_rng(seed)
            sampled_seeds=rng.integers(len(methods),size=(draws,len(methods)))
            boot=np.zeros(draws)
            for ix in positions:
                selected=ix[rng.integers(len(ix),size=(draws,len(ix)))]
                boot+=matrix[sampled_seeds[:,:,None],selected[:,None,:]].mean((1,2))/len(positions)
            results.append({'condition':name,'deadline_steps':budget,'baseline':baseline,
                            'training_seeds':len(methods),'state_clusters':len(index),
                            'macro_gain':point,'ci_low':float(np.quantile(boot,.025)),
                            'ci_high':float(np.quantile(boot,.975)),
                            'interval_type':'crossed_training_seed_and_initial_state_pointwise'})
    write_csv(root/'analysis'/'crossed_seed_deadlines.csv',results)
    return results
