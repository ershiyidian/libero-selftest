"""Compare a small replacement-code run against its historical paired records."""
from pathlib import Path
import numpy as np
from .io import atomic_json
from .records import episode_records


def compare_runs(reference, current, output):
    left = episode_records(Path(reference).expanduser().resolve())
    right = episode_records(Path(current).expanduser().resolve())
    keys = ["checkpoint","condition","intervention","task_id","state_id","repeat_id","environment_seed","policy_seed"]
    index = {}
    for row in left:
        key = tuple(row[k] for k in keys)
        if key in index:
            raise ValueError("Duplicate reference identity")
        index[key] = row
    results = []
    for row in right:
        key = tuple(row[k] for k in keys)
        if key not in index:
            raise ValueError(f"New run contains a case absent from the reference: {key}")
        old = index[key]
        item = {k:row[k] for k in keys}
        item.update({"success_equal":old["success"]==row["success"],"steps_equal":old["steps"]==row["steps"],
                     "first_token_equal":old["first_token"]==row["first_token"]})
        paths = [Path(x["source_run"])/"trajectories"/f"{x['source_episode_id']}.npz" for x in (old,row)]
        with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
            for name in ("initial_state","initial_agentview","initial_wristview","first_raw_probs","chunk_tokens","applied_actions","final_state"):
                item[name+"_shape_equal"]=a[name].shape==b[name].shape
                item[name+"_max_abs_difference"]=(float(np.max(np.abs(a[name].astype(float)-b[name].astype(float))))
                                                 if a[name].shape==b[name].shape else None)
        results.append(item)
    atomic_json(Path(output),{"reference":str(Path(reference).resolve()),"current":str(Path(current).resolve()),
                             "cases":results,"interpretation":"descriptive numerical compatibility; review changes before pooling versions"})
    print(output)
