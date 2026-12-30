from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from ..io import atomic_json


def displacement(position,step,delay):
    window=np.asarray(position)[step:step+delay+1]
    if len(window)!=delay+1:
        raise ValueError("Incomplete pending horizon")
    return float(np.linalg.norm(window[-1]-window[0])),float(np.linalg.norm(np.diff(window,axis=0),axis=1).sum())


def analyze_episode(row,trace,run_name,translation_scale=.05):
    if row.get("interface", "relative") != "relative" or row.get("control_representation", "relative_osc") != "relative_osc":
        raise ValueError(f"Integration analysis requires relative OSC control representation, rejected: {row.get('interface') or row.get('control_representation')}")
    delay=int(row["delay_steps"])
    if delay<0:
        raise ValueError("Negative delay")
    start=int(row.get("start_step",0))
    pos=trace.get("eef_history")
    if pos is None and "eef_positions" in trace and "initial_eef" in trace:
        pos=np.concatenate([trace["initial_eef"][None],trace["eef_positions"]])
    n=len(trace["applied_actions"])
    event=row.get("contact_branch_step")
    if "target_contact_history" in trace:
        found=np.flatnonzero(trace["target_contact_history"])
        event=start+int(found[0]) if len(found) else None
    records=[]
    coverage={"cold_start":0,"right_censored":0,"missing_position":pos is None,
              "contact_reached":event is not None}
    for absolute in np.asarray(trace["chunk_steps"],dtype=int):
        local=int(absolute)-start
        if absolute<delay:
            coverage["cold_start"]+=1
            continue
        if local<0 or local+delay>n:
            coverage["right_censored"]+=1
            continue
        if pos is None:
            continue
        net,travel=displacement(pos,local,delay)
        actual=pos[local+delay]-pos[local]
        predicted=translation_scale*trace["applied_actions"][local:local+delay,:3].sum(0)
        angle=None;grip=None
        if "eef_rotation_history" in trace:
            m=trace["eef_rotation_history"]
            angle=float(Rotation.from_matrix(m[local+delay]@m[local].T).magnitude())
        if "gripper_history" in trace:
            g=trace["gripper_history"]
            grip=float(np.linalg.norm(g[local+delay]-g[local]))
        elif "gripper_positions" in trace and local>0:
            g=trace["gripper_positions"]
            grip=float(np.linalg.norm(g[local+delay-1]-g[local-1]))
        for window,inside in (("W1",0<=absolute<32),
                              ("W2",event is not None and event-16<=absolute<event+16)):
            if inside:
                records.append({"window":window,"D_net_m":net,"D_travel_m":travel,
                    "integration_error_m":float(np.linalg.norm(actual-predicted)),
                    "rotation_rad":angle,"gripper_change":grip})
    identity={"run":run_name,"episode":row.get("case_id",row.get("episode_id")),
        "suite":row["suite"],"task":int(row["task_id"]),
        "state":int(row["initial_state_id"] if "initial_state_id" in row else row["state_id"]),
        "policy":row.get("policy_name",row.get("checkpoint")),"delay":delay,
        "success":bool(row["success"]),"condition":row["condition"],
        "contact_definition":"target_contact" if "target_contact_history" in trace else "legacy_recorded_contact"}
    metrics=("D_net_m","D_travel_m","integration_error_m","gripper_change","rotation_rad")
    aggregate=[]
    for window in ("W1","W2"):
        selected=[r for r in records if r["window"]==window]
        item={**identity,"window":window,"blocks":len(selected)}
        for metric in metrics:
            values=[r[metric] for r in selected if r[metric] is not None]
            item[metric]=float(np.mean(values)) if values else None
            item[metric+"_observed"]=len(values)
        aggregate.append(item)
    return aggregate,{**identity,**coverage,"blocks_observed":len(records)}


def analyze_existing(roots,output,delays=(1,2),limit=None,translation_scale=.05):
    if limit is not None and limit<1:
        raise ValueError("Limit must be positive")
    if translation_scale<=0:
        raise ValueError("Translation scale must be positive")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows,coverage=[],[]
    for name in roots:
        root=Path(name)
        folder=root/("episodes" if (root/"episodes").is_dir() else "raw")
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        seen=0
        for path in sorted(folder.glob("*.json")):
            record=json.loads(path.read_text())
            if record["delay_steps"] not in delays:
                continue
            if record.get("protocol","command_fifo").startswith("async"):
                raise ValueError("Fixed FIFO analysis must not mix asynchronous wall-clock records")
            if record.get("interface", "relative") != "relative" or record.get("control_representation", "relative_osc") != "relative_osc":
                raise ValueError(f"Integration analysis requires relative OSC control representation, rejected: {record.get('interface') or record.get('control_representation')}")
            if limit is not None and seen>=limit:
                break
            with np.load(root/"trajectories"/(path.stem+".npz"),allow_pickle=False) as z:
                trace={k:z[k] for k in z.files}
            episode,cov=analyze_episode(record,trace,str(root),translation_scale)
            rows.extend(episode);coverage.append(cov);seen+=1
    if not coverage:
        raise ValueError("No actual episode matches the requested delays")
    frame=pd.DataFrame(rows)
    frame.to_csv(output/"episodes.csv",index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv",index=False)
    metrics=["D_net_m","D_travel_m","integration_error_m","gripper_change","rotation_rad"]
    keys=["run","suite","task","policy","delay","condition","contact_definition","window"]
    states=frame.groupby(keys+["state"],dropna=False)[metrics].mean().reset_index()
    states.to_csv(output/"states.csv",index=False)
    states.groupby(keys,dropna=False)[metrics].agg(["mean","count"]).to_csv(output/"conditions.csv")
    summary={"episodes":len(coverage),"roots":list(roots),"delays":list(delays),
             "translation_scale":translation_scale,"new_robot_rollouts":0,
             "aggregation":"block within episode, episode within state, then states",
             "missing_rotation_episodes":int(frame.groupby(["run","episode"]).rotation_rad.count().eq(0).sum()),
             "limits":"correlational; missing modalities stay missing; W2 definitions kept separate"}
    atomic_json(output/"summary.json",summary)
    return summary
