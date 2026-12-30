from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..io import atomic_json


def load_episodes(directory):
    return [json.loads(p.read_text()) for p in sorted(Path(directory).glob("*.json"))]


def compute_decomposition(v_rr, v_rs, v_sr, v_ss):
    return {
        "v_rr": float(v_rr), "v_rs": float(v_rs), "v_sr": float(v_sr), "v_ss": float(v_ss),
        "path1_receiver_effect": float(v_rr-v_sr), "path1_source_effect": float(v_sr-v_ss),
        "path2_receiver_effect": float(v_rs-v_ss), "path2_source_effect": float(v_rr-v_rs),
        "symmetric_receiver_effect": float(((v_rr-v_sr)+(v_rs-v_ss))/2),
        "symmetric_source_effect": float(((v_sr-v_ss)+(v_rr-v_rs))/2),
        "interaction": float(v_rr-v_rs-v_sr+v_ss),
        "conditional_diagonal_gap": float(v_rr-v_ss),
    }


def clustered_intervals(frame, columns, draws, seed):
    if draws < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    # Always resample all sources and repeats of the same task-initial-state together.
    groups = [g[columns].to_numpy(float) for _,g in frame.groupby(["suite","task_id"],sort=True)]
    if not groups:
        return {}
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(draws):
        values.append(np.mean([g[rng.integers(0,len(g),len(g))].mean(0) for g in groups],axis=0))
    intervals=np.quantile(np.asarray(values),[.025,.975],axis=0)
    return {c:{"low":float(intervals[0,j]),"high":float(intervals[1,j])} for j,c in enumerate(columns)}


def cross_report(cfg,split,output,draws):
    parent_path=Path(cfg.output_root)/"parents"/f"{split}.json"
    if not parent_path.exists():
        return {"status":"parents_not_prepared"}
    cohort=json.loads(parent_path.read_text())
    active_parents=[p for p in cohort["parents"] if p.get("suite") in cfg.suites]
    pd.DataFrame([c for c in cohort["coverage"] if c.get("suite") in cfg.suites]).to_csv(output/f"coverage_{split}.csv",index=False)
    records=load_episodes(Path(cfg.output_root)/"cross"/split/"raw")
    expected={(p["parent_id"],r,j) for p in active_parents
              for r in ("ript","sft") for j in range(cfg.fork_repeats)}
    selected=[r for r in records if r.get("suite") in cfg.suites and r["policy_name"] in ("ript","sft") and r["input_mode"]=="B0"]
    indexed={(r["parent_id"],r["policy_name"],r["repeat"]):r for r in selected}
    if len(indexed)!=len(selected):
        raise ValueError("Duplicate parent/receiver/repeat in cross results")
    missing=sorted(expected-set(indexed))
    atomic_json(output/f"missing_cross_{split}.json",missing)
    if not selected:
        return {"status":"no_records","expected":len(expected),"missing":len(missing)}
    frame=pd.DataFrame(selected)
    frame.groupby(["suite","task_id","source_policy","policy_name"]).success.agg(["sum","count","mean"]).to_csv(output/f"cross_observed_cells_{split}.csv")
    group=["suite","task_id","initial_state_id","source_repeat","repeat"]
    cellrows=[]
    incomplete=[]
    for key,g in frame.groupby(group,sort=True):
        cells={(r["source_policy"],r["policy_name"]):float(r["success"]) for r in g.to_dict("records")}
        required={("ript","ript"),("ript","sft"),("sft","ript"),("sft","sft")}
        if len(g)!=len(cells):
            raise ValueError("Duplicate source/receiver cell")
        if not required.issubset(cells):
            incomplete.append(dict(zip(group,key)))
            continue
        cellrows.append({**dict(zip(group,key)),
            **compute_decomposition(cells["ript","ript"],cells["sft","ript"],
                                    cells["ript","sft"],cells["sft","sft"])})
    atomic_json(output/f"incomplete_cross_blocks_{split}.json",incomplete)
    if not cellrows:
        return {"status":"no_complete_cross_blocks","records":len(selected),"missing":len(missing)}
    cells=pd.DataFrame(cellrows)
    cells.to_csv(output/f"cross_blocks_{split}.csv",index=False)
    metrics=list(compute_decomposition(0,0,0,0))
    states=cells.groupby(["suite","task_id","initial_state_id"],sort=True)[metrics].mean().reset_index()
    states.to_csv(output/f"cross_states_{split}.csv",index=False)
    task=states.groupby(["suite","task_id"])[metrics].mean()
    task.to_csv(output/f"cross_tasks_{split}.csv")
    result={"records":len(selected),"expected":len(expected),"missing":len(missing),
        "complete_initial_state_clusters":len(states),"complete_blocks":len(cells),
        "means":{k:float(v) for k,v in task.mean().items()},
        "intervals":clustered_intervals(states,metrics,draws,cfg.seed),
        "estimand":"common-support event-conditioned restarted continuation",
        "source_effect_includes":["geometry","contact phase","arrival time","remaining budget","pending"],
        "natural_start_gap_is_separate":True,"missing_cells_are_not_failures":True}
    atomic_json(output/f"cross_{split}.json",result)
    return result


def input_report(cfg,split,output,draws):
    parent_path=Path(cfg.output_root)/"parents"/f"{split}.json"
    active_parents=[]
    if parent_path.exists():
        cohort=json.loads(parent_path.read_text())
        active_parents=[p for p in cohort["parents"] if p.get("suite") in cfg.suites]
    records=load_episodes(Path(cfg.output_root)/"inputs"/split/"raw")
    records=[r for r in records if r.get("suite") in cfg.suites]
    expected_tuples={(p["parent_id"],r,m,j) for p in active_parents
                     for r in ("ript","sft") for m in ("B0","B1","B2","B3")
                     for j in range(cfg.input_repeats)}
    actual_tuples={(r["parent_id"],r["policy_name"],r["input_mode"],r["repeat"]) for r in records}
    missing_tuples=sorted(expected_tuples-actual_tuples)
    key=["suite","task_id","initial_state_id","parent_id","policy_name","repeat"]
    matched=[]
    missing=list(missing_tuples)
    if not records:
        atomic_json(output/f"missing_inputs_{split}.json",missing)
        return {"status":"no_records","expected":len(expected_tuples),"missing":len(missing)}
    frame=pd.DataFrame(records)
    for ident,g in frame.groupby(key,sort=True):
        modes={r["input_mode"]:r for r in g.to_dict("records")}
        if len(modes)!=len(g):
            raise ValueError("Duplicate input mode")
        absent=sorted({"B0","B1","B2","B3"}-set(modes))
        if absent:
            continue
        for mode,row in modes.items():
            matched.append({**dict(zip(key,ident)),"mode":mode,"success":float(row["success"]),
                            "delta_vs_B0":float(row["success"])-float(modes["B0"]["success"]),
                            "source_pending_completed":row["completion_phase"]=="source_pending_completed"})
    atomic_json(output/f"missing_inputs_{split}.json",missing)
    if not matched:
        return {"status":"no_complete_four_mode_blocks","records":len(records),"missing":len(missing)}
    complete=pd.DataFrame(matched)
    complete.to_csv(output/f"input_pairs_{split}.csv",index=False)
    rows=[]
    for (policy,mode),g in complete.groupby(["policy_name","mode"],sort=True):
        states=g.groupby(["suite","task_id","initial_state_id"])[["success","delta_vs_B0"]].mean().reset_index()
        means=states.groupby(["suite","task_id"])[["success","delta_vs_B0"]].mean().mean()
        rows.append({"policy":policy,"mode":mode,"attempts":len(g),"successes":int(g.success.sum()),
                     "macro_success":float(means.success),"delta_vs_B0":float(means.delta_vs_B0),
                     "intervals":clustered_intervals(states,["success","delta_vs_B0"],draws,cfg.seed),
                     "source_pending_completions":int(g.source_pending_completed.sum())})
    result={"records":len(records),"complete_rows":len(complete),"expected":len(expected_tuples),
            "missing_records":len(missing),
            "incomplete_blocks":len({(p,r,j) for p,r,m,j in missing}),
            "scope":"first_receiver_chunk_only; later observations and queue operate normally",
            "future_information_is_privileged":True,"rows":rows}
    atomic_json(output/f"inputs_{split}.json",result)
    return result


def normal_report(cfg,output,split="eval"):
    from .jobs import evaluation_identity
    records=load_episodes(Path(cfg.output_root)/"evaluations"/"raw")
    records=[r for r in records if r["suite"] in cfg.suites and r["split"]==split]
    suites={s.name:s for s in cfg.revision().suites}
    expected=set()
    for path in sorted((Path(cfg.output_root)/"execution").glob("evaluate_*/jobs.json")):
        payload=json.loads(path.read_text())
        for job in payload["jobs"]:
            if job["kind"]=="evaluate" and job["suite"] in suites and job["split"]==split:
                expected.add(evaluation_identity(suites[job["suite"]],job))
    actual={r["case_id"] for r in records}
    if len(actual)!=len(records):
        raise ValueError("Duplicate normal-start episode identities")
    missing=sorted(expected-actual)
    atomic_json(output/f"missing_normal_{split}.json",missing)
    if not records:
        return {"status":"no_records","expected":len(expected),"missing":len(missing)}
    frame=pd.DataFrame(records)
    frame["restricted_completion"]=frame.apply(lambda r:r["first_success_step"] if r["success"] else r["horizon"],axis=1)
    keys=["suite","task_id","protocol","interface","delay_steps","arm_gain","policy_name"]
    table=frame.groupby(keys,dropna=False).agg(attempts=("success","size"),successes=("success","sum"),
        restricted_steps=("restricted_completion","mean")).reset_index()
    table["success_rate"]=table.successes/table.attempts
    table.to_csv(output/f"normal_conditions_{split}.csv",index=False)
    contrast=[]
    pairkeys=["suite","task_id","protocol","interface","arm_gain","delay_steps","initial_state_id","repeat"]
    two=frame[frame.policy_name.isin(["ript","sft"])]
    for ident,g in two.groupby(pairkeys,dropna=False):
        by={r["policy_name"]:r for r in g.to_dict("records")}
        if set(by)=={"ript","sft"} and len(g)==2:
            contrast.append({**dict(zip(pairkeys,ident)),"G":float(by["ript"]["success"])-float(by["sft"]["success"])})
    if contrast:
        pairs=pd.DataFrame(contrast)
        group=pairkeys[:-3]
        base=pairs[pairs.delay_steps==0].drop(columns="delay_steps").rename(columns={"G":"G0"})
        joined=pairs.merge(base,on=group+["initial_state_id","repeat"],how="left",validate="many_to_one")
        joined["G_minus_G0"]=joined.G-joined.G0
        joined["G_pp"]=100*joined.G
        joined["G_minus_G0_pp"]=100*joined.G_minus_G0
        joined["measured_async_no_synchronous_G0"]=joined.protocol.eq("async_wallclock")
        joined.loc[joined.protocol.eq("async_wallclock"),["G0","G_minus_G0","G_minus_G0_pp"]]=np.nan
        joined.to_csv(output/f"normal_paired_gaps_{split}.csv",index=False)
    return {"records":len(frame),"conditions":len(table),"split":split,
            "expected":len(expected),"missing":len(missing),
            "G_definition":"RIPT minus SFT; G is a proportion, *_pp columns are percentage points",
            "wallclock_latency_is_measured_not_delay_steps":True}


def generate_report(cfg,split="eval",draws=2000):
    output=Path(cfg.output_root)/"reports"
    output.mkdir(parents=True,exist_ok=True)
    results={"cross":cross_report(cfg,split,output,draws),
             "inputs":input_report(cfg,split,output,draws),"normal":normal_report(cfg,output,split)}
    sources=load_episodes(Path(cfg.output_root)/"sources"/split/"raw")
    sources=[s for s in sources if s.get("suite") in cfg.suites]
    if sources:
        pd.DataFrame(sources)[["suite","task_id","initial_state_id","policy_name","repeat","success",
                              "first_success_step","horizon"]].to_csv(output/f"natural_sources_{split}.csv",index=False)
    atomic_json(output/f"summary_{split}.json",results)
    return results
