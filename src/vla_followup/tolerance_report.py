from pathlib import Path
from collections import defaultdict
import csv
import json
import numpy as np

from .io import read_json, write_json
from .reporting import evidence
from .records import load_records


def collect(project, spec, seed):
    root = project / spec["output_root"] / f"seed_{seed}"
    records = {}
    coverage = []
    for stage in ("repair", "sides", "native"):
        if seed == 0 and stage == "native":
            continue
        sources=sorted((root/stage).rglob("definition.json"))
        if not sources:
            coverage.append({"stage": stage, "defined": False})
            continue
        for definition in sources:
            _, rows, status = evidence(definition.parent)
            coverage.append({"stage":stage,"source":str(definition.parent),**status})
            for row in rows:
                if row["case_id"] in records:
                    raise ValueError("Checkpoint case was executed multiple times; select a unique evaluation directory")
                records[row["case_id"]] = row
    if seed == 0:
        for task in spec["tasks"]:
            base = project / "outputs/latency_followup/B_curve" / f"task_{task}"
            _, rows, status = evidence(base)
            coverage.append({"stage":f"native_reused_task_{task}","source":str(base),**status})
            for row in rows:
                if row["condition_name"] == "R0":
                    if row["case_id"] in records:
                        raise ValueError("Both new and historical results exist for the native interface")
                    records[row["case_id"]] = row
    return list(records.values()), coverage


def interval(x, rng):
    x = np.asarray(x, dtype=float)
    boot = x[rng.integers(len(x), size=(10000, len(x)))].mean(1) * 100
    return {"effect_pp": float(100*x.mean()),
            "ci95_pp": np.quantile(boot, [.025, .975]).tolist(),
            "ci90_pp": np.quantile(boot, [.05, .95]).tolist(), "n": len(x)}


def report(project: Path, spec: dict, seed: int):
    rows, coverage = collect(project, spec, seed)
    root = project / spec["output_root"] / f"seed_{seed}" / "report"
    root.mkdir(parents=True, exist_ok=True)
    cells = defaultdict(dict)
    for row in rows:
        key = (row["task_id"], row["policy_name"], row["condition_name"], row["delay_steps"])
        initial = row["initial_state_id"]
        if initial in cells[key]:
            raise ValueError("Duplicate initial state in the same cell")
        cells[key][initial] = row
    ids = list(range(spec["first_state"], spec["first_state"] + spec["state_count"]))
    summaries, contrasts, curves = [], [], []
    rng = np.random.default_rng(2026100507)
    for key, cell in sorted(cells.items()):
        for deadline in spec["deadlines"]:
            available = [cell[i] for i in ids if i in cell and cell[i]["horizon"] >= deadline]
            success = sum(r["first_success_step"] is not None and r["first_success_step"] <= deadline
                          for r in available)
            restricted = [min(r["first_success_step"] if r["first_success_step"] is not None else deadline, deadline)
                          for r in available]
            summaries.append(dict(task=key[0], role=key[1], control=key[2], delay=key[3],
                                  deadline=deadline, n=len(available), successful=success,
                                  success_rate=success/len(available) if available else None,
                                  restricted_mean_steps=float(np.mean(restricted)) if restricted else None,
                                  expected=spec["state_count"], complete=len(available)==spec["state_count"]))
        eligible = [cell[i] for i in ids if i in cell and cell[i]["horizon"]>=spec["horizon"]]
        steps=list(range(spec["horizon"]+1))
        curves.append(dict(task=key[0],role=key[1],control=key[2],delay=key[3],n=len(eligible),
                           steps=steps,successes=[sum(r["first_success_step"] is not None and
                           r["first_success_step"]<=t for r in eligible) for t in steps]))

    def estimate(name, task, update, deadline, terms):
        missing = []
        vectors = []
        for role, control, d, sign in terms:
            cell=cells.get((task,role,control,d),{})
            absent=[i for i in ids if i not in cell or cell[i]["horizon"]<deadline]
            if absent:
                missing.append({"role":role,"control":control,"delay":d,"initials":absent})
            else:
                vectors.append(sign*np.array([cell[i]["first_success_step"] is not None and
                    cell[i]["first_success_step"]<=deadline for i in ids],dtype=float))
        result=dict(test=name,task=task,update=update,deadline=deadline,available=not missing)
        if missing:
            result["missing"]=missing
        else:
            for initial in ids:
                references=[cells[(task,role,control,d)][initial] for role,control,d,_ in terms]
                if len({(r["policy_seed"],r.get("environment_seed")) for r in references}) != 1:
                    raise ValueError("Policy or environment seeds differ for the same initial state; cannot compute paired differences")
            # Resample all four cell differences per initial state jointly to preserve pairing across conditions.
            result.update(interval(np.sum(vectors,axis=0),rng))
            result["equivalent_within_5pp"]=result["ci90_pp"][0]>-5 and result["ci90_pp"][1]<5
        contrasts.append(result)

    for task in spec["tasks"]:
        delay=spec["delays"][task]
        early=f"d0_s{seed:03d}_u005"
        late=f"d0_s{seed:03d}_u020"
        for deadline in spec["deadlines"]:
            for update in spec["updates"]:
                current=f"d0_s{seed:03d}_u{update:03d}"
                estimate("H1_native_alpha_extra_vs_u5",task,update,deadline,
                         [(current,"R0",0,1),(current,"C1",0,-1),(early,"R0",0,-1),(early,"C1",0,1)])
                for method in ("R0","C1","C2"):
                    native = "R0" if method=="C2" else method
                    estimate(f"H3_fixed_{method}_extra_vs_u5",task,update,deadline,
                             [(current,native,0,1),(current,method,delay,-1),
                              (early,native,0,-1),(early,method,delay,1)])
                estimate("H3_conditional_alpha_extra_vs_u5",task,update,deadline,
                         [(current,"R0",0,1),(current,"C1",delay,-1),
                          (early,"R0",0,-1),(early,"C1",delay,1)])
            for gain in spec["physical_gains"]:
                control=f"PHYS{round(gain*100):03d}"
                estimate(f"H2_local_{control}_extra_u20_vs_u5",task,20,deadline,
                         [(late,"R0",0,1),(late,control,0,-1),(early,"R0",0,-1),(early,control,0,1)])
    payload={"coverage":coverage,"cells":summaries,"contrasts":contrasts,"curves":curves,
             "scope":"Single training path with fixed within-task initial-state pairing; H2 probes local sensitivity rather than full tolerance width.",
             "definitions":{"C1":"0.6 scaling on 6-DoF arm delta prior to submission; native input clipping unchanged.",
                            "PHYS080/120":"Scale 6-DoF arm physical delta after native input clipping and meter/radian mapping.",
                            "H3_conditional":"Use native amplitude at zero delay and C1 scaling under nonzero delay."}}
    write_json(root/"results.json",payload)
    for name, data in (("cells",summaries),("contrasts",contrasts)):
        fields=sorted(set().union(*(r.keys() for r in data)))
        with (root/f"{name}.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                              for k,v in row.items()} for row in data)
    return {"output":str(root),"records":len(rows),"available_contrasts":sum(r["available"] for r in contrasts),
            "missing_contrasts":sum(not r["available"] for r in contrasts)}


def table_report(source: Path, deadlines: list[int]) -> dict:
    from .reporting import paired
    definition, rows, coverage = evidence(source)
    destination=source/"report"
    destination.mkdir(parents=True,exist_ok=True)
    cells=defaultdict(dict)
    for row in rows:
        key=(row["suite"],row["task_id"],row["policy_name"],row["condition_name"],row["delay_steps"])
        if row["initial_state_id"] in cells[key]:
            raise ValueError("Duplicate initial state in main table")
        cells[key][row["initial_state_id"]]=row
    summaries, comparisons, penalties=[],[],[]
    rng=np.random.default_rng(2026100511)
    for key, values in sorted(cells.items()):
        for deadline in deadlines:
            selected=[r for r in values.values() if r["horizon"]>=deadline]
            successes=sum(r["first_success_step"] is not None and r["first_success_step"]<=deadline for r in selected)
            times=[min(deadline,r["first_success_step"]) if r["first_success_step"] is not None else deadline for r in selected]
            summaries.append(dict(suite=key[0],task=key[1],role=key[2],control=key[3],delay=key[4],
                                  deadline=deadline,n=len(selected),successes=successes,
                                  restricted_mean_steps=float(np.mean(times)) if times else None))
    tasks={(r["suite"],r["task_id"]) for r in rows}
    for suite,task in sorted(tasks):
        for delay in (0,2,4):
            for deadline in deadlines:
                for role in ("sft","ript"):
                    for left,right in (("C1","R0"),("C2","R0"),("C1","C2")):
                        def select(name,d):
                            if name=="C2" and d==0:
                                name="R0"
                            return {i:r for i,r in cells.get((suite,task,role,name,d),{}).items() if r["horizon"]>=deadline}
                        a,b=select(left,delay),select(right,delay)
                        comparisons.append(dict(suite=suite,task=task,role=role,left=left,right=right,
                                                delay=delay,**paired(a,b,deadline)))
                if delay==0:
                    continue
                for method in ("R0","C1","C2","conditional06"):
                    native="R0" if method in ("R0","C2","conditional06") else "C1"
                    delayed="C1" if method=="conditional06" else method
                    definitions=[("ript",native,0,1),("ript",delayed,delay,-1),
                                 ("sft",native,0,-1),("sft",delayed,delay,1)]
                    groups=[{i:r for i,r in cells.get((suite,task,role,name,d),{}).items() if r["horizon"]>=deadline}
                            for role,name,d,sign in definitions]
                    common=set.intersection(*(set(g) for g in groups))
                    record=dict(suite=suite,task=task,control=method,delay=delay,deadline=deadline,
                                available=bool(common),n=len(common),paired_complete=all(set(g)==common for g in groups))
                    if common:
                        values=[]
                        for initial in sorted(common):
                            if len({(g[initial]["policy_seed"],g[initial].get("environment_seed")) for g in groups})!=1:
                                raise ValueError("Paired seeds inconsistent across main-table four-cell design")
                            values.append(sum(sign*int(g[initial]["first_success_step"] is not None and
                                    g[initial]["first_success_step"]<=deadline)
                                    for g,(_,_,_,sign) in zip(groups,definitions)))
                        record.update(interval(values,rng))
                    penalties.append(record)
    interactions=[]
    for suite,task in sorted(tasks):
        for delay in (2,4):
            for deadline in deadlines:
                definitions=[
                    ("ript","C1",delay,1),("ript","C1",0,-1),
                    ("ript","R0",delay,-1),("ript","R0",0,1),
                    ("sft","C1",delay,-1),("sft","C1",0,1),
                    ("sft","R0",delay,1),("sft","R0",0,-1),
                ]
                groups=[{i:r for i,r in cells.get((suite,task,role,name,d),{}).items()
                         if r["horizon"]>=deadline} for role,name,d,_ in definitions]
                common=set.intersection(*(set(group) for group in groups))
                record={"suite":suite,"task":task,"delay":delay,"deadline":deadline,
                        "available":bool(common),"n":len(common),
                        "definition":"RIPT amplitude-delay interaction minus SFT interaction"}
                if common:
                    values=[]
                    for initial in sorted(common):
                        if len({(group[initial]["policy_seed"],group[initial].get("environment_seed"))
                                for group in groups})!=1:
                            raise ValueError("Paired seeds inconsistent for amplitude-delay interaction")
                        values.append(sum(sign*int(group[initial]["first_success_step"] is not None and
                            group[initial]["first_success_step"]<=deadline)
                            for group,(_,_,_,sign) in zip(groups,definitions)))
                    record.update(interval(values,rng))
                interactions.append(record)
    interaction_macro=[]
    buckets=defaultdict(list)
    for row in interactions:
        if row["available"]:
            buckets[(row["suite"],row["delay"],row["deadline"])].append(row["effect_pp"]/100)
    for key,values in sorted(buckets.items()):
        interaction_macro.append({"suite":key[0],"delay":key[1],"deadline":key[2],
                                  "tasks":len(values),**interval(values,rng)})
    result={"coverage":coverage,"cells":summaries,"pairs":comparisons,"penalties":penalties,
            "amplitude_delay_interactions":interactions,
            "amplitude_delay_interaction_macro":interaction_macro,
            "protocol":definition["source"],"scope":"Per-task pairing; official fixed initial states and newly sampled initial states reported separately."}
    write_json(destination/"results.json",result)
    for name, items in (("cells",summaries),("pairs",comparisons),("penalties",penalties),
                        ("amplitude_delay_interactions",interactions),
                        ("amplitude_delay_interaction_macro",interaction_macro)):
        columns=sorted(set().union(*(r.keys() for r in items))) if items else []
        with (destination/f"{name}.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader()
            writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in items)
    return {"output":str(destination),"records":len(rows),"complete":coverage["complete"]}
