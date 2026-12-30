from pathlib import Path
from collections import Counter
import random
import numpy as np

from .io import read_json, write_json


def inspect(env):
    native=env.env.env
    sim=env.env.sim
    rows=[]
    regions=native.parsed_problem["regions"]
    for predicate in native.parsed_problem["initial_state"]:
        row={"predicate":predicate,"holds":bool(native._eval_predicate(predicate)),
             "required_attached_relation":False}
        if len(predicate)==3 and predicate[2] in native.object_sites_dict:
            site=native.object_sites_dict[predicate[2]]
            parent=site.parent_name
            if parent in native.obj_body_id and predicate[1] in native.obj_body_id:
                body=native.obj_body_id[predicate[1]]
                site_pos=sim.data.get_site_xpos(predicate[2]).copy()
                position=sim.data.body_xpos[body].copy()
                rotation=sim.data.get_site_xmat(predicate[2]).reshape(3,3)
                row.update(required_attached_relation=True,parent=parent,
                           position=position.tolist(),site_position=site_pos.tolist(),
                           site_local_object_center=(rotation.T@(position-site_pos)).tolist(),
                           site_half_size=sim.model.site_size[sim.model.site_name2id(predicate[2])].tolist())
        rows.append(row)
    positions={name:sim.data.body_xpos[body].tolist() for name,body in native.obj_body_id.items()}
    return {"relations":rows,"object_positions":positions,
            "finite":bool(np.isfinite(env.state()).all()),
            "attached_relations_hold":all(r["holds"] for r in rows if r["required_attached_relation"]),
            "scope":"Records all task predicates; auxiliary region relations are evaluated separately. Narrow tabletop region predicates alone do not serve as failure labels."}


def generate(project,spec,tasks=None,count=None,output=None,family="quest",gpu=0):
    from vla_branch_lab.latency.causal_plan import load_causal
    from vla_branch_lab.latency.initial_states import generate_states
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.runtime import select_gpu
    prepare_runtime(); select_gpu(gpu)
    cfg=(read_json(project/spec['official']['oft_source_definition'])['config'] if family=='oft'
         else load_causal(project/spec["source_config"]))
    item=spec["corrected"]
    cfg.update(state_root=str(output or project/item["oft_state_root" if family=='oft' else "state_root"]),seed=item["seed"],
               screen_count=0,confirm_count=item["oft_confirm_count" if family=='oft' else "confirm_count"] if count is None else count,
               sampler_revision=item["sampler_revision"])
    selected=item["affected_tasks"] if tasks is None else tasks
    manifests=[]
    for t in selected:
        task={"suite":"libero_spatial","task_id":t,"role":"control"}
        result=generate_states(cfg,task)
        manifests.append({"task":t,"counts":dict(Counter(r["status"] for r in result["attempts"]))})
    write_json(Path(cfg["state_root"])/"generation_summary.json",{"tasks":manifests,"config":cfg})
    return {"tasks":manifests,"state_root":cfg["state_root"]}


def audit(project,roots,output,tasks=None,count=None,gpu=0):
    from vla_branch_lab.config import Condition
    from vla_branch_lab.latency.causal_plan import load_causal
    from vla_branch_lab.latency.initial_states import environment_config
    from vla_branch_lab.envs.libero import LiberoEnvironment
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.runtime import select_gpu
    prepare_runtime(); select_gpu(gpu)
    cfg=load_causal(project/"configs/latency_causal/quest.yaml")
    summaries=[]
    output.mkdir(parents=True,exist_ok=True)
    for source_number,root in enumerate(roots):
        for manifest_path in sorted(root.glob("*/manifest.json")):
            manifest=read_json(manifest_path)
            settings=manifest["settings"]
            if tasks is not None and settings["task_id"] not in tasks:
                continue
            task={"suite":settings["suite"],"task_id":settings["task_id"],"role":"control"}
            local={**cfg,"settle_steps":settings["settle_steps"],"seed":settings["seed"]}
            destination=output/f"source_{source_number}"/manifest_path.parent.name
            env=LiberoEnvironment(environment_config(local,task),task["task_id"])
            try:
                attempts=[r for r in manifest["attempts"] if r["status"]=="ready"]
                if count is not None:
                    attempts=attempts[:count]
                checked=[]
                for row in attempts:
                    target=destination/f"state_{row['state_id']:04d}.json"
                    if target.exists():
                        result=read_json(target)
                        if result["source"]!=str((manifest_path.parent/row["file"]).resolve()):
                            raise ValueError("Semantic check output belongs to a different initial state")
                    else:
                        with np.load(manifest_path.parent/row["file"],allow_pickle=False) as data:
                            # Restore the seed's static scene before loading the saved dynamic state.
                            env.reset(row['state_id'],row['seed'],Condition('initial_semantics'),
                                      initial_state=data['initial_state'])
                            stages={}
                            for name in ("initial_state","settled_state"):
                                env.env.set_init_state(data[name])
                                stages[name]=inspect(env)
                            if settings.get('family')=='oft' or settings['settle_steps']==0:
                                for _ in range(10):
                                    env.env.step(np.array([0,0,0,0,0,0,-1],dtype=np.float32))
                                stages['native_oft_initialization']=inspect(env)
                        result={"source":str((manifest_path.parent/row["file"]).resolve()),
                                "state_id":row["state_id"],"stages":stages,
                                "contract":"restored_static_context_v2"}
                        write_json(target,result)
                    checked.append(result)
                summaries.append({"source":str(manifest_path),"task":task,"checked":len(checked),
                    "full_requested":count is None,
                    "initial_attached_pass":sum(r["stages"]["initial_state"]["attached_relations_hold"] for r in checked),
                    "settled_attached_pass":sum(r["stages"]["settled_state"]["attached_relations_hold"] for r in checked),
                    "settled_attached_invalid_ids":[r["state_id"] for r in checked if not r["stages"]["settled_state"]["attached_relations_hold"]],
                    "oft_native_checked":sum('native_oft_initialization' in r['stages'] for r in checked),
                    "oft_native_attached_pass":sum(r['stages'].get('native_oft_initialization',{}).get('attached_relations_hold',False) for r in checked)})
                write_json(output/"summary.json",{"tasks":summaries,"extra_settle_steps":0})
            finally:
                env.close()
    return {"tasks":summaries,"extra_settle_steps":0,
            "scope":"Restores raw and post-initialization states without extra idle stepping or filtering by policy success."}
