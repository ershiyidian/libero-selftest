from pathlib import Path
import json
import time
import numpy as np
from ..io import atomic_json
from ..plan import seed_for
from ..feedback.revision_runtime import publish_episode, completed_episode
from .physics import restore_source, preview_pending, mixed_observation, IMAGE_KEYS, PROPRIO_KEYS
from .rollout import run_fifo


def read_arrays(path):
    with np.load(path,allow_pickle=False) as values:
        return {k:values[k] for k in values.files}


def selected_cut(chunk_steps,flags,event_step,delay,horizon):
    if event_step is None:
        return None,"target_event_not_reached"
    eligible=np.asarray(chunk_steps)[np.asarray(chunk_steps)>=max(event_step,delay)]
    if not len(eligible):
        return None,"no_new_chunk_after_event"
    cut=int(eligible[0])
    if np.asarray(flags)[:cut+1].any():
        return cut,"success_before_or_at_cut"
    if cut+delay+1>horizon:
        return cut,"no_receiver_action_budget"
    return cut,"selected"


def prepare(cfg,split):
    from .jobs import source_identity
    root=Path(cfg.output_root)/"sources"/split
    parents,coverage=[],[]
    for suite in cfg.revision().suites:
        for state in cfg.states(split):
            for source in cfg.source_policies:
                for repeat in range(cfg.source_repeats):
                    identity=source_identity(suite,source,state,repeat)
                    path=root/"raw"/f"{identity}.json"
                    record=json.loads(path.read_text())
                    arrays=read_arrays(root/"trajectories"/f"{identity}.npz")
                    if record["protocol"]!="command_fifo" or record["delay_steps"]!=cfg.delay_steps:
                        raise ValueError("Parent sources must use the declared FIFO protocol")
                    reached=np.flatnonzero(arrays["target_contact_history"])
                    event_step=int(reached[0]) if len(reached) else None
                    if cfg.event=="fixed_cut":
                        event_step=cfg.fixed_cut
                    cut,reason=selected_cut(arrays["chunk_steps"],arrays["success_flags"],
                                           event_step,cfg.delay_steps,cfg.horizon)
                    coverage.append({"parent_id":identity,"suite":suite.name,"task_id":suite.task_id,
                        "source_policy":source,"source_repeat":repeat,"initial_state_id":state,
                        "event_step":event_step,"cut_step":cut,"reason":reason,
                        "source_success":record["success"],
                        "source_first_success_step":record["first_success_step"]})
                    if reason=="selected":
                        parents.append({"parent_id":identity,"record_path":str(path.resolve()),
                            "trajectory_path":str((root/"trajectories"/f"{identity}.npz").resolve()),
                            "suite":suite.name,"task_id":suite.task_id,"initial_state_id":state,
                            "source_policy":source,"source_repeat":repeat,"event_step":event_step,
                            "cut_step":cut,"event":cfg.event,"delay_steps":cfg.delay_steps,"split":split})
    result=json.loads(json.dumps({"config":cfg.serializable(),"parents":parents,"coverage":coverage,
            "estimand":"event-conditioned restarted continuation, not full-task natural success"}))
    dest=Path(cfg.output_root)/"parents"/f"{split}.json"
    if dest.exists() and json.loads(dest.read_text())!=result:
        raise ValueError("The parent cohort or protocol changed; choose a new output root")
    atomic_json(dest,result)
    return {"sources":len(coverage),"applicable_parents":len(parents),"path":str(dest)}


def evaluate_parent(cfg,suite,env,policy,parent,receiver,repeat,mode,kind):
    from .jobs import checkpoint_identity,policy_label
    record=json.loads(Path(parent["record_path"]).read_text())
    arrays=read_arrays(parent["trajectory_path"])
    cut=parent["cut_step"]
    out=Path(cfg.output_root)/kind/parent["split"]
    identity=f"{parent['parent_id']}_{policy_label(receiver)}_{mode}_r{repeat}"
    spec=json.loads(json.dumps({"parent":parent,"receiver":receiver,"repeat":repeat,"mode":mode,
        "config":cfg.serializable(),"first_chunk_only":True,
        "checkpoint":checkpoint_identity(cfg,suite,receiver)}))
    if completed_episode(out,identity,spec):
        return
    obs,queue=restore_source(env,record,arrays,cut)
    future=obs
    preview_first=None
    preview_seconds=0.
    if kind=="inputs":
        begun=time.perf_counter()
        future,preview_first=preview_pending(env,obs,queue)
        preview_seconds=time.perf_counter()-begun
        obs,queue=restore_source(env,record,arrays,cut)
    chosen=mixed_observation(obs,future,mode)
    seed=seed_for(cfg.seed,parent["task_id"],parent["initial_state_id"],
                  parent["source_repeat"],repeat,991)
    summary,trace=run_fifo(env,policy,obs,queue,task=suite.task_id,target=suite.movable_object,
        start=cut,horizon=cfg.horizon,policy_seed=seed,first_observation=chosen,
        history=arrays["applied_actions"][:cut],images=False)
    first=summary["first_success_step"]
    phase=("not_completed" if first is None else "source_pending_completed"
           if first<=cut+cfg.delay_steps else "receiver_applied_completed")
    summary.update(case_id=identity,parent_id=parent["parent_id"],suite=suite.name,task_id=suite.task_id,
        initial_state_id=parent["initial_state_id"],source_policy=parent["source_policy"],
        source_repeat=parent["source_repeat"],policy_name=receiver,repeat=repeat,input_mode=mode,
        protocol="command_fifo_fork",delay_steps=cfg.delay_steps,condition=mode,
        first_receiver_applied_boundary=cut+cfg.delay_steps+1,completion_phase=phase,
        preview_steps=cfg.delay_steps if kind=="inputs" else 0,preview_seconds=preview_seconds,
        preview_first_success_boundary=None if preview_first is None else cut+preview_first,
        privileged_future_input=mode!="B0",restart_rng=True,input_scope="first_receiver_chunk_only",
        parent_replay_steps=cut*(2 if kind=="inputs" else 1),policy_seed=seed)
    for key in IMAGE_KEYS+PROPRIO_KEYS:
        trace["decision_"+key]=np.asarray(chosen[key]).copy()
        trace["current_"+key]=np.asarray(obs[key]).copy()
        if kind=="inputs":
            trace["future_"+key]=np.asarray(future[key]).copy()
    publish_episode(out,identity,summary,trace,spec)


def replay_check(env,parent):
    record=json.loads(Path(parent["record_path"]).read_text())
    arrays=read_arrays(parent["trajectory_path"])
    cut=parent["cut_step"]
    obs,queue=restore_source(env,record,arrays,cut)
    from ..branching.core import execute
    count=min(8,len(arrays["applied_actions"])-cut)
    for step in range(cut,cut+count):
        obs,_,_,_,applied=execute(env,queue,arrays["proposed_actions"][step])
        if not np.array_equal(applied,arrays["applied_actions"][step]):
            raise AssertionError("Replayed applied action differs")
        if not np.allclose(env.state(),arrays["state_history"][step+1],rtol=0,atol=1e-7):
            raise AssertionError("Replayed physical state differs")
    return {"parent_id":parent["parent_id"],"cut_step":cut,"checked_followup_steps":count,"matches":True}
