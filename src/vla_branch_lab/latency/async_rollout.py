from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from ..branching.core import copy_obs, execute
from ..config import Sampling
from ..envs.perturbations import ActionDelay
from .rollout import ObservedTrace


def append_plan(queue, actions, call_index, observation_step):
    if np.asarray(actions).shape != (8, 7):
        raise ValueError("An executed action chunk must contain eight seven-dimensional actions")
    queue.extend((a.copy(), call_index, observation_step) for a in actions)


@torch.no_grad()
def generate(policy, observation, task):
    from ..policies.sampling import sample_skills
    begun=time.perf_counter()
    context_tensor = policy.context(observation, task)
    context = context_tensor[0].detach().cpu().numpy()
    sampled = sample_skills(policy.prior, context_tensor, policy.start_token, policy.length,
                            1.0, 0, policy.generator)
    actions = policy.model.autoencoder.decode_actions(sampled.tokens)[0].float().detach().cpu().numpy()
    if actions.shape != (32, 7) or not np.isfinite(actions).all():
        raise FloatingPointError("Invalid proposal from QueST decoder")
    tokens = sampled.tokens[0].detach().cpu().numpy()
    return {"actions": actions.copy(), "tokens": tokens.copy(), "context": context.copy(),
            "started": begun, "ended": time.perf_counter()}


def run_async(env,policy,obs,*,task,target,horizon,policy_seed,lead_steps=2,
              compute_steps=2,clock_mode="simulated",gain=1.,images=False):
    if clock_mode not in ("simulated","wallclock") or not 0<=lead_steps<8 or not 0<=compute_steps<8:
        raise ValueError("Unknown clock mode or unsupported action horizon")
    if not np.isfinite(gain) or gain<=0:
        raise ValueError("Arm gain must be finite and positive")
    if policy.execution_adapter is not None:
        raise ValueError("The asynchronous baseline requires an unconditioned native prior")
    policy.reset(policy_seed,Sampling(temperature=1.,top_k=0))
    zero=ActionDelay(0)
    trace=ObservedTrace(env,obs,zero,target,images)
    origin=time.perf_counter()
    queue=deque()
    completed=[]
    timings=[]

    def register(observation,step):
        index=len(timings)
        timings.append({"call_index":index,"observation_step":step,
            "observation_wall_seconds":time.perf_counter()-origin,
            "compute_start_step":step,"compute_start_wall_seconds":None,
            "compute_end_step":None,"compute_end_wall_seconds":None,
            "first_action_effect_boundary":None,"first_action_effect_wall_seconds":None,
            "compute_end_step_is_poll_boundary":clock_mode=="wallclock"})
        return index,copy_obs(observation)

    def finish(index,payload,step,enqueue):
        timing=timings[index]
        timing["compute_start_wall_seconds"]=payload["started"]-origin
        timing["compute_end_wall_seconds"]=payload["ended"]-origin
        timing["compute_end_step"]=step
        trace.base.policy_seconds+=payload["ended"]-payload["started"]
        completed.append((index,payload))
        if enqueue:
            append_plan(queue,payload["actions"][:8],index,timing["observation_step"])

    first=0 if env.env.check_success() else None
    prefill=0.
    if first is None:
        index,image=register(obs,0)
        payload=generate(policy,image,task)
        finish(index,payload,0,True)
        prefill=payload["ended"]-payload["started"]
    control_origin=time.perf_counter()
    executor=ThreadPoolExecutor(max_workers=1) if clock_mode=="wallclock" else None
    pending=None
    step=0
    underruns=0
    late_cycles=0
    ages=[]
    action_calls=[]
    unused_wait=0.
    try:
        while step<horizon and first is None:
            if clock_mode=="wallclock":
                remaining=control_origin+step/20.-time.perf_counter()
                if remaining>0:
                    time.sleep(remaining)
                elif remaining < -1/20.:
                    late_cycles+=1
            if pending is not None:
                ready=(step>=pending["ready_step"] if clock_mode=="simulated" else pending["future"].done())
                if ready:
                    payload=pending["payload"] if clock_mode=="simulated" else pending["future"].result()
                    finish(pending["index"],payload,step,True)
                    pending=None
            if pending is None and len(queue)<=lead_steps:
                index,image=register(obs,step)
                if clock_mode=="simulated":
                    pending={"index":index,"ready_step":step+compute_steps,
                             "payload":generate(policy,image,task)}
                    if compute_steps==0:
                        finish(index,pending["payload"],step,True)
                        pending=None
                else:
                    pending={"index":index,"future":executor.submit(generate,policy,image,task)}
            if queue:
                command,index,observed_step=queue.popleft()
                age=step-observed_step
            else:
                # Explicit queue-exhaustion protocol: hold zero delta without substituting actions from another model.
                command=np.zeros(7,np.float32)
                index=-1;age=-1
                underruns+=1
            command=command.copy();command[:6]*=gain
            begun=time.perf_counter()
            new_obs,success,_,_,applied=execute(env,zero,command)
            trace.base.environment_seconds+=time.perf_counter()-begun
            trace.base.record(env,zero,command,applied,success,None,None)
            trace.append_observation(env,new_obs)
            if index>=0 and timings[index]["first_action_effect_boundary"] is None:
                timings[index]["first_action_effect_boundary"]=step+1
                timings[index]["first_action_effect_wall_seconds"]=time.perf_counter()-origin
            ages.append(age);action_calls.append(index)
            obs=new_obs;step+=1
            if success:
                first=step
    finally:
        if executor is not None:
            begun=time.perf_counter()
            executor.shutdown(wait=True,cancel_futures=False)
            unused_wait=time.perf_counter()-begun
    if pending is not None:
        payload=pending["payload"] if clock_mode=="simulated" else pending["future"].result()
        finish(pending["index"],payload,step,False)
    completed.sort(key=lambda item:item[0])
    arrays=trace.arrays()
    arrays["chunk_steps"]=np.asarray([timings[i]["observation_step"] for i,_ in completed],dtype=np.int64)
    if completed:
        arrays["chunk_tokens"]=np.stack([p["tokens"] for _,p in completed])
        arrays["chunk_contexts"]=np.stack([p["context"] for _,p in completed])
        arrays["student_contexts"]=arrays["chunk_contexts"].copy()
        arrays["chunk_action_predictions"]=np.stack([p["actions"] for _,p in completed])
    arrays["action_observation_ages"]=np.asarray(ages,dtype=np.int64)
    arrays["action_call_indices"]=np.asarray(action_calls,dtype=np.int64)
    return {"success":first is not None,"first_success_step":first,"start_step":0,
        "horizon":horizon,"total_steps":step,"restricted_steps":first if first is not None else horizon,
        "policy_calls":len(timings),"policy_seconds":trace.base.policy_seconds,
        "environment_seconds":trace.base.environment_seconds,"timings":timings,"arm_gain":gain,
        "control_representation":"relative_osc","tail_steps":0,"clock_mode":clock_mode,
        "lead_steps":lead_steps,"compute_steps":compute_steps if clock_mode=="simulated" else None,
        "underrun_steps":underruns,"late_control_cycles":late_cycles,
        "initial_prefill_seconds":prefill,"final_future_join_seconds":unused_wait,
        "wall_seconds":time.perf_counter()-origin,
        "prefill_precedes_control_clock":True,
        "clock_definition":"prescribed simulated availability" if clock_mode=="simulated" else "paced simulation with actual concurrent inference",
        "actual_model_failure_is_propagated":True},arrays
