from pathlib import Path
import copy
import json
import numpy as np
import torch
import torch.nn.functional as F
from ..io import atomic_json, atomic_npz
from ..plan import seed_for
from ..config import Sampling
from ..feedback.revision_objectives import raw_logits, reference_logits
from ..feedback.targets import categorical_kl
from ..feedback.revision_learning import save_model
from .physics import IMAGE_KEYS, PROPRIO_KEYS
from .config import checkpoint
from ..policies.quest import read_checkpoint, model_state


def check_frozen_modules(teacher_state, student_state):
    teacher = {k: v for k, v in teacher_state.items() if not k.startswith("policy_prior.")}
    student = {k: v for k, v in student_state.items() if not k.startswith("policy_prior.")}
    if teacher.keys() != student.keys():
        raise ValueError("Teacher and student have different frozen module structures")
    for key in teacher:
        if not torch.equal(teacher[key], student[key]):
            raise ValueError(f"Teacher and student frozen weights differ at {key}")


def observation_at(trace, boundary):
    return {key: trace["obs_"+key][boundary].copy() for key in IMAGE_KEYS+PROPRIO_KEYS}


def offset_observation(trace, boundary, offset):
    if offset < 0 or boundary < offset:
        raise ValueError("The requested old image precedes the source")
    result=observation_at(trace,boundary)
    for key in IMAGE_KEYS:
        result[key]=trace["obs_"+key][boundary-offset].copy()
    return result


def make_offset_data(cfg,suite,teacher,split,offsets,teacher_name):
    if not offsets or min(offsets)<0 or max(offsets)>=8 or len(offsets)!=len(set(offsets)):
        raise ValueError("Use distinct offsets in [0,7]")
    if teacher.execution_adapter is not None:
        raise ValueError("Temporal data currently uses the released unconditioned teacher")
    root=Path(cfg.output_root)
    paths=sorted((root/"sources"/split/"raw").glob(f"{suite.name}_*.json"))
    if not paths:
        raise ValueError("Create actual train/validation sources before temporal data")
    teacher_state=model_state(read_checkpoint(checkpoint(cfg,suite,teacher_name)))
    checked_sources=set()
    contexts={d:[] for d in offsets}
    targets,anchors,anchor_tokens,identities,anchor_sources=[],[],[],[],[]
    for path in paths:
        record=json.loads(path.read_text())
        if record["initial_state_id"] not in cfg.states(split):
            raise ValueError("Temporal source is outside the declared split")
        source_path=record["checkpoint_path"]
        if source_path not in checked_sources:
            check_frozen_modules(teacher_state,model_state(read_checkpoint(source_path)))
            checked_sources.add(source_path)
        source_index = cfg.source_policies.index(record["policy_name"])
        with np.load(root/"sources"/split/"trajectories"/(path.stem+".npz"),allow_pickle=False) as z:
            trace={k:z[k] for k in z.files}
        chunks=trace["chunk_steps"]
        chosen=[int(u) for u in chunks if u>=max(offsets) and
                not trace["success_flags"][:int(u)+1].any()]
        for boundary in chosen:
            future=observation_at(trace,boundary)
            # All time offsets share one teacher sample without relabeling; seed encodes source policy identity.
            _,tokens=teacher.propose(future,suite.task_id,
                seed_for(cfg.seed,suite.task_id,record["initial_state_id"],record["repeat"],boundary,source_index,517),
                Sampling(temperature=1.,top_k=0))
            targets.append(tokens)
            identities.append({"source":path.stem,"state":record["initial_state_id"],"boundary":boundary})
            for offset in offsets:
                contexts[offset].append(teacher.context(offset_observation(trace,boundary,offset),
                                                       suite.task_id)[0].cpu().numpy())
        if len(chunks):
            for index in np.unique(np.linspace(0,len(chunks)-1,min(4,len(chunks)),dtype=int)):
                anchors.append(trace["chunk_contexts"][index])
                anchor_tokens.append(trace["chunk_tokens"][index])
                anchor_sources.append(record["policy_name"])
    if not targets or not anchors:
        raise ValueError("No actual temporal supervision or anchor observations")
    for offset in offsets:
        dest=root/"temporal"/split/suite.name/f"offset_{offset}"
        metadata={"split":split,"suite":suite.name,"offset":offset,"teacher":teacher_name,
                  "teacher_checkpoint":str(Path(checkpoint(cfg,suite,teacher_name)).resolve()),
                  "examples":identities,"anchor_sources":sorted(list(set(anchor_sources))),
                  "same_target_support_offsets":list(offsets),
                  "target":"natural teacher sequence at future boundary",
                  "input":"image from boundary-offset, joint/eef/gripper from boundary",
                  "adaptation":"frozen encoder and decoder; train prior only"}
        if dest.with_suffix(".json").exists():
            old=json.loads(dest.with_suffix(".json").read_text())
            if old!=metadata:
                raise ValueError("Different temporal data already exists; use a new root")
        atomic_npz(dest.with_suffix(".npz"),contexts=np.stack(contexts[offset]).astype(np.float32),
            tokens=np.stack(targets).astype(np.int64),anchor_contexts=np.stack(anchors).astype(np.float32),
            anchor_tokens=np.stack(anchor_tokens).astype(np.int64))
        atomic_json(dest.with_suffix(".json"),metadata)
    return {"suite":suite.name,"split":split,"examples":len(targets),"offsets":offsets}


def load_temporal(root,split,suite,offset):
    path=Path(root)/"temporal"/split/suite/f"offset_{offset}"
    metadata=json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    return data,metadata


def train_offset(cfg,rev,suite,job):
    from ..feedback.revision_models import model
    train,tm=load_temporal(cfg.output_root,"train",suite.name,job["offset"])
    val,vm=load_temporal(cfg.output_root,"validation",suite.name,job["offset"])
    if {r["state"] for r in tm["examples"]}&{r["state"] for r in vm["examples"]}:
        raise ValueError("Training and validation temporal states overlap")
    if job["updates"]<1 or job["batch_size"]<1 or job["learning_rate"]<=0 or job["anchor"]<0:
        raise ValueError("Invalid training budget or optimizer settings")
    output=Path(cfg.output_root)/"fits"/f"{suite.name}_{job['name']}"
    if (output/"final.pth").exists():
        raise FileExistsError(output/"final.pth")
    policy=model(rev,suite,checkpoint(cfg,suite,job["initial"]))
    if policy.execution_adapter is not None:
        raise ValueError("Temporal adaptation uses the native QueST prior")
    # Verify strict compatibility between student initial and teacher encoder weights
    teacher_state = model_state(read_checkpoint(tm["teacher_checkpoint"]))
    student_state = model_state(read_checkpoint(checkpoint(cfg, suite, job["initial"])))
    check_frozen_modules(teacher_state, student_state)
    policy.model.eval().requires_grad_(False)
    policy.prior.requires_grad_(True)
    reference=copy.deepcopy(policy.prior).eval()
    optimizer=torch.optim.Adam(policy.prior.parameters(),lr=job["learning_rate"])
    rng=np.random.default_rng(job["seed"])
    order=rng.integers(0,len(train["tokens"]),size=(job["updates"],job["batch_size"]))
    anchor_order=rng.integers(0,len(train["anchor_tokens"]),size=order.shape)
    atomic_npz(output/"schedule.npz",supervision=order,anchors=anchor_order)
    def tensors(data,index,prefix=""):
        return (torch.as_tensor(data[prefix+"contexts"][index],device=policy.device),
                torch.as_tensor(data[prefix+"tokens"][index],device=policy.device))
    def validation_loss():
        total=0.
        with torch.no_grad():
            for start in range(0,len(val["tokens"]),job["batch_size"]):
                c,t=tensors(val,slice(start,start+job["batch_size"]))
                logits=raw_logits(policy.prior,c,t,policy.start_token)
                total+=float(F.cross_entropy(logits.flatten(0,-2),t.flatten()))*len(t)
        return total/len(val["tokens"])
    initial=validation_loss()
    history=[]
    for i in range(job["updates"]):
        c,t=tensors(train,order[i])
        ac,at=tensors(train,anchor_order[i],"anchor_")
        logits=raw_logits(policy.prior,c,t,policy.start_token)
        bc=F.cross_entropy(logits.flatten(0,-2),t.flatten())
        target=reference_logits(reference,ac,at,policy.start_token)
        anchor=categorical_kl(raw_logits(policy.prior,ac,at,policy.start_token),target).mean()
        loss=bc+job["anchor"]*anchor
        if not torch.isfinite(loss):
            raise FloatingPointError("Temporal training loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(policy.prior.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append({"update":i+1,"bc":float(bc.detach()),"anchor":float(anchor.detach()),
                        "gradient_norm":float(norm)})
    metadata={"family":"temporal_offset_prior","options":{**job,"optimizer_seed":job["seed"]},
              "training":tm,"validation":vm,"initial_validation_ce":initial,
              "validation_ce":validation_loss(),"updates":len(history),
              "scope":"QueST temporal-offset prior adaptation, not full VLASH reproduction"}
    save_model(policy,None,output/"final.pth",metadata)
    atomic_json(output/"history.json",history)
    atomic_json(output/"summary.json",metadata)
    return metadata
