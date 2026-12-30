from pathlib import Path
import json
import time
import numpy as np
from ..io import atomic_json, atomic_npz
from .physics import mixed_observation


def proprio(observation):
    return np.r_[observation["robot0_joint_pos"],observation["robot0_eef_pos"],
                 observation["robot0_gripper_qpos"]].astype(np.float64)


def fit_ridge(inputs,targets,regularization):
    if regularization<=0 or len(inputs)<2:
        raise ValueError("Ridge needs positive regularization and at least two actual samples")
    mean=inputs.mean(0)
    scale=inputs.std(0)
    scale[scale<1e-12]=1.
    x=np.c_[(inputs-mean)/scale,np.ones(len(inputs))]
    penalty=np.eye(x.shape[1])*regularization
    penalty[-1,-1]=0.
    weights=np.linalg.solve(x.T@x+penalty,x.T@targets)
    return mean,scale,weights


def predict_delta(features,mean,scale,weights):
    return np.r_[(features-mean)/scale,1.] @ weights


def _samples(cfg,suite,split):
    x,y=[],[]
    for path in sorted((Path(cfg.output_root)/"sources"/split/"raw").glob(f"{suite.name}_*.json")):
        record=json.loads(path.read_text())
        if record["delay_steps"]!=cfg.delay_steps:
            raise ValueError("Predictor sources have a different delay")
        with np.load(path.parent.parent/"trajectories"/(path.stem+".npz"),allow_pickle=False) as z:
            for raw_t in z["chunk_steps"]:
                t=int(raw_t);u=t+cfg.delay_steps
                if t<cfg.delay_steps or u>=len(z["state_history"]):
                    continue
                q=z["obs_robot0_joint_pos"];e=z["obs_robot0_eef_pos"];g=z["obs_robot0_gripper_qpos"]
                x.append(np.r_[q[t],e[t],g[t],z["pending_history"][t].ravel()])
                y.append(np.r_[q[u]-q[t],g[u]-g[t]])
    if not x:
        raise ValueError(f"No real predictor samples: {suite.name}/{split}")
    return np.asarray(x),np.asarray(y)


def fit_forecasters(cfg,regularization=1.):
    if cfg.delay_steps==0:
        raise ValueError("A zero-delay protocol needs no state predictor")
    reports=[]
    for suite in cfg.revision().suites:
        x,y=_samples(cfg,suite,"train")
        vx,vy=_samples(cfg,suite,"validation")
        mean,scale,weights=fit_ridge(x,y,regularization)
        pred=np.stack([predict_delta(f,mean,scale,weights) for f in vx])
        report={"suite":suite.name,"delay_steps":cfg.delay_steps,"train_examples":len(x),
                "validation_examples":len(vx),"ridge":regularization,
                "joint_delta_rmse":float(np.sqrt(np.mean((pred[:,:7]-vy[:,:7])**2))),
                "gripper_delta_rmse":float(np.sqrt(np.mean((pred[:,7:]-vy[:,7:])**2))),
                "zero_change_joint_rmse":float(np.sqrt(np.mean(vy[:,:7]**2))),
                "input":"current joint/eef/gripper and already committed actions",
                "output":"joint/gripper delta; eef recomputed by forward kinematics",
                "images":"remain the actual current images; no generated future image"}
        dest=Path(cfg.output_root)/"forecast"/suite.name
        atomic_npz(dest.with_suffix(".npz"),mean=mean,scale=scale,weights=weights,
                   delay_steps=np.asarray(cfg.delay_steps))
        atomic_json(dest.with_suffix(".json"),report)
        reports.append(report)
    return reports


class ForwardProprio:
    def __init__(self,env,path):
        import mujoco
        with np.load(path,allow_pickle=False) as z:
            self.mean=z["mean"];self.scale=z["scale"];self.weights=z["weights"]
            self.delay=int(z["delay_steps"])
        self.robot=env.env.robots[0]
        sim=env.env.sim
        # Separate MuJoCo data instance used only for forward kinematics; does not step dynamics or access future states.
        self.kinematics_model=sim.model._model
        self.kinematics=mujoco.MjData(self.kinematics_model)
        arm_ids=[sim.model.joint_name2id(name) for name in self.robot.robot_model.joints]
        gripper_ids=[sim.model.joint_name2id(name) for name in self.robot.gripper.joints]
        self.arm_limits=np.array(sim.model.jnt_range[arm_ids],copy=True)
        self.gripper_limits=np.array(sim.model.jnt_range[gripper_ids],copy=True)
        self.seconds=0.;self.calls=0

    def __call__(self,env,observation,queue):
        import mujoco
        if queue.steps==0:
            return observation
        if queue.steps!=self.delay:
            raise ValueError("Predictor horizon differs from the execution queue")
        begun=time.perf_counter()
        feature=np.r_[proprio(observation),queue.snapshot().ravel()]
        delta=predict_delta(feature,self.mean,self.scale,self.weights)
        q=np.asarray(observation["robot0_joint_pos"])+delta[:7]
        g=np.asarray(observation["robot0_gripper_qpos"])+delta[7:]
        q=np.clip(q,self.arm_limits[:,0],self.arm_limits[:,1])
        g=np.clip(g,self.gripper_limits[:,0],self.gripper_limits[:,1])
        data=self.kinematics
        data.qpos[self.robot._ref_joint_pos_indexes]=q
        data.qpos[self.robot._ref_gripper_joint_pos_indexes]=g
        mujoco.mj_kinematics(self.kinematics_model,data)
        future=dict(observation)
        future["robot0_joint_pos"]=q
        future["robot0_gripper_qpos"]=g
        future["robot0_eef_pos"]=data.site_xpos[self.robot.eef_site_id].copy()
        result=mixed_observation(observation,future,"B1")
        self.seconds+=time.perf_counter()-begun;self.calls+=1
        return result
