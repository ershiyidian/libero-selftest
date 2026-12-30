"""Direct LIBERO adapter: deterministic initial states, real success and physics."""
from __future__ import annotations

import os
import random
import time
import numpy as np

from ..assets import benchmark
from ..config import Condition, Experiment
from .perturbations import SlidingFriction


class LiberoEnvironment:
    def __init__(self, cfg: Experiment, task_id: int):
        self.cfg, self.task_id = cfg, task_id
        self.benchmark = benchmark(cfg)
        if not 0 <= task_id < self.benchmark.n_tasks:
            raise ValueError(f"Task {task_id} is outside {cfg.suite}")
        self.task = self.benchmark.get_task(task_id)
        self.initial_states = self.benchmark.get_task_init_states(task_id)
        from libero.libero.envs import OffScreenRenderEnv
        self.env = OffScreenRenderEnv(
            bddl_file_name=self.benchmark.get_task_bddl_file_path(task_id),
            camera_heights=cfg.image_size, camera_widths=cfg.image_size,
            camera_names=["agentview", "robot0_eye_in_hand"],
            control_freq=cfg.control_hz, horizon=cfg.horizon + cfg.settle_steps + 10,
            ignore_done=True, hard_reset=False,
            render_gpu_device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
        self.friction = SlidingFriction(self.env.sim.model)
        self.nominal_light_diffuse = self.env.sim.model.light_diffuse.copy()
        self.action_low, self.action_high = (np.asarray(v) for v in self.env.env.action_spec)
        if self.action_low.shape != (7,):
            raise ValueError("Expected one seven-dimensional Panda OSC_POSE action")
        # Object identifiers come from the task, not a guessed name parser.
        self.objects = sorted(self.env.obj_of_interest)
        self.object_body_ids = {name: int(self.env.env.obj_body_id[name]) for name in self.objects
                                if name in self.env.env.obj_body_id}
        self.contact_body_ids = {}
        model = self.env.sim.model
        for name in self.objects:
            state = self.env.env.object_states_dict[name]
            if state.object_state_type == 'site':
                site = model.site_name2id(name)
                body = int(model.site_bodyid[site])
                if body == 0:
                    # World-coordinate regions lack collision geometry; table contacts must not be attributed to the region.
                    self.contact_body_ids[name] = frozenset()
                    continue
            else:
                body = int(self.env.env.obj_body_id[name])
            descendants = set()
            for candidate in range(model.nbody):
                current = candidate
                while current and current != body:
                    current = int(model.body_parentid[current])
                if current == body:
                    descendants.add(candidate)
            self.contact_body_ids[name] = frozenset(descendants)
        if cfg.recording.objects and len(self.object_body_ids) != len(self.objects):
            raise ValueError("Selected task includes non-body sites; specify body-based tasks for object recording")
        self.finger_sides = {}
        gripper = self.env.robots[0].gripper
        for key, names in gripper.important_geoms.items():
            side = "left" if key.startswith("left_finger") else "right" if key.startswith("right_finger") else None
            if side is not None:
                for name in names:
                    self.finger_sides[name] = side

    def metadata(self) -> dict:
        return {"suite": self.cfg.suite, "task_id": self.task_id, "task_name": self.task.name,
                "language": self.task.language, "initial_state_count": len(self.initial_states),
                "control_hz": self.cfg.control_hz, "objects_of_interest": self.objects}

    def _finite(self):
        for value in (self.env.sim.data.qpos, self.env.sim.data.qvel):
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite simulator position or velocity")

    def state(self) -> np.ndarray:
        return np.asarray(self.env.get_sim_state(), dtype=np.float64).copy()

    def reset(self, state_id: int, seed: int, condition: Condition, *, initial_state=None):
        if initial_state is None and not 0 <= state_id < len(self.initial_states):
            raise ValueError(f"Initial state {state_id} exceeds {len(self.initial_states)} available states")
        state = np.asarray(self.initial_states[state_id] if initial_state is None else initial_state,
                           dtype=np.float64)
        if state.shape != self.state().shape or not np.isfinite(state).all():
            raise ValueError("Initial state does not match the actual simulator state vector")
        started = time.perf_counter()
        self.env.sim.model.light_diffuse[:] = self.nominal_light_diffuse
        self.friction.restore()
        random.seed(seed)
        np.random.seed(seed)
        self.env.seed(seed)
        from robosuite.utils.errors import RandomizationError
        for attempt in range(5):
            try:
                self.env.env.reset()
                break
            except RandomizationError:
                if attempt == 4:
                    raise
        # This returns a refreshed observation AFTER state assignment.
        observation = self.env.set_init_state(state)
        assigned_state = self.state()
        for _ in range(self.cfg.settle_steps):
            observation, _, _, _ = self.env.step(np.zeros(7, dtype=np.float32))
        self._finite()
        if self.env.check_success():
            raise RuntimeError("Task is already successful after initialization; inspect the selected state")
        settled_state = self.state()
        # All conditions start with the same settled state and policy observation.
        friction = self.friction.apply(condition.friction_scale)
        self.env.sim.forward()
        return observation, {"reset_seconds": time.perf_counter() - started,
                             "assigned_state": assigned_state, "initial_state": settled_state,
                             "friction": friction,
                             "initial_contact_friction": self.contact_friction()}

    def clip_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Invalid robot action")
        return np.clip(action, self.action_low, self.action_high)

    def step(self, action):
        observation, reward, terminated, info = self.env.step(action)
        self._finite()
        success = bool(self.env.check_success())
        return observation, success, {"environment_reward": float(reward),
                                      "environment_done": bool(terminated)}

    def contact_friction(self) -> list:
        data = self.env.sim.data
        return [np.asarray(data.contact[i].friction, dtype=np.float64).tolist()
                for i in range(int(data.ncon))]

    def object_poses(self) -> dict:
        data = self.env.sim.data
        return {name: np.concatenate((np.asarray(data.body_xpos[index]),
                                      np.asarray(data.body_xquat[index]))).copy()
                for name, index in self.object_body_ids.items()}

    def contacts(self) -> list[dict]:
        model, data = self.env.sim.model, self.env.sim.data
        found = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            ids = (int(contact.geom1), int(contact.geom2))
            names = [model.geom_id2name(i) or "" for i in ids]
            for side in (0, 1):
                if "gripper" not in names[side].lower() and "finger" not in names[side].lower():
                    continue
                body_id = int(model.geom_bodyid[ids[1 - side]])
                body_name = model.body_id2name(body_id) or ""
                for object_name in self.objects:
                    if body_id not in self.contact_body_ids[object_name]:
                        continue
                    row = {"object": object_name, "body": body_name,
                           "object_position": np.asarray(data.get_body_xpos(body_name)).tolist(),
                           "contact_friction": np.asarray(contact.friction).tolist(),
                           "contact_index": index, "geom_ids": list(ids), "geom_names": names,
                           "contact_position": np.asarray(contact.pos).tolist(),
                           "finger_side": self.finger_sides.get(names[side]),
                           "constraint_active": int(contact.efc_address) >= 0,
                           "efc_address": int(contact.efc_address), "normal_force_n": None}
                    if self.cfg.recording.contact_forces:
                        force = self.contact_wrench(index)
                        row["contact_wrench"] = force.tolist()
                        row["normal_force_n"] = float(force[0])
                    found.append(row)
        return found

    def scene_contacts(self) -> list[dict]:
        """Contacts involving tracked objects, including table/plate/robot geometry.

        This is a read-only geometric/force record, not an inferred support label.
        The normal is stored in MuJoCo's reported contact-frame convention.
        """
        model, data = self.env.sim.model, self.env.sim.data
        tracked = {body: name for name, body in self.object_body_ids.items()}
        def owner(geom):
            body = int(model.geom_bodyid[geom])
            while body:
                if body in tracked:
                    return tracked[body]
                body = int(model.body_parentid[body])
            return None
        result = []
        for index in range(int(data.ncon)):
            c = data.contact[index]; geoms = [int(c.geom1), int(c.geom2)]
            objects = [owner(g) for g in geoms]
            if not any(o is not None for o in objects):
                continue
            row = {'contact_index': index, 'geom_ids': geoms,
                   'geom_names': [model.geom_id2name(g) or '' for g in geoms],
                   'body_names': [model.body_id2name(int(model.geom_bodyid[g])) or '' for g in geoms],
                   'tracked_objects': objects, 'position': np.asarray(c.pos).tolist(),
                   'reported_normal_world': np.asarray(c.frame).reshape(3,3)[0].tolist(),
                   'distance': float(c.dist), 'constraint_active': int(c.efc_address) >= 0,
                   'normal_force_n': None}
            if self.cfg.recording.contact_forces:
                row['normal_force_n'] = float(self.contact_wrench(index)[0])
            result.append(row)
        return result

    def contact_wrench(self, index: int) -> np.ndarray:
        import mujoco
        model, data = self.env.sim.model, self.env.sim.data
        if not 0 <= index < int(data.ncon):
            raise ValueError("Contact index is outside the current simulator contact list")
        force = np.zeros(6, dtype=np.float64)
        # robosuite 1.4 wraps native MuJoCo objects; use the underlying structures.
        mujoco.mj_contactForce(model._model, data._data, index, force)
        if not np.isfinite(force).all():
            raise FloatingPointError("Nonfinite contact wrench")
        return force

    def close(self):
        self.env.close()
