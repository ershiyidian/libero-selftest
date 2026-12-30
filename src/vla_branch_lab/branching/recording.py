"""Read-only suffix measurements shared by live execution and action replay."""
import numpy as np
from ..envs.events import ObjectEvents


class SuffixRecorder:
    def __init__(self, env, settings, control_hz):
        self.env=env;self.control_hz=control_hz
        self.events=ObjectEvents(env.object_poses(),settings)
        self.contacts=[];self.gripper=[]

    def update(self, observation):
        contacts=self.env.contacts();step=len(self.gripper)+1
        self.events.update(step,self.env.object_poses(),contacts)
        self.contacts.append({'step':step,'contacts':contacts,'scene_contacts':self.env.scene_contacts()})
        self.gripper.append(np.asarray(observation['robot0_gripper_qpos']).copy())

    def summary(self):
        return {**self.events.summary(),'contact_events':self.contacts,
                'object_height_reference':'fork boundary, not original episode',
                'object_recording_scope':'suffix only; read-only privileged diagnostics'}

    def arrays(self):
        return {**self.events.arrays(self.control_hz),'gripper_qpos':np.stack(self.gripper)}
