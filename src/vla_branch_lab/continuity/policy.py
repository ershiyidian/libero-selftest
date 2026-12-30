"""Switch once, at an existing chunk boundary, without touching physical commands."""
from __future__ import annotations
import time
import numpy as np


class SwitchingPolicy:
    def __init__(self, policies, method, context_policy=None):
        self.policies = policies  # role -> independent policy object, even for a self-switch
        self.method = method
        self.context_policy = context_policy
        self.active = policies['initial']
        self.model, self.device = self.active.model, self.active.device
        self.entry_source_name = None
        self.reset_logs()

    @property
    def prior(self):
        return self.active.prior

    @property
    def first_call(self):
        return self.active.first_call

    @first_call.setter
    def first_call(self, value):
        self.active.first_call = value

    def reset_logs(self):
        self.switched_at = None
        self.owners, self.contexts = [], []
        self.extra_context_seconds = 0.0
        self.extra_context_calls = 0

    def reset(self, seed, sampling, first_override=None):
        for policy in self.policies.values():
            policy.reset(seed, sampling, first_override)
        self.active = self.policies['initial']
        self.reset_logs()

    def warmup(self, obs, task, count):
        for policy in self.policies.values():
            policy.warmup(obs, task, count)

    def act(self, observation, task_id, step):
        due = self.method.switch_step
        if due is not None and self.switched_at is None and step >= due:
            if self.active.queue:
                raise RuntimeError('Switch would truncate a previously issued action chunk')
            receiver = self.policies['receiver']
            # Copy the stream, rather than reseeding. A self-switch reproduces native sampling.
            receiver.generator.set_state(self.active.generator.get_state().clone())
            receiver.queue.clear()
            receiver.first_call = self.active.first_call
            receiver.first_override = self.active.first_override
            receiver.sampling = self.active.sampling
            self.active = receiver
            self.switched_at = step
        action, chunk = self.active.act(observation, task_id, step)
        if chunk is not None:
            owner = self.method.initial if self.switched_at is None else self.method.receiver
            self.owners.append(owner)
            if self.context_policy is not None:
                if self.context_policy is self.active:
                    context = chunk.context.copy()
                else:
                    self.context_policy.synchronize()
                    begin = time.perf_counter()
                    context = self.context_policy.context(observation, task_id)[0].cpu().numpy().copy()
                    self.context_policy.synchronize()
                    self.extra_context_seconds += time.perf_counter() - begin
                    self.extra_context_calls += 1
                self.contexts.append(context)
        return action, chunk

    def annotate(self, episode, context_name=None):
        episode.summary.update({
            'record_kind': 'switch_episode', 'method': self.method.name,
            'initial_policy': self.method.initial, 'receiver_policy': self.method.receiver,
            'requested_switch_step': self.method.switch_step, 'actual_switch_step': self.switched_at,
            'switch_count': int(self.switched_at is not None),
            'rng_transfer': 'copy_at_boundary', 'command_queue_preserved': True,
            'composed_plan': self.method.receiver is not None,
            'context_checkpoint': context_name,
            'extra_context_calls': self.extra_context_calls,
            'extra_context_seconds': self.extra_context_seconds,
        })
        episode.trace['chunk_policy_names'] = np.asarray(self.owners, dtype='U128')
        if self.contexts:
            episode.trace['student_contexts'] = np.stack(self.contexts)
        return episode
