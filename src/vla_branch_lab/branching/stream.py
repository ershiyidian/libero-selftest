"""Observe a policy's queue/random stream without changing them."""
import copy
import numpy as np


def snapshot(policy):
    generator = policy.generator
    state = generator.get_state().cpu().numpy().copy() if hasattr(generator, 'get_state') else copy.deepcopy(generator.bit_generator.state)
    return {'random_state': state, 'queue': [np.asarray(a).copy() for a in policy.queue],
            'first_call': policy.first_call, 'first_override': copy.deepcopy(getattr(policy, 'first_override', None))}


def equal(left, right):
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return isinstance(right, (tuple, list)) and len(left) == len(right) and all(equal(a,b) for a,b in zip(left,right))
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    return left == right


def synchronize(policy):
    if hasattr(policy, 'synchronize'):
        policy.synchronize()
