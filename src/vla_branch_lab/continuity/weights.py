"""Prior-only export and a fixed weight interpolation control."""
from pathlib import Path
import torch
from ..policies.quest import read_checkpoint, model_state
from ..training.trainer import save_torch

PREFIX = 'policy_prior.'


def interpolate_states(base, adapted, coefficient):
    if not 0 <= coefficient <= 1:
        raise ValueError('Interpolation coefficient must be in [0,1]')
    if base.keys() != adapted.keys():
        raise ValueError('Model keys differ')
    result = {}
    for name, a in base.items():
        b = adapted[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'Model tensor mismatch: {name}')
        if name.startswith(PREFIX):
            if a.is_floating_point():
                value = a if coefficient == 0 else b if coefficient == 1 else torch.lerp(a, b, coefficient)
            else:
                if not torch.equal(a, b):
                    raise ValueError(f'Non-floating prior buffer changed: {name}')
                value = a
        else:
            if not torch.equal(a, b):
                raise ValueError(f'Expected identical frozen encoder/decoder: {name}')
            value = a
        result[name] = value.detach().cpu().clone()
    if not any(k.startswith(PREFIX) for k in result):
        raise ValueError('No QueST prior in this checkpoint')
    return result


def interpolate(base_path, adapted_path, output, coefficient=.5):
    state = interpolate_states(model_state(read_checkpoint(base_path)),
                               model_state(read_checkpoint(adapted_path)), coefficient)
    output = Path(output)
    save_torch(output, {'model': state, 'method': 'fixed_prior_interpolation', 'coefficient': coefficient,
                        'base_checkpoint': str(Path(base_path).resolve()),
                        'adapted_checkpoint': str(Path(adapted_path).resolve())})
    return output


def export_prior(base_path, adapted_path, output):
    base = model_state(read_checkpoint(base_path))
    adapted = model_state(read_checkpoint(adapted_path))
    # This also checks that importing the trainable part into the base is well-defined.
    interpolate_states(base, adapted, 1.)
    prior = {k: v.detach().cpu().clone() for k, v in adapted.items() if k.startswith(PREFIX)}
    output = Path(output)
    import os
    save_torch(output, {'format': 'quest_prior_only_v1', 'prior': prior,
                        'base_relative': os.path.relpath(Path(base_path).resolve(), output.resolve().parent),
                        'base_filename': Path(base_path).name,
                        'frozen_parts': 'identical to the explicitly supplied base model'})
    return output


def restore_prior(prior_path, output, base_path=None):
    prior_path = Path(prior_path).resolve()
    data = torch.load(prior_path, map_location='cpu', weights_only=True)
    if data.get('format') != 'quest_prior_only_v1':
        raise ValueError('Not a prior-only export')
    base_path = Path(base_path) if base_path else (prior_path.parent / data['base_relative']).resolve()
    state = model_state(read_checkpoint(base_path))
    names = {k for k in state if k.startswith(PREFIX)}
    if names != set(data['prior']):
        raise ValueError('Prior and base architectures differ')
    for name, value in data['prior'].items():
        if state[name].shape != value.shape or state[name].dtype != value.dtype:
            raise ValueError(f'Prior tensor differs from base structure: {name}')
        state[name] = value.clone()
    save_torch(Path(output), {'model': state, 'restored_from': str(prior_path),
                              'base_checkpoint': str(base_path)})
    return Path(output)
