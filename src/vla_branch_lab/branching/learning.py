"""Outcome and matched-difference learning on the same frozen, visible inputs.

Neither objective is a policy-gradient update. Paired differences use matched
physical suffixes, including ties, and leave the foundation policy unchanged.
"""
from pathlib import Path
import json
import numpy as np
import torch
from ..io import atomic_json, atomic_npz, write_csv
from .analysis import dataset, clustered_interval
from .assets import prepared_assets
from .choices import run_representatives, unique_weights, verify_alias_rewards


def features_from_file(path, view):
    with np.load(path, allow_pickle=False) as data:
        context = data['context_' + view].astype(np.float32)
        numeric = data['numeric'].astype(np.float32)
    return np.concatenate([np.repeat(context[None], len(numeric), axis=0), numeric], axis=1)


def features_for_run(root, view):
    prefixes, names, rewards, costs = dataset(root)
    x = np.stack([features_from_file(Path(root)/'prefixes'/(p['prefix_id']+'.npz'), view) for p in prefixes])
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite learning inputs')
    return prefixes, names, x, rewards


class Scorer(torch.nn.Module):
    def __init__(self, dimension, hidden=128, architecture='legacy'):
        super().__init__()
        self.architecture = architecture
        if architecture == 'bilinear':
            if dimension <= 56 or hidden < 1:
                raise ValueError('Bilinear features require shared context followed by 8 x 7 candidate commands')
            self.context_projection = torch.nn.Linear(dimension-56, hidden)
            self.action_projection = torch.nn.Linear(56, hidden, bias=False)
            self.action_linear = torch.nn.Linear(56, 1, bias=False)
            self.state_value = torch.nn.Linear(dimension-56, 1)
            self.rank_scale = hidden ** -.5
            return
        if architecture == 'linear':
            layers = [torch.nn.Linear(dimension, 1)]
        elif architecture == 'shallow':
            layers = [torch.nn.Linear(dimension, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1)]
        elif architecture == 'legacy':
            layers = [torch.nn.Linear(dimension, hidden), torch.nn.SiLU(),
                      torch.nn.Linear(hidden, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)]
        else:
            raise ValueError('Unknown scorer architecture')
        self.network = torch.nn.Sequential(*layers)

    def forward(self, x):
        if self.architecture == 'bilinear':
            h, c = x[..., :-56], x[..., -56:]
            interaction = (self.context_projection(h)*self.action_projection(c)).sum(-1)*self.rank_scale
            return interaction+self.action_linear(c).squeeze(-1)+self.state_value(h).squeeze(-1)
        return self.network(x).squeeze(-1)


def state_keys(prefixes):
    return {(p['task_id'], p['state_id']) for p in prefixes}


def save_model(path, model, mean, scale, metadata):
    arrays = {'mean': mean, 'scale': scale, 'metadata': np.asarray(json.dumps(metadata))}
    arrays.update({'parameter_' + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    atomic_npz(Path(path), **arrays)


def load_model(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d['metadata'].item()))
        mean, scale = d['mean'].copy(), d['scale'].copy()
        model = Scorer(len(mean), meta['hidden'], meta.get('architecture', 'legacy'))
        model.load_state_dict({k: torch.from_numpy(d['parameter_' + k].copy()) for k in model.state_dict()})
    if mean.ndim != 1 or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid saved feature normalization')
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Nonfinite scorer weights')
    model.eval()
    return model, mean, scale, meta


def relative_values(logits, objective, base=0):
    """Candidate axis is last. Identical actions get exactly zero relative value."""
    if objective == 'paired_mse':
        return torch.tanh(logits - logits[..., base:base+1])
    if objective == 'absolute_bce':
        p = logits.sigmoid()
        return p - p[..., base:base+1]
    raise ValueError('Unknown learning objective')


def decision_scores(model, features, mean, scale, metadata):
    """Shared offline/deployment inference; v3 artifacts retain their old logits."""
    from ..envs.commands import feature_view
    x = feature_view(features, metadata.get('feature_semantics','raw'))
    if not np.isfinite(x).all() or x.shape[-1] != len(mean):
        raise ValueError('Invalid scorer feature matrix')
    with torch.no_grad():
        logits = model(torch.from_numpy((x - mean) / scale))
        if metadata.get('objective', 'absolute_bce') == 'paired_mse':
            logits = relative_values(logits, 'paired_mse', metadata['candidates'].index('continue'))
    return logits.numpy()


def choose_scores(scores, names, mappings=None):
    """Stable exact-command ties prefer the first canonical candidate (continue)."""
    a = np.asarray(scores, dtype=float)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[1] != len(names) or not len(names) or not np.isfinite(a).all():
        raise ValueError('Finite candidate score matrix with matching names required')
    if mappings is not None and np.asarray(mappings).shape != a.shape:
        raise ValueError('Candidate alias shape differs from scores')
    if mappings is not None:
        a = a.copy()
        a[np.asarray(mappings) != np.arange(a.shape[1])] = -np.inf
    selected = a.argmax(1)
    if 'continue' in names:
        base = names.index('continue')
        reference = np.full(len(a), base) if mappings is None else np.asarray(mappings)[:, base]
        ties = a[np.arange(len(a)), reference] == a[np.arange(len(a)), selected]
        selected[ties] = reference[ties]
    return selected


def _weighted_mean(loss, weights):
    return (loss * weights).sum(-1).mean()


def objective_loss(logits, reward_means, weights, objective, base):
    if objective == 'absolute_bce':
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, reward_means, reduction='none')
    elif objective == 'paired_mse':
        targets = reward_means - reward_means[:, base:base+1]
        losses = (relative_values(logits, objective, base) - targets).square()
    else:
        raise ValueError('Unknown scorer objective')
    return _weighted_mean(losses, weights)


def fit(train_root, val_root, output, seed=0, view='current', epochs=80,
        learning_rate=1e-3, *, objective='absolute_bce', architecture='legacy',
        hidden=128, deduplicate=False, select_by='objective', feature_semantics='raw', candidate_semantics=None):
    from ..envs.commands import feature_view, SEMANTICS
    if candidate_semantics not in (*SEMANTICS,None):raise ValueError('Unsupported candidate interpretation')
    if feature_semantics not in SEMANTICS:raise ValueError('Unsupported command features')
    if view not in {'current', 'stale', 'blind'}:
        raise ValueError('Unsupported vision condition')
    if type(epochs) is not int or epochs < 1 or not 0 < learning_rate < 1:
        raise ValueError('Invalid optimization settings')
    if type(hidden) is not int or hidden < 1 or objective not in {'absolute_bce', 'paired_mse'}:
        raise ValueError('Invalid scorer definition')
    if select_by not in {'objective', 'paired_mse'}:
        raise ValueError('Choose a fixed validation criterion')
    train_root, val_root, output = map(lambda p: Path(p).expanduser().resolve(), (train_root, val_root, output))
    a, names, x, r = features_for_run(train_root, view)
    b, names2, v, vr = features_for_run(val_root, view)
    x=feature_view(x,feature_semantics); v=feature_view(v,feature_semantics)
    if state_keys(a) & state_keys(b):
        raise ValueError('Training and validation share initial states')
    if prepared_assets(train_root) != prepared_assets(val_root):
        raise ValueError('Frozen representations come from different model/embedding assets')
    if names != names2 or x.shape[1:] != v.shape[1:]:
        raise ValueError('Candidate/feature contracts differ')
    if {p['split'] for p in a} != {'train'} or {p['split'] for p in b} != {'validation'}:
        raise ValueError('Use explicitly declared train/validation data')
    if any('continuation_checkpoint' in p for p in a+b):
        raise ValueError('Handoff factorial has different receivers; train a dedicated target rather than mixing their outcomes')
    if any(p['post_success'] for p in a+b):
        raise ValueError('Persistence labels are a different learning target')
    if 'arrival' in names:
        raise ValueError('Arrival observation is a future-information diagnostic, not a selector label')
    if objective == 'paired_mse' and 'continue' not in names:
        raise ValueError('Paired learning requires a continue reference')
    base = names.index('continue') if 'continue' in names else 0
    mapping, vmap = run_representatives(train_root, a, names, candidate_semantics), run_representatives(val_root, b, names, candidate_semantics)
    verify_alias_rewards(r, mapping); verify_alias_rewards(vr, vmap)
    w = unique_weights(mapping) if deduplicate else np.full(r.shape[:2], 1/len(names), np.float32)
    vw = unique_weights(vmap) if deduplicate else np.full(vr.shape[:2], 1/len(names), np.float32)
    output.mkdir(parents=True, exist_ok=True)
    settings = {'train': str(train_root), 'validation': str(val_root), 'seed': seed, 'view': view,
                'epochs': epochs, 'learning_rate': learning_rate, 'objective': objective,
                'architecture': architecture, 'hidden': hidden, 'deduplicate': deduplicate, 'select_by': select_by, 'feature_semantics':feature_semantics, 'candidate_semantics':candidate_semantics}
    if (output/'fit.json').exists():
        raise FileExistsError('Use a new scorer output directory for each training run')
    atomic_json(output/'fit.json', settings)
    torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    # Equal prefix mass, distributed across its unique executable choices.
    mean = (x*w[..., None]).sum((0, 1))/len(x)
    variance = (((x-mean)**2)*w[..., None]).sum((0, 1))/len(x)
    scale = np.maximum(np.sqrt(variance), 1e-3).astype(np.float32); mean = mean.astype(np.float32)
    tx, vx = torch.from_numpy((x-mean)/scale), torch.from_numpy((v-mean)/scale)
    y, vy = torch.from_numpy(r.mean(2).astype(np.float32)), torch.from_numpy(vr.mean(2).astype(np.float32))
    tw, tvw = torch.from_numpy(w), torch.from_numpy(vw)
    zero_validation_mse = float(_weighted_mean((vy-vy[:, base:base+1]).square(), tvw))
    zero_training_mse = float(_weighted_mean((y-y[:, base:base+1]).square(), tw))
    model = Scorer(x.shape[-1], hidden, architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best = float('inf'); history = []
    metadata = {'version': 6, 'feature_semantics':feature_semantics, 'candidate_semantics':candidate_semantics, 'hidden': hidden, 'architecture': architecture, 'objective': objective,
                'view': view, 'seed': seed, 'candidates': names, 'deduplicate': deduplicate,
                'train_states': sorted(map(list, state_keys(a))), 'validation_states': sorted(map(list, state_keys(b))),
                'task': 'verified_suffix_completion', 'feature_contract': 'frozen_context_plus_visible_commands_v1',
                'base_checkpoints': sorted({p['checkpoint'] for p in a}), 'source_assets': prepared_assets(train_root),
                'selection_criterion': select_by, 'paired_target': 'mean of matched binary outcome differences; all ties retained'}
    for epoch in range(epochs):
        model.train(); losses = []
        for indices in np.array_split(rng.permutation(len(tx)), max(1, (len(tx)+15)//16)):
            optimizer.zero_grad(set_to_none=True)
            loss = objective_loss(model(tx[indices]), y[indices], tw[indices], objective, base)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite scorer loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits = model(vx)
            vl = float(objective_loss(logits, vy, tvw, objective, base))
            paired_error = (relative_values(logits, objective, base) - (vy-vy[:, base:base+1])).square()
            pmse = float(_weighted_mean(paired_error, tvw))
        criterion = pmse if select_by == 'paired_mse' else vl
        history.append({'epoch': epoch+1, 'train_objective': float(np.mean(losses)),
                        'validation_objective': vl, 'validation_paired_mse': pmse, 'selection_value': criterion,
                        'zero_advantage_validation_mse': zero_validation_mse,
                        'validation_mse_minus_zero': pmse-zero_validation_mse})
        if criterion < best:
            best = criterion
            save_model(output/'best.npz', model, mean, scale, {**metadata, 'selected_epoch': epoch+1, 'validation_loss': criterion})
    write_csv(output/'history.csv', history)
    atomic_json(output/'training_summary.json', {'prefixes_train': len(a), 'prefixes_validation': len(b),
        'task_state_clusters_train': len(state_keys(a)), 'task_state_clusters_validation': len(state_keys(b)),
        'parameters': sum(p.numel() for p in model.parameters()), 'best_validation_loss': best,
        'unique_candidates_mean_train': float((unique_weights(mapping)>0).sum(1).mean()),
        'training_rewards_changed': False, 'optimizer': 'AdamW', 'loss': objective,
        'zero_advantage_validation_mse': zero_validation_mse, 'zero_advantage_training_mse': zero_training_mse,
        'reference_policy': 'always continue; zero predicted advantage',
        'interaction_architecture': architecture == 'bilinear',
        'sampling_repeats_train': r.shape[2], 'source_results_are_not_new_environment_interactions': True})
    return output/'best.npz'


def predict(weights, root, require_holdout=True):
    model, mean, scale, meta = load_model(weights)
    prefixes, names, x, rewards = features_for_run(root, meta['view'])
    if names != meta['candidates']:
        raise ValueError('Scorer candidate names differ')
    if prepared_assets(root) != meta['source_assets']:
        raise ValueError('Scorer and evaluation feature model differ')
    used = {tuple(x) for x in meta['train_states'] + meta['validation_states']}
    if require_holdout and used & state_keys(prefixes):
        raise ValueError('Scorer evaluation overlaps training/validation states')
    scores = decision_scores(model, x, mean, scale, meta)
    mapping = run_representatives(root, prefixes, names,meta.get('candidate_semantics')) if meta.get('deduplicate', False) else None
    return choose_scores(scores, names, mapping), scores, meta
