"""Small experiment descriptions; physics stays in the existing Experiment type."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import yaml
from ..config import load_config
from ..io import atomic_json, read_json


@dataclass(frozen=True)
class SwitchMethod:
    name: str
    initial: str
    receiver: str | None = None
    switch_step: int | None = None

    def validate(self, cfg):
        cfg.checkpoint(self.initial)
        if not self.name or '/' in self.name:
            raise ValueError('Method needs a simple nonempty name')
        if self.receiver is None:
            if self.switch_step is not None:
                raise ValueError('A switch step needs a receiver')
        else:
            cfg.checkpoint(self.receiver)
            if (type(self.switch_step) is not int or not 0 < self.switch_step < cfg.horizon
                    or self.switch_step % cfg.executed_actions_per_chunk):
                raise ValueError('Switch at a positive chunk boundary before the horizon')


def load_switch(path):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    cfg = load_config(path.parent / data['config'])
    methods = tuple(SwitchMethod(**row) for row in data['methods'])
    if not methods or len({m.name for m in methods}) != len(methods):
        raise ValueError('Methods must be nonempty and uniquely named')
    for method in methods:
        method.validate(cfg)
    if any(i.mode != 'none' for i in cfg.interventions):
        raise ValueError('Whole-episode switching does not combine token interventions')
    root = (Path(cfg.project_root) / data['output_dir']).resolve()
    deadlines = tuple(data.get('deadlines', [64, 128, 256, cfg.horizon]))
    if (not deadlines or len(set(deadlines)) != len(deadlines)
            or any(type(b) is not int or not 0 < b <= cfg.horizon for b in deadlines)):
        raise ValueError('Deadlines must be distinct positive control-cycle counts within the horizon')
    context_checkpoint = data.get('context_checkpoint')
    if context_checkpoint is not None:
        cfg.checkpoint(context_checkpoint)
    snapshot = {'format_version': 1, 'experiment': cfg.serializable(),
                'methods': [asdict(m) for m in methods], 'deadlines': sorted(deadlines),
                'context_checkpoint': context_checkpoint,
                'split': data.get('split', 'development'), 'source_spec': str(path)}
    return cfg, methods, root, snapshot


def publish_snapshot(root, filename, snapshot):
    """One immutable experimental description per result directory."""
    path = Path(root) / filename
    if path.exists():
        old, new = read_json(path), dict(snapshot)
        old.pop('source_spec', None)
        new.pop('source_spec', None)
        if old != new:
            raise ValueError(f'Use a new output directory for a changed experiment: {path}')
    else:
        atomic_json(path, snapshot)
