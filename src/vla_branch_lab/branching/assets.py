"""Explicit source-file identities for frozen-model experiments."""
from pathlib import Path
from ..io import read_json


def file_record(path):
    path=Path(path).resolve();status=path.stat()
    return {'path':str(path),'bytes':status.st_size,'modified_time_ns':status.st_mtime_ns}


def current_assets(cfg,checkpoint):
    cp=cfg.checkpoint(checkpoint)
    return {'checkpoint_name':checkpoint,'checkpoint':file_record(cp.path),
            'language_vectors':file_record(Path(cfg.cache_dir)/'language'/(cfg.suite+'.npz')),
            'language_metadata':file_record(Path(cfg.cache_dir)/'language'/(cfg.suite+'.json')),
            'suite':cfg.suite,'upstream_root':cfg.upstream_root,'libero_root':cfg.libero_root}


def source_assets(cfg,checkpoint):
    assets=current_assets(cfg,checkpoint)
    recorded=read_json(Path(cfg.output_dir)/'checkpoint_files.json')
    if checkpoint not in recorded or recorded[checkpoint]!=assets['checkpoint']:
        raise ValueError('The checkpoint file changed after source rollouts; use the original file')
    return assets


def prepared_assets(root):
    record=read_json(Path(root)/'fork.json')
    if 'source_assets' not in record:
        raise ValueError('Prepared dataset lacks the frozen feature/model identity')
    return record['source_assets']
