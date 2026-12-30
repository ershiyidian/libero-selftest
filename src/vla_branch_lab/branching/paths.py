"""Explicit source relocation for saved derived runs."""
from pathlib import Path

def source_path(root, settings, override=None):
    if override is not None:return Path(override).expanduser().resolve()
    if settings.get('source_relative') is not None:return (Path(root)/settings['source_relative']).resolve()
    return Path(settings['spec']['source_fork'])
