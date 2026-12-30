from pathlib import Path
import os


def prepare_runtime(project=None):
    root = Path(project or Path(__file__).resolve().parents[3]) / 'cache' / 'runtime'
    defaults = {'TMPDIR': root/'tmp', 'HF_HOME': root/'huggingface',
                'TORCH_HOME': root/'torch', 'XDG_CACHE_HOME': root/'xdg',
                'MPLCONFIGDIR': root/'matplotlib', 'WANDB_DIR': root/'wandb'}
    for key, path in defaults.items():
        selected = Path(os.environ.setdefault(key, str(path)))
        selected.mkdir(parents=True, exist_ok=True)
    return {key: os.environ[key] for key in defaults}
