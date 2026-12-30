from pathlib import Path
import yaml

_FIELDS = {"use_val_init", "mix_val_init_in_rloo", "enable_dynamic_sampling",
           "enable_rollout_stats_tracking", "rollouts_per_env", "n_steps",
           "rloo_batch_size", "num_ppo_epochs", "use_token_level_loss_avg"}


def review(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    banner = "Set multiprocessing start method to 'spawn'\n"
    removed_banner = text.startswith(banner)
    if removed_banner:
        text = text[len(banner):]
    configuration = yaml.safe_load(text)
    if not isinstance(configuration, dict):
        raise ValueError("Training config must be a YAML mapping")
    values = []
    def visit(value, location):
        if isinstance(value, dict):
            for key, child in value.items():
                next_location = location + [str(key)]
                if key in _FIELDS:
                    values.append({
                        "path": ".".join(next_location), "value": child,
                        "resolved": not (isinstance(child, str) and "${" in child),
                    })
                visit(child, next_location)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, location + [str(index)])
    visit(configuration, [])
    return {"source": str(path), "settings": values,
            "removed_known_stdout_banner": removed_banner,
            "scope": "Reads saved configs directly; unresolved Hydra expressions are reported verbatim without guessing values."}
