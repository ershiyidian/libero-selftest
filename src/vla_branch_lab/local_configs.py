"""Generate immutable local-model evaluation and fixed-panel configurations."""
from pathlib import Path
import yaml
from .config import load_config
from .io import read_json, atomic_json


def local_configs(template, training_root, destination):
    cfg = load_config(template)
    root = Path(cfg.project_root)
    training = (root / training_root).resolve()
    output = (root / destination).resolve()
    output.mkdir(parents=True, exist_ok=True)
    from .policies.quest import read_checkpoint, model_state
    import torch
    source = model_state(read_checkpoint(cfg.checkpoint("sft").path))
    models, extension_files, panel_files = [], [], []
    seen_seeds = set()
    for folder in sorted(training.glob("seed_*")):
        settings_file = folder / "training_config.json"
        if not settings_file.exists():
            continue
        record = read_json(settings_file)
        seed = int(record["training_seed"])
        if seed in seen_seeds:
            raise ValueError("Training folders must represent distinct seeds")
        seen_seeds.add(seed)
        trained = record["experiment"]
        final_update = int(trained["training"]["updates"])
        if trained["suite"] != cfg.suite or set(trained["training"]["state_ids"]) & set(cfg.state_ids):
            raise ValueError("Local evaluation must use the matching suite and separate training states")
        initial = model_state(read_checkpoint(folder / "checkpoints" / "step_000000.pth"))
        if source.keys() != initial.keys() or any(not torch.equal(source[k], initial[k]) for k in source):
            raise ValueError("A shared SFT baseline requires tensor-equal training initial checkpoints")
        final = folder / "checkpoints" / f"step_{final_update:06d}.pth"
        payload = read_checkpoint(final)
        if payload["update"] != final_update:
            raise ValueError("Final numbered checkpoint metadata differs from training settings")
        values = cfg.serializable()
        values["name"] = f"extension_seed_{seed:03d}"
        values["output_dir"] = str(root / "outputs" / "v2" / "local_extension" / f"seed_{seed:03d}")
        values["checkpoints"] = [{"name": f"local_{seed:03d}", "path": str(final)}]
        values["training"]["state_ids"] = trained["training"]["state_ids"]
        values["candidate_file"] = None
        target = output / f"seed_{seed:03d}_extension.yaml"
        target.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf8")
        load_config(target)
        extension_files.append(str(target))
        models.append({"seed": seed, "run": values["output_dir"],
                       "where": {"checkpoint": f"local_{seed:03d}", "condition": "nominal", "intervention": "free"}})
        snapshots = [0, *range(5, final_update+1, 5)]
        if final_update not in snapshots:
            snapshots.append(final_update)
        paths = [folder / "checkpoints" / f"step_{step:06d}.pth" for step in snapshots]
        if not all(path.exists() for path in paths):
            raise FileNotFoundError("Fixed-panel schedule requires every selected numbered snapshot")
        values["name"] = f"panel_seed_{seed:03d}"
        values["checkpoints"] = [{"name": f"step_{step:06d}", "path": str(path)} for step,path in zip(snapshots,paths)]
        target = output / f"seed_{seed:03d}_panel.yaml"
        target.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf8")
        load_config(target)
        panel_files.append(str(target))
    if len(models) < 2:
        raise ValueError("At least two completed independent training seeds are required")
    analysis = {"project_root": str(root), "output_dir": "outputs/v2/local_extension_summary",
                "task_ids": list(cfg.task_ids), "state_ids": list(cfg.state_ids),
                "repeat_ids": list(range(cfg.repeats)), "bootstrap_samples": 10000,
                "seed": 917, "require_initial_arrays": True,
                "baseline": {"run": "outputs/study_full", "where": {"checkpoint": "sft", "condition": "nominal", "intervention": "free"}},
                "models": models}
    (output/"extension_analysis.yaml").write_text(yaml.safe_dump(analysis,sort_keys=False),encoding="utf8")
    atomic_json(output / "generated_files.json", {"extension_configs": extension_files,
                "panel_configs": panel_files, "training_seeds": sorted(seen_seeds)})
    print(output)
