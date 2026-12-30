"""Released policy/environment construction with the suite's actual assets."""
from dataclasses import replace
from pathlib import Path
from ..config import load_config, Checkpoint


def experiment_config(cfg, suite):
    original = load_config(cfg.base_config)
    checkpoints = tuple(Checkpoint(name, str(Path(path).resolve())) for name, path in suite.checkpoints.items())
    return replace(original, suite=suite.name, checkpoint_suite=suite.name,
                   checkpoints=checkpoints, task_ids=(suite.task_id,), horizon=cfg.horizon,
                   seed=cfg.seed, output_dir=str(Path(cfg.output_root).resolve()))


def model(cfg, suite, checkpoint):
    from ..assets import load_language
    from .revision_conditioning import ExecutionPolicy
    configured = experiment_config(cfg, suite)
    embeddings = load_language(configured)
    return ExecutionPolicy(configured, str(checkpoint), embeddings, device="cuda:0")


def environment(cfg, suite):
    from ..envs.libero import LiberoEnvironment
    env = LiberoEnvironment(experiment_config(cfg, suite), suite.task_id)
    if env.task.name != suite.task_name:
        env.close()
        raise ValueError(f"Registered task differs from the requested task: {suite.task_name}")
    return env


def teachers(cfg, suite):
    from ..policies.quest import compare_decoders
    base_path, teacher_path = suite.checkpoints["ript"], suite.checkpoints[cfg.teacher_choice]
    if not compare_decoders(base_path, teacher_path)["equal"]:
        raise ValueError("Feedback transfer requires shared skill decoding semantics")
    return model(cfg, suite, base_path), model(cfg, suite, teacher_path)
