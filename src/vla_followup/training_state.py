from pathlib import Path
import os
import random
import tempfile
import numpy as np
import torch


def capture_rng(cuda_device: int | None = None) -> dict:
    result = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(), "cuda_device": cuda_device,
    }
    if cuda_device is not None:
        result["torch_cuda"] = torch.cuda.get_rng_state(cuda_device)
    return result


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["cuda_device"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], state["cuda_device"])


def save(path: Path, *, model, optimizers: dict, schedulers: dict,
         completed_updates: int, rank_rng: dict, rank_sampler: dict,
         world_size: int, scaler=None) -> None:
    ranks = set(range(world_size))
    if set(rank_rng) != ranks or set(rank_sampler) != ranks:
        raise ValueError("RNG states and sampling progress must be provided for all ranks")
    if not optimizers:
        raise ValueError("Full training checkpoint must include optimizer state")
    payload = {
        "model": model.state_dict(),
        "optimizers": {name: value.state_dict() for name, value in optimizers.items()},
        "schedulers": {name: value.state_dict() for name, value in schedulers.items()},
        "completed_updates": completed_updates, "world_size": world_size,
        "rank_rng": rank_rng, "rank_sampler": rank_sampler,
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def restore(path: Path, *, model, optimizers: dict, schedulers: dict,
            rank: int, world_size: int, scaler=None) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    required = {"optimizers", "schedulers", "rank_rng", "rank_sampler", "world_size", "scaler"}
    if not required <= saved.keys():
        raise ValueError("Legacy model file lacks full training state for exact resumption")
    if saved["world_size"] != world_size or rank not in saved["rank_rng"]:
        raise ValueError("Training world topology changed; specify a new training plan")
    if set(optimizers) != set(saved["optimizers"]) or set(schedulers) != set(saved["schedulers"]):
        raise ValueError("Optimizer or scheduler sets differ")
    if (saved["scaler"] is None) != (scaler is None):
        raise ValueError("AMP settings differ")
    model.load_state_dict(saved["model"], strict=True)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved["optimizers"][name])
    for name, scheduler in schedulers.items():
        scheduler.load_state_dict(saved["schedulers"][name])
    if scaler is not None:
        scaler.load_state_dict(saved["scaler"])
    restore_rng(saved["rank_rng"][rank])
    return {"completed_updates": saved["completed_updates"],
            "sampler_state": saved["rank_sampler"][rank]}
