from pathlib import Path
import torch
import torch.distributed as dist

from .training_state import capture_rng, restore_rng, save, restore


class CyclingBatches:
    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)
        self.completed_epochs = 0

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.completed_epochs += 1
            self.iterator = iter(self.loader)
            return next(self.iterator)

    def state_dict(self):
        return {"loader": self.loader.state_dict(), "completed_epochs": self.completed_epochs}

    def load_state_dict(self, state):
        self.loader.load_state_dict(state["loader"])
        self.completed_epochs = state["completed_epochs"]
        self.iterator = iter(self.loader)


def save_boundary(path: Path, *, model, optimizers, schedulers, batches,
                  completed_updates: int, epoch: int, rollout_state: dict,
                  identity: dict, cuda_device=None) -> None:
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    local = {"rng": capture_rng(cuda_device), "progress": {
        "batches": batches.state_dict(), "epoch": epoch,
        "rollout": rollout_state, "identity": identity,
    }}
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank == 0:
        save(path, model=model, optimizers=dict(enumerate(optimizers)),
             schedulers=dict(enumerate(schedulers)), completed_updates=completed_updates,
             rank_rng={i: r["rng"] for i, r in enumerate(states)},
             rank_sampler={i: r["progress"] for i, r in enumerate(states)}, world_size=world)
    if world > 1:
        dist.barrier()


def restore_boundary(path: Path, *, model, optimizers, schedulers, batches,
                     identity: dict) -> dict:
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "rank_sampler" not in saved:
        raise ValueError("This file contains model weights only and lacks resumable training state")
    if saved["rank_sampler"][rank]["identity"] != identity:
        raise ValueError("Data, training settings, or rank task assignment changed on resume")
    result = restore(path, model=model, optimizers=dict(enumerate(optimizers)),
                     schedulers=dict(enumerate(schedulers)), rank=rank, world_size=world)
    batches.load_state_dict(result["sampler_state"]["batches"])
    # Rebuilding iterators consumes RNG state; restore the model RNG stream afterwards.
    restore_rng(saved["rank_rng"][rank])
    return {"completed_updates": result["completed_updates"], **result["sampler_state"]}
