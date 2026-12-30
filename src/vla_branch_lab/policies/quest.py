"""One adapter for the released QueST architecture; no simulator dependency."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch

from ..assets import import_roots
from ..config import Experiment, Sampling
from .sampling import categorical, normalized_override, sample_skills


from .observations import OBSERVATIONS


@dataclass
class Chunk:
    step: int
    context: np.ndarray
    tokens: np.ndarray
    old_log_probs: np.ndarray
    raw_probs: np.ndarray
    behavior_probs: np.ndarray
    inference_seconds: float
    original_first_token: int
    forced: bool
    override_position: int | None = None
    phase_seconds: dict | None = None
    full_actions: np.ndarray | None = None


def read_checkpoint(path: str | Path) -> dict:
    # These files contain tensors and plain containers, not model Python objects.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a tensor dictionary: {path}")
    if "model" in payload:
        return payload
    if "state_dict" in payload:
        return {"model": payload["state_dict"]}
    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return {"model": payload}
    raise ValueError(f"Unrecognized checkpoint format: {path}")


def model_state(payload: dict) -> dict:
    state = payload["model"]
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    return state


def compare_decoders(first_path: str, second_path: str) -> dict:
    left, right = model_state(read_checkpoint(first_path)), model_state(read_checkpoint(second_path))
    keys = sorted(key for key in left if key.startswith("autoencoder."))
    right_keys = sorted(key for key in right if key.startswith("autoencoder."))
    if not keys or keys != right_keys:
        raise ValueError("Checkpoints have different action autoencoder structures")
    different = [key for key in keys if left[key].shape != right[key].shape
                 or not torch.equal(left[key], right[key])]
    return {"equal": not different, "tensor_count": len(keys), "different_tensors": different}


class QuestPolicy:
    def __init__(self, cfg: Experiment, checkpoint: str, embeddings: np.ndarray,
                 device: str = "cuda:0"):
        import_roots(cfg)
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        task_cfg = "libero_long_rl" if cfg.suite == "libero_10" else f"{cfg.suite}_rl"
        with initialize_config_dir(version_base="1.3", config_dir=str(Path(cfg.upstream_root) / "config")):
            source = compose(config_name="train_prior_rl", overrides=[f"task={task_cfg}", f"device={device}"])
            # Replace this one arithmetic interpolation, avoiding a general expression resolver.
            source.algo.policy.policy_prior.block_size = (
                int(source.algo.skill_block_size) // int(source.algo.downsample_factor))
            self.resolved_config = OmegaConf.to_container(source.algo.policy, resolve=True)
            self.model = instantiate(source.algo.policy)
        self.model.load_state_dict(model_state(read_checkpoint(checkpoint)), strict=True)
        self.model.to(device).eval()
        self.model.device = device
        self.model.policy_prior.device = device
        self.device = torch.device(device)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.start_token = int(self.model.policy_prior.start_token)
        self.length = int(source.algo.skill_block_size) // int(source.algo.downsample_factor)
        self.action_horizon = cfg.executed_actions_per_chunk
        self.profile_policy = cfg.recording.profile_policy
        self.entry_policy = None
        self.vocab_size = int(self.model.policy_prior.head.out_features)
        self.model.codebook_size = self.vocab_size
        if self.start_token != self.vocab_size or self.length != 8 or int(self.model.action_horizon) != 8:
            raise ValueError("This adapter expects released QueST: 8 skills, 8 executed actions and a start token")
        self.queue = deque()
        self.generator = torch.Generator(device=self.device)
        self.first_call = True
        self.sampling = Sampling()
        self.first_override = None

    @property
    def prior(self):
        return self.model.policy_prior

    def reset(self, seed: int, sampling: Sampling, first_override=None) -> None:
        self.queue.clear()
        self.generator.manual_seed(seed)
        self.first_call = True
        self.sampling = sampling
        self.first_override = first_override
        self.model.eval()

    def __deepcopy__(self, memo):
        result = self.__class__.__new__(self.__class__)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "generator":
                g = torch.Generator(device=self.device)
                g.set_state(self.generator.get_state())
                setattr(result, k, g)
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def context(self, observation: dict, task_id: int) -> torch.Tensor:
        tensors = {}
        for target, raw_key in OBSERVATIONS.items():
            value = np.asarray(observation[raw_key])
            if target.endswith("rgb"):
                if value.shape != (128, 128, 3) or value.dtype != np.uint8:
                    raise ValueError(f"Expected unnormalized uint8 HWC image, received {raw_key}: {value.shape}/{value.dtype}")
                value = np.moveaxis(value, -1, 0).copy()
            tensor = torch.as_tensor(value, device=self.device).float()[None, None]
            tensors[target] = tensor
        batch = {"obs": tensors, "task_emb": torch.as_tensor(self.embeddings[task_id],
                  device=self.device).unsqueeze(0)}
        batch = self.model.preprocess_input(batch, train_mode=False)
        return self.model.get_context(batch).detach()

    def first_distribution(self, observation: dict, task_id: int) -> np.ndarray:
        with torch.no_grad():
            context = self.context(observation, task_id)
            start = torch.full((1, 1), self.start_token, device=self.device, dtype=torch.long)
            return self.prior(start, context)[0, -1].float().softmax(-1).cpu().numpy()

    @torch.no_grad()
    def act(self, observation: dict, task_id: int, step: int):
        chunk = None
        if not self.queue:
            self.synchronize()
            begin = time.perf_counter()
            phases = {}
            profile = getattr(self, "profile_policy", False)
            context = self.context(observation, task_id)
            if profile:
                self.synchronize()
                phases["observation_encoding"] = time.perf_counter() - begin
            phase_start = time.perf_counter()
            override = self.first_override if self.first_call else None
            source = getattr(self, "entry_policy", None) if self.first_call else None
            first_probs = None
            if source is not None:
                donor_context = source.context(observation, task_id)
                start = torch.full((1, 1), source.start_token, device=self.device, dtype=torch.long)
                logits = source.prior(start, donor_context)[:, -1].float()
                first_probs = categorical(logits, self.sampling.temperature, 0)[0]
            sampled = sample_skills(self.prior, context, self.start_token, self.length,
                                    self.sampling.temperature, self.sampling.top_k, self.generator,
                                    override, first_probs)
            if profile:
                self.synchronize()
                phases["prior_and_entry_source"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            actions = self.model.autoencoder.decode_actions(sampled.tokens)[0]
            self.synchronize()
            if profile:
                phases["decoder"] = time.perf_counter() - phase_start
            values = actions[:self.action_horizon].float().cpu().numpy()
            if values.shape != (self.action_horizon, 7) or not np.isfinite(values).all():
                raise FloatingPointError("Invalid action chunk from QueST decoder")
            if actions.shape != (32, 7):
                raise ValueError("Expected the released 32-action decoder")
            self.queue.extend(values)
            chunk = Chunk(step, context[0].cpu().numpy(), sampled.tokens[0].cpu().numpy(),
                          sampled.log_probs[0].cpu().numpy(), sampled.first_raw_probs[0].cpu().numpy(),
                          sampled.first_behavior_probs[0].cpu().numpy(), 0.0,
                          sampled.original_first_token,
                          override is not None and normalized_override(override, self.length).position == 0,
                          normalized_override(override, self.length).position if override is not None else None,
                          phases or None)
            chunk.full_actions = actions.float().cpu().numpy().copy()
            chunk.inference_seconds = time.perf_counter() - begin
            self.first_call = False
        return self.queue.popleft().copy(), chunk

    @torch.no_grad()
    def propose(self, observation: dict, task_id: int, seed: int,
                sampling: Sampling | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Use an independent random stream, leaving queued execution untouched."""
        sampling = sampling or self.sampling
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        context = self.context(observation, task_id)
        sampled = sample_skills(self.prior, context, self.start_token, self.length,
                                sampling.temperature, sampling.top_k, generator)
        actions = self.model.autoencoder.decode_actions(sampled.tokens)[0].float().cpu().numpy()
        if actions.shape != (32, 7) or not np.isfinite(actions).all():
            raise FloatingPointError("Invalid proposal from QueST decoder")
        return actions.copy(), sampled.tokens[0].cpu().numpy().copy()

    def warmup(self, observation: dict, task_id: int, count: int) -> None:
        for iteration in range(count):
            self.reset(iteration, self.sampling)
            self.act(observation, task_id, 0)
        self.queue.clear()

    def resources(self) -> dict:
        total = sum(parameter.numel() for parameter in self.model.parameters())
        trainable = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        return {"parameters": total, "trainable_parameters": trainable,
                "parameter_bytes": sum(p.numel() * p.element_size() for p in self.model.parameters()),
                "vocabulary_size": self.vocab_size, "skill_tokens_per_chunk": self.length,
                "decoded_actions_per_chunk": 32, "executed_actions_per_chunk": self.action_horizon}
