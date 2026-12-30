"""Matched-capacity execution context; no simulator truth enters the policy."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from ..policies.quest import QuestPolicy, read_checkpoint

HISTORY_STEPS = 8
ACTION_DIM = 7
FEATURE_DIM = 2 * HISTORY_STEPS * ACTION_DIM
MODES = ("current", "history", "pending", "both")


def execution_features(applied, pending) -> np.ndarray:
    history = np.zeros((HISTORY_STEPS, ACTION_DIM), dtype=np.float32)
    future = np.zeros_like(history)
    past = np.asarray(applied, dtype=np.float32).reshape(-1, ACTION_DIM)[-HISTORY_STEPS:]
    queued = np.asarray(pending, dtype=np.float32).reshape(-1, ACTION_DIM)
    if len(queued) > HISTORY_STEPS:
        raise ValueError("Pending queue exceeds the explicit eight-command feature window")
    if len(past):
        history[-len(past):] = past
    if len(queued):
        future[-len(queued):] = queued
    return np.concatenate((history.ravel(), future.ravel()))


class ExecutionAdapter(nn.Module):
    def __init__(self, mode: str, *, context_dim: int = 384, hidden: int = 64):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown execution-context mode: {mode}")
        self.mode, self.hidden = mode, hidden
        self.network = nn.Sequential(nn.Linear(FEATURE_DIM, hidden), nn.Tanh(),
                                     nn.Linear(hidden, context_dim))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, contexts: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        mask = features.new_zeros(FEATURE_DIM)
        half = FEATURE_DIM // 2
        if self.mode in ("history", "both"):
            mask[:half] = 1
        if self.mode in ("pending", "both"):
            mask[half:] = 1
        return contexts + self.network(features * mask).unsqueeze(-2)


class ExecutionPolicy(QuestPolicy):
    """Original policy, optionally loading a trained execution-context residual."""
    def __init__(self, cfg, checkpoint, embeddings, device="cuda:0"):
        super().__init__(cfg, checkpoint, embeddings, device=device)
        payload = read_checkpoint(checkpoint)
        self.feedback_metadata = payload.get("feedback_fit", {})
        self.execution_adapter = None
        if "execution_adapter" in payload:
            metadata = payload["execution_adapter"]
            self.execution_adapter = ExecutionAdapter(metadata["mode"],
                                                       hidden=metadata["hidden"]).to(device)
            self.execution_adapter.load_state_dict(metadata["state"], strict=True)
            self.execution_adapter.eval()
        self.execution_input = np.zeros(FEATURE_DIM, dtype=np.float32)

    def reset(self, seed, sampling, first_override=None) -> None:
        super().reset(seed, sampling, first_override)
        self.execution_input = np.zeros(FEATURE_DIM, dtype=np.float32)

    def set_execution_context(self, applied, pending) -> None:
        self.execution_input = execution_features(applied, pending)

    @torch.no_grad()
    def context(self, observation: dict, task_id: int) -> torch.Tensor:
        context = super().context(observation, task_id)
        if self.execution_adapter is not None:
            features = torch.as_tensor(self.execution_input, device=self.device).unsqueeze(0)
            context = self.execution_adapter(context, features)
        return context
