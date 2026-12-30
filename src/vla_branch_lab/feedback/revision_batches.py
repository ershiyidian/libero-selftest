"""Case-level sampling: preserve physical parents and share training indices."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch


@dataclass(frozen=True)
class CachedCase:
    case_id: str
    metadata: dict
    arrays: dict[str, np.ndarray]


def read_cases(directory: str | Path, suite: str) -> list[CachedCase]:
    cases = []
    for path in sorted((Path(directory) / "cases").glob("*.json")):
        metadata = json.loads(path.read_text())
        if metadata["case"]["suite"] != suite:
            continue
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        if arrays["base_contexts"].shape[0] != 5:
            raise ValueError(f"{path}: expected the five ordered displacement points")
        if len(arrays["anchor_contexts"]) != len(arrays["anchor_tokens"]):
            raise ValueError(f"{path}: anchor context/token identity is not aligned")
        cases.append(CachedCase(path.stem, metadata, arrays))
    if not cases:
        raise ValueError(f"No complete {suite} cases in {directory}")
    return cases


def make_schedule(cases: list[CachedCase], *, updates: int, batch_size: int,
                  data_seed: int, optimizer_seed: int = 0) -> dict[str, np.ndarray]:
    if min(updates, batch_size) <= 0:
        raise ValueError("Training updates and batch size must be positive")
    seed_seq = np.random.SeedSequence([int(data_seed), int(optimizer_seed)])
    pair_rng, anchor_rng = [np.random.default_rng(s) for s in seed_seq.spawn(2)]
    shape = (updates, batch_size)
    pairs = pair_rng.integers(len(cases), size=shape)
    prefixes = np.empty(shape, dtype=np.int64)
    anchors = anchor_rng.integers(len(cases), size=shape)
    anchor_indices = np.empty(shape, dtype=np.int64)
    for row in range(updates):
        for col in range(batch_size):
            p_case, a_case = cases[pairs[row, col]], cases[anchors[row, col]]
            prefixes[row, col] = pair_rng.integers(len(p_case.arrays["common_tokens"]))
            anchor_indices[row, col] = anchor_rng.integers(len(a_case.arrays["anchor_tokens"]))
    order = pair_rng.permutation(len(cases))
    shuffled = np.empty(len(cases), dtype=np.int64)
    shuffled[order] = np.roll(order, 1)
    return {"pair": pairs, "prefix": prefixes, "anchor_case": anchors,
            "anchor_index": anchor_indices, "shuffle_case": shuffled,
            "case_ids": np.asarray([c.case_id for c in cases]),
            "data_seed": np.asarray(data_seed),
            "optimizer_seed": np.asarray(optimizer_seed)}


def _stack(rows: list, device: str, *, integer: bool = False) -> torch.Tensor:
    dtype = torch.long if integer else torch.float32
    return torch.as_tensor(np.stack(rows), device=device, dtype=dtype)


def roll_plus_endpoints(batch: dict, shift: int = 1) -> dict:
    """Rematch plus endpoints across the batch while holding minus endpoints fixed.

    Keeps the marginal distribution and multi-set of plus endpoints identical across the batch.
    Under TT, total batch loss is invariant; under BT, cross-parent hybrid contrast alters loss.
    """
    rolled = dict(batch)
    for key in ("contexts", "features", "native_tokens"):
        if key in batch and torch.is_tensor(batch[key]) and batch[key].ndim >= 2:
            val = batch[key].clone()
            val[:, 1] = torch.roll(val[:, 1], shifts=shift, dims=0)
            rolled[key] = val
    if "teacher" in batch and torch.is_tensor(batch["teacher"]) and batch["teacher"].ndim >= 3:
        t = batch["teacher"].clone()
        t[:, :, 1] = torch.roll(t[:, :, 1], shifts=shift, dims=0)
        rolled["teacher"] = t
    return rolled


def pair_batch(cases: list[CachedCase], indices, prefixes, *, device: str) -> dict:
    rows = [cases[int(i)].arrays for i in indices]
    endpoints = [1, 3]
    teacher = [r["teacher_logits"][endpoints, int(p)].transpose(1, 0, 2)
               for r, p in zip(rows, prefixes)]
    teacher_center = [r["teacher_logits"][2, int(p)] for r, p in zip(rows, prefixes)]
    teacher_appearance = [r["teacher_appearance_logits"][int(p)]
                          for r, p in zip(rows, prefixes)]
    return {
        "contexts": _stack([r["base_contexts"][endpoints] for r in rows], device),
        "features": _stack([r["execution_features"][endpoints] for r in rows], device),
        "tokens": _stack([r["common_tokens"][int(p)] for r, p in zip(rows, prefixes)],
                         device, integer=True),
        "teacher": _stack(teacher, device),
        "teacher_center": _stack(teacher_center, device),
        "teacher_appearance": _stack(teacher_appearance, device),
        "native_tokens": _stack([r["native_teacher_tokens"][endpoints] for r in rows],
                                device, integer=True),
        "center": _stack([r["base_contexts"][2] for r in rows], device),
        "center_features": _stack([r["execution_features"][2] for r in rows], device),
        "appearance": _stack([r["appearance_contexts"] for r in rows], device),
    }


def anchor_batch(cases: list[CachedCase], indices, tokens, *, device: str) -> tuple:
    contexts, prefixes = [], []
    for case_index, token_index in zip(indices, tokens):
        arrays = cases[int(case_index)].arrays
        contexts.append(arrays["anchor_contexts"][int(token_index)])
        prefixes.append(arrays["anchor_tokens"][int(token_index)])
    return _stack(contexts, device), _stack(prefixes, device, integer=True)
