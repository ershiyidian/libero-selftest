"""Fixed-endpoint prior fitting with shared schedules and explicit cache inputs."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import copy
import os
import hashlib
import json
import numpy as np
import torch
from ..io import atomic_json, atomic_npz
from .revision_batches import (read_cases, make_schedule, pair_batch,
                               anchor_batch, roll_plus_endpoints)
from .revision_conditioning import ExecutionAdapter
from .revision_objectives import (FitOptions, OBJECTIVES, raw_logits, paired_logits,
                                  reference_logits, paired_objective, native_bc,
                                  student_appearance_invariance, center_and_appearance, adapt)
from .targets import categorical_kl, soft_target_kl


def save_model(policy, adapter, path: Path, metadata: dict):
    payload = {"model": {k: v.detach().cpu().clone() for k, v in
                          policy.model.state_dict().items()}, "feedback_fit": metadata}
    if adapter is not None:
        payload["execution_adapter"] = {
            "mode": adapter.mode, "hidden": adapter.hidden,
            "state": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _schedule(cases, options, path):
    expected = make_schedule(cases, updates=options.updates,
                             batch_size=options.batch_size,
                             data_seed=options.data_seed,
                             optimizer_seed=options.optimizer_seed)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(expected) or any(
                    not np.array_equal(old[k], value) for k, value in expected.items()):
                raise ValueError("Existing shared schedule belongs to another data configuration")
    else:
        atomic_npz(path, **expected)
    return expected


def _anchor_loss(policy, reference, cases, schedule, step, device, adapter, batch):
    indices, locations = schedule["anchor_case"][step], schedule["anchor_index"][step]
    contexts, tokens = anchor_batch(cases, indices, locations, device=device)
    target = reference_logits(reference, contexts, tokens, policy.start_token)
    if adapter is not None:
        features = torch.as_tensor(np.stack([
            cases[int(i)].arrays["anchor_features"][int(j)] for i, j in zip(indices, locations)
        ]), device=device)
        contexts = adapt(contexts, features, adapter)
    prediction = raw_logits(policy.prior, contexts, tokens, policy.start_token)
    return categorical_kl(prediction, target).mean()


def _loss(policy, reference, batch, objective, options, adapter, *, bank_loss=None):
    if objective == "BC":
        return native_bc(policy.prior, batch, policy.start_token, adapter), {}
    if objective in ("action_mmd", "action_response"):
        if bank_loss is None:
            raise ValueError("Execution-distribution fitting needs explicit precomputed action banks")
        return bank_loss(policy, batch, adapter, objective)
    contexts = adapt(batch["contexts"], batch["features"], adapter)
    student = paired_logits(policy.prior, contexts, batch["tokens"], policy.start_token)
    base = reference_logits(reference, batch["contexts"], batch["tokens"],
                            policy.start_token, paired=True)
    if objective == "center_transfer":
        base_center = reference_logits(reference, batch["center"], batch["tokens"],
                                       policy.start_token)
        loss, metrics = paired_objective(objective, student, base, batch["teacher"],
                                         options, teacher_center=batch["teacher_center"],
                                         base_center=base_center)
    else:
        loss, metrics = paired_objective(objective, student, base, batch["teacher"], options)
    if objective in ("TT_invariant", "BT_invariant"):
        invariance = student_appearance_invariance(policy.prior, batch, policy.start_token, adapter)
        loss = loss + options.lambda_appearance * invariance
        metrics["appearance_invariance_js"] = invariance
    elif objective == "TT_augmented":
        app_ctx = adapt(batch["appearance"], batch["center_features"], adapter)
        app_logits = raw_logits(policy.prior, app_ctx, batch["tokens"], policy.start_token)
        app_kl = categorical_kl(app_logits, batch["teacher_appearance"],
                               temperature=options.temperature).mean()
        loss = loss + options.lambda_appearance * app_kl
        metrics["appearance_kd_kl"] = app_kl
    elif objective == "response_center":
        center, _ = center_and_appearance(policy.prior, reference, batch, policy.start_token, adapter)
        loss = loss + center
        metrics["center_kl"] = center
    return loss, metrics


def validation(policy, reference, cases, objective, options, adapter, *, bank_loss=None):
    losses, centers, appearances = [], [], []
    for case_index, case in enumerate(cases):
        for prefix in range(len(case.arrays["common_tokens"])):
            batch = pair_batch(cases, [case_index], [prefix], device=str(policy.device))
            batch["case_ids"] = [case.case_id]
            val_objective = "BT" if objective == "BT_shuffle" else objective
            with torch.no_grad():
                pair, _ = _loss(policy, reference, batch, val_objective, options,
                                adapter, bank_loss=bank_loss)
                center, appearance = center_and_appearance(policy.prior, reference,
                                                           batch, policy.start_token, adapter)
            losses.append(float(pair))
            centers.append(float(center))
            appearances.append(float(appearance))
    return {"pair_loss": float(np.mean(losses)), "center_base_kl": float(np.mean(centers)),
            "appearance_base_kl": float(np.mean(appearances)), "prefix_paths": len(losses)}


def _train_batch(policy, reference, cases, schedule, step, options, objective, adapter, bank_loss):
    batch = pair_batch(cases, schedule["pair"][step], schedule["prefix"][step], device=str(policy.device))
    batch["case_ids"] = [cases[int(i)].case_id for i in schedule["pair"][step]]
    if objective == "BT_shuffle":
        batch = roll_plus_endpoints(batch)
    pair, metrics = _loss(policy, reference, batch, objective, options, adapter, bank_loss=bank_loss)
    anchor = _anchor_loss(policy, reference, cases, schedule, step, str(policy.device), adapter, batch)
    return pair + options.lambda_anchor * anchor, pair, anchor, metrics


def _optimize(policy, reference, cases, schedule, options, objective, adapter, bank_loss):
    parameters = [p for p in policy.prior.parameters() if p.requires_grad]
    if adapter is not None:
        parameters += list(adapter.parameters())
    optimizer = torch.optim.Adam(parameters, lr=options.learning_rate)
    history = []
    for step in range(options.updates):
        total, pair, anchor, metrics = _train_batch(policy, reference, cases, schedule, step,
                                                   options, objective, adapter, bank_loss)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, options.grad_clip)
        optimizer.step()
        history.append({"update": step + 1, "total": float(total.detach()),
                        "pair": float(pair.detach()), "anchor": float(anchor.detach()),
                        "gradient_norm_before_clip": float(norm),
                        **{k: float(v.detach()) for k, v in metrics.items()}})
    return history, sum(p.numel() for p in parameters)


def fit(policy, train_directory, validation_directory, output, *,
        suite: str, objective: str, options: FitOptions, bank_loss=None, family=None):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective: {objective}")
    if objective == "BT_shuffle" and options.positions != "j0":
        raise ValueError("BT_shuffle is a matched j0 experiment; later prefixes cannot be interchanged")
    cases = read_cases(train_directory, suite)
    val_cases = read_cases(validation_directory, suite)
    if objective == "BT_shuffle" and len(cases) < 2:
        raise ValueError("Response shuffling needs at least two physical parents")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "final.pth").exists():
        raise FileExistsError(f"Training output exists: {output}; select a new experiment name")
    torch.manual_seed(options.optimizer_seed)
    policy.model.eval().requires_grad_(False)
    if objective == "bias":
        policy.prior.requires_grad_(False)
        policy.prior.head.bias.requires_grad_(True)
    else:
        policy.prior.requires_grad_(True)
    reference = copy.deepcopy(policy.prior).eval()
    adapter = None
    if options.context_mode != "none":
        adapter = ExecutionAdapter(options.context_mode, hidden=options.adapter_hidden).to(policy.device)
    cache_identity = json.dumps([str(Path(train_directory).resolve()),
                                 [case.case_id for case in cases]], ensure_ascii=False)
    cache_tag = hashlib.sha256(cache_identity.encode()).hexdigest()[:12]
    schedule_path = output.parent / f"schedule_{suite}_{cache_tag}_d{options.data_seed}_o{options.optimizer_seed}_u{options.updates}_b{options.batch_size}.npz"
    schedule = _schedule(cases, options, schedule_path)
    metadata = {"suite": suite, "objective": objective, "family": family or objective, "options": asdict(options),
                "train_cache": str(Path(train_directory).resolve()),
                "validation_cache": str(Path(validation_directory).resolve()), "schedule": str(schedule_path)}
    atomic_json(output / "config.json", metadata)
    history, parameter_count = _optimize(policy, reference, cases, schedule, options,
                                         objective, adapter, bank_loss)
    metadata["trainable_parameters"] = parameter_count
    summary = validation(policy, reference, val_cases, objective, options, adapter, bank_loss=bank_loss)
    save_model(policy, adapter, output / "final.pth", metadata)
    atomic_json(output / "history.json", history)
    atomic_json(output / "summary.json", {**metadata, "validation": summary, "updates": len(history)})
    return summary
