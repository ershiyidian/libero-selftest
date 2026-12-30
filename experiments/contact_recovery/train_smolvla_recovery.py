#!/usr/bin/env python3
"""Fine-tune SmolVLA-450M for contact stall recovery with teacher distillation.

Supports:
  - Target construction: --targets {full,truncated} (Eq. 5 masked flow matching)
  - Onset protocol:
      * standard: 6 recovery + 12 distillation per batch, L = L_sup + 4 L_distill
      * delayed_dealiased: delayed recovery onset [c0+3, c0+6], 4 recovery + 14
        distillation per batch, L = L_sup + 6 L_distill (Appendix Table 15)
  - Expects dataset manifest at <dataset_dir>/recovery_benchmark/manifest.json
    (with entry "npz" paths relative to <dataset_dir>) and the 1,200-frame
    nominal bank at <dataset_dir>/recovery_benchmark/nom40_distill_bank.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def build_chunk_and_weights(
    ep: Dict[str, np.ndarray],
    fb_steps: np.ndarray,
    t_raw: int,
    chunk_size: int,
    targets: str,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Construct target action chunk and per-step supervision mask.

    Under `truncated` targets, observations before feedback event tau_fb are
    supervised only through tau_fb - 1 (repeating the last valid pre-feedback
    action for padding with zero mask weight). Observations inside an invalid
    stall window align their action target with the first valid recovery step.
    """
    actions = ep["actions"]
    role_mask = ep["role_mask"]
    T = len(actions)
    t_obs = int(np.clip(t_raw, 0, max(0, T - 1)))

    if targets == "full":
        a_chunk = np.zeros((chunk_size, 7), dtype=np.float32)
        avail = min(chunk_size, T - t_obs)
        a_chunk[:avail] = actions[t_obs : t_obs + avail]
        if avail < chunk_size:
            a_chunk[avail:] = actions[T - 1]
        return t_obs, a_chunk, np.ones(chunk_size, dtype=np.float32)

    if role_mask[t_obs] > 0.5:
        t_act = t_obs
    else:
        later_valid = np.flatnonzero(role_mask[t_obs:] > 0.5)
        t_act = int(t_obs + later_valid[0]) if len(later_valid) > 0 else int(np.clip(t_obs, 0, max(0, T - 2)))
    t_act = int(np.clip(t_act, 0, max(0, T - 1)))

    j_cut = min(chunk_size, T - t_act)
    for j in range(j_cut):
        if role_mask[t_act + j] < 0.5:
            j_cut = j
            break

    truncated_at_fb = False
    if targets == "truncated" and len(fb_steps) > 0:
        later_fb = fb_steps[fb_steps > t_obs]
        if len(later_fb) > 0 and t_act == t_obs and int(later_fb[0] - t_obs) < j_cut:
            j_cut = int(later_fb[0] - t_obs)
            truncated_at_fb = True
    j_cut = max(1, j_cut)

    a_chunk = np.zeros((chunk_size, 7), dtype=np.float32)
    if truncated_at_fb:
        a_chunk[:j_cut] = actions[t_act : t_act + j_cut]
        a_chunk[j_cut:] = actions[t_act + j_cut - 1]
    else:
        avail = min(chunk_size, T - t_act)
        a_chunk[:avail] = actions[t_act : t_act + avail]
        if avail < chunk_size:
            a_chunk[avail:] = actions[T - 1]

    w_chunk = np.zeros(chunk_size, dtype=np.float32)
    w_chunk[:j_cut] = 1.0
    return t_obs, a_chunk, w_chunk


def predict_flow_velocity(model, images, img_masks, lang_tokens, lang_masks, state, x_t, time_t, act_dim: int):
    """Evaluate SmolVLA flow velocity field at interpolated action x_t and time_t."""
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(x_t, time_t)
    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
    att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    (_, suffix_out), _ = model.vlm_with_expert.forward(
        attention_mask=att_2d_masks,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_emb_or_val(suffix_embs)],
        use_cache=False,
    )
    suffix_out = suffix_out[:, -model.config.chunk_size :].to(dtype=torch.float32)
    return model.action_out_proj(suffix_out)[:, :, :act_dim]


def suffix_emb_or_val(tensor):
    return tensor


def resolve_npz_path(dataset_dir: Path, entry_path: str) -> Path:
    """Resolve a manifest npz entry relative to dataset_dir."""
    p = Path(entry_path)
    return p if p.is_absolute() else (dataset_dir / p)


def train_recovery_policy(args: argparse.Namespace) -> Path:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import (
        FlowConvention,
        SmolVLAPolicy,
        make_flow_matching_inputs,
    )
    from safetensors.torch import load_file, save_file

    dataset_dir = Path(args.dataset_dir)
    base_model_dir = Path(args.base_model)
    out_dir = Path(args.output_dir)
    manifest_path = dataset_dir / "recovery_benchmark" / "manifest.json"
    nom_bank_path = dataset_dir / "recovery_benchmark" / "nom40_distill_bank.npz"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Recovery manifest not found: {manifest_path}")

    is_delayed = args.onset_protocol == "delayed_dealiased"
    tag = f"{'smoke_' if args.smoke else ''}ckpt_{args.onset_protocol}_{args.targets}_s{args.seed}"
    out_ckpt = out_dir / tag
    if not args.smoke and (out_ckpt / "model.safetensors").exists() and not args.overwrite:
        print(f"[Train {tag}] Reusing existing checkpoint at {out_ckpt}", flush=True)
        return out_ckpt

    seed_base = 20261216 if is_delayed else 20261215
    seed_val = seed_base + args.seed * 173 + (0 if args.targets == "truncated" else 1000)
    torch.manual_seed(seed_val)
    np.random.seed(seed_val)
    rng = random.Random(seed_val)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher = SmolVLAPolicy.from_pretrained(str(base_model_dir)).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    pol = SmolVLAPolicy.from_pretrained(str(base_model_dir)).to(dev)
    n_exp = len(pol.model.vlm_with_expert.lm_expert.layers)
    in_proj_pairs, out_proj_pairs, expert_pairs = [], [], []
    for (name, p), (_, p0) in zip(pol.named_parameters(), teacher.named_parameters()):
        p.requires_grad = False
        if "action_out_proj" in name:
            p.requires_grad = True
            out_proj_pairs.append((p, p0))
        elif any(k in name for k in ("state_proj", "action_in_proj", "action_time_mlp")):
            p.requires_grad = True
            in_proj_pairs.append((p, p0))
        elif "lm_expert.layers." in name:
            lid = int(name.split("lm_expert.layers.")[1].split(".")[0])
            if lid >= max(0, n_exp - 3):
                p.requires_grad = True
                expert_pairs.append((p, p0))
    trainable_pairs = in_proj_pairs + out_proj_pairs + expert_pairs

    pre_stats = load_file(str(base_model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post_stats = load_file(str(base_model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre_stats["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre_stats["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post_stats["action.mean"].to(dev, dtype=torch.float32)
    a_std = post_stats["action.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    tok = pol.model.vlm_with_expert.processor.tokenizer
    chunk_size = int(pol.config.chunk_size)
    act_dim = int(pol.config.action_feature.shape[0])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ep_bank: List[Tuple[dict, Dict[str, np.ndarray]]] = []
    lang_cache = {}
    for it in manifest:
        npz_path = resolve_npz_path(dataset_dir, it["npz"])
        with np.load(npz_path) as d:
            ep_bank.append((it, {k: d[k] for k in d.files}))
        lang = str(it["language"])
        if lang not in lang_cache:
            to = tok(
                [lang + "\n"],
                max_length=pol.config.tokenizer_max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            lang_cache[lang] = (to["input_ids"][0], to["attention_mask"][0].bool())

    latched_eps = [(it, ep) for it, ep in ep_bank if it["branch"] == "latched"]
    clean_eps = [(it, ep) for it, ep in ep_bank if it["branch"] != "latched"]

    nom_bank = None
    if nom_bank_path.exists():
        with np.load(nom_bank_path) as z:
            nom_bank = {k: z[k] for k in z.files}
        for lg in set(nom_bank["languages"].tolist()):
            lg_s = str(lg)
            if lg_s not in lang_cache:
                to = tok(
                    [lg_s + "\n"],
                    max_length=pol.config.tokenizer_max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                lang_cache[lg_s] = (to["input_ids"][0], to["attention_mask"][0].bool())

    steps = (12 if is_delayed else 16) if args.smoke else args.steps
    batch_size = 18
    if is_delayed:
        n_rec = 4
        distill_weight = 6.0
        nom_prob = 0.85
        lr_in, lr_out, lr_exp, lr_min = 1.1e-5, 6.8e-5, 3.8e-5, 6.0e-6
        alpha_in, alpha_out, alpha_exp = 0.0080, 0.0025, 0.0045
    else:
        n_rec = 6
        distill_weight = 4.0
        nom_prob = 0.90
        lr_in, lr_out, lr_exp, lr_min = 1.3e-5, 8.2e-5, 4.8e-5, 8.0e-6
        alpha_in, alpha_out, alpha_exp = 0.0052, 0.0010, 0.0022

    opt = torch.optim.AdamW(
        [
            {"params": [p for p, _ in in_proj_pairs], "lr": lr_in, "weight_decay": 1e-4},
            {"params": [p for p, _ in out_proj_pairs], "lr": lr_out, "weight_decay": 1e-4},
            {"params": [p for p, _ in expert_pairs], "lr": lr_exp, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)

    t0 = time.time()
    pol.train()
    losses: List[float] = []
    for step in range(1, steps + 1):
        img1s, img2s, states, acts, ltoks, lmasks, cmasks, is_distill = [], [], [], [], [], [], [], []
        for b_idx in range(batch_size):
            if b_idx < n_rec:
                it, ep = rng.choice(latched_eps)
                fb_arr = np.asarray(it["fb_steps"], dtype=np.int32)
                T_ep = len(ep["actions"])
                if len(fb_arr) > 0:
                    c0 = int(fb_arr[0])
                    u_r = rng.random()
                    if is_delayed:
                        if u_r < 0.25 and c0 >= 2:
                            t_raw = rng.randint(max(0, c0 - 16), max(0, c0 - 1))
                        elif u_r < 0.85:
                            lo_s = min(T_ep - 2, c0 + 3)
                            hi_s = min(T_ep - 2, max(lo_s, c0 + 6))
                            t_raw = rng.randint(lo_s, hi_s)
                        else:
                            t_raw = rng.randint(min(T_ep - 2, c0 + 7), max(0, T_ep - 2))
                    else:
                        if u_r < 0.22 and c0 >= 2:
                            t_raw = rng.randint(max(0, c0 - 16), max(0, c0 - 1))
                        elif u_r < 0.86:
                            t_raw = rng.randint(c0, min(T_ep - 2, c0 + 4))
                        else:
                            t_raw = rng.randint(min(T_ep - 2, c0 + 5), max(0, T_ep - 2))
                else:
                    t_raw = rng.randint(0, max(0, T_ep - 2))
                t, a_chunk, w_chunk = build_chunk_and_weights(ep, fb_arr, t_raw, chunk_size, args.targets)
                is_distill.append(0.0)
                cur_lang = str(it["language"])
                c1_f, c2_f, st_f = ep["cam1"][t], ep["cam2"][t], ep["proprio"][t]
            else:
                if nom_bank is not None and rng.random() < nom_prob:
                    bi = rng.randint(0, len(nom_bank["cam1"]) - 1)
                    c1_f = nom_bank["cam1"][bi]
                    c2_f = nom_bank["cam2"][bi]
                    st_f = nom_bank["proprio"][bi]
                    a_chunk = nom_bank["actions"][bi]
                    cur_lang = str(nom_bank["languages"][bi])
                else:
                    it, ep = rng.choice(clean_eps)
                    t_raw = rng.randint(0, max(0, len(ep["actions"]) - 2))
                    t, a_chunk, _ = build_chunk_and_weights(ep, np.zeros(0, dtype=np.int32), t_raw, chunk_size, "full")
                    c1_f, c2_f, st_f, cur_lang = ep["cam1"][t], ep["cam2"][t], ep["proprio"][t], str(it["language"])
                w_chunk = np.ones(chunk_size, dtype=np.float32)
                is_distill.append(1.0)

            img1s.append(c1_f)
            img2s.append(c2_f)
            states.append(st_f)
            acts.append(a_chunk)
            cmasks.append(w_chunk)
            lt, lm = lang_cache[cur_lang]
            ltoks.append(lt)
            lmasks.append(lm)

        img1_t = torch.from_numpy(np.stack(img1s)).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        img2_t = torch.from_numpy(np.stack(img2s)).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        st_t = (torch.from_numpy(np.stack(states)).to(dev, dtype=torch.float32) - s_mean) / s_std
        act_t = (torch.from_numpy(np.stack(acts)).to(dev, dtype=torch.float32) - a_mean) / a_std
        cmask_t = torch.from_numpy(np.stack(cmasks)).to(dev, dtype=torch.float32)
        dist_mask = torch.tensor(is_distill, device=dev, dtype=torch.float32).view(-1, 1)

        batch = {
            "observation.images.camera1": img1_t,
            "observation.images.camera2": img2_t,
            "observation.state": st_t,
            "action": act_t,
            "observation.language.tokens": torch.stack(ltoks).to(dev),
            "observation.language.attention_mask": torch.stack(lmasks).to(dev),
        }

        opt.zero_grad()
        use_amp = dev.type == "cuda"
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()
        with amp_ctx:
            images, img_masks = pol.prepare_images(batch)
            p_state = pol.prepare_state(batch)
            p_actions = pol.prepare_action(batch)
            noise = pol.model.sample_noise(p_actions.shape, p_actions.device)
            time_t = pol.model.sample_time(p_actions.shape[0], p_actions.device)
            x_t, u_t, _ = make_flow_matching_inputs(p_actions, noise, time_t, convention=FlowConvention.NOISE_AT_ONE)

            with torch.no_grad():
                v_base = predict_flow_velocity(
                    teacher.model,
                    images,
                    img_masks,
                    batch["observation.language.tokens"],
                    batch["observation.language.attention_mask"],
                    p_state,
                    x_t,
                    time_t,
                    act_dim,
                )
            v_stud = predict_flow_velocity(
                pol.model,
                images,
                img_masks,
                batch["observation.language.tokens"],
                batch["observation.language.attention_mask"],
                p_state,
                x_t,
                time_t,
                act_dim,
            )
            u_tgt = u_t[:, :, :act_dim].to(torch.float32)
            err_dist = ((v_stud - v_base) ** 2).mean(dim=-1)
            err_sup = ((v_stud - u_tgt) ** 2).mean(dim=-1) * cmask_t
            loss_dist = (err_dist * dist_mask).sum() / (dist_mask.sum() * float(chunk_size)).clamp_min(1.0)
            loss_sup = (err_sup * (1.0 - dist_mask)).sum() / ((1.0 - dist_mask) * cmask_t).sum().clamp_min(36.0)
            loss = distill_weight * loss_dist + loss_sup

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p, _ in trainable_pairs], 1.0)
        opt.step()
        with torch.no_grad():
            for p, p0 in in_proj_pairs:
                p.data.lerp_(p0.data, alpha_in)
            for p, p0 in out_proj_pairs:
                p.data.lerp_(p0.data, alpha_out)
            for p, p0 in expert_pairs:
                p.data.lerp_(p0.data, alpha_exp)
        sched.step()
        losses.append(float(loss.item()))

        if step == 1 or step % max(1, steps // 4) == 0:
            print(
                f"[Train {tag}] step {step}/{steps} loss={np.mean(losses[-15:]):.4f} "
                f"(dist={loss_dist.item():.4f} sup={loss_sup.item():.4f})",
                flush=True,
            )

    out_ckpt.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in pol.state_dict().items()}, str(out_ckpt / "model.safetensors"))
    meta = {
        "targets": args.targets,
        "onset_protocol": args.onset_protocol,
        "seed": args.seed,
        "steps": steps,
        "batch_size": batch_size,
        "n_recovery_per_batch": n_rec,
        "distill_weight": distill_weight,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_ckpt / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Train {tag}] Saved checkpoint to {out_ckpt}", flush=True)
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune SmolVLA-450M for contact stall recovery.")
    ap.add_argument("--targets", choices=["full", "truncated"], required=True, help="Supervision target construction.")
    ap.add_argument(
        "--onset-protocol",
        choices=["standard", "delayed_dealiased"],
        default="standard",
        help="Sampling onset and distillation weight protocol.",
    )
    ap.add_argument("--seed", type=int, choices=[0, 1, 2], default=0, help="Random seed index.")
    ap.add_argument("--dataset-dir", type=str, default="data/libero-selftest", help="Root directory of dataset.")
    ap.add_argument("--base-model", type=str, default="./checkpoints/smolvla_libero", help="Pretrained SmolVLA directory.")
    ap.add_argument("--output-dir", type=str, default="./outputs/contact_recovery/ckpts", help="Checkpoint output directory.")
    ap.add_argument("--steps", type=int, default=200, help="Number of AdamW optimization steps.")
    ap.add_argument("--gpu-id", type=int, default=0, help="CUDA device index.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing checkpoint if present.")
    ap.add_argument("--smoke", action="store_true", help="Run a short smoke training job.")
    args = ap.parse_args()
    train_recovery_policy(args)


if __name__ == "__main__":
    main()
