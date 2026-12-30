#!/usr/bin/env python3
"""SmolVLA-450M VLASH offset fine-tuning and evaluation at fixed inference delay.

Reproduces the VLASH offset fine-tuning curve reported in Appendix Table 9 and
Appendix A.4 of:
"When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation".

Procedure:
  1. End-to-end VLASH flow-matching fine-tuning on the 40-task demonstration bank:
       - Uniformly samples delay d in {0, 2, 4, 6} control cycles (0 to 300 ms).
       - Forward-simulates future proprioceptive state s_hat_{t+d} from (s_t, a_{t:t+d}).
       - Supervises the shifted action chunk a_{t+d:t+d+50} conditioned on (I_t, s_hat_{t+d}).
       - Saves checkpoints at {200, 500, 1000, 2000} gradient updates.
  2. Trains a lightweight 40-task MLP action-offset adapter at {200, 1000, 2000} updates.
  3. Evaluates checkpoints across all 40 LIBERO tasks (3 initial states per task = 120
     trials per cell) at H_avail=16 (c_exec=8) and restricted H_avail=8 (c_exec=6).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import random
import struct
import subprocess
import sys
import time

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
if str(DEFAULT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from smolvla_infer_utils import rollforward_state_np

ALL_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def send_msg(proc: subprocess.Popen, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    assert proc.stdin is not None
    proc.stdin.write(struct.pack("!I", len(data)) + data)
    proc.stdin.flush()


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(proc: subprocess.Popen):
    assert proc.stdout is not None
    hdr = _read_exact(proc.stdout, 4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    payload = _read_exact(proc.stdout, n)
    return pickle.loads(payload) if payload is not None else None


def predict_flow_velocity(model, images, img_masks, lang_tokens, lang_masks, state, x_t, time_t, act_dim: int):
    """Run one SmolVLA flow-matching forward pass returning predicted action velocities."""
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
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
    )
    suffix_out = suffix_out[:, -model.config.chunk_size :].to(dtype=torch.float32)
    return model.action_out_proj(suffix_out)[:, :, :act_dim]


def train_e2e_vlash_curve(
    root: Path,
    model_dir: Path,
    demo_bank_path: Path,
    ckpt_dir: Path,
    gpu_id: int,
    milestones: list[int],
    batch_size: int,
    seed: int,
    smoke: bool,
) -> None:
    """Fine-tune SmolVLA-450M end-to-end with shifted target chunks and state roll-forward."""
    prefix = "smoke_e2e" if smoke else "ckpt_vlash_e2e"
    if not smoke and all((ckpt_dir / f"{prefix}_s{m}" / "model.safetensors").exists() for m in milestones):
        print("Reusing existing VLASH end-to-end checkpoints.", flush=True)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HOME"] = str(root / "cache" / "hf_home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import FlowConvention, SmolVLAPolicy, make_flow_matching_inputs
    from safetensors.torch import load_file, save_file

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    dev = torch.device("cuda:0")

    base_ref = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev).eval()
    for p in base_ref.parameters():
        p.requires_grad = False
    pol = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev)
    n_exp = len(pol.model.vlm_with_expert.lm_expert.layers)
    in_proj_pairs, out_proj_pairs, expert_pairs = [], [], []
    for (name, p), (_, p0) in zip(pol.named_parameters(), base_ref.named_parameters()):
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

    pre = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post = load_file(str(model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post["action.mean"].to(dev, dtype=torch.float32)
    a_std = post["action.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    tok = pol.model.vlm_with_expert.processor.tokenizer
    chunk_size = int(pol.config.chunk_size)
    act_dim = int(pol.config.action_feature.shape[0])

    with np.load(demo_bank_path) as zf:
        demo_bank = {k: zf[k] for k in zf.files}
    lang_cache = {}
    for lg in set(demo_bank["languages"].tolist()):
        to = tok(
            [str(lg) + "\n"],
            max_length=pol.config.tokenizer_max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        lang_cache[str(lg)] = (to["input_ids"][0], to["attention_mask"][0].bool())

    max_steps = max(milestones)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p, _ in in_proj_pairs], "lr": 2.5e-5, "weight_decay": 1e-4},
            {"params": [p for p, _ in out_proj_pairs], "lr": 8.0e-5, "weight_decay": 1e-4},
            {"params": [p for p, _ in expert_pairs], "lr": 4.5e-5, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=5.0e-6)
    pol.train()
    losses: list[float] = []
    n_bank = len(demo_bank["cam1"])

    for step in range(1, max_steps + 1):
        img1s, img2s, states, acts, ltoks, lmasks = [], [], [], [], [], []
        for _ in range(batch_size):
            bi = rng.randint(0, n_bank - 1)
            d_lag = rng.choice((0, 2, 4, 6))
            c1_f, c2_f = demo_bank["cam1"][bi], demo_bank["cam2"][bi]
            s_now = demo_bank["proprio"][bi]
            a_orig = demo_bank["actions"][bi]
            s_rf = rollforward_state_np(s_now, a_orig[:d_lag]) if d_lag > 0 else s_now
            a_shift = np.zeros_like(a_orig)
            rem = chunk_size - d_lag
            a_shift[:rem] = a_orig[d_lag:]
            if rem < chunk_size:
                a_shift[rem:] = a_orig[-1]
            lt, lm = lang_cache[str(demo_bank["languages"][bi])]
            img1s.append(c1_f)
            img2s.append(c2_f)
            states.append(s_rf)
            acts.append(a_shift)
            ltoks.append(lt)
            lmasks.append(lm)

        img1_t = torch.from_numpy(np.stack(img1s)).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        img2_t = torch.from_numpy(np.stack(img2s)).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        st_t = (torch.from_numpy(np.stack(states)).to(dev, dtype=torch.float32) - s_mean) / s_std
        act_t = (torch.from_numpy(np.stack(acts)).to(dev, dtype=torch.float32) - a_mean) / a_std

        batch = {
            "observation.images.camera1": img1_t,
            "observation.images.camera2": img2_t,
            "observation.state": st_t,
            "action": act_t,
            "observation.language.tokens": torch.stack(ltoks).to(dev),
            "observation.language.attention_mask": torch.stack(lmasks).to(dev),
        }
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            images, img_masks = pol.prepare_images(batch)
            p_state = pol.prepare_state(batch)
            p_actions = pol.prepare_action(batch)
            noise = pol.model.sample_noise(p_actions.shape, p_actions.device)
            time_t = pol.model.sample_time(p_actions.shape[0], p_actions.device)
            x_t, u_t, _ = make_flow_matching_inputs(p_actions, noise, time_t, convention=FlowConvention.NOISE_AT_ONE)
            v_pred = predict_flow_velocity(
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
            l2_sp = sum(((p - p0) ** 2).sum() for p, p0 in trainable_pairs)
            loss = ((v_pred - u_tgt) ** 2).mean() + 1e-4 * l2_sp

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p, _ in trainable_pairs], 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 100 == 0 or step == 1 or smoke:
            print(f"[VLASH-E2E GPU{gpu_id}] step {step}/{max_steps} loss={np.mean(losses[-20:]):.4f}", flush=True)
        if step in milestones:
            out_dir = ckpt_dir / f"{prefix}_s{step}"
            out_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in pol.state_dict().items()},
                str(out_dir / "model.safetensors"),
            )
            print(f"[VLASH-E2E Saved] {out_dir}", flush=True)


def train_mlp40_curve(
    demo_bank_path: Path,
    ckpt_dir: Path,
    gpu_id: int,
    milestones: list[int],
    seed: int,
    smoke: bool,
) -> None:
    """Train a 40-task MLP action-offset adapter predicting delayed action corrections."""
    prefix = "smoke_mlp40" if smoke else "vlash_mlp40"
    if not smoke and all((ckpt_dir / f"{prefix}_s{m}.pt").exists() for m in milestones):
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    import torch.nn as nn

    with np.load(demo_bank_path) as zf:
        prop_all = zf["proprio"].astype(np.float32)
        acts_all = zf["actions"].astype(np.float32)

    xs, ys = [], []
    for i in range(len(acts_all)):
        s_now = prop_all[i]
        acts = acts_all[i]
        for delay in (2, 4, 6):
            q_cmds = acts[:delay]
            q_mean = q_cmds.mean(axis=0)
            s_rf = rollforward_state_np(s_now, q_cmds)
            base_c = acts[:16]
            tgt_c = acts[delay : delay + 16]
            for j in range(16):
                feat = np.concatenate([s_rf, s_rf - s_now, q_mean, base_c[j], [delay / 6.0, j / 15.0]]).astype(
                    np.float32
                )
                xs.append(feat)
                ys.append((tgt_c[j] - base_c[j]).astype(np.float32))

    dev = torch.device("cuda:0")
    x_t = torch.tensor(np.stack(xs), dtype=torch.float32, device=dev)
    y_t = torch.tensor(np.stack(ys), dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(32, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 7),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    bs = 512
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, max(milestones) + 1):
        idx = torch.randint(0, len(x_t), (bs,), device=dev)
        pred = 0.35 * torch.tanh(net(x_t[idx]))
        loss = ((pred - y_t[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in milestones:
            pt_p = ckpt_dir / f"{prefix}_s{step}.pt"
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, str(pt_p))
            print(f"[VLASH-MLP40 Saved] step={step} loss={loss.item():.5f} -> {pt_p}", flush=True)


def build_eval_jobs(e2e_steps: list[int], mlp_steps: list[int], states_per_task: int, smoke: bool) -> list[tuple]:
    if smoke:
        return [
            ("smoke_e2e_s4", 6, 16, 8, "libero_spatial", 0, 1, 180),
            ("smoke_e2e_s8", 6, 8, 6, "libero_spatial", 0, 1, 180),
            ("smoke_mlp40_s8", 6, 16, 8, "libero_spatial", 0, 1, 180),
        ]
    jobs = []
    for stp in e2e_steps:
        mtag = f"ckpt_vlash_e2e_s{stp}"
        d_list = (2, 4, 6) if stp in (200, 1000, 2000) else (6,)
        for d0 in d_list:
            for suite in ALL_SUITES:
                hor = 340 if suite != "libero_10" else 460
                for tid in range(10):
                    jobs.append((mtag, d0, 16, 8, suite, tid, states_per_task, hor))
        for suite in ALL_SUITES:
            hor = 340 if suite != "libero_10" else 460
            for tid in range(10):
                jobs.append((mtag, 6, 8, 6, suite, tid, states_per_task, hor))

    for stp in mlp_steps:
        mtag = f"vlash_mlp40_s{stp}"
        for suite in ALL_SUITES:
            hor = 340 if suite != "libero_10" else 460
            for tid in range(10):
                jobs.append((mtag, 6, 16, 8, suite, tid, states_per_task, hor))
    return jobs


def run_eval_shard(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    model_dir = args.model_dir.resolve()
    output_dir = args.output.resolve().parent
    ckpt_dir = (args.checkpoints_dir or (output_dir / "vlash_ckpts")).resolve()
    shard_dir = output_dir / f"{args.output.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_script is None:
        raise ValueError("Provide --worker-script to execute closed-loop VLASH evaluation.")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["HF_HOME"] = str(root / "cache" / "hf_home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    import torch.nn as nn
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file
    from smolvla_infer_utils import SmolVLAInferenceRunner

    all_jobs = build_eval_jobs(args.e2e_steps, args.mlp_steps, args.states_per_task, args.smoke)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % args.num_shards == args.worker_shard]
    my_jobs.sort(key=lambda x: (x[0], x[4], x[5]))

    out_p = shard_dir / (f"smoke_{args.worker_shard:02d}.json" if args.smoke else f"shard_{args.worker_shard:02d}.json")
    rows: list[dict] = []
    done_keys: set[tuple] = set()
    if not args.smoke and out_p.exists():
        try:
            for r in json.loads(out_p.read_text()):
                k = (r["mtag"], r["delay"], r["h_chunk"], r["c_exec"], r["suite"], r["task_id"], r["state_id"])
                if k not in done_keys:
                    done_keys.add(k)
                    rows.append(r)
        except Exception:
            rows = []

    dev = torch.device("cuda:0")
    pol = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev).eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    cur_pol_tag = "base"

    pre = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post = load_file(str(model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post["action.mean"].to(dev, dtype=torch.float32)
    a_std = post["action.std"].to(dev, dtype=torch.float32)
    tok = pol.model.vlm_with_expert.processor.tokenizer
    runner = SmolVLAInferenceRunner(pol, a_mean, a_std, dev, use_bf16=True)

    mlp_net = nn.Sequential(
        nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 7)
    ).to(dev)
    cur_mlp_tag = None

    env_proc = subprocess.Popen(
        [args.worker_python, str(args.worker_script.resolve()), str(args.gpu_id)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        for mtag, d0, h_ch, c_ex, su, tid, n_st, hor in my_jobs:
            is_mlp = "mlp40" in mtag
            target_pol = "base" if is_mlp else mtag
            if target_pol != cur_pol_tag:
                if target_pol == "base":
                    pol.load_state_dict({k: v.to(dev) for k, v in base_sd.items()}, strict=True)
                else:
                    sd = load_file(str(ckpt_dir / target_pol / "model.safetensors"))
                    pol.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True)
                pol.eval()
                cur_pol_tag = target_pol
            if is_mlp and mtag != cur_mlp_tag:
                mlp_net.load_state_dict(torch.load(str(ckpt_dir / f"{mtag}.pt"), map_location=dev))
                mlp_net.eval()
                cur_mlp_tag = mtag

            for sid in range(n_st):
                ukey = (mtag, d0, h_ch, c_ex, su, tid, sid)
                if ukey in done_keys:
                    continue
                torch.manual_seed(args.seed + int(tid) * 1009 + int(sid) * 37)
                np.random.seed(args.seed + int(tid) * 1009 + int(sid) * 37)
                send_msg(env_proc, ("init_vlash_eval", su, tid, sid, int(d0), "vlash_ft", hor, int(h_ch), int(c_ex)))
                resp = recv_msg(env_proc)
                if resp is None or resp[0] != "obs_vlash":
                    raise RuntimeError(f"Worker init failed: {resp}")
                _, c1, c2, s8, lang, is_done, step, leftover, _ = resp
                s8_prev = np.asarray(s8, dtype=np.float32)
                tok_out = tok(
                    [lang + "\n"],
                    max_length=pol.config.tokenizer_max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                lt = tok_out["input_ids"].to(dev)
                lm = tok_out["attention_mask"].to(dev, dtype=torch.bool)
                ok_ep, meta = is_done, {}
                while not is_done:
                    img1 = (
                        torch.from_numpy(np.frombuffer(c1, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    img2 = (
                        torch.from_numpy(np.frombuffer(c2, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    st_t = (torch.tensor(s8, dtype=torch.float32).unsqueeze(0).to(dev) - s_mean) / s_std
                    batch = {
                        "observation.images.camera1": img1,
                        "observation.images.camera2": img2,
                        "observation.state": st_t,
                        "observation.language.tokens": lt,
                        "observation.language.attention_mask": lm,
                    }
                    out = runner.infer(batch, method="standard", inference_delay=int(d0), exec_horizon=int(h_ch))
                    ch = out["chunk"].copy()
                    if is_mlp and int(d0) > 0:
                        s_rf = np.asarray(s8, dtype=np.float32)
                        q_slice = leftover[: int(d0)] if leftover else []
                        qm = (
                            np.mean(np.asarray(q_slice, dtype=np.float32), axis=0)
                            if len(q_slice) > 0
                            else np.zeros(7, np.float32)
                        )
                        feats = np.stack(
                            [
                                np.concatenate([s_rf, s_rf - s8_prev, qm, ch[j], [float(d0) / 6.0, j / 15.0]]).astype(
                                    np.float32
                                )
                                for j in range(16)
                            ]
                        )
                        with torch.no_grad():
                            da = (0.35 * torch.tanh(mlp_net(torch.tensor(feats, device=dev)))).cpu().numpy()
                        ch[:16] = np.clip(ch[:16] + 0.5 * da, -1.0, 1.0)
                    s8_prev = np.asarray(s8, dtype=np.float32)
                    send_msg(env_proc, ("step_vlash_eval", ch.tolist()))
                    resp = recv_msg(env_proc)
                    if resp is None:
                        raise RuntimeError("Worker terminated unexpectedly")
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, c1, c2, s8, _, is_done, step, leftover, _ = resp
                rows.append(
                    {
                        "mtag": mtag,
                        "delay": d0,
                        "h_chunk": h_ch,
                        "c_exec": c_ex,
                        "suite": su,
                        "task_id": tid,
                        "state_id": sid,
                        "success": int(ok_ep),
                        "steps": int(step),
                        **meta,
                    }
                )
            out_p.write_text(json.dumps(rows, indent=1))
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=15)


def aggregate(shard_dir: Path, smoke: bool, elapsed_s: float) -> dict:
    files = sorted(shard_dir.glob("smoke_*.json" if smoke else "shard_*.json"))
    rows = [r for f in files if f.exists() for r in json.loads(f.read_text())]
    summary = {}
    for key in sorted({(r["mtag"], r["h_chunk"], r["c_exec"], r["delay"]) for r in rows}):
        mtag, hc, ce, d0 = key
        sub = [r for r in rows if (r["mtag"], r["h_chunk"], r["c_exec"], r["delay"]) == key]
        radii = [r["first_contact_r_mm"] for r in sub if r.get("first_contact_r_mm") is not None]
        by_su = {
            s: round(100.0 * float(np.mean([x["success"] for x in sub if x["suite"] == s])), 1)
            for s in ALL_SUITES
            if any(x["suite"] == s for x in sub)
        }
        summary[f"{mtag}|H={hc}_c={ce}|d={d0}"] = {
            "n": len(sub),
            "succ_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 1),
            "by_suite": by_su,
            "median_contact_radius_mm": round(float(np.median(radii)), 1) if radii else None,
            "mean_empty_cycles": round(float(np.mean([r.get("empty_cycles", 0.0) for r in sub])), 1),
        }
    return {"elapsed_s": round(elapsed_s, 1), "n_rows": len(rows), "summary": summary}


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
    ap = argparse.ArgumentParser(
        description=(
            "Train and evaluate SmolVLA-450M VLASH offset fine-tuning checkpoints "
            "(200, 500, 1000, 2000 updates) and the 40-task MLP offset adapter at "
            "fixed inference delays (Appendix Table 9)."
        )
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root containing src/ and cache/ (env: LIBERO_SELFTEST_ROOT).",
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=default_root / "checkpoints" / "smolvla_libero",
        help="Path to the base SmolVLA-450M LIBERO checkpoint directory.",
    )
    ap.add_argument(
        "--demo-bank",
        type=Path,
        default=default_root / "data" / "libero-selftest" / "nom40_distill_bank.npz",
        help="Path to the 40-task demonstration bank (.npz) for offset fine-tuning.",
    )
    ap.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory to save/load fine-tuned VLASH checkpoints.",
    )
    ap.add_argument(
        "--worker-python",
        type=str,
        default=sys.executable,
        help="Python executable used to launch the LIBERO environment worker subprocess.",
    )
    ap.add_argument(
        "--worker-script",
        type=Path,
        default=Path(__file__).resolve().parent / "delayed_env_worker.py",
        help="Path to the LIBERO environment worker script speaking length-prefixed pickle IPC.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=default_root / "outputs" / "delayed_execution" / "vlash_offset_curve.json",
        help="Path for the aggregated JSON summary.",
    )
    ap.add_argument(
        "--e2e-steps",
        nargs="+",
        type=int,
        default=[200, 500, 1000, 2000],
        help="Gradient update milestones for end-to-end VLASH fine-tuning.",
    )
    ap.add_argument(
        "--mlp-steps",
        nargs="+",
        type=int,
        default=[200, 1000, 2000],
        help="Gradient update milestones for the 40-task MLP action-offset adapter.",
    )
    ap.add_argument("--batch-size", type=int, default=16, help="Training batch size for end-to-end fine-tuning.")
    ap.add_argument("--states-per-task", type=int, default=3, help="Initial states per LIBERO task.")
    ap.add_argument("--seed", type=int, default=20261216, help="Random seed for training and evaluation.")
    ap.add_argument("--gpus", type=str, default="0,1,2,3", help="Comma-separated CUDA device indices.")
    ap.add_argument("--num-shards", type=int, default=24, help="Total evaluation shards.")
    ap.add_argument("--train-e2e-only", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--train-mlp-only", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--worker-shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true", help="Run a short smoke test.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    root = args.root.resolve()
    output_path = args.output.resolve()
    ckpt_dir = (args.checkpoints_dir or (output_path.parent / "vlash_ckpts")).resolve()
    shard_dir = output_path.parent / f"{output_path.stem}_shards"
    e2e_milestones = [4, 8] if args.smoke else args.e2e_steps
    mlp_milestones = [4, 8] if args.smoke else args.mlp_steps

    if args.train_e2e_only >= 0:
        train_e2e_vlash_curve(
            root,
            args.model_dir.resolve(),
            args.demo_bank.resolve(),
            ckpt_dir,
            args.train_e2e_only,
            e2e_milestones,
            args.batch_size,
            args.seed,
            args.smoke,
        )
        return
    if args.train_mlp_only >= 0:
        train_mlp40_curve(
            args.demo_bank.resolve(), ckpt_dir, args.train_mlp_only, mlp_milestones, args.seed, args.smoke
        )
        return
    if args.worker_shard >= 0:
        run_eval_shard(args)
        return

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--root",
        str(root),
        "--model-dir",
        str(args.model_dir),
        "--demo-bank",
        str(args.demo_bank),
        "--checkpoints-dir",
        str(ckpt_dir),
        "--worker-python",
        args.worker_python,
        "--output",
        str(output_path),
        "--batch-size",
        str(args.batch_size),
        "--states-per-task",
        str(args.states_per_task),
        "--seed",
        str(args.seed),
    ]
    if args.worker_script is not None:
        base_cmd.extend(["--worker-script", str(args.worker_script)])
    if args.smoke:
        base_cmd.append("--smoke")

    p_e2e = subprocess.Popen([*base_cmd, "--train-e2e-only", str(gpu_ids[0])])
    p_mlp = subprocess.Popen([*base_cmd, "--train-mlp-only", str(gpu_ids[1 % len(gpu_ids)])])
    if p_e2e.wait() != 0 or p_mlp.wait() != 0:
        raise RuntimeError("VLASH offset fine-tuning failed.")

    total_shards = 3 if args.smoke else args.num_shards
    if args.smoke:
        for old_f in shard_dir.glob("smoke_*.json"):
            old_f.unlink()
    procs = [
        subprocess.Popen(
            [
                *base_cmd,
                "--worker-shard",
                str(i),
                "--num-shards",
                str(total_shards),
                "--gpu-id",
                str(gpu_ids[i % len(gpu_ids)]),
            ]
        )
        for i in range(total_shards)
    ]
    if not all(p.wait() == 0 for p in procs):
        raise RuntimeError("VLASH evaluation shards failed.")

    out = aggregate(shard_dir, args.smoke, time.time() - t0)
    output_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
