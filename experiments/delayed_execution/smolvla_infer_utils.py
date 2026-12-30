#!/usr/bin/env python3
"""Self-contained SmolVLA-450M flow-matching inference helpers.

Provides inference routines for:
  - Standard Euler sampling (M=10 steps)
  - Reduced-step Euler sampling (M=4 steps)
  - Guided Real-Time Chunking (RTC) with linear prefix attention and VJP guidance
  - Training-time action conditioning (clean prefix inpainting)
  - Adaptive execution horizon helpers (DVAC and attention-based AutoHorizon)
"""
from __future__ import annotations

from collections import deque
import contextlib
import math
import time

import numpy as np
import torch


class DVACState:
    """Rolling variance tracker for dynamic action-chunk horizon selection."""

    def __init__(self, m: int = 5, alpha: float = 2.0, n_min: int = 2, n_max: int = 16):
        self.buf: deque[np.ndarray] = deque(maxlen=m)
        self.alpha = alpha
        self.n_min = n_min
        self.n_max = n_max

    def select_horizon(self, v_seq: np.ndarray) -> tuple[int, float]:
        """Select execution horizon given per-step flow prediction variance."""
        v_win = np.asarray(v_seq[: self.n_max], dtype=np.float64)
        if len(self.buf) == 0:
            mu_s = float(np.mean(v_win))
            sig_s = float(np.std(v_win)) + 1e-8
        else:
            all_v = np.concatenate(list(self.buf), axis=0)
            mu_s = float(np.mean(all_v))
            sig_s = float(np.std(all_v)) + 1e-8
        tau_s = mu_s + self.alpha * sig_s
        high_k = np.flatnonzero(v_win > tau_s)
        n_exec = self.n_max if len(high_k) == 0 else max(self.n_min, int(high_k[0]))
        self.buf.append(v_win.copy())
        return int(n_exec), float(np.sum(v_win))


def compute_autohorizon_from_attn(
    s_mat: np.ndarray,
    p_hor: int = 16,
    q: float = 0.9,
    tau: float = 0.3,
    n_min: int = 3,
) -> int:
    """Estimate execution horizon from an action-expert self-attention matrix."""
    s_norm = np.asarray(s_mat[:p_hor, :p_hor], dtype=np.float64)
    s_norm = np.clip(s_norm, 1e-9, None)
    s_norm = s_norm / np.sum(s_norm, axis=-1, keepdims=True)
    p = s_norm.shape[0]
    if p <= n_min:
        return max(n_min, p)

    def _one_dir(mat: np.ndarray) -> int:
        ent = -np.sum(mat * np.log(mat), axis=-1) / max(math.log(p), 1e-6)
        q_thr = float(np.quantile(ent, q))
        r_set = set(np.flatnonzero(ent <= q_thr + 1e-9).tolist())
        j_idx = np.arange(p, dtype=np.float64)
        mu = np.maximum.accumulate(mat @ j_idx)
        dmu = np.diff(mu, prepend=mu[0])
        cand = [i for i in range(1, p) if (i in r_set and dmu[i] < tau)]
        if not cand:
            return p
        return int(math.floor(mu[min(cand)])) + 1

    n_f = _one_dir(s_norm)
    n_b = _one_dir(s_norm[::-1, ::-1])
    n_est = p if (n_f + n_b >= p) else n_f
    return int(np.clip(n_est, n_min, p))


def rollforward_state_np(state_8: np.ndarray, actions_q: np.ndarray, dt: float = 0.05) -> np.ndarray:
    """Forward-simulate an 8-D proprioceptive state across queued relative actions."""
    eef = state_8[:3].astype(np.float64).copy()
    aa = state_8[3:6].astype(np.float64).copy()
    grip = state_8[6:8].astype(np.float32).copy()
    for act in actions_q:
        eef = eef + dt * act[:3].astype(np.float64)
        aa = aa + 0.25 * act[3:6].astype(np.float64)
        if float(act[6]) > 0.2:
            grip = np.array([0.002, -0.002], dtype=np.float32)
        elif float(act[6]) < -0.2:
            grip = np.array([0.038, -0.038], dtype=np.float32)
    return np.concatenate([eef.astype(np.float32), aa.astype(np.float32), grip]).astype(np.float32)


class SmolVLAInferenceRunner:
    """Unified inference wrapper for SmolVLA-450M supporting standard and RTC sampling."""

    def __init__(
        self,
        policy,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        device: torch.device,
        use_bf16: bool = True,
        max_guidance_weight: float = 5.0,
        rtc_execution_horizon: int = 8,
    ):
        from lerobot.configs import RTCAttentionSchedule
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.policies.rtc.modeling_rtc import RTCProcessor
        from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope

        self.pol = policy
        self.a_mean = action_mean
        self.a_std = action_std
        self.dev = device
        self.use_bf16 = use_bf16
        self._make_att_2d_masks = make_att_2d_masks
        self._apply_rope = apply_rope

        rtc_cfg = RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule.LINEAR,
            max_guidance_weight=max_guidance_weight,
            execution_horizon=rtc_execution_horizon,
        )
        self.rtc_proc = RTCProcessor(rtc_cfg)

    def _prefill(self, batch: dict[str, torch.Tensor]):
        m = self.pol.model
        images, img_masks = self.pol.prepare_images(batch)
        state = self.pol.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d = self._make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_kv = m.vlm_with_expert.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=m.config.use_cache,
        )
        return state.shape[0], prefix_pad_masks, past_kv

    def _denoise_step_with_self_attn(
        self,
        prefix_pad_masks: torch.Tensor,
        past_kv,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, np.ndarray]:
        m = self.pol.model
        vwe = m.vlm_with_expert
        c_len = m.config.chunk_size
        pos_ids = torch.arange(c_len, device=self.dev, dtype=torch.long).unsqueeze(0)
        q_list: list[torch.Tensor] = []
        k_list: list[torch.Tensor] = []
        handles = []
        for layer in vwe.lm_expert.layers:
            sa = layer.self_attn
            if sa.k_proj.in_features != sa.q_proj.in_features:
                continue
            hdim = sa.head_dim
            handles.append(
                sa.q_proj.register_forward_hook(
                    lambda _mod, _inp, out, hd=hdim: q_list.append(
                        out[:, -c_len:, :].view(1, c_len, -1, hd).detach()
                    )
                )
            )
            handles.append(
                sa.k_proj.register_forward_hook(
                    lambda _mod, _inp, out, hd=hdim: k_list.append(
                        out[:, -c_len:, :].view(1, c_len, -1, hd).detach()
                    )
                )
            )
        try:
            v_t = m.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_kv,
                x_t=x_t,
                timestep=timestep,
            )
        finally:
            for h in handles:
                h.remove()

        mats = []
        for q, k in zip(q_list, k_list):
            qr = self._apply_rope(q, pos_ids).float()
            kr = self._apply_rope(k, pos_ids).float()
            if kr.shape[2] != qr.shape[2]:
                kr = kr.repeat_interleave(qr.shape[2] // kr.shape[2], dim=2)
            logits = torch.matmul(qr[0].permute(1, 0, 2), kr[0].permute(1, 2, 0)) / math.sqrt(qr.shape[-1])
            mats.append(torch.softmax(logits, dim=-1).mean(dim=0))
        s_attn = torch.stack(mats, dim=0).mean(dim=0).cpu().numpy()
        return v_t, s_attn

    def infer(
        self,
        batch: dict[str, torch.Tensor],
        method: str = "standard",
        num_steps: int = 10,
        dvac_state: DVACState | None = None,
        prev_leftover_norm: torch.Tensor | None = None,
        inference_delay: int = 0,
        exec_horizon: int = 8,
        autohorizon_p: int = 16,
    ) -> dict:
        """Run one SmolVLA inference call and return unnormalized action chunk and metadata."""
        m = self.pol.model
        torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        amp_ctx = (
            (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
            if self.use_bf16
            else contextlib.nullcontext
        )

        if method == "rtc_guided" and prev_leftover_norm is not None and inference_delay > 0:
            with torch.no_grad(), amp_ctx():
                bsize, prefix_pad_masks, past_kv = self._prefill(batch)
                x_t = m.sample_noise((bsize, m.config.chunk_size, m.config.max_action_dim), self.dev)
            dt = -1.0 / num_steps
            d_eff = min(int(inference_delay), int(prev_leftover_norm.shape[1]), m.config.chunk_size - 2)
            for step in range(num_steps):
                t_scalar = 1.0 + step * dt
                t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=self.dev)
                with amp_ctx():
                    v_t = self.rtc_proc.denoise_step(
                        x_t=x_t,
                        prev_chunk_left_over=prev_leftover_norm,
                        inference_delay=d_eff,
                        time=t_scalar,
                        original_denoise_step_partial=lambda inp, ts=t_tensor: m.denoise_step(
                            prefix_pad_masks=prefix_pad_masks,
                            past_key_values=past_kv,
                            x_t=inp,
                            timestep=ts,
                        ),
                        execution_horizon=exec_horizon,
                    )
                x_t = (x_t + dt * v_t).detach()
            x_final = x_t
            n_exec = exec_horizon
            extra: dict = {}
        elif method == "training_rtc":
            with torch.inference_mode(), amp_ctx():
                bsize, prefix_pad_masks, past_kv = self._prefill(batch)
                x_t = m.sample_noise((bsize, m.config.chunk_size, m.config.max_action_dim), self.dev)
                d_eff = 0
                if prev_leftover_norm is not None and inference_delay > 0:
                    d_eff = min(int(inference_delay), int(prev_leftover_norm.shape[1]), m.config.chunk_size - 2)
                dt = -1.0 / num_steps
                for step in range(num_steps):
                    if d_eff > 0:
                        x_t[:, :d_eff, :] = prev_leftover_norm[:, :d_eff, :].to(x_t.dtype)
                    t_scalar = 1.0 + step * dt
                    t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=self.dev)
                    v_t = m.denoise_step(
                        prefix_pad_masks=prefix_pad_masks,
                        past_key_values=past_kv,
                        x_t=x_t,
                        timestep=t_tensor,
                    )
                    x_t = x_t + dt * v_t
                if d_eff > 0:
                    x_t[:, :d_eff, :] = prev_leftover_norm[:, :d_eff, :].to(x_t.dtype)
                x_final = x_t
            n_exec = exec_horizon
            extra = {"d_cond": d_eff}
        else:
            steps = 4 if method == "faster_m4" else num_steps
            with torch.inference_mode(), amp_ctx():
                bsize, prefix_pad_masks, past_kv = self._prefill(batch)
                x_t = m.sample_noise((bsize, m.config.chunk_size, m.config.max_action_dim), self.dev)
                dt = -1.0 / steps
                z_tail = []
                tail_len = min(5, steps)
                s_attn = None
                for step in range(steps):
                    t_scalar = 1.0 + step * dt
                    t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=self.dev)
                    if method == "autohorizon" and step == min(2, steps - 1):
                        v_t, s_attn = self._denoise_step_with_self_attn(prefix_pad_masks, past_kv, x_t, t_tensor)
                    else:
                        v_t = m.denoise_step(
                            prefix_pad_masks=prefix_pad_masks,
                            past_key_values=past_kv,
                            x_t=x_t,
                            timestep=t_tensor,
                        )
                    if method == "dvac" and step >= steps - tail_len:
                        z_i = (x_t - t_scalar * v_t)[0, :, :7].detach().cpu().numpy()
                        z_tail.append(z_i)
                    x_t = x_t + dt * v_t
                x_final = x_t
            n_exec = exec_horizon
            extra = {}
            if method == "dvac":
                z_arr = np.stack(z_tail, axis=0)
                v_seq = np.sum(np.var(z_arr, axis=0), axis=-1)
                if dvac_state is None:
                    raise ValueError("dvac_state must be provided when method='dvac'")
                n_exec, v_tot = dvac_state.select_horizon(v_seq)
                extra["dvac_v_total"] = v_tot
            elif method == "autohorizon" and s_attn is not None:
                n_exec = compute_autohorizon_from_attn(s_attn, p_hor=autohorizon_p, q=0.9, tau=0.3, n_min=4)

        torch.cuda.synchronize(self.dev)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        act_norm_7 = x_final[0, :, :7].detach()
        act_chunk = (act_norm_7 * self.a_std + self.a_mean).cpu().numpy().astype(np.float32)
        return {
            "chunk": act_chunk,
            "chunk_full_norm": x_final.detach(),
            "n_exec": int(n_exec),
            "infer_ms": float(infer_ms),
            **extra,
        }
