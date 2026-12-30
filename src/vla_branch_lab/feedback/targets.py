"""Paired targets and distribution losses; all gradients use ordinary autograd."""
from __future__ import annotations
from typing import Literal
import torch
from torch import Tensor
import torch.nn.functional as F

Source = Literal["base", "teacher", "inverted_teacher", "inverted_base", "reflect_delta"]
MIN_VOCABULARY = 2
MIN_DIMENSIONS = 2
TEMPERATURE_DEFAULT = 1.0


def validate_pair_logits(x: Tensor) -> None:
    if not x.is_floating_point() or x.ndim < MIN_DIMENSIONS:
        raise ValueError("Expected floating logits with shape [..., 2, vocabulary>=2]")
    if x.shape[-2] != 2 or x.shape[-1] < MIN_VOCABULARY:
        raise ValueError("Expected pair dimension == 2 and vocabulary >= 2")
    if not torch.isfinite(x).all():
        raise ValueError("Logits contain non-finite values")


def center_logits(x: Tensor) -> Tensor:
    """Remove softmax-invariant scalar offset at each observation."""
    return x - x.mean(dim=-1, keepdim=True)


def decompose(logits: Tensor) -> tuple[Tensor, Tensor]:
    """Return local midpoint and full contrast (plus - minus)."""
    validate_pair_logits(logits)
    centered = center_logits(logits)
    midpoint = centered.mean(dim=-2)
    contrast = centered[..., 1, :] - centered[..., 0, :]
    return midpoint, contrast


def compose(midpoint: Tensor, contrast: Tensor) -> Tensor:
    if midpoint.shape != contrast.shape:
        raise ValueError("Midpoint and contrast shapes differ")
    minus = midpoint - 0.5 * contrast
    plus = midpoint + 0.5 * contrast
    return torch.stack((minus, plus), dim=-2)


def transplant_targets(base_logits: Tensor, teacher_logits: Tensor, *,
                       midpoint_source: str = "base",
                       contrast_source: str = "teacher") -> Tensor:
    """Synthesize BB, BT, TB, TT, or inverted-contrast targets."""
    validate_pair_logits(base_logits)
    validate_pair_logits(teacher_logits)
    if base_logits.shape != teacher_logits.shape:
        raise ValueError("Base and teacher must have identical shape")
    if midpoint_source not in ("base", "teacher"):
        raise ValueError(f"Unknown midpoint source: {midpoint_source}")
    # Same-source reconstruction is algebraically the original distribution.
    # Avoid a numerically unnecessary centering / subtracting / adding round trip.
    if midpoint_source == contrast_source:
        return (base_logits if midpoint_source == "base" else teacher_logits).detach()
    with torch.no_grad():
        bm, bd = decompose(base_logits.detach())
        tm, td = decompose(teacher_logits.detach())
        chosen_m = bm if midpoint_source == "base" else tm
        if contrast_source == "teacher":
            chosen_d = td
        elif contrast_source == "base":
            chosen_d = bd
        elif contrast_source == "inverted_teacher":
            chosen_d = -td
        elif contrast_source == "inverted_base":
            chosen_d = -bd
        elif contrast_source == "reflect_delta":
            chosen_d = 2 * bd - td
        else:
            raise ValueError(f"Unknown contrast source: {contrast_source}")
        return compose(chosen_m, chosen_d)


def categorical_kl(student_logits: Tensor, target_logits: Tensor, *,
                   temperature: float = TEMPERATURE_DEFAULT) -> Tensor:
    """KL(target || student), one scalar per categorical distribution.

    sum(q-p) is zero for normalized distributions. Including this algebraically
    zero mass term makes the same-input derivative cancel as q-p *before* the
    log-softmax backward reduction. No threshold, skipped update or custom
    backward is involved. Float64 is confined to the small categorical loss.
    """
    if student_logits.shape != target_logits.shape:
        raise ValueError("Student and target shapes differ")
    if not 0 < temperature < float("inf"):
        raise ValueError("Temperature must be finite and positive")
    s_log = F.log_softmax(student_logits.double() / temperature, dim=-1)
    t_log = F.log_softmax(target_logits.detach().double() / temperature, dim=-1)
    q, p = s_log.exp(), t_log.exp()
    return (p * (t_log - s_log) + q - p).sum(-1) * temperature ** 2


def soft_target_kl(student_logits: Tensor, target_logits: Tensor, *,
                   temperature: float = TEMPERATURE_DEFAULT,
                   weights: Tensor | None = None) -> Tensor:
    """Average endpoints, then prefix positions / examples, with optional weights."""
    validate_pair_logits(student_logits)
    validate_pair_logits(target_logits)
    if student_logits.shape != target_logits.shape:
        raise ValueError("Student and target shapes differ")
    per_item = categorical_kl(student_logits, target_logits,
                              temperature=temperature).mean(dim=-1)
    if weights is None:
        return per_item.mean()
    if (weights.shape != per_item.shape or not torch.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Weights must match examples/prefix positions and have positive mass")
    return (per_item * weights).sum() / weights.sum()


def contrast_mse(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    """Finite difference contrast matching: ||d_S - d_T||^2."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Student and teacher shapes differ")
    _, ds = decompose(student_logits)
    _, dt = decompose(teacher_logits.detach())
    return (ds - dt).square().mean()


def squared_error_components(student_logits: Tensor, teacher_logits: Tensor) -> dict[str, Tensor]:
    """Exact MSE decomposition into midpoint and contrast components."""
    sm, sd = decompose(student_logits)
    tm, td = decompose(teacher_logits.detach())
    c_s = center_logits(student_logits)
    c_t = center_logits(teacher_logits.detach())
    endpoint = (c_s - c_t).square().mean()
    midpoint = (sm - tm).square().mean()
    contrast = (sd - td).square().mean()
    return {
        "endpoint": endpoint, "midpoint": midpoint,
        "contrast": contrast, "reconstructed": midpoint + 0.25 * contrast
    }


def compute_five_point_curvature(f_minus_delta: Tensor, f_zero: Tensor, f_plus_delta: Tensor) -> dict[str, Tensor]:
    """Compute midpoint m = (f(-d) + f(+d))/2 and curvature kappa = m - f(0)."""
    c_m = center_logits(f_minus_delta)
    c_0 = center_logits(f_zero)
    c_p = center_logits(f_plus_delta)
    midpoint = 0.5 * (c_m + c_p)
    kappa = midpoint - c_0
    contrast = c_p - c_m
    return {"midpoint": midpoint, "curvature_kappa": kappa, "contrast": contrast}


def compute_shared_endpoint_conflict(m_left: Tensor, d_left: Tensor,
                                    m_right: Tensor, d_right: Tensor) -> Tensor:
    """Compute target discrepancy at shared zero endpoint: target_left(0) - target_right(0)."""
    target_left_zero = m_left + 0.5 * d_left
    target_right_zero = m_right - 0.5 * d_right
    return target_left_zero - target_right_zero


def gaussian_action_kernel_mmd(x: Tensor, y: Tensor,
                               w_x: Tensor | None = None,
                               w_y: Tensor | None = None,
                               sigma: float = 1.0) -> Tensor:
    """Compute MMD^2 with Gaussian RBF kernel between action distributions."""
    gamma = 1.0 / (2.0 * sigma ** 2)
    dist_xx = torch.cdist(x, x).square()
    dist_yy = torch.cdist(y, y).square()
    dist_xy = torch.cdist(x, y).square()
    k_xx = (-gamma * dist_xx).exp()
    k_yy = (-gamma * dist_yy).exp()
    k_xy = (-gamma * dist_xy).exp()
    if w_x is None:
        w_x = torch.full((x.shape[0],), 1.0 / x.shape[0], device=x.device)
    if w_y is None:
        w_y = torch.full((y.shape[0],), 1.0 / y.shape[0], device=y.device)
    term_xx = (w_x.unsqueeze(1) * w_x.unsqueeze(0) * k_xx).sum()
    term_yy = (w_y.unsqueeze(1) * w_y.unsqueeze(0) * k_yy).sum()
    term_xy = (w_x.unsqueeze(1) * w_y.unsqueeze(0) * k_xy).sum()
    return term_xx + term_yy - 2.0 * term_xy


def categorical_js(first: Tensor, second: Tensor) -> Tensor:
    """Jensen-Shannon divergence with gradients into both distributions."""
    a = first.double().log_softmax(-1)
    b = second.double().log_softmax(-1)
    middle = torch.logaddexp(a, b) - torch.log(a.new_tensor(2.))
    return .5 * (a.exp() * (a-middle) + b.exp() * (b-middle)).sum(-1)

def center_transfer_targets(teacher_logits: Tensor, teacher_center: Tensor,
                            base_center: Tensor) -> Tensor:
    """Center-transfer target t(x) = C l_T(x) - C l_T(o0) + C l_B(o0).

    All points within the same parent share the true o0 center reference.
    For both endpoints, t(x) - BT(x) equals exactly the curvature difference kappa_T - kappa_B.
    At the center point x=o0, t(o0) identically recovers the base center distribution C l_B(o0).
    """
    validate_pair_logits(teacher_logits)
    c_t = center_logits(teacher_logits.detach())
    c_t0 = center_logits(teacher_center.detach()).unsqueeze(-2)
    c_b0 = center_logits(base_center.detach()).unsqueeze(-2)
    return c_t - c_t0 + c_b0

