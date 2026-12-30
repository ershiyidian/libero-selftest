"""Unit tests for motion-dependent prefix selection and delayed target revision (Section 3)."""
import math
import numpy as np


def select_prefix(delay: int, horizon: int, c_exec: int, travel_m: float, d_min_m: float = 0.0045) -> int:
    """Motion-dependent prefix skip k_0 = min(d, H - c_exec) when D_d >= D_min, else 0."""
    if delay < 0:
        raise ValueError("delay must be non-negative")
    if horizon <= c_exec:
        raise ValueError("horizon must exceed execution period c_exec")
    if travel_m >= d_min_m:
        return min(delay, horizon - c_exec)
    return 0


def residual_delay(delay: int, k_0: int) -> int:
    """Residual delay r = d - k_0 after prefix skipping."""
    return delay - k_0


def closed_form_gain(r: int) -> float:
    """Closed-form contraction gain gamma_r = 1 - (r + 1)^(-1/2)."""
    if r < 0:
        raise ValueError("residual delay must be non-negative")
    return 1.0 - (r + 1.0) ** (-0.5)


def revise_wrist_target(action: np.ndarray, x_delayed: np.ndarray, x_current: np.ndarray, r: int) -> np.ndarray:
    """Wrist target correction: a_tilde = a + gamma_r * (x_{n-r} - x_n)."""
    gamma = closed_form_gain(r)
    return action + gamma * (x_delayed - x_current)


def local_companion_spectral_radius(r: int, gamma: float) -> float:
    """Spectral radius of the 1D scalar delay recurrence x_{n+1} = x_n + gamma * (x_{n-r} - x_n)."""
    if r == 0:
        return abs(1.0 - gamma)
    # Characteristic polynomial: z^{r+1} - (1 - gamma) z^r - gamma = 0
    coeffs = np.zeros(r + 2, dtype=np.float64)
    coeffs[0] = 1.0
    coeffs[1] = -(1.0 - gamma)
    coeffs[-1] = -gamma
    # Exclude the marginal rigid-body translation root z = 1
    roots = np.roots(coeffs)
    non_unit = [abs(z) for z in roots if abs(z - 1.0) > 1e-6]
    return float(max(non_unit)) if non_unit else 0.0


def test_prefix_selection_motion_threshold():
    # Above threshold: skip min(d, H - c_exec)
    assert select_prefix(delay=4, horizon=16, c_exec=6, travel_m=0.010) == 4
    assert select_prefix(delay=12, horizon=16, c_exec=6, travel_m=0.010) == 10
    # Below threshold: hold k_0 = 0
    assert select_prefix(delay=4, horizon=16, c_exec=6, travel_m=0.002) == 0


def test_queue_supply_bound():
    for horizon, c_exec in [(8, 6), (16, 6), (16, 8), (32, 8)]:
        for delay in range(0, horizon + 5):
            for travel in (0.0, 0.0045, 0.02):
                k_0 = select_prefix(delay, horizon, c_exec, travel)
                assert 0 <= k_0 <= delay
                assert horizon - k_0 >= c_exec


def test_residual_delay_and_target_revision():
    a = np.array([0.05, -0.02, 0.01])
    x_del = np.array([0.10, 0.20, 0.30])
    x_cur = np.array([0.14, 0.20, 0.30])

    # Zero residual delay yields gamma_0 = 0 and no correction
    assert closed_form_gain(0) == 0.0
    np.testing.assert_allclose(revise_wrist_target(a, x_del, x_cur, r=0), a)

    # Positive residual delay shifts target toward x_{n-r}
    for r in (1, 2, 4, 8):
        g = closed_form_gain(r)
        assert 0.0 < g < 1.0
        assert math.isclose(g, 1.0 - 1.0 / math.sqrt(r + 1))
        revised = revise_wrist_target(a, x_del, x_cur, r=r)
        expected = a + g * (x_del - x_cur)
        np.testing.assert_allclose(revised, expected, atol=1e-12)


def test_closed_form_gain_contraction():
    # For moderate residual delays, non-unit roots of the delay recurrence stay strictly inside the unit circle
    for r in (1, 2, 3, 4, 6, 8):
        gamma = closed_form_gain(r)
        rho = local_companion_spectral_radius(r, gamma)
        assert rho < 1.0, f"Expected spectral radius < 1 for r={r}, got {rho}"
