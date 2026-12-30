"""Unit tests for feedback-truncated chunk target construction (Section 5)."""
import numpy as np


def build_action_loss_mask(
    start_step: int,
    horizon: int,
    tau_fb: int,
    truncate_pre_feedback: bool,
    valid_len: int | None = None,
) -> np.ndarray:
    """Build binary loss mask for an action chunk starting at start_step.

    When truncate_pre_feedback is True and start_step < tau_fb, supervision is
    masked out for indices j >= tau_fb - start_step so pre-feedback observations
    are not supervised on post-feedback recovery actions.
    """
    mask = np.ones(horizon, dtype=np.float32)
    if valid_len is not None:
        mask[max(0, min(valid_len, horizon)) :] = 0.0
    if truncate_pre_feedback and start_step < tau_fb:
        cutoff = max(0, tau_fb - start_step)
        if cutoff < horizon:
            mask[cutoff:] = 0.0
    return mask


def test_full_supervision_is_unmasked():
    mask = build_action_loss_mask(start_step=10, horizon=8, tau_fb=14, truncate_pre_feedback=False)
    np.testing.assert_array_equal(mask, np.ones(8, dtype=np.float32))


def test_pre_feedback_truncation_masks_post_feedback_targets():
    # Start at t=10 with feedback arriving at tau_fb=14 -> keep j=0,1,2,3 only
    mask = build_action_loss_mask(start_step=10, horizon=8, tau_fb=14, truncate_pre_feedback=True)
    expected = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(mask, expected)

    # Start right before feedback -> keep only j=0
    mask_edge = build_action_loss_mask(start_step=13, horizon=8, tau_fb=14, truncate_pre_feedback=True)
    expected_edge = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(mask_edge, expected_edge)


def test_post_feedback_observation_retains_recovery_targets():
    # Inside arrested/post-feedback interval (start_step >= tau_fb): all valid recovery actions remain supervised
    mask = build_action_loss_mask(start_step=14, horizon=8, tau_fb=14, truncate_pre_feedback=True)
    np.testing.assert_array_equal(mask, np.ones(8, dtype=np.float32))

    mask_tail = build_action_loss_mask(
        start_step=18, horizon=8, tau_fb=14, truncate_pre_feedback=True, valid_len=5
    )
    expected_tail = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(mask_tail, expected_tail)
