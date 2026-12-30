"""Regenerate the vector Matplotlib figures from aggregated JSON summaries.

Outputs written next to this script:
  - fig02_panel_a.pdf
  - fig03_probing_v2.pdf
  - fig04_bifurcation_v2.pdf
  - fig05_rl_narrowing_v2.pdf
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Wedge
import numpy as np
from scipy.stats import gaussian_kde

FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = FIG_DIR / "source_data"

# Publication typography settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2,
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Shared palette across figures
BLACK = "#000000"
DARK_BAR = "#1F2937"
BLUE = "#1D4ED8"
BLUE_TINT = "#DBEAFE"
GREEN = "#15803D"
RED = "#B91C1C"
RED_TINT = "#FEE2E2"
GRID = "#E5E7EB"
BOWL_FILL = "#F3F4F6"
BOWL_EDGE = "#374151"


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)
    ax.tick_params(direction="out", length=2.4, width=0.65, pad=2.0, colors=BLACK)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5, zorder=0)


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300)
    plt.close(fig)


a_data, b_data, c_data = json.loads(
    (DATA_DIR / "concurrent_and_probing_summary.json").read_text(encoding="utf-8-sig")
)
density = json.loads(
    (DATA_DIR / "planar_action_densities.json").read_text(encoding="utf-8-sig")
)
contacts = np.array(
    json.loads(
        (DATA_DIR / "opening_contact_positions.json").read_text(encoding="utf-8-sig")
    )
)


# ==================== Fig 2 Panel (a): Concurrent QueST latency curve ====================
def make_fig2_panel_a():
    W = list(a_data["summary"].values())
    xs = np.array([44, 198, 298])
    fig = plt.figure(figsize=(2.68, 1.38))
    ax = fig.add_axes([0.20, 0.23, 0.77, 0.72])
    style_ax(ax, "y")

    for key, lbl, col, mk, ls, lw, zo in [
        ("full_alg1_ap", "Gated + gripper", BLUE, "o", "-", 1.65, 5),
        ("blend_only", "Blend only", GREEN, "s", ":", 1.30, 3),
        ("prefix_skip", "Prefix", RED, "^", "--", 1.45, 4),
        ("refresh_only", "Refresh", BLACK, "d", "-.", 1.15, 2),
    ]:
        mu = np.array([u[key]["rate_pct"] for u in W])
        ci = np.array([u[key]["wilson_95_ci"] for u in W])
        yerr = np.vstack([mu - ci[:, 0], ci[:, 1] - mu])
        ax.errorbar(
            xs,
            mu,
            yerr=yerr,
            color=col,
            marker=mk,
            ms=3.8,
            lw=lw,
            ls=ls,
            capsize=2.0,
            elinewidth=0.85,
            zorder=zo,
        )

    ax.set(xlim=(22, 318), xticks=xs, ylim=(-6, 108), yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Inference latency (ms)", labelpad=2.2)
    ax.set_ylabel("Grasp success (%)", labelpad=2.2)
    save_fig(fig, "fig02_panel_a")


# ==================== Fig 3: Probing under resistance ====================
def make_fig3():
    s_phys = b_data["exp2_same_trajectory_sweep"]["physical_curves_by_state"]
    steps = np.arange(1, 9)
    states = [
        ("low", "Low friction", GREEN, "o", 4),
        ("high", "High friction", BLUE, "^", 3),
        ("latched", "Locked", RED, "s", 5),
    ]

    fig = plt.figure(figsize=(5.50, 1.60))
    handles = [
        Line2D([0], [0], color=c, marker=m, ms=4.2, lw=1.45, label=l)
        for _, l, c, m, _ in states
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=3,
        frameon=False,
        handlelength=1.9,
        columnspacing=1.5,
        handletextpad=0.45,
    )

    xs_ax = [0.075, 0.405, 0.735]
    w_ax = 0.253
    y0_ax, h_ax = 0.20, 0.51

    ax1 = fig.add_axes([xs_ax[0], y0_ax, w_ax, h_ax])
    ax2 = fig.add_axes([xs_ax[1], y0_ax, w_ax, h_ax])
    ax3 = fig.add_axes([xs_ax[2], y0_ax, w_ax, h_ax])

    for ax, title, ykey, ylabel in [
        (ax1, "(a) Joint displacement", "joint_disp_mm_mean", "Joint displacement (mm)"),
        (ax2, "(b) Cumulative wrist travel", "cum_xy_mm_mean", "Wrist travel (mm)"),
    ]:
        style_ax(ax, "y")
        ax.axvspan(3.65, 4.35, color=BLUE_TINT, alpha=0.75, zorder=0)
        ax.axvline(4.0, color=BLUE, ls=":", lw=0.85, zorder=1)
        ax.text(4.35, 38.5, "Step 4", color=BLUE, fontsize=7.0, fontweight="bold", ha="left")
        for key, lbl, col, mk, zo in states:
            vals = [s_phys[key][f"m={m}"][ykey] for m in steps]
            ax.plot(steps, vals, color=col, marker=mk, ms=3.4, lw=1.45, zorder=zo)
        ax.set(xlim=(0.6, 8.4), xticks=[1, 2, 4, 6, 8], ylim=(-2, 46), yticks=[0, 10, 20, 30, 40])
        ax.set_xlabel("Pull steps", labelpad=2.2)
        ax.set_ylabel(ylabel, labelpad=2.2)
        ax.set_title(title, loc="left", pad=5.5, color=BLACK)

    style_ax(ax3, "both")
    ax3.plot([0, 44], [0, 44], color=BLACK, ls="--", lw=0.8, alpha=0.55, zorder=1)
    ax3.text(26.5, 28.5, "Identity (1:1)", color=BLACK, fontsize=7.0, rotation=40, ha="center")
    for key, lbl, col, mk, zo in states:
        wx = [s_phys[key][f"m={m}"]["cum_xy_mm_mean"] for m in steps]
        jy = [s_phys[key][f"m={m}"]["joint_disp_mm_mean"] for m in steps]
        ax3.plot(wx, jy, color=col, marker=mk, ms=3.4, lw=1.45, zorder=zo)
    ax3.scatter([10.2], [0.4], s=26, color=RED, edgecolor="white", lw=0.8, zorder=6)
    ax3.annotate(
        "Step 4 lock\n(10.2, 0.4)",
        xy=(10.2, 0.8),
        xytext=(36.0, 2.5),
        color=RED,
        fontsize=6.9,
        fontweight="bold",
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.8, connectionstyle="arc3,rad=0.12"),
    )
    ax3.set(xlim=(-1, 46), xticks=[0, 15, 30, 45], ylim=(-2, 46), yticks=[0, 15, 30, 45])
    ax3.set_xlabel("Wrist travel (mm)", labelpad=2.2)
    ax3.set_ylabel("Joint displacement (mm)", labelpad=2.2)
    ax3.set_title("(c) Wrist vs. joint motion", loc="left", pad=5.5, color=BLACK)

    save_fig(fig, "fig03_probing_v2")


# ==================== Fig 4: Bifurcation and delayed LIBERO release ====================
def make_fig4():
    fig = plt.figure(figsize=(5.50, 1.64))
    xs_ax = [0.075, 0.395, 0.722]
    ws_ax = [0.242, 0.232, 0.266]
    y0_ax, h_ax = 0.20, 0.51

    ax1 = fig.add_axes([xs_ax[0], y0_ax, ws_ax[0], h_ax])
    ax2 = fig.add_axes([xs_ax[1], y0_ax, ws_ax[1], h_ax])
    ax3 = fig.add_axes([xs_ax[2], y0_ax, ws_ax[2], h_ax])

    # (a) Planar lateral action KDE
    style_ax(ax1, "y")
    xx = np.linspace(-11.5, 11.5, 501)
    ax1.axvspan(-3.5, 3.5, color=RED_TINT, alpha=0.80, zorder=0)
    ax1.axvline(-3.5, color=RED, ls=":", lw=0.75, zorder=1)
    ax1.axvline(3.5, color=RED, ls=":", lw=0.75, zorder=1)
    ax1.text(0.0, 0.60, "Obstruction", color=RED, fontsize=6.8, fontweight="bold", ha="center")

    for k, col, ls, lbl, lw, zo in [
        ("L2", BLACK, "--", r"$L_2$", 1.25, 3),
        ("L1", GREEN, "-.", r"$L_1$", 1.25, 3),
        ("Flow", BLUE, "-", "Flow", 1.60, 4),
    ]:
        yy = gaussian_kde(density[k]["samples_mm"], bw_method=0.28 if k == "Flow" else 0.45)(xx)
        ax1.plot(xx, yy, color=col, ls=ls, lw=lw, label=lbl, zorder=zo)
        if k == "Flow":
            ax1.fill_between(xx, 0, yy, color=BLUE_TINT, alpha=0.55, zorder=2)

    ax1.set(xlim=(-11.5, 11.5), xticks=[-8, 0, 8], ylim=(0, 0.68), yticks=[0.0, 0.3, 0.6])
    ax1.set_xlabel("Lateral action (mm)", labelpad=2.2)
    ax1.set_ylabel("Density", labelpad=2.2)
    ax1.set_title("(a) Predicted lateral actions", loc="left", pad=5.5, color=BLACK)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1,
        l1,
        loc="upper center",
        bbox_to_anchor=(xs_ax[0] + ws_ax[0] / 2, 0.995),
        ncol=3,
        frameon=False,
        handlelength=1.25,
        columnspacing=0.65,
        handletextpad=0.3,
        fontsize=7.0,
    )

    # (b) Planar recovery bars
    style_ax(ax2, "y")
    fixed_v = [4.0, 8.5]
    replan_v = [18.5, 96.5]
    xb = np.array([0, 1])
    bw = 0.34
    ax2.bar(xb - bw / 2 - 0.02, fixed_v, width=bw, color=DARK_BAR, label="Fixed", zorder=3)
    ax2.bar(xb + bw / 2 + 0.02, replan_v, width=bw, color=BLUE, label="Stall replan", zorder=3)
    for i in range(2):
        ax2.text(xb[i] - bw / 2 - 0.02, fixed_v[i] + 3.0, f"{fixed_v[i]:.1f}", ha="center", fontsize=7.0, color=BLACK)
        ax2.text(xb[i] + bw / 2 + 0.02, replan_v[i] + 3.0, f"{replan_v[i]:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=BLUE)
    ax2.set(xticks=xb, xticklabels=["Full", "Truncated"], ylim=(0, 114), yticks=[0, 50, 100])
    ax2.set_xlabel("Supervision targets", labelpad=2.2)
    ax2.set_ylabel("Recovery (%)", labelpad=2.2)
    ax2.set_title("(b) Planar recovery (%)", loc="left", pad=5.5, color=BLACK)
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h2,
        l2,
        loc="upper center",
        bbox_to_anchor=(xs_ax[1] + ws_ax[1] / 2, 0.995),
        ncol=2,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
        handletextpad=0.35,
        fontsize=7.0,
    )

    # (c) LIBERO 300 ms release vs. skipped actions
    style_ax(ax3, "both")
    cf = c_data["exp4b_cross_chapter_delay_counterfactual"]
    pts = [
        ("Raw", BLACK, "s", 0.00, 65.3, (0.35, 3.5), "left", False),
        (
            "Measured motion",
            BLUE,
            "o",
            cf["stat_6|gated_alg1_fixed"]["mean_stall_k0_latched"],
            cf["stat_6|gated_alg1_fixed"]["latched_released_pct"],
            (0.35, -3.5),
            "left",
            True,
        ),
        ("RTC+motion", GREEN, "D", 0.08, 50.0, (0.35, -3.2), "left", True),
        (
            "Predicted motion",
            BLACK,
            "o",
            cf["stat_6|pred_only_nostall"]["mean_stall_k0_latched"],
            cf["stat_6|pred_only_nostall"]["latched_released_pct"],
            (0.00, -11.5),
            "center",
            False,
        ),
        ("Guided RTC", RED, "v", 6.00, 8.3, (-0.35, 3.5), "right", True),
        (
            "Prefix",
            RED,
            "^",
            cf["stat_6|uncond_pref"]["mean_stall_k0_latched"],
            cf["stat_6|uncond_pref"]["latched_released_pct"],
            (-0.35, 0.2),
            "right",
            True,
        ),
    ]
    for lbl, col, mk, x, y, (dx, dy), ha, bold in pts:
        fc = "white" if "Predicted" in lbl else col
        ec = col if "Predicted" in lbl else "white"
        elw = 1.25 if "Predicted" in lbl else 0.55
        ms = 34 if "Measured" in lbl else 24
        ax3.scatter([x], [y], s=ms, marker=mk, facecolor=fc, edgecolor=ec, lw=elw, zorder=5 if "Measured" in lbl else 4)
        ax3.text(x + dx, y + dy, lbl, color=col, fontsize=7.0, fontweight="bold" if bold else "normal", ha=ha, va="center")

    ax3.set(xlim=(-0.5, 6.6), xticks=[0, 2, 4, 6], ylim=(-4, 76), yticks=[0, 20, 40, 60])
    ax3.set_xlabel("Actions skipped at stall", labelpad=2.2)
    ax3.set_ylabel("Release (%)", labelpad=2.2)
    ax3.set_title("(c) Delayed release (300 ms)", loc="left", pad=5.5, color=BLACK)

    save_fig(fig, "fig04_bifurcation_v2")


# ==================== Fig 5: QueST opening distribution and contacts ====================
def make_fig5():
    fig = plt.figure(figsize=(5.50, 1.68))
    h_left = [
        Line2D([0], [0], color=BLACK, marker="s", ms=4.0, lw=0, label="SFT"),
        Line2D([0], [0], color=RED, marker="o", ms=4.2, lw=0, label="RIPT"),
        Line2D([0], [0], color=BLUE, marker="o", ms=4.2, lw=1.4, label="Forced opening"),
    ]
    h_right = [
        Line2D([0], [0], color=BLUE, marker="o", ms=4.0, lw=0, label="Successful grasp"),
        Line2D([0], [0], color=RED, marker="x", ms=4.4, lw=0, markeredgewidth=1.3, label="Failed grasp"),
        Patch(facecolor=RED_TINT, edgecolor=RED, ls="--", lw=0.7, label="Obstructed flank"),
    ]
    fig.legend(
        handles=h_left,
        loc="upper center",
        bbox_to_anchor=(0.28, 0.995),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.75,
        handletextpad=0.3,
        fontsize=6.9,
    )
    fig.legend(
        handles=h_right,
        loc="upper center",
        bbox_to_anchor=(0.77, 0.995),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.70,
        handletextpad=0.3,
        fontsize=6.9,
    )

    y0_ax, h_ax = 0.19, 0.51
    ax1 = fig.add_axes([0.095, y0_ax, 0.185, h_ax])
    ax2 = fig.add_axes([0.335, y0_ax, 0.185, h_ax])
    ax3 = fig.add_axes([0.555, y0_ax - 0.03, 0.212, h_ax + 0.04])
    ax4 = fig.add_axes([0.780, y0_ax - 0.03, 0.212, h_ax + 0.04])

    rows = [
        ("A1", 21, 33, 16),
        ("A2", 3, 0, 16),
        ("A3", 3, 0, 14),
        ("A4", 4, 0, 15),
        ("B1", 12, 55, 16),
        ("B2", 14, 1, 15),
        ("B3", 8, 1, 15),
        ("B4", 3, 0, 16),
    ]
    ys = np.arange(len(rows))[::-1]
    labels = [r[0] for r in rows]

    # (a) Opening draws
    style_ax(ax1, "x")
    ax1.axhline(3.5, color=BLACK, ls="--", lw=0.55, alpha=0.45)
    for y, (_, sft, ript, _) in zip(ys, rows):
        ax1.plot([sft, ript], [y, y], color=BLACK, lw=0.85, alpha=0.55, zorder=2)
    ax1.scatter([r[1] for r in rows], ys, s=18, marker="s", color=BLACK, zorder=3)
    ax1.scatter([r[2] for r in rows], ys, s=22, marker="o", color=RED, zorder=4)
    ax1.set(xlim=(-3, 64), xticks=[0, 32, 64], ylim=(-0.6, 7.6), yticks=ys, yticklabels=labels)
    ax1.set_xlabel("Draws / 64", labelpad=2.2)
    ax1.set_title("(a) Opening draws", loc="left", pad=5.5, color=BLACK)
    ax1.text(-21, 5.5, "Layout A", rotation=90, va="center", ha="center", fontsize=7.0, fontweight="bold", color=BLACK)
    ax1.text(-21, 1.5, "Layout B", rotation=90, va="center", ha="center", fontsize=7.0, fontweight="bold", color=BLACK)

    # (b) Forced continuation
    style_ax(ax2, "x")
    ax2.axhline(3.5, color=BLACK, ls="--", lw=0.55, alpha=0.45)
    for y, (_, _, _, succ) in zip(ys, rows):
        ax2.plot([0, succ], [y, y], color=BLUE, lw=1.35, zorder=3)
    ax2.scatter([r[3] for r in rows], ys, s=22, marker="o", color=BLUE, zorder=4)
    ax2.set(xlim=(0, 17.5), xticks=[0, 8, 16], ylim=(-0.6, 7.6), yticks=ys, yticklabels=[])
    ax2.set_xlabel("Successes / 16", labelpad=2.2)
    ax2.set_title("(b) Forced continuation", loc="left", pad=5.5, color=BLACK)

    # (c) First contacts in Layout B (25 mm rings)
    fig.text(
        0.558,
        0.740,
        "(c) First contacts in Layout B (25 mm rings)",
        fontsize=8.0,
        fontweight="bold",
        color=BLACK,
        ha="left",
    )

    for i, (ax, sub_t) in enumerate([(ax3, "Unassisted"), (ax4, "Guided right")]):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(
            Wedge((0, 0), 82, 130, 230, width=32, facecolor=RED_TINT, edgecolor=RED, ls="--", lw=0.75, zorder=1)
        )
        ax.add_patch(Circle((0, 0), 50, facecolor=BOWL_FILL, edgecolor=BOWL_EDGE, lw=0.7, zorder=2))
        ax.add_patch(Circle((0, 0), 25, facecolor="none", edgecolor=BOWL_EDGE, lw=0.45, alpha=0.5, zorder=2))
        ax.plot(0, 0, "+", color=BLACK, ms=4.0, mew=0.8, zorder=3)
        ax.text(0, 19, "Bowl", ha="center", va="center", fontsize=7.0, color=BLACK, zorder=4)
        ax.text(0, -64, "Front", ha="center", va="top", fontsize=7.0, color=BLACK)
        ax.text(0, 68, sub_t, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=BLACK)

        v = contacts[(contacts[:, 0] == 2) & (contacts[:, 1] == i)]
        t = np.radians(v[:, 2])
        cx = v[:, 3] * np.sin(t)
        cy = -v[:, 3] * np.cos(t)
        q_ok = v[:, 4] == 1
        q_no = v[:, 4] == 0
        ax.scatter(cx[q_ok], cy[q_ok], s=14, color=BLUE, edgecolor="white", lw=0.35, zorder=5)
        ax.scatter(cx[q_no], cy[q_no], s=16, marker="x", color=RED, lw=0.95, zorder=6)
        ax.set(xlim=(-86, 62), ylim=(-80, 84))

    save_fig(fig, "fig05_rl_narrowing_v2")


if __name__ == "__main__":
    make_fig2_panel_a()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Regenerated fig02_panel_a.pdf, fig03_probing_v2.pdf, fig04_bifurcation_v2.pdf, fig05_rl_narrowing_v2.pdf.")
