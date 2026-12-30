<div align="center">

# When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation

**Qiancheng Zhou**

School of Future Technology, Shanghai University  
`zhou_3721@shu.edu.cn`

[![HuggingFace Dataset](https://img.shields.io/badge/Dataset-LIBERO--SelfTest-yellow.svg)](https://huggingface.co/datasets/esyd/libero-selftest)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/overview-light.png">
  <img alt="Motion feedback during action-chunk execution" src="assets/overview-light.png" width="840">
</picture>

*Figure 1: Motion feedback during action-chunk execution. (a) During a delayed approach, correcting relative wrist targets allows the controller to retain enough actions for continuous execution. (b) At a contact stall, retaining the initial actions of a newly predicted chunk preserves the recovery lift. (c) When the preferred approach is obstructed, changing the initial trajectory can enable the same policy to complete the grasp. Selecting a feasible alternative requires information about the surrounding geometry.*

</div>

## Overview

Action-chunked vision–language–action (VLA) policies execute predicted action sequences across multiple control cycles while computing the next chunk asynchronously. When inference is delayed or the robot encounters unexpected contact, deciding which actions in an incoming chunk remain valid depends on the motion actually executed since the observation was captured. This repository accompanies *When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation* and provides the core controller implementations, evaluation suites, dataset verification tools, and figure reproduction scripts.

Our experiments examine four settings on LIBERO and articulated manipulation tasks:

- **Revising action targets under inference delay (§3).** Selecting the chunk starting index from measured wrist displacement and available queue capacity, and correcting retained relative wrist targets from a sliding history of wrist positions, keeps execution continuous without discarding needed approach or release steps. Without delay-specific retraining, this improves concurrent 20 Hz QueST grasp success at approximately 300 ms latency from 3.9% under prefix skipping to 89.1% (and 84.4%–89.1% across queue thresholds), with consistent improvements across OpenVLA-OFT and SmolVLA-450M.
- **Ending a chunk under contact resistance (§4).** Finger-pad and controller compliance obscure joint displacement during early pull steps, making resistance difficult to infer immediately. Monitoring translational stalls from commanded versus measured wrist motion enables the controller to terminate or escalate a chunk while limiting peak arm loads above 180 N.
- **Learning and executing chunks across contact stalls (§5).** Truncating pre-stall action targets at feedback onset $\tau_{\mathrm{fb}}$ together with frozen-teacher velocity distillation and stall-triggered replanning improves recovery on paired LIBERO contact-arrest tasks. At 300 ms inference delay on the same SmolVLA recovery policy, motion-dependent prefix selection preserves the initial release maneuver, achieving 62.5% release success compared with 1.4% under unconditional prefix skipping and 8.3% under guided real-time chunking (RTC) alone (rising to 50.0% when guided RTC is combined with motion-based gating).
- **Selecting alternative approaches after an obstructed approach (§6).** Outcome-based reinforcement fine-tuning (RIPT) narrows QueST opening skill selection even when alternative approach corridors remain viable for the same policy. Pairing motion-based stall detection with codebook-guided or geometric sidestep retries improves grasp recovery when the preferred approach is obstructed.

## Repository Structure

```text
libero-selftest/
├── assets/                          # Light/dark overview figures
├── configs/                         # Suite splits and evaluation configurations
├── src/
│   ├── vla_branch_lab/              # Core asynchronous rollout, target revision & LIBERO wrappers
│   └── vla_followup/                # Checkpoint management & evaluation utilities
├── dataset/
│   ├── audit_dataset.py             # Checksum, mask & step-count verification for LIBERO-SelfTest
│   ├── verify_replay.py             # Deterministic MuJoCo physics replay verification
│   └── render_rgb.py                # Offscreen 256x256 dual-view RGB rendering from physics states
├── experiments/
│   ├── delayed_execution/           # §3 Concurrent QueST, closed-form gain & multi-policy latency
│   ├── contact_probing/             # §4 Compliant pull identifiability & stall-triggered control
│   ├── contact_recovery/            # §5 Planar bifurcation, SmolVLA recovery distillation & 300 ms delay
│   └── opening_selection/           # §6 QueST opening skill distribution & obstructed-approach retry
├── figures/
│   ├── generate_paper_figures.py    # Reproduces vector plots from aggregated experimental outputs
│   └── source_data/                 # Summary JSONs for figure reproduction
├── scripts/
│   └── download_assets.py           # Downloads LIBERO-SelfTest dataset and baseline checkpoints
└── tests/                           # Unit tests for target revision, stall detection & mask truncation
```

## Installation and Data Preparation

Install the core package in editable mode (Python 3.10+):

```bash
pip install -e .
```

For the SmolVLA training and evaluation scripts in §3 and §5, install the additional dependencies:

```bash
pip install -r requirements-smolvla.txt
```

Download the `LIBERO-SelfTest` dataset and baseline QueST checkpoints using the provided helper script:

```bash
python scripts/download_assets.py --dataset --quest-checkpoints
```

The dataset is hosted on Hugging Face at [`esyd/libero-selftest`](https://huggingface.co/datasets/esyd/libero-selftest) and contains two subsets:

- `recovery_benchmark/`: Paired contact-arrest trajectories with pre-rendered 256×256 dual-view RGB observations, frame-level feedback-onset ($\tau_{\mathrm{fb}}$) annotations, role masks, and the 1,200-frame nominal distillation bank used in §5.
- `curated_1040/`: 1,040 replay-verified nominal and contact-recovery trajectories across all 130 LIBERO tasks (8 trajectories per task, storing full MuJoCo physics states for deterministic dual-view 256×256 RGB reconstruction, feedback-onset indices, and action loss masks).

## Reproducing Experiments and Figures

Run the unit tests covering delayed target revision, contact stall detection, and supervision mask truncation:

```bash
pytest tests/
```

Run the standalone planar bifurcation and stall-replanning benchmark:

```bash
python experiments/contact_recovery/run_planar_recovery.py
```

Regenerate the vector Matplotlib figures (`fig02_panel_a.pdf`, `fig03_probing_v2.pdf`, `fig04_bifurcation_v2.pdf`, and `fig05_rl_narrowing_v2.pdf`) directly from the aggregated source JSON files in `figures/source_data/`:

```bash
python figures/generate_paper_figures.py
```

Run the full evaluation and training pipelines for Sections 3–6:

```bash
# §3 Delayed execution
python experiments/delayed_execution/run_quest_concurrent.py
python experiments/delayed_execution/run_quest_closedform_sweep.py
python experiments/delayed_execution/eval_fixed_delay_baselines.py
python experiments/delayed_execution/eval_time_varying_latency.py

# §4 Contact probing and stall-triggered control
python experiments/contact_probing/eval_pull_identifiability.py
python experiments/contact_probing/eval_contact_control_strategies.py

# §5 Contact recovery supervision and delayed release
python experiments/contact_recovery/train_smolvla_recovery.py
python experiments/contact_recovery/eval_smolvla_recovery.py

# §6 Opening skill distribution and obstructed-approach retry
python experiments/opening_selection/eval_opening_skills_and_directions.py
python experiments/opening_selection/eval_obstructed_approach_retry.py
```

## License and Citation

This repository is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`). If you find this code or dataset useful in your research, please cite:

```bibtex
@article{zhou2026revisit,
  title   = {When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation},
  author  = {Zhou, Qiancheng},
  journal = {arXiv preprint},
  year    = {2026}
}
```
