# LIBERO-SelfTest Dataset Tools

This directory provides standalone utilities for verifying, replaying, and rendering the
`LIBERO-SelfTest` dataset (`esyd/libero-selftest` on Hugging Face).

## Directory Layout

```text
<dataset-dir>/
├── metadata/
│   └── manifest.jsonl
├── recovery_benchmark/
│   ├── manifest.json
│   ├── nom40_distill_bank.npz
│   ├── paired_episodes/
│   │   └── *.npz
│   └── nominal_replay/
│       └── *.npz
└── curated_1040/
    └── <suite>/
        └── <task_id>_<bddl_stem>.hdf5
```

- **`recovery_benchmark/`**: Dual-view RGB episodes used for policy fine-tuning and evaluation,
  paired with a nominal distillation bank (`nom40_distill_bank.npz`).
- **`curated_1040/`**: 130 per-task HDF5 files spanning 8 episodes per task (1,040 episodes,
  342,059 action steps total). Full dual-view RGB observations are omitted from the HDF5 files to
  keep storage compact and can be reconstructed deterministically with `render_rgb.py` from the
  embedded `scene_xml` and `observations/integration_state`.

## File Schemas

### `recovery_benchmark/` Episode NPZ

Each `.npz` under `paired_episodes/` and `nominal_replay/` stores:

| Key | Shape / Type | Description |
| --- | --- | --- |
| `cam1` | `(T, 256, 256, 3)` `uint8` | Third-person camera RGB frames |
| `cam2` | `(T, 256, 256, 3)` `uint8` | Wrist-mounted camera RGB frames |
| `proprio` | `(T, 8)` `float32` | End-effector position, axis-angle orientation, and gripper state |
| `actions` | `(T, 7)` `float32` | Executed robot control commands |
| `role_mask` | `(T,)` `float32` | Supervision mask over action steps |
| `fb_steps` | `(K,)` `int32` | Frame-level feedback boundary indices |
| `language` | scalar string | Task instruction |

### `curated_1040/` Task HDF5

Each HDF5 file contains `episodes/ep_00` through `episodes/ep_07`. Each episode group has:

- **Attributes**: `episode_id`, `branch`, `physics_mechanism`, `physics_severity`, `num_steps`,
  `supervised_steps`, `context_only_ranges_json`, `fb_steps`, `scene_xml`.
- **Datasets**: `actions`, `action_loss_mask`, `phase`, and `observations/` containing
  `contact_both`, `eef`, `eef_rot`, `integration_state`, `joint`, `object_rot`, `proprio`,
  `state`, `success`, and `target`.

## Commands

### 1. Audit Dataset Integrity

Validate `recovery_benchmark/` NPZ schemas, `curated_1040/` counts (130 tasks, 1,040 episodes,
342,059 action steps), `action_loss_mask` consistency, and SHA-256 digests against
`metadata/manifest.jsonl`:

```bash
python dataset/audit_dataset.py --dataset-dir /path/to/libero-selftest
```

For partial downloads, pass `--skip-full-counts` or `--max-tasks N`.

### 2. Verify Deterministic MuJoCo Replay

Replay any episode from `curated_1040/` using its embedded `scene_xml` and recorded states:

```bash
python dataset/verify_replay.py \
  --hdf5 /path/to/libero-selftest/curated_1040/libero_spatial/00_task.hdf5 \
  --episode ep_00
```

Pass `--mode ctrl_replay` to step MuJoCo directly using raw actuator controls instead of
forward-kinematics checking over `observations/integration_state`.

### 3. Render Dual-View RGB Frames

Reconstruct `256x256` `agent_rgb` and `wrist_rgb` frames using MuJoCo offscreen rendering:

```bash
python dataset/render_rgb.py \
  --hdf5 /path/to/libero-selftest/curated_1040/libero_spatial/00_task.hdf5 \
  --episode ep_00 \
  --output-npz rendered_ep_00.npz \
  --output-mp4 rendered_ep_00.mp4
```

Use `--stride` to subsample frames, `--agent-camera` / `--wrist-camera` to override MuJoCo
camera names, and `--egl-device` to choose a headless rendering GPU.
