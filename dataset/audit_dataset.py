#!/usr/bin/env python3
"""Verify integrity of a downloaded LIBERO-SelfTest dataset directory.

Checks:
  1. recovery_benchmark/: validates manifest.json, nom40_distill_bank.npz, and episode
     NPZ files under paired_episodes/ and nominal_replay/ (keys, shapes, finiteness, bounds).
  2. curated_1040/<suite>/<task_id>_<bddl_stem>.hdf5: validates required episode groups,
     attributes, observation datasets, action_loss_mask consistency, and optional full-dataset
     totals (130 tasks, 1,040 episodes, 342,059 action steps).
  3. metadata/manifest.jsonl (if present): verifies SHA-256 checksums for listed files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

EXPECTED_TOTAL_TASKS = 130
EXPECTED_EPISODES_PER_TASK = 8
EXPECTED_TOTAL_EPISODES = 1040
EXPECTED_TOTAL_STEPS = 342059

REQUIRED_EPISODE_ATTRS: tuple[str, ...] = (
    "episode_id",
    "branch",
    "physics_mechanism",
    "physics_severity",
    "num_steps",
    "supervised_steps",
    "context_only_ranges_json",
    "fb_steps",
    "scene_xml",
)

REQUIRED_OBS_DATASETS: tuple[str, ...] = (
    "integration_state",
    "proprio",
    "state",
    "success",
)

REQUIRED_RECOVERY_KEYS: tuple[str, ...] = (
    "cam1",
    "cam2",
    "proprio",
    "actions",
    "role_mask",
    "fb_steps",
    "language",
)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audit_recovery_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        missing = [k for k in REQUIRED_RECOVERY_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"{path.name}: missing NPZ keys {missing}")
        cam1 = data["cam1"]
        cam2 = data["cam2"]
        proprio = data["proprio"]
        actions = data["actions"]
        role_mask = data["role_mask"]
        fb_steps = data["fb_steps"]

        t_steps = int(actions.shape[0])
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"{path.name}: expected actions (T, 7), got {actions.shape}")
        if cam1.shape != (t_steps, 256, 256, 3) or cam2.shape != (t_steps, 256, 256, 3):
            raise ValueError(
                f"{path.name}: expected cam1/cam2 ({t_steps}, 256, 256, 3), got {cam1.shape} and {cam2.shape}"
            )
        if proprio.shape != (t_steps, 8):
            raise ValueError(f"{path.name}: expected proprio ({t_steps}, 8), got {proprio.shape}")
        if role_mask.shape != (t_steps,):
            raise ValueError(f"{path.name}: expected role_mask ({t_steps},), got {role_mask.shape}")
        if not np.isfinite(actions).all() or not np.isfinite(proprio).all() or not np.isfinite(role_mask).all():
            raise ValueError(f"{path.name}: non-finite values detected in actions/proprio/role_mask")
        if float(np.max(np.abs(actions))) > 2.5:
            raise ValueError(f"{path.name}: action magnitude exceeds 2.5 ({float(np.max(np.abs(actions)))})")

        return {
            "file": path.name,
            "steps": t_steps,
            "supervised_steps": int(np.sum(role_mask > 0)),
            "num_fb_steps": int(np.asarray(fb_steps).size),
        }


def audit_recovery_benchmark(dataset_dir: Path) -> dict[str, Any]:
    rb_dir = dataset_dir / "recovery_benchmark"
    if not rb_dir.is_dir():
        return {"present": False, "episodes": 0, "errors": ["Missing recovery_benchmark directory."]}

    errors: list[str] = []
    manifest_path = rb_dir / "manifest.json"
    if not manifest_path.is_file():
        errors.append("Missing recovery_benchmark/manifest.json.")
        manifest_info: dict[str, Any] = {}
    else:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_info = {"manifest_keys": sorted(manifest_data.keys()) if isinstance(manifest_data, dict) else ["list"]}

    bank_path = rb_dir / "nom40_distill_bank.npz"
    bank_info: dict[str, Any] = {"present": bank_path.is_file()}
    if bank_path.is_file():
        with np.load(bank_path, allow_pickle=True) as bank:
            bank_info["keys"] = sorted(bank.files)
            bank_info["shapes"] = {k: list(bank[k].shape) for k in bank.files}
    else:
        errors.append("Missing recovery_benchmark/nom40_distill_bank.npz.")

    episode_files: list[Path] = []
    for subdir in ("paired_episodes", "nominal_replay"):
        target = rb_dir / subdir
        if target.is_dir():
            episode_files.extend(sorted(target.glob("*.npz")))
        else:
            errors.append(f"Missing recovery_benchmark/{subdir} directory.")

    checked = 0
    total_steps = 0
    for ep_path in episode_files:
        try:
            info = audit_recovery_npz(ep_path)
            checked += 1
            total_steps += info["steps"]
        except Exception as exc:
            errors.append(str(exc))

    return {
        "present": True,
        "manifest": manifest_info,
        "distill_bank": bank_info,
        "episode_files": len(episode_files),
        "episodes_checked": checked,
        "total_steps": total_steps,
        "errors": errors,
    }


def audit_curated_hdf5(path: Path) -> dict[str, Any]:
    episode_count = 0
    total_steps = 0
    supervised_steps = 0
    errors: list[str] = []

    with h5py.File(path, "r") as h5:
        if "episodes" not in h5:
            return {
                "file": str(path.name),
                "episodes": 0,
                "steps": 0,
                "supervised_steps": 0,
                "errors": [f"{path.name}: missing top-level 'episodes' group."],
            }
        ep_group = h5["episodes"]
        ep_names = sorted(ep_group.keys())
        for ep_name in ep_names:
            ep = ep_group[ep_name]
            episode_count += 1
            missing_attrs = [a for a in REQUIRED_EPISODE_ATTRS if a not in ep.attrs]
            if missing_attrs:
                errors.append(f"{path.name}/{ep_name}: missing attrs {missing_attrs}")

            for dset in ("actions", "action_loss_mask", "phase"):
                if dset not in ep:
                    errors.append(f"{path.name}/{ep_name}: missing dataset '{dset}'")

            if "observations" not in ep:
                errors.append(f"{path.name}/{ep_name}: missing 'observations' group")
                continue

            obs = ep["observations"]
            missing_obs = [k for k in REQUIRED_OBS_DATASETS if k not in obs]
            if missing_obs:
                errors.append(f"{path.name}/{ep_name}: missing observations {missing_obs}")

            if "actions" in ep and "action_loss_mask" in ep:
                actions = ep["actions"][:]
                mask = ep["action_loss_mask"][:]
                n_steps = int(actions.shape[0])
                total_steps += n_steps
                sup = int(np.sum(mask > 0))
                supervised_steps += sup

                if actions.ndim != 2 or actions.shape[1] != 7:
                    errors.append(f"{path.name}/{ep_name}: expected actions (T, 7), got {actions.shape}")
                if mask.shape != (n_steps,):
                    errors.append(f"{path.name}/{ep_name}: action_loss_mask shape {mask.shape} != ({n_steps},)")
                if not np.isfinite(actions).all():
                    errors.append(f"{path.name}/{ep_name}: non-finite values in actions")
                if "num_steps" in ep.attrs and int(ep.attrs["num_steps"]) != n_steps:
                    errors.append(
                        f"{path.name}/{ep_name}: attr num_steps={int(ep.attrs['num_steps'])} != {n_steps}"
                    )
                if "supervised_steps" in ep.attrs and int(ep.attrs["supervised_steps"]) != sup:
                    errors.append(
                        f"{path.name}/{ep_name}: attr supervised_steps={int(ep.attrs['supervised_steps'])} != {sup}"
                    )

                if "phase" in ep and len(ep["phase"]) != n_steps:
                    errors.append(
                        f"{path.name}/{ep_name}: phase length {len(ep['phase'])} != {n_steps}"
                    )
                for obs_key in ("eef", "proprio", "state"):
                    if obs_key in obs:
                        obs_arr = obs[obs_key][:]
                        if obs_arr.shape[0] not in (n_steps, n_steps + 1):
                            errors.append(
                                f"{path.name}/{ep_name}: observations/{obs_key} length {obs_arr.shape[0]} "
                                f"incompatible with {n_steps} action steps"
                            )
                        if not np.isfinite(obs_arr).all():
                            errors.append(f"{path.name}/{ep_name}: non-finite values in observations/{obs_key}")

    return {
        "file": str(path.name),
        "episodes": episode_count,
        "steps": total_steps,
        "supervised_steps": supervised_steps,
        "errors": errors,
    }


def audit_curated_1040(
    dataset_dir: Path,
    max_tasks: int | None = None,
    check_full_counts: bool = True,
) -> dict[str, Any]:
    curated_dir = dataset_dir / "curated_1040"
    if not curated_dir.is_dir():
        return {"present": False, "tasks": 0, "episodes": 0, "steps": 0, "errors": ["Missing curated_1040 directory."]}

    hdf5_files = sorted(curated_dir.glob("*/*.hdf5"))
    if max_tasks is not None:
        hdf5_files = hdf5_files[:max_tasks]

    total_episodes = 0
    total_steps = 0
    total_supervised = 0
    errors: list[str] = []

    for h5_path in hdf5_files:
        res = audit_curated_hdf5(h5_path)
        total_episodes += res["episodes"]
        total_steps += res["steps"]
        total_supervised += res["supervised_steps"]
        if res["episodes"] != EXPECTED_EPISODES_PER_TASK and max_tasks is None and check_full_counts:
            errors.append(
                f"{h5_path.name}: expected {EXPECTED_EPISODES_PER_TASK} episodes, found {res['episodes']}"
            )
        errors.extend(res["errors"])

    if check_full_counts and max_tasks is None:
        if len(hdf5_files) != EXPECTED_TOTAL_TASKS:
            errors.append(f"Expected {EXPECTED_TOTAL_TASKS} task HDF5 files, found {len(hdf5_files)}.")
        if total_episodes != EXPECTED_TOTAL_EPISODES:
            errors.append(f"Expected {EXPECTED_TOTAL_EPISODES} total episodes, found {total_episodes}.")
        if total_steps != EXPECTED_TOTAL_STEPS:
            errors.append(f"Expected {EXPECTED_TOTAL_STEPS} total action steps, found {total_steps}.")

    return {
        "present": True,
        "tasks": len(hdf5_files),
        "episodes": total_episodes,
        "steps": total_steps,
        "supervised_steps": total_supervised,
        "errors": errors,
    }


def verify_sha256_manifest(dataset_dir: Path, max_files: int | None = None) -> dict[str, Any]:
    manifest_path = dataset_dir / "metadata" / "manifest.jsonl"
    if not manifest_path.is_file():
        return {"present": False, "checked": 0, "mismatches": 0, "errors": []}

    checked = 0
    mismatches = 0
    errors: list[str] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            if max_files is not None and checked >= max_files:
                break
            entry = json.loads(line)
            rel_path = entry.get("path") or entry.get("file") or entry.get("filename")
            expected_sha = entry.get("sha256")
            if not rel_path or not expected_sha:
                continue
            target = dataset_dir / rel_path
            if not target.is_file():
                mismatches += 1
                errors.append(f"manifest line {line_no}: missing file {rel_path}")
                continue
            actual_sha = sha256_file(target)
            checked += 1
            if actual_sha.lower() != str(expected_sha).lower():
                mismatches += 1
                errors.append(f"manifest line {line_no}: SHA-256 mismatch for {rel_path}")

    return {"present": True, "checked": checked, "mismatches": mismatches, "errors": errors}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit a downloaded LIBERO-SelfTest dataset directory for schema, counts, and checksums."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to the root of the downloaded LIBERO-SelfTest dataset.",
    )
    parser.add_argument(
        "--skip-recovery",
        action="store_true",
        help="Skip auditing recovery_benchmark/.",
    )
    parser.add_argument(
        "--skip-curated",
        action="store_true",
        help="Skip auditing curated_1040/.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification against metadata/manifest.jsonl.",
    )
    parser.add_argument(
        "--skip-full-counts",
        action="store_true",
        help="Allow partial curated_1040 downloads without enforcing 130 tasks / 1,040 episodes / 342,059 steps.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optional cap on the number of curated_1040 HDF5 files to inspect.",
    )
    parser.add_argument(
        "--max-hash-files",
        type=int,
        default=None,
        help="Optional cap on the number of manifest.jsonl files to hash.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON audit report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    report: dict[str, Any] = {"dataset_dir": str(dataset_dir)}
    all_errors: list[str] = []

    if not args.skip_recovery:
        rb_res = audit_recovery_benchmark(dataset_dir)
        report["recovery_benchmark"] = rb_res
        all_errors.extend(rb_res["errors"])

    if not args.skip_curated:
        cur_res = audit_curated_1040(
            dataset_dir,
            max_tasks=args.max_tasks,
            check_full_counts=not args.skip_full_counts,
        )
        report["curated_1040"] = cur_res
        all_errors.extend(cur_res["errors"])

    if not args.skip_sha256:
        sha_res = verify_sha256_manifest(dataset_dir, max_files=args.max_hash_files)
        report["sha256_manifest"] = sha_res
        all_errors.extend(sha_res["errors"])

    report["status"] = "ok" if not all_errors else "failed"
    report["error_count"] = len(all_errors)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2), flush=True)
    if all_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
