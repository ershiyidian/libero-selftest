#!/usr/bin/env python3
"""Download datasets and model checkpoints required to reproduce experiments.

Supports downloading:
  - The LIBERO-SelfTest dataset from Hugging Face (`esyd/libero-selftest`),
    optionally restricted to the contact recovery subset.
  - QueST checkpoints (`LIBERO_SPATIAL_sft.pth`, `LIBERO_SPATIAL_ript.pth`,
    `LIBERO_GOAL_sft.pth`, `LIBERO_GOAL_ript.pth`) from `tanshh97/RIPT_VLA`.
  - Base SmolVLA checkpoint into `./checkpoints/smolvla_libero`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

QUEST_FILES = (
    "quest/LIBERO_SPATIAL_sft.pth",
    "quest/LIBERO_SPATIAL_ript.pth",
    "quest/LIBERO_GOAL_sft.pth",
    "quest/LIBERO_GOAL_ript.pth",
)


def download_dataset(dataset_repo: str, dataset_dir: Path, subset: str | None) -> Path:
    """Download the dataset snapshot (or recovery benchmark subset) from Hugging Face."""
    from huggingface_hub import snapshot_download

    allow_patterns = None
    if subset == "recovery_benchmark":
        allow_patterns = ["recovery_benchmark/**", "metadata/**", "README.md"]
    elif subset is not None:
        allow_patterns = [f"{subset}/**", "metadata/**", "README.md"]

    dataset_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=dataset_repo,
        repo_type="dataset",
        local_dir=str(dataset_dir),
        allow_patterns=allow_patterns,
    )
    print(f"Downloaded dataset '{dataset_repo}' to {local_path}", flush=True)
    return Path(local_path)


def download_quest_checkpoints(quest_repo: str, checkpoints_dir: Path) -> list[Path]:
    """Download the four QueST SFT/RIPT checkpoints from Hugging Face."""
    from huggingface_hub import hf_hub_download

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for filename in QUEST_FILES:
        path = hf_hub_download(
            repo_id=quest_repo,
            filename=filename,
            local_dir=str(checkpoints_dir),
        )
        downloaded.append(Path(path))
        print(f"Downloaded {filename} -> {path}", flush=True)
    return downloaded


def download_smolvla_base(smolvla_repo: str, smolvla_dir: Path) -> Path:
    """Download the base SmolVLA checkpoint snapshot from Hugging Face."""
    from huggingface_hub import snapshot_download

    smolvla_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=smolvla_repo,
        repo_type="model",
        local_dir=str(smolvla_dir),
    )
    print(f"Downloaded SmolVLA model '{smolvla_repo}' to {local_path}", flush=True)
    return Path(local_path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download LIBERO-SelfTest dataset and QueST / SmolVLA checkpoints from Hugging Face."
    )
    ap.add_argument(
        "--dataset",
        action="store_true",
        help="Download the LIBERO-SelfTest dataset into --dataset-dir.",
    )
    ap.add_argument(
        "--dataset-repo-id",
        type=str,
        default="esyd/libero-selftest",
        help="Hugging Face dataset repository ID.",
    )
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/libero-selftest"),
        help="Destination directory for the dataset.",
    )
    ap.add_argument(
        "--subset",
        type=str,
        default=None,
        choices=["recovery_benchmark"],
        help="Optional dataset subset to download (e.g., recovery_benchmark).",
    )
    ap.add_argument(
        "--quest-checkpoints",
        action="store_true",
        help="Download the four QueST checkpoints from --quest-repo-id into --checkpoints-dir.",
    )
    ap.add_argument(
        "--quest-repo-id",
        type=str,
        default="tanshh97/RIPT_VLA",
        help="Hugging Face model repository ID hosting QueST checkpoints.",
    )
    ap.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path("./checkpoints"),
        help="Destination directory for QueST checkpoints.",
    )
    ap.add_argument(
        "--smolvla-base",
        action="store_true",
        help="Download the base SmolVLA checkpoint into --smolvla-dir.",
    )
    ap.add_argument(
        "--smolvla-repo-id",
        type=str,
        default="HuggingFaceTB/SmolVLA-base",
        help="Hugging Face model repository ID for the SmolVLA checkpoint.",
    )
    ap.add_argument(
        "--smolvla-dir",
        type=Path,
        default=Path("./checkpoints/smolvla_libero"),
        help="Destination directory for the SmolVLA checkpoint.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.dataset or args.quest_checkpoints or args.smolvla_base):
        print("No asset flag specified. Use --dataset, --quest-checkpoints, and/or --smolvla-base.", file=sys.stderr)
        raise SystemExit(2)

    if args.dataset:
        download_dataset(args.dataset_repo_id, args.dataset_dir, args.subset)
    if args.quest_checkpoints:
        download_quest_checkpoints(args.quest_repo_id, args.checkpoints_dir)
    if args.smolvla_base:
        download_smolvla_base(args.smolvla_repo_id, args.smolvla_dir)


if __name__ == "__main__":
    main()
