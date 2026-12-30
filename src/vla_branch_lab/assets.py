"""External source setup, official weights and language embeddings."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from .config import Experiment
from .io import atomic_json, read_json


SUITE_FILES = {
    "libero_spatial": "LIBERO_SPATIAL", "libero_goal": "LIBERO_GOAL",
    "libero_object": "LIBERO_OBJECT", "libero_10": "LIBERO_LONG", "libero_90": "LIBERO_90",
}


def import_roots(cfg: Experiment) -> None:
    for directory in (cfg.upstream_root, cfg.libero_root):
        path = Path(directory)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing source directory: {path}. Run scripts/bootstrap.sh first")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def configure_libero(cfg: Experiment) -> None:
    """Write the documented path config before LIBERO can prompt during import."""
    root = Path(cfg.libero_root) / "libero" / "libero"
    cache = Path(cfg.cache_dir)
    directory = cache / "libero_config"
    directory.mkdir(parents=True, exist_ok=True)
    datasets = cache / "datasets"
    datasets.mkdir(exist_ok=True)
    paths = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
             "init_states": str(root / "init_files"), "assets": str(root / "assets"),
             "datasets": str(datasets)}
    for key, value in paths.items():
        if not Path(value).is_dir():
            raise FileNotFoundError(f"Missing LIBERO {key}: {value}")
    target = directory / "config.yaml"
    text = yaml.safe_dump(paths, sort_keys=True)
    if target.exists() and target.read_text() != text:
        raise ValueError(f"Existing LIBERO path configuration differs: {target}")
    if not target.exists():
        temporary = directory / f"config.{os.getpid()}.tmp"
        temporary.write_text(text)
        os.replace(temporary, target)
    os.environ["LIBERO_CONFIG_PATH"] = str(directory)
    import_roots(cfg)


def benchmark(cfg: Experiment):
    configure_libero(cfg)
    from libero.libero.benchmark import get_benchmark
    return get_benchmark(cfg.suite)()


def fetch_checkpoints(cfg: Experiment) -> None:
    from huggingface_hub import hf_hub_download
    import shutil
    for checkpoint in cfg.checkpoints:
        target = Path(checkpoint.path)
        if target.is_file():
            print(f"Keep existing checkpoint: {target}", flush=True)
            continue
        if checkpoint.name not in {"sft", "ript"}:
            raise ValueError(f"Supply local checkpoint {checkpoint.name} at {target}")
        name = f"quest/{SUITE_FILES[cfg.suite]}_{checkpoint.name}.pth"
        source = hf_hub_download("tanshh97/RIPT_VLA", name,
                                cache_dir=str(Path(cfg.cache_dir) / "huggingface"))
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        atomic_json(target.with_suffix(".source.json"), {
            "repository": "tanshh97/RIPT_VLA", "filename": name,
            "downloaded_bytes": target.stat().st_size,
        })


def language_path(cfg: Experiment) -> Path:
    return Path(cfg.cache_dir) / "language" / f"{cfg.suite}.npz"


def prepare_language(cfg: Experiment) -> None:
    path = language_path(cfg)
    bench = benchmark(cfg)
    descriptions = [bench.get_task(i).language for i in range(bench.n_tasks)]
    metadata = path.with_suffix(".json")
    expected = {"model": "openai/clip-vit-base-patch32", "descriptions": descriptions,
                "normalized": False, "max_length": 25}
    if path.exists():
        if not metadata.exists() or read_json(metadata) != expected:
            raise ValueError("Existing language cache has different task descriptions or settings")
        return
    import torch
    from transformers import AutoModel, AutoTokenizer
    from .io import atomic_npz
    location = str(Path(cfg.cache_dir) / "huggingface")
    tokenizer = AutoTokenizer.from_pretrained(expected["model"], cache_dir=location,
                                             clean_up_tokenization_spaces=True)
    model = AutoModel.from_pretrained(expected["model"], cache_dir=location).cpu().eval()
    encoded = tokenizer(descriptions, add_special_tokens=True, max_length=25,
                        padding="max_length", return_attention_mask=True, return_tensors="pt")
    with torch.no_grad():
        vectors = model.get_text_features(**encoded).float().numpy()
    if vectors.shape != (len(descriptions), 512) or not np.isfinite(vectors).all():
        raise ValueError(f"Unexpected language embedding shape: {vectors.shape}")
    atomic_npz(path, embeddings=vectors)
    atomic_json(metadata, expected)


def load_language(cfg: Experiment) -> np.ndarray:
    path = language_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Missing language embeddings: {path}. Run vbl assets")
    with np.load(path) as data:
        vectors = data["embeddings"].copy()
    bench = benchmark(cfg)
    expected = [bench.get_task(i).language for i in range(bench.n_tasks)]
    metadata = {"model": "openai/clip-vit-base-patch32", "descriptions": expected,
                "normalized": False, "max_length": 25}
    if read_json(path.with_suffix(".json")) != metadata:
        raise ValueError("Language cache settings or task order differ from the released protocol")
    if vectors.shape != (len(expected), 512) or not np.isfinite(vectors).all():
        raise ValueError("Language cache has invalid shape or nonfinite values")
    return vectors


def environment_info() -> dict:
    import importlib.metadata
    import platform
    packages = {}
    for name in ("torch", "torchvision", "numpy", "mujoco", "robosuite", "hydra-core",
                 "transformers", "vector-quantize-pytorch", "vla-branch-lab"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {"python": sys.version, "platform": platform.platform(), "packages": packages,
              "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "MUJOCO_EGL_DEVICE_ID": os.environ.get("MUJOCO_EGL_DEVICE_ID")}
    try:
        result["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,pci.bus_id",
             "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        result["nvidia_smi"] = str(exc)
    return result
