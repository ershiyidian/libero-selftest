from pathlib import Path
from .io import write_json
from .native_log import extract
from .config_review import review
from .checkpoints import select
from .records import load_records, choose_delay, summarize


def collect(project: Path, output: Path) -> dict:
    d0 = project / "outputs/latency_causal/d0"
    required = {
        "training_log": d0 / "d0_train_20260929_4gpu.log",
        "composed": d0 / "seed_0/composed_libero_spatial_seed0.yaml",
        "raw": project / "outputs/latency_causal/study_c1/runs/raw",
        "checkpoints": d0 / "seed_0/training",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing P0 input in workspace: {missing}")
    rows = load_records(required["raw"])
    native = extract(required["training_log"])
    configs = review(required["composed"])
    checkpoints = select(required["checkpoints"], [5, 10, 15, 20])
    delay = [choose_delay(rows, task) for task in (0, 2)]
    results = {
        "source_project": str(project.resolve()),
        "native": native, "composed_config": configs,
        "checkpoints": checkpoints, "existing_cases": len(rows),
        "delay_selection": delay,
        "current_endpoints": summarize([
            r for r in rows if r["policy_name"] in ("sft", "ript")
            and r["condition_name"] == "R0"
        ]),
        "unresolved": [
            "Compare training and evaluation initial states under matching dtype, loading, and settling procedures",
            "Per-task sample groups contributing to updates require original training batch logs",
            "Verify random seeds, full initial states, and control definitions for every reused record",
        ],
    }
    write_json(output / "p0.json", results)
    write_json(output / "delay_selection.json", delay)
    return {"written": str(output / "p0.json"), "unresolved": results["unresolved"],
            "selected_delays": delay}
