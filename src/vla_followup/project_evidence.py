from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import ast
import numpy as np

from .io import read_json, write_json
from .state_pools import load_demo_starts, compare


def sampler_options(project: Path) -> dict:
    entry_path = project / "external/ript-vla/train_ript.py"
    implementation = project / "external/ript-vla/ript/algos/rl_optimizers/rollout_generator.py"
    tree = ast.parse(entry_path.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "RolloutGenerator"]
    if len(calls) != 1:
        raise ValueError("Requires a unique RolloutGenerator construction site")
    definition = ast.parse(implementation.read_text())
    cls = next(n for n in definition.body if isinstance(n, ast.ClassDef) and n.name == "RolloutGenerator")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([n.arg for n in init.args.args][-len(init.args.defaults):], init.args.defaults))
    keywords = {k.arg: k.value for k in calls[0].keywords}
    result = {}
    for name in ("use_val_init", "mix_val_init_in_rloo"):
        value = keywords[name] if name in keywords else defaults[name]
        result[name] = {"value": ast.literal_eval(value),
                        "origin": "entrypoint_argument" if name in keywords else "constructor_default"}
    return {"entrypoint": str(entry_path), "implementation": str(implementation), "settings": result}


def initial_pools(project: Path) -> list[dict]:
    from vla_branch_lab.config import load_config
    from vla_branch_lab.assets import benchmark
    cfg = replace(load_config(project/"configs/base.yaml"), suite="libero_spatial")
    bench = benchmark(cfg)
    output = []
    for task_id in range(bench.n_tasks):
        task = bench.get_task(task_id)
        path = project/"cache/datasets/libero/libero_spatial"/(task.name+"_demo.hdf5")
        names, train = load_demo_starts(path)
        evaluation = np.asarray(bench.get_task_init_states(task_id))
        output.append({"task_id": task_id, "task_name": task.name, "hdf5": str(path),
                       "demo_names": names, "raw_saved_vectors": compare(train, evaluation),
                       "common_float32_vectors": compare(train.astype(np.float32),
                                                        evaluation.astype(np.float32), atol=1e-6),
                       "physical_without_time": compare(train[:, 1:].astype(np.float32),
                                                        evaluation[:, 1:].astype(np.float32), atol=1e-6),
                       "physical_scope": "Excludes the leading MuJoCo simulation clock; retains all positions, velocities, and actuator states without settling."})
    return output


def endpoint_overlap(project: Path) -> dict:
    old = project/"outputs/latency_causal/study_c1/runs"
    new = project/"outputs/latency_causal/review_20261002/endpoint_u20/runs"
    results = []
    for path in sorted((new/"raw").glob("*.json")):
        row = read_json(path)
        with np.load(new/"trajectories"/(path.stem+".npz"), allow_pickle=False) as actual:
            initial = actual["initial_state"]
            compared = []
            for role in ("sft", "ript"):
                source_id = row["case_id"].replace("d0_s000_u020", role)
                source_path = old/"raw"/(source_id+".json")
                if not source_path.is_file():
                    compared.append({"role": role, "available": False})
                    continue
                source = read_json(source_path)
                with np.load(old/"trajectories"/(source_id+".npz"), allow_pickle=False) as z:
                    equal = np.array_equal(initial, z["initial_state"])
                fields = ("suite", "task_id", "initial_state_id", "policy_seed",
                          "delay_steps", "condition_name", "horizon", "protocol")
                differences = [k for k in fields if source.get(k) != row.get(k)]
                compared.append({"role": role, "available": True, "same_initial_state": bool(equal),
                                 "different_definition_fields": differences})
        results.append({"case_id": row["case_id"], "comparisons": compared})
    return {"endpoint_records": len(results), "records": results}


def native_tasks(p0: dict) -> list[dict]:
    curve = p0["native"]["native_curve"]
    original = curve[0]["tasks"]
    final = curve[-1]["tasks"]
    output = []
    for name in sorted(original):
        series = [{"update": r["completed_update"], "rate": r["tasks"][name]["rate"]}
                  for r in curve]
        output.append({"task_name": name, "initial_rate": original[name]["rate"],
                       "last_rate": final[name]["rate"],
                       "change_pp": 100*(final[name]["rate"]-original[name]["rate"]),
                       "curve": series})
    return output


def collect(project: Path, p0_path: Path, output: Path) -> dict:
    p0 = read_json(p0_path)
    results = {"sampler_options": sampler_options(project),
               "native_tasks": native_tasks(p0),
               "initial_pools": initial_pools(project),
               "endpoint_overlap": endpoint_overlap(project),
               "accepted_groups_by_task": p0["native"]["accepted_groups_by_task"],
               "accepted_group_note": p0["native"]["accepted_group_note"]}
    write_json(output, results)
    return results
