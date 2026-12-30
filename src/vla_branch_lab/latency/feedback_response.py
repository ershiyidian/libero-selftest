from collections import defaultdict
from functools import partial
from pathlib import Path
import json

import numpy as np

from ..envs.perturbations import ActionDelay
from ..io import atomic_json, atomic_npz, write_csv
from ..plan import seed_for
from ..branching.core import execute
from ..feedback.revision_rollout import snapshot
from .initial_states import reset_study_state
from .rollout import run_fifo


PERTURBATIONS = (("minus", -1.0), ("zero", 0.0), ("plus", 1.0))
MODES = ("frozen", "replan")


def contract(name: str) -> dict:
    if name == "raw_relative":
        return {"name": name, "issued_goal": False, "xyz_gain": 1.0, "rotation_gain": 1.0}
    if name == "damped_contract":
        return {"name": name, "issued_goal": False, "xyz_gain": 0.6, "rotation_gain": 0.6}
    if name == "anchored_contract":
        return {"name": name, "issued_goal": True, "xyz_gain": 1.0, "rotation_gain": 1.0}
    raise ValueError(f"Unknown execution contract: {name}")


def select_precontact_cut(arrays: dict, lead_steps: int) -> tuple[int | None, int | None, str]:
    contacts = np.flatnonzero(np.asarray(arrays["target_contact_history"], dtype=bool))
    if not len(contacts):
        return None, None, "no_contact_event"
    contact = int(contacts[0])
    chunks = np.asarray(arrays["chunk_steps"], dtype=np.int64)
    eligible = chunks[chunks <= contact - lead_steps]
    if not len(eligible):
        return None, contact, "no_complete_precontact_chunk"
    cut = int(eligible[-1])
    if bool(np.asarray(arrays["success_flags"], dtype=bool)[:cut + 1].any()):
        return cut, contact, "success_before_cut"
    indices = np.flatnonzero(chunks == cut)
    if len(indices) != 1:
        return cut, contact, "source_chunk_is_not_unique"
    if cut >= len(arrays["state_history"]) - 1:
        return cut, contact, "source_ends_at_cut"
    return cut, contact, "selected"


def make_plan(project: Path, spec: dict, output: Path, *, max_sources_per_task: int | None = None,
              response_steps: int | None = None) -> tuple[dict, list[dict]]:
    from vla_followup.checkpoints import require_selected
    from .causal_plan import load_causal

    settings = spec["feedback_response"]
    cfg = load_causal(project / spec["source_config"])
    cfg.update(output_root=str(output.resolve()), workers_per_gpu=spec["workers_per_gpu"],
               packet_size=2, horizon=spec["horizon"])
    selected = require_selected(project / spec["checkpoint_roots"][0], settings["receiver_updates"])
    roles = {}
    for update, path in selected.items():
        role = f"d0_s000_u{update:03d}"
        cfg["models"][role] = {"checkpoint": str(path)}
        roles[update] = role
    cfg["tasks"] = [task for task in cfg["tasks"] if task["task_id"] in spec["tasks"]]
    task_lookup = {task["task_id"]: task for task in cfg["tasks"]}
    jobs = []
    coverage = []
    state_first = int(settings["source_first_state"])
    state_last = state_first + int(settings["source_state_count"])
    for task_id in spec["tasks"]:
        source_root = project / settings["source_roots"][task_id]
        candidates = []
        for path in sorted((source_root / "runs/raw").glob("*.json")):
            row = json.loads(path.read_text())
            if (row.get("policy_name") != f"d0_s000_u{settings['source_update']:03d}"
                    or row.get("condition_name") != "R0" or row.get("delay_steps") != 0
                    or not state_first <= row.get("initial_state_id", -1) < state_last):
                continue
            trajectory = source_root / "runs/trajectories" / f"{path.stem}.npz"
            if not trajectory.is_file():
                raise FileNotFoundError(trajectory)
            with np.load(trajectory, allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
            cut, contact_step, status = select_precontact_cut(arrays, int(settings["precontact_lead_steps"]))
            coverage.append({"task_id": task_id, "initial_state_id": row["initial_state_id"],
                             "source_json": str(path.resolve()), "cut": cut,
                             "contact_step": contact_step, "status": status})
            if status == "selected":
                chunk_index = int(np.flatnonzero(arrays["chunk_steps"] == cut)[0])
                candidates.append((row["initial_state_id"], path, trajectory, row, cut, chunk_index))
        candidates.sort(key=lambda item: item[0])
        if max_sources_per_task is not None:
            candidates = candidates[:max_sources_per_task]
        for state_id, path, trajectory, source, cut, chunk_index in candidates:
            original = source["specification"]["job"]
            for update in settings["receiver_updates"]:
                for contract_name in settings["contracts"]:
                    definition = contract(contract_name)
                    case_id = (f"feedback_t{task_id:02d}_s{state_id:04d}_u{update:03d}_"
                               f"{contract_name}")
                    jobs.append({
                        "case_id": case_id, "operation": "feedback_response",
                        "stage": "feedback_response", "task": task_lookup[task_id],
                        "state": original["state"], "split": original["split"], "repeat": 0,
                        "policy": roles[update], "receiver_update": update,
                        "source_policy": original["policy"], "source_json": str(path.resolve()),
                        "source_npz": str(trajectory.resolve()), "cut": cut,
                        "source_chunk_index": chunk_index, "delay": spec["delays"][task_id],
                        "contract": definition, "perturbation_m": float(settings["perturbation_m"]),
                        "direction_steps": int(settings["direction_steps"]),
                        "response_steps": int(response_steps or settings["response_steps"]),
                    })
    definition = {
        "config": cfg, "jobs": jobs, "coverage": coverage,
        "source_protocol": "update5_d0_precontact_chunk",
        "perturbation_protocol": "one_control_step_target_offset_along_source_motion_v1",
        "branch_protocol": {
            "perturbations": [name for name, _ in PERTURBATIONS],
            "modes": list(MODES),
            "frozen": "execute the recorded update5 source chunk, then replan with the receiver",
            "replan": "replan immediately from the perturbed observation",
        },
        "unselected_sources_are_not_replaced": True,
    }
    destination = output / "definition.json"
    if destination.exists() and json.loads(destination.read_text()) != definition:
        raise ValueError("Feedback-response output directory contains a different definition; choose a new directory")
    atomic_json(destination, definition)
    return cfg, jobs


def _motion_direction(env, actions: np.ndarray, steps: int) -> np.ndarray:
    controller = env.env.robots[0].controller
    controller.update()
    deltas = [controller.scale_action(env.clip_action(action)[:6])[:3]
              for action in np.asarray(actions)[:steps]]
    vector = np.sum(deltas, axis=0)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        raise ValueError("Source actions contain no usable translational direction within the scheduled window")
    return vector / norm


def _restore_study_source(env, source: dict, arrays: dict, cut: int):
    original = source["specification"]["job"]
    observation, _ = reset_study_state(
        env, original["task"], original["state"], source["environment_seed"], 0)
    queue = ActionDelay(0)
    if not np.allclose(env.state(), arrays["state_history"][0], rtol=0, atol=1e-8):
        raise ValueError("Source initial state could not be restored from the saved fresh state")
    for step in range(cut):
        observation, _, _, _, applied = execute(
            env, queue, arrays["proposed_actions"][step])
        if not np.array_equal(applied, arrays["applied_actions"][step]):
            raise ValueError("Source action queue changed before the response cutpoint")
    actual = snapshot(env, observation, queue)
    comparisons = {
        "state": arrays["state_history"][cut],
        "pending": arrays["pending_history"][cut],
        "controller_goal_pos": arrays["controller_goal_pos_history"][cut],
        "controller_goal_ori": arrays["controller_goal_ori_history"][cut],
        "gripper_target": arrays["gripper_target_history"][cut],
    }
    for key, expected in comparisons.items():
        if not np.allclose(actual[key], expected, rtol=0, atol=1e-7):
            raise ValueError(f"Source history mismatch for {key} at response cutpoint")
    return observation, queue


def _perturb(env, direction: np.ndarray, distance: float):
    from robosuite.utils.control_utils import set_goal_position

    robot = env.env.robots[0]
    controller = robot.controller
    controller.update()
    before = controller.ee_pos.copy()
    gripper_before = robot.gripper.current_action.copy()
    target = set_goal_position(direction * distance, before,
                               position_limit=controller.position_limits)
    orientation = controller.goal_ori.copy()
    original = controller.set_goal
    controller.set_goal = partial(original, set_pos=target, set_ori=orientation)
    try:
        observation, success, info = env.step(np.zeros(7, dtype=np.float32))
    finally:
        controller.set_goal = original
    controller.update()
    after = controller.ee_pos.copy()
    np.testing.assert_allclose(robot.gripper.current_action, gripper_before, rtol=0, atol=1e-8)
    return observation, bool(success), info, before, target, after


def _branch_key(perturbation: str, mode: str) -> str:
    return f"{perturbation}__{mode}"


def run_job(cfg: dict, job: dict, env, policy) -> dict:
    from .study_runtime import model_identity, model_spec

    output = Path(cfg["output_root"]) / job["stage"]
    record_path = output / "records" / f"{job['case_id']}.json"
    array_path = output / "arrays" / f"{job['case_id']}.npz"
    specification = {
        "study": cfg, "job": job,
        "model": model_spec(cfg, job["task"], job["policy"]),
        "model_files": model_identity(model_spec(cfg, job["task"], job["policy"])),
    }
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if saved["specification"] != specification or not array_path.is_file():
            raise ValueError("Existing feedback-response record has a different definition or missing arrays")
        return {"case_id": job["case_id"], "status": "existing_complete"}
    source = json.loads(Path(job["source_json"]).read_text())
    with np.load(job["source_npz"], allow_pickle=False) as saved:
        source_arrays = {key: saved[key] for key in saved.files}
    source_actions = np.asarray(
        source_arrays["chunk_action_predictions"][job["source_chunk_index"], :8], dtype=np.float32)
    obs, _ = _restore_study_source(env, source, source_arrays, job["cut"])
    direction = _motion_direction(env, source_actions, job["direction_steps"])
    contract_spec = job["contract"]
    branch_rows = []
    output_arrays = {
        "source_direction": direction,
        "source_chunk_actions": source_actions,
        "source_state_at_cut": source_arrays["state_history"][job["cut"]],
    }
    common_seed = seed_for(cfg["seed"], job["task"]["task_id"],
                           job["state"]["state_id"], job["receiver_update"], 777)
    for perturbation, sign in PERTURBATIONS:
        for mode in MODES:
            obs, _ = _restore_study_source(env, source, source_arrays, job["cut"])
            obs, perturb_success, _, before, target, after = _perturb(
                env, direction, sign * job["perturbation_m"])
            queue = ActionDelay(job["delay"])
            prefix = source_actions if mode == "frozen" else None
            start = job["cut"] + 1
            horizon = min(cfg["horizon"], start + job["response_steps"])
            summary, arrays = run_fifo(
                env, policy, obs, queue, task=job["task"]["task_id"], target=None,
                start=start, horizon=horizon, policy_seed=common_seed,
                history=[*source_arrays["applied_actions"][:job["cut"]], np.zeros(7, np.float32)],
                images=False, issued_goal=contract_spec["issued_goal"],
                xyz_gain=contract_spec["xyz_gain"], rotation_gain=contract_spec["rotation_gain"],
                command_prefix=prefix, allow_recorded_prefix_transform=mode == "frozen")
            key = _branch_key(perturbation, mode)
            actual = after - before
            branch_rows.append({
                "key": key, "perturbation": perturbation, "sign": sign, "mode": mode,
                "requested_offset_m": sign * job["perturbation_m"],
                "actual_offset_vector_m": actual.tolist(),
                "actual_offset_projection_m": float(actual @ direction),
                "requested_target_position": target.tolist(),
                "success_after_perturbation_step": perturb_success,
                **summary,
            })
            for name, value in arrays.items():
                output_arrays[f"{key}__{name}"] = value
    atomic_npz(array_path, **output_arrays)
    atomic_json(record_path, {
        "case_id": job["case_id"], "specification": specification,
        "source_case_id": source["case_id"], "source_direction": direction.tolist(),
        "branches": branch_rows,
        "response_interpretation": "matched short-horizon response after a one-step physical target offset",
    })
    return {"case_id": job["case_id"], "status": "completed", "branches": len(branch_rows)}


def _prefixed(arrays, key: str, name: str):
    field = f"{key}__{name}"
    if field not in arrays:
        raise KeyError(field)
    return arrays[field]


def _bootstrap(values, seed=2026100801):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(sampled, [.025, .975]).tolist()}


def report(root: Path) -> dict:
    root = Path(root)
    definition = json.loads((root / "definition.json").read_text())
    rows = []
    missing = []
    for job in definition["jobs"]:
        record_path = root / job["stage"] / "records" / f"{job['case_id']}.json"
        array_path = root / job["stage"] / "arrays" / f"{job['case_id']}.npz"
        if not record_path.is_file() or not array_path.is_file():
            missing.append(job["case_id"])
            continue
        record = json.loads(record_path.read_text())
        if record["specification"]["job"] != job:
            raise ValueError(f"Feedback-response record does not match plan: {job['case_id']}")
        branch = {item["key"]: item for item in record["branches"]}
        with np.load(array_path, allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        direction = np.asarray(record["source_direction"], dtype=float)
        for perturbation, sign in PERTURBATIONS:
            if sign == 0:
                continue
            for mode in MODES:
                key = _branch_key(perturbation, mode)
                baseline_key = _branch_key("zero", mode)
                current = _prefixed(arrays, key, "eef_history")
                baseline = _prefixed(arrays, baseline_key, "eef_history")
                count = min(len(current), len(baseline))
                difference = np.asarray(current[:count], float) - np.asarray(baseline[:count], float)
                projection = difference @ direction
                oriented = projection * sign
                distance = np.linalg.norm(difference, axis=1)
                item = {
                    "case_id": job["case_id"], "task": job["task"]["task_id"],
                    "initial_state": job["state"]["state_id"],
                    "receiver_update": job["receiver_update"],
                    "contract": job["contract"]["name"], "mode": mode,
                    "perturbation": perturbation, "delay": job["delay"], "steps": count,
                    "actual_offset_projection_mm": 1000 * branch[key]["actual_offset_projection_m"],
                    "mean_abs_projection_mm": float(1000 * np.mean(np.abs(projection))),
                    "mean_distance_mm": float(1000 * np.mean(distance)),
                    "signed_overshoot_steps": int(np.sum(oriented < 0)),
                    "success": bool(branch[key]["success"]),
                    "baseline_success": bool(branch[baseline_key]["success"]),
                }
                for step in (0, 8, 16, 32, 64):
                    if step < count:
                        item[f"oriented_projection_step_{step}_mm"] = float(1000 * oriented[step])
                        item[f"distance_step_{step}_mm"] = float(1000 * distance[step])
                    else:
                        item[f"oriented_projection_step_{step}_mm"] = None
                        item[f"distance_step_{step}_mm"] = None
                current_chunks = _prefixed(arrays, key, "chunk_action_predictions")
                baseline_chunks = _prefixed(arrays, baseline_key, "chunk_action_predictions")
                if len(current_chunks) and len(baseline_chunks):
                    item["first_chunk_xyz_delta_norm"] = float(np.linalg.norm(
                        np.asarray(current_chunks[0, :8, :3], float)
                        - np.asarray(baseline_chunks[0, :8, :3], float)))
                else:
                    item["first_chunk_xyz_delta_norm"] = None
                rows.append(item)
    grouped = defaultdict(list)
    for row in rows:
        key = (row["task"], row["receiver_update"], row["contract"], row["mode"], row["perturbation"])
        grouped[key].append(row)
    summaries = []
    for key, values in sorted(grouped.items()):
        summaries.append({
            "task": key[0], "receiver_update": key[1], "contract": key[2],
            "mode": key[3], "perturbation": key[4], "n": len(values),
            "mean_abs_projection_mm": float(np.mean([v["mean_abs_projection_mm"] for v in values])),
            "mean_distance_mm": float(np.mean([v["mean_distance_mm"] for v in values])),
            "success_rate": float(np.mean([v["success"] for v in values])),
            "baseline_success_rate": float(np.mean([v["baseline_success"] for v in values])),
        })
    indexed = {(r["task"], r["initial_state"], r["contract"], r["mode"], r["perturbation"],
                r["receiver_update"]): r for r in rows}
    contrasts = []
    groups = sorted({key[:-1] for key in indexed})
    for group in groups:
        early = indexed.get((*group, 5))
        late = indexed.get((*group, 20))
        if early is None or late is None:
            continue
        contrasts.append({
            "task": group[0], "initial_state": group[1], "contract": group[2],
            "mode": group[3], "perturbation": group[4],
            "late_minus_early_mean_abs_projection_mm":
                late["mean_abs_projection_mm"] - early["mean_abs_projection_mm"],
            "late_minus_early_mean_distance_mm": late["mean_distance_mm"] - early["mean_distance_mm"],
            "late_minus_early_success": int(late["success"]) - int(early["success"]),
        })
    contrast_summary = []
    contrast_groups = defaultdict(list)
    for row in contrasts:
        contrast_groups[(row["task"], row["contract"], row["mode"], row["perturbation"])].append(row)
    for key, values in sorted(contrast_groups.items()):
        contrast_summary.append({
            "task": key[0], "contract": key[1], "mode": key[2], "perturbation": key[3],
            "projection": _bootstrap([v["late_minus_early_mean_abs_projection_mm"] for v in values]),
            "distance": _bootstrap([v["late_minus_early_mean_distance_mm"] for v in values]),
            "success": _bootstrap([v["late_minus_early_success"] for v in values]),
        })
    destination = root / "report"
    write_csv(destination / "branch_metrics.csv", rows)
    write_csv(destination / "cell_summary.csv", summaries)
    write_csv(destination / "update_contrasts.csv", contrasts)
    atomic_json(destination / "results.json", {
        "expected_jobs": len(definition["jobs"]), "completed_jobs": len(definition["jobs"]) - len(missing),
        "missing": missing, "branch_metrics": rows, "cell_summary": summaries,
        "update_contrasts": contrasts, "update_contrast_summary": contrast_summary,
        "scope": "matched source histories; short-horizon response, not a full stability proof",
    })
    return {"output": str(destination), "expected": len(definition["jobs"]),
            "completed": len(definition["jobs"]) - len(missing), "missing": len(missing)}
