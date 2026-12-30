from pathlib import Path
from collections import Counter, defaultdict
import ast
import re

_EVALUATION = re.compile(r"\[RANK (\d+)\]\s+Rollout results:\s*(.*)")
_DISCARD = re.compile(
    r"Rank (\d+) discarding sample at batch index (\d+) for task (.*?) "
    r"due to uniform rollout successes:\s*(\[.*?\])"
)
_START = re.compile(r"Rank (\d+) running rollouts for init_hash:")
_RUNNING = re.compile(r"running (.+)")
_RANK = re.compile(r"(?:\[RANK |Rank )(\d+)")


def extract(path: Path, expected_world_size: int = 4) -> dict:
    evaluations = defaultdict(list)
    discards = Counter()
    starts = Counter()
    unknown_uniform = 0
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, 1):
            evaluation = _EVALUATION.search(line)
            if evaluation:
                payload = ast.literal_eval(evaluation.group(2))
                evaluations[int(evaluation.group(1))].append(
                    {"line": line_number, "result": payload}
                )
            start = _START.search(line)
            if start:
                starts[int(start.group(1))] += 1
            discard = _DISCARD.search(line)
            if discard:
                outcomes = ast.literal_eval(discard.group(4))
                if not outcomes or len(set(outcomes)) != 1:
                    raise ValueError(f"Inconsistent reward record format at line {line_number}")
                label = "all_success" if bool(outcomes[0]) else "all_failure"
                discards[(int(discard.group(1)), discard.group(3), label)] += 1
            elif "uniform rollout successes:" in line:
                unknown_uniform += 1
    lengths = {rank: len(rows) for rank, rows in evaluations.items()}
    if not lengths:
        raise ValueError("No native evaluation records with RANK tags found")
    expected_ranks = set(range(expected_world_size))
    if set(lengths) != expected_ranks:
        raise ValueError(f"Incomplete native evaluation ranks: got {sorted(lengths)}, expected {sorted(expected_ranks)}")
    complete_updates = min(lengths.values())
    curve = [_combine(evaluations, update) for update in range(complete_updates)]
    return {
        "source": str(path), "rank_evaluation_counts": lengths,
        "complete_evaluation_count": complete_updates,
        "incomplete_rank_tails": {r: n - complete_updates for r, n in lengths.items()},
        "native_curve": curve,
        "started_groups_by_rank": dict(starts),
        "explicit_discarded_groups": [
            {"rank": rank, "task": task, "outcome": label, "groups": count}
            for (rank, task, label), count in sorted(discards.items())
        ],
        "uniform_lines_without_attributable_task": unknown_uniform,
        "accepted_groups_by_task": None,
        "accepted_group_note": (
            "The raw log lacks per-group task tags. Do not assign the most recently logged task on a rank"
            "or (total started minus dropped) as per-task retained groups. Read the raw training batch logs instead."
        ),
        "count_note": "Merge only within complete evaluation rounds per rank. Separate duplicated post-resume logs by run first.",
    }


def _combine(evaluations: dict, update: int) -> dict:
    tasks = {}
    count = 0
    successes = 0
    for rank in sorted(evaluations):
        item = evaluations[rank][update]["result"]
        n = int(item["rollout"]["rollout_count"])
        fractional = n * float(item["rollout"]["overall_success_rate"])
        if abs(fractional - round(fractional)) > 1e-5:
            raise ValueError("Native total success count cannot be reconstructed from log precision")
        count += n
        successes += round(fractional)
        for task, rate in item["rollout_success_rate"].items():
            if task in tasks:
                raise ValueError(f"Different ranks evaluated the same task; merge using per-task denominators: {task}")
            tasks[task] = {"rate": float(rate), "rank": rank}
    return {
        "completed_update": update, "attempts": count,
        "successes": successes, "rate": successes / count,
        "tasks": tasks,
        "task_counts_note": "Task entries store raw logged proportions without assuming per-task denominators.",
    }
