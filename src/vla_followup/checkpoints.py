from pathlib import Path
import re
from collections.abc import Iterable

_PATTERN = re.compile(r"multitask_model_step_(\d+)\.pth$")


def discover(root: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in sorted(root.rglob("multitask_model_step_*.pth")):
        match = _PATTERN.fullmatch(path.name)
        if match is None:
            continue
        update = int(match.group(1)) + 1
        if update in result:
            raise ValueError(f"Multiple candidates found for round {update}; narrow directory: {result[update]}; {path}")
        result[update] = path.resolve()
    return result


def select(root: Path, requested: Iterable[int]) -> dict:
    updates = list(requested)
    if not updates or any(u < 1 for u in updates) or len(set(updates)) != len(updates):
        raise ValueError("Provide unique, 1-indexed completed update numbers")
    available = discover(root)
    return {
        "requested_updates": updates,
        "available_updates": sorted(available),
        "selected": [
            {"completed_update": u, "path": str(available[u])}
            for u in updates if u in available
        ],
        "missing_requested": [u for u in updates if u not in available],
        "requested_complete": all(u in available for u in updates),
        "scope": "Checks only explicitly requested rounds; does not require a second seed or round 30.",
    }


def require_selected(root: Path, requested: Iterable[int]) -> dict[int, Path]:
    result = select(root, requested)
    if result["missing_requested"]:
        raise FileNotFoundError(f"Explicitly requested checkpoints are missing: {result['missing_requested']}")
    return {r["completed_update"]: Path(r["path"]) for r in result["selected"]}
