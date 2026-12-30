"""Resume an uncommitted sampling round without replaying completed interactions."""
from pathlib import Path
import numpy as np
from ..io import read_json
from ..records import check_trajectory
from ..policies.quest import Chunk
from ..rollout import Episode


def cached_episode(root: Path, episode_id: str, expected: dict):
    json_path = root / "episodes" / f"{episode_id}.json"
    if not json_path.exists():
        return None
    summary = read_json(json_path)
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Stored training rollout belongs to different sampling settings: {json_path}")
    path = root / "trajectories" / f"{episode_id}.npz"
    check_trajectory(path, summary)
    with np.load(path, allow_pickle=False) as data:
        required = {"chunk_contexts", "chunk_raw_probs", "chunk_behavior_probs", "chunk_original_first_tokens"}
        if not required.issubset(data.files):
            raise ValueError("Training resume requires complete context and chunk distributions")
        trace = {key: data[key].copy() for key in data.files}
    chunks = [Chunk(int(step), trace["chunk_contexts"][i], trace["chunk_tokens"][i],
                    trace["chunk_old_log_probs"][i], trace["chunk_raw_probs"][i],
                    trace["chunk_behavior_probs"][i], float(trace["chunk_inference_seconds"][i]),
                    int(trace["chunk_original_first_tokens"][i]), False)
              for i, step in enumerate(trace["chunk_steps"])]
    return Episode(summary, trace, chunks)
