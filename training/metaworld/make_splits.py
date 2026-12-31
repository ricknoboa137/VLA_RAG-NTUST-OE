"""Choose the protocol's episodes and write the N-demonstration splits.

    python training/metaworld/make_splits.py

Reads the fetched ``meta/`` of ``lerobot/metaworld_mt50`` (no data files needed)
and writes ``training/splits/metaworld_r10.json``:

- ``episodes``: the local dataset's episodes in order, each with its source
  ``episode_index``, task and length. Each task contributes its first
  ``demos_per_task`` source episodes by ``episode_index``; the local order is the
  source order, so local episode ``i`` is always the same demonstration.
- ``episodes_for_n``: for every N in ``demo_counts``, the local indices of the
  first N episodes of every task, as NTUST select them. Smaller sets are subsets
  of larger ones.

Deterministic: no randomness, and the output names the source revision, so a
split cannot silently be applied to a different dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import REPO, SPLIT_FILE, load_protocol


def task_instructions(tasks: list[str]) -> dict[str, str]:
    """LeRobot's instruction for every Meta-World task name; the dataset names tasks by it."""
    from lerobot.envs.metaworld import TASK_DESCRIPTIONS

    instructions = {task: TASK_DESCRIPTIONS[task] for task in tasks}
    if len(set(instructions.values())) != len(instructions):
        raise ValueError(f"two tasks share an instruction: {instructions}")
    return instructions


def build_split(protocol: dict[str, Any]) -> dict[str, Any]:
    """The split dictionary described in the module docstring."""
    ds = protocol["dataset"]
    root = REPO / ds["source_root"]
    instructions = task_instructions(protocol["tasks"])
    by_instruction = {v: k for k, v in instructions.items()}
    rows: list[dict[str, Any]] = []
    for meta in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        for row in pq.read_table(
            meta, columns=["episode_index", "tasks", "length"]
        ).to_pylist():
            task = by_instruction.get(row["tasks"][0])
            if task is not None:
                rows.append(
                    {
                        "source_episode": int(row["episode_index"]),
                        "task": task,
                        "length": int(row["length"]),
                    }
                )
    rows.sort(key=lambda r: r["source_episode"])

    per_task = int(ds["demos_per_task"])
    chosen: list[dict[str, Any]] = []
    for task in protocol["tasks"]:
        mine = [r for r in rows if r["task"] == task]
        if len(mine) < per_task:
            raise ValueError(f"{task}: {len(mine)} episodes, need {per_task}")
        chosen.extend(mine[:per_task])
    chosen.sort(key=lambda r: r["source_episode"])
    episodes = [
        {"local_episode": i, **r, "instruction": instructions[r["task"]]}
        for i, r in enumerate(chosen)
    ]

    episodes_for_n: dict[str, list[int]] = {}
    for n in protocol["demo_counts"]:
        if n > per_task:
            raise ValueError(f"N={n} exceeds demos_per_task={per_task}")
        picked: list[int] = []
        for task in protocol["tasks"]:
            picked.extend(
                [e["local_episode"] for e in episodes if e["task"] == task][:n]
            )
        episodes_for_n[str(n)] = sorted(picked)

    return {
        "dataset": ds["source_repo"],
        "revision": ds["source_revision"],
        "fetch_entry": ds["fetch_entry"],
        "local_repo_id": ds["local_repo_id"],
        "method": "per task, the first demos_per_task source episodes by episode_index; "
        "N-split = first N of each task; local order = source episode_index order",
        "tasks": protocol["tasks"],
        "total_episodes": len(episodes),
        "total_frames": sum(e["length"] for e in episodes),
        "episodes_for_n": episodes_for_n,
        "episodes": episodes,
    }


def main() -> int:
    """Write the split file."""
    split = build_split(load_protocol())
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    sizes = {n: len(v) for n, v in split["episodes_for_n"].items()}
    print(
        f"{SPLIT_FILE.relative_to(REPO)}: {split['total_episodes']} episodes, "
        f"{split['total_frames']} frames, N-splits {sizes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
