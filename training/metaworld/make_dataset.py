"""Rewrite the protocol's 500 demonstrations into a local LeRobot dataset, actions clipped.

    python training/metaworld/make_dataset.py            # build, then verify
    python training/metaworld/make_dataset.py --verify   # verify an existing build

Input: the fetched subset of ``lerobot/metaworld_mt50`` and the split file of
``make_splits.py``. Output: ``dataset.local_root`` of ``protocol.yaml``, a LeRobot
dataset v3.0 with the same features as the source, in the split's episode order.

The only change to the data is that ``action`` is clipped to
``dataset.action_clip`` ([-1, 1], the range the simulator applies; the scripted
demonstrations sometimes command more). Every other field is copied unchanged;
images are PNG in both datasets, so decoding and re-encoding them is lossless.
``meta/stats.json`` is recomputed over all 500 episodes by LeRobot, as in NTUST's
runs, so N=10 and N=25 normalise with the statistics of all 500 too.

``--verify`` re-reads the build and compares, for every episode, the frame count,
the clipped actions, the states and a sample of images (first, middle and last
frame) against the source, and exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import REPO, load_protocol, load_split, set_offline_env

# Features written by LeRobot itself for every frame; not passed to create().
AUTOMATIC = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _source_files(root: Path) -> dict[int, Path]:
    """Source data file of every source episode, from ``meta/episodes``."""
    files: dict[int, Path] = {}
    for meta in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        cols = ["episode_index", "data/chunk_index", "data/file_index"]
        for row in pq.read_table(meta, columns=cols).to_pylist():
            files[int(row["episode_index"])] = (
                root
                / "data"
                / f"chunk-{row['data/chunk_index']:03d}"
                / f"file-{row['data/file_index']:03d}.parquet"
            )
    return files


@functools.lru_cache(maxsize=2)
def _read_table(path: Path) -> Any:
    # Episodes are visited in source order, so each 100 MB file is read once.
    return pq.read_table(path)


def _read_episode(path: Path, episode: int) -> list[dict[str, Any]]:
    """Rows of one source episode, by frame index."""
    import pyarrow.compute as pc

    table = _read_table(path)
    rows = table.filter(pc.equal(table["episode_index"], episode)).to_pylist()
    rows.sort(key=lambda r: r["frame_index"])
    return rows


def _features(root: Path) -> dict[str, Any]:
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    feats = {k: dict(v) for k, v in info["features"].items() if k not in AUTOMATIC}
    for v in feats.values():
        v.pop("fps", None)
    return feats


def _frame(row: dict[str, Any], low: float, high: float, task: str) -> dict[str, Any]:
    image = np.asarray(
        Image.open(io.BytesIO(row["observation.image"]["bytes"])).convert("RGB")
    )
    return {
        "observation.state": np.asarray(row["observation.state"], dtype=np.float32),
        "action": np.clip(np.asarray(row["action"], dtype=np.float32), low, high),
        "next.reward": np.asarray([row["next.reward"]], dtype=np.float32),
        "next.success": np.asarray([row["next.success"]], dtype=bool),
        "observation.environment_state": np.asarray(
            row["observation.environment_state"], dtype=np.float32
        ),
        "observation.image": image,
        "task_id": np.asarray([row["task_id"]], dtype=np.int16),
        "task": task,
    }


def build(protocol: dict[str, Any], split: dict[str, Any]) -> None:
    """Write the local dataset (see the module docstring)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = protocol["dataset"]
    src = REPO / ds["source_root"]
    out = REPO / ds["local_root"]
    if out.exists():
        shutil.rmtree(out)
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    low, high = (float(x) for x in ds["action_clip"])
    files = _source_files(src)
    dataset = LeRobotDataset.create(
        repo_id=ds["local_repo_id"],
        fps=int(info["fps"]),
        features=_features(src),
        root=out,
        robot_type=info["robot_type"],
        use_videos=False,
        image_writer_threads=8,
    )
    t0 = time.perf_counter()
    for k, ep in enumerate(split["episodes"]):
        for row in _read_episode(files[ep["source_episode"]], ep["source_episode"]):
            dataset.add_frame(_frame(row, low, high, ep["instruction"]))
        dataset.save_episode()
        if k % 25 == 0:
            print(
                f"episode {k}/{len(split['episodes'])} ({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
    dataset.finalize()
    print(f"wrote {out.relative_to(REPO)} in {time.perf_counter() - t0:.0f} s")


def verify(protocol: dict[str, Any], split: dict[str, Any]) -> bool:
    """Compare the build with the source; see the module docstring."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = protocol["dataset"]
    src = REPO / ds["source_root"]
    low, high = (float(x) for x in ds["action_clip"])
    local = LeRobotDataset(ds["local_repo_id"], root=REPO / ds["local_root"])
    files = _source_files(src)
    ok = (
        local.meta.total_episodes == split["total_episodes"]
        and local.num_frames == split["total_frames"]
    )
    print(
        f"episodes {local.meta.total_episodes}/{split['total_episodes']}, "
        f"frames {local.num_frames}/{split['total_frames']}"
    )
    clipped = 0
    for ep in split["episodes"]:
        rows = _read_episode(files[ep["source_episode"]], ep["source_episode"])
        start = int(local.meta.episodes[ep["local_episode"]]["dataset_from_index"])
        end = int(local.meta.episodes[ep["local_episode"]]["dataset_to_index"])
        if end - start != len(rows):
            print(
                f"episode {ep['local_episode']}: {end - start} frames, source {len(rows)}"
            )
            ok = False
            continue
        hf = local.hf_dataset.select(range(start, end)).with_format(None)
        actions = np.asarray(hf["action"], dtype=np.float32)
        source_actions = np.asarray([r["action"] for r in rows], dtype=np.float32)
        clipped += int(
            np.any(source_actions != np.clip(source_actions, low, high), axis=1).sum()
        )
        same = (
            np.array_equal(actions, np.clip(source_actions, low, high))
            and np.array_equal(
                np.asarray(hf["observation.state"]),
                np.asarray([r["observation.state"] for r in rows], dtype=np.float32),
            )
            and local[start]["task"] == ep["instruction"]
        )
        for i in (0, len(rows) // 2, len(rows) - 1):
            mine = (
                (local[start + i]["observation.image"].numpy() * 255)
                .round()
                .astype(np.uint8)
                .transpose(1, 2, 0)
            )
            theirs = np.asarray(
                Image.open(io.BytesIO(rows[i]["observation.image"]["bytes"])).convert(
                    "RGB"
                )
            )
            same = same and np.array_equal(mine, theirs)
        if not same:
            print(
                f"episode {ep['local_episode']} (source {ep['source_episode']}) differs"
            )
            ok = False
    print(f"frames whose action was clipped: {clipped}; verified: {ok}")
    return ok


def main() -> int:
    """Build and verify, or verify only."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--verify", action="store_true", help="only verify an existing build"
    )
    args = parser.parse_args()
    set_offline_env()
    protocol, split = load_protocol(), load_split()
    if split["revision"] != protocol["dataset"]["source_revision"]:
        raise SystemExit(
            "split file was made from another dataset revision; rerun make_splits.py"
        )
    if not args.verify:
        build(protocol, split)
    return 0 if verify(protocol, split) else 1


if __name__ == "__main__":
    raise SystemExit(main())
