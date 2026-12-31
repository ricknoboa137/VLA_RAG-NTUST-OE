"""Meta-World environments and demonstrations exactly as the protocol uses them.

Needs the training environment (LeRobot, Meta-World, MuJoCo). The environment is
LeRobot's ``MetaworldEnv`` with the protocol's observation (one 480x480 camera
and the 4-D state) and the frame-0 fix installed, so a reset with seed
``s`` gives the same start position as episode ``s - eval.seed`` of the
protocol evaluation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt

from carma_metaworld.study import REPO, protocol_module


def _frame0_module() -> ModuleType:
    name = "metaworld_frame0_fix"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "training" / "metaworld" / "frame0_fix.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot import {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_env(task: str) -> Any:
    """One protocol environment for ``task`` (for example ``"push-v3"``), frame-0 fix on."""
    protocol_module().set_offline_env()
    frame0 = _frame0_module()
    frame0.install()
    from lerobot.envs.metaworld import MetaworldEnv

    return MetaworldEnv(task=task, obs_type="pixels_agent_pos")


def fixed_resets() -> int:
    """Resets that went through the frame-0 fix in this process."""
    return int(_frame0_module().FIXED_RESETS["count"])


def control_period_s(env: Any) -> float:
    """Simulated seconds per environment step: model timestep times frame skip."""
    env._ensure_env()
    return float(env._env.dt)


def action_scale(env: Any) -> float:
    """Metres of gripper-target movement per unit of action per step."""
    env._ensure_env()
    return float(env._env.action_scale)


def position_target(env: Any) -> npt.NDArray[np.float64]:
    """The mocap position (metres) that actions move and the gripper follows with a lag."""
    return np.asarray(env._env.data.mocap_pos[0], dtype=np.float64).copy()


def raw_observation(env: Any) -> npt.NDArray[np.float64]:
    """The full 39-D Meta-World observation of the current state (for the scripted expert)."""
    return np.asarray(_frame0_module().forward_observation(env._env), dtype=np.float64)


def task_demos(task: str, positions: list[int]) -> list[int]:
    """Local episode indices of ``task``'s demonstrations at 0-based ``positions``."""
    split = protocol_module().load_split()
    mine = [e["local_episode"] for e in split["episodes"] if e["task"] == task]
    return [mine[p] for p in positions]


def read_demos(episodes: list[int], *, images: bool = False) -> dict[int, dict[str, Any]]:
    """State, action and (optionally) PNG image bytes of local episodes, in frame order.

    Read from ``protocol.dataset.local_root`` (the clipped local dataset).
    """
    import pyarrow.dataset as ds

    protocol = protocol_module().load_protocol()
    root = REPO / protocol["dataset"]["local_root"]
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    if images:
        columns.append("observation.image")
    table = ds.dataset(str(Path(root) / "data"), format="parquet").to_table(
        columns=columns, filter=ds.field("episode_index").isin(episodes)
    )
    out: dict[int, dict[str, Any]] = {}
    ep = table.column("episode_index").to_numpy()
    frame = table.column("frame_index").to_numpy()
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    pngs = table.column("observation.image").to_pylist() if images else None
    for e in episodes:
        rows = np.flatnonzero(ep == e)
        rows = rows[np.argsort(frame[rows])]
        demo: dict[str, Any] = {"state": state[rows], "action": action[rows]}
        if pngs is not None:
            demo["png"] = [pngs[i]["bytes"] for i in rows]
        out[e] = demo
    return out
