"""Read ``protocol.yaml`` and the split file; shared by every Meta-World script.

Paths in the protocol are relative to the repository root, and every script runs
from there, so they are returned unchanged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROTOCOL_FILE = HERE / "protocol.yaml"
SPLIT_FILE = REPO / "training" / "splits" / "metaworld_r10.json"
# torchvision looks for ImageNet backbone weights under $TORCH_HOME/hub/checkpoints;
# scripts/fetch_training_assets.py resnet18_imagenet puts them there.
TORCH_HOME = REPO / "assets" / "torch"


def load_protocol() -> dict[str, Any]:
    """The parsed ``protocol.yaml``."""
    with PROTOCOL_FILE.open(encoding="utf-8") as f:
        protocol: dict[str, Any] = yaml.safe_load(f)
    return protocol


def protocol_hash(protocol: dict[str, Any] | None = None) -> str:
    """First 12 hex digits of the SHA-256 of the protocol, key order and comments ignored.

    Every result carries it; results with different hashes were not produced
    under the same protocol and must not be pooled. The ``deviations`` list is
    documentation and is left out, so rewording it does not split results.
    """
    import hashlib

    data = dict(protocol if protocol is not None else load_protocol())
    data.pop("deviations", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def git_state() -> dict[str, Any]:
    """Commit of the checkout and whether its tracked files differ from it."""
    import subprocess

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def software_versions() -> dict[str, str]:
    """Versions of the packages that decide a result."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for name in (
        "lerobot",
        "torch",
        "torchvision",
        "transformers",
        "metaworld",
        "mujoco",
        "gymnasium",
        "numpy",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def load_split() -> dict[str, Any]:
    """The split file written by ``make_splits.py``."""
    split: dict[str, Any] = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    return split


def episodes_for_n(n: int) -> list[int]:
    """Local episode indices of the first ``n`` demonstrations of every task."""
    split = load_split()
    key = str(n)
    if key not in split["episodes_for_n"]:
        raise KeyError(f"no split for N={n}; have {sorted(split['episodes_for_n'])}")
    return [int(i) for i in split["episodes_for_n"][key]]


@dataclass(frozen=True)
class RunName:
    """Name of one training configuration, ``<model>_n<N>_s<seed>``, as NTUST names them."""

    model: str
    n: int
    seed: int
    tag: str = ""

    def __str__(self) -> str:
        suffix = f"_{self.tag}" if self.tag else ""
        return f"{self.model}_n{self.n}_s{self.seed}{suffix}"


def offline_env() -> dict[str, str]:
    """Environment variables that keep a run off the network and its output UTF-8."""
    env = dict(os.environ)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "WANDB_MODE": "disabled",
            "PYTHONUTF8": "1",
            "TORCH_HOME": str(TORCH_HOME),
        }
    )
    return env


def set_offline_env() -> None:
    """Apply :func:`offline_env` to this process, before LeRobot is imported."""
    os.environ.update(offline_env())
