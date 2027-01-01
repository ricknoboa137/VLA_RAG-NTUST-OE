"""Read the study file and its fitted values, and compute the hash every result carries.

The study's ``protocol_hash`` is the first 12 hex digits of the SHA-256 of
``{"study": <carma_study.yaml>, "fitted": <carma_fitted.json>,
"base_protocol_hash": <hash of protocol.yaml>}`` in canonical JSON. It covers
the layer's parameters (cost model, retriever, every condition's arbiter
parameters, which are also checked against ``carma_layer``), the keep-out boxes,
the uncertainty calibration and, through its hash, the base protocol. The base
protocol's own hash is unchanged, so the base evaluations keep theirs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from carma_layer.layer import CONDITIONS

REPO = Path(__file__).resolve().parents[1]
STUDY_FILE = REPO / "training" / "metaworld" / "carma_study.yaml"
FITTED_FILE = REPO / "training" / "metaworld" / "carma_fitted.json"
STUDY_SCHEMA = "carma-metaworld-study/1"


def protocol_module() -> ModuleType:
    """``training/metaworld/protocol.py``, imported by path (it is not in a package)."""
    name = "metaworld_protocol"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "training" / "metaworld" / "protocol.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot import {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look themselves up here
    spec.loader.exec_module(module)
    return module


def load_study(path: Path = STUDY_FILE) -> dict[str, Any]:
    """The parsed study file, checked against the base protocol and the layer's code."""
    study: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if study.get("schema") != STUDY_SCHEMA:
        msg = f"{path}: schema {study.get('schema')!r}, expected {STUDY_SCHEMA!r}"
        raise ValueError(msg)
    base = protocol_module().protocol_hash()
    if study["base_protocol"]["hash"] != base:
        msg = (
            f"{path} names base protocol {study['base_protocol']['hash']}, "
            f"but protocol.yaml hashes to {base}"
        )
        raise ValueError(msg)
    declared = {k: list(v) for k, v in study["layer"]["conditions"].items()}
    in_code = {k: [a, dict(p), h] for k, (a, p, h) in CONDITIONS.items()}
    if declared != in_code:
        msg = f"{path}: layer.conditions differ from carma_layer.layer.CONDITIONS"
        raise ValueError(msg)
    return study


def load_fitted(path: Path = FITTED_FILE) -> dict[str, Any]:
    """The boxes and calibration fitted for the study; empty before the scripts have run."""
    if not path.exists():
        return {}
    fitted: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return fitted


def write_fitted(section: str, value: Any, path: Path = FITTED_FILE) -> None:
    """Replace one top-level section of ``carma_fitted.json``, keeping the others."""
    fitted = load_fitted(path)
    fitted[section] = value
    path.write_text(json.dumps(fitted, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def study_hash(study: dict[str, Any], fitted: dict[str, Any], base_protocol_hash: str) -> str:
    """First 12 hex digits of the SHA-256 of the study, its fitted values and the base hash."""
    canonical = json.dumps(
        {"study": study, "fitted": fitted, "base_protocol_hash": base_protocol_hash},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def demo_positions(first: int, last: int) -> list[int]:
    """0-based positions within a task's demonstrations for the 1-based range ``first..last``."""
    if not 1 <= first <= last:
        msg = f"bad demonstration range {first}..{last}"
        raise ValueError(msg)
    return list(range(first - 1, last))
