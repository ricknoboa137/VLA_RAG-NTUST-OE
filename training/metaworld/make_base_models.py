"""Make Meta-World copies of the SmolVLA and X-VLA base checkpoints: 1 camera, 4-D state.

    python training/metaworld/make_base_models.py

``smolvla_base`` declares three cameras and a 6-D state, ``xvla-base`` two
cameras and an 8-D state. LeRobot builds a policy's inputs from the checkpoint's
``input_features`` when it fine-tunes from a path, so the copies declare what the
protocol feeds them: the dataset's one 480x480 camera (under the camera name
each model uses, via the protocol's ``rename_map``) and the 4-D state
(end-effector xyz and gripper). The output action is taken from the dataset by
LeRobot (4-D). Nothing else changes:

- weights are untouched (``model.safetensors`` is hard-linked when the volume
  allows, else copied) and load strictly;
- both models pad the state internally (SmolVLA to 32, X-VLA to 20 dims), and
  X-VLA keeps ``num_image_views: 3``, so it fills its two missing views with
  blank images that it masks out, as NTUST describe;
- normalisation statistics are replaced by the dataset's when training starts
  (``lerobot-train`` overrides the normaliser's features and stats).

Each copy gets ``metaworld_rewrite.json`` recording the source and the change.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import REPO, load_protocol

STATE = {"type": "STATE", "shape": [4]}
IMAGE_SHAPE = [3, 480, 480]

# model key in protocol.yaml -> (source asset, destination asset)
BASES = {
    "smolvla": ("smolvla_base", "smolvla_base_mw"),
    "xvla": ("xvla_base", "xvla_base_mw"),
}


def _copy(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name.startswith("."):
            continue
        if item.suffix == ".safetensors" and item.stat().st_size > 2**26:
            try:
                os.link(item, dst / item.name)
                continue
            except OSError:
                pass
        if item.is_dir():
            shutil.copytree(item, dst / item.name)
        else:
            shutil.copy2(item, dst / item.name)


def rewrite(model: str, protocol: dict[str, Any]) -> dict[str, Any]:
    """Copy one base checkpoint and rewrite its declared inputs; returns the record."""
    src_name, dst_name = BASES[model]
    src, dst = REPO / "assets" / src_name, REPO / "assets" / dst_name
    if not src.exists():
        raise SystemExit(
            f"{src} missing: python scripts/fetch_training_assets.py {src_name}"
        )
    _copy(src, dst)
    config_file = dst / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    camera = protocol["models"][model]["rename_map"]["observation.image"]
    before = {
        "input_features": config["input_features"],
        "output_features": config["output_features"],
    }
    config["input_features"] = {
        camera: {"type": "VISUAL", "shape": IMAGE_SHAPE},
        "observation.state": STATE,
    }
    config["output_features"] = {"action": {"type": "ACTION", "shape": [4]}}
    config_file.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    record = {
        "source": f"assets/{src_name}",
        "change": "input_features: one camera + 4-D state; output_features: 4-D action; "
        "weights unchanged",
        "before": before,
        "after": {
            "input_features": config["input_features"],
            "output_features": config["output_features"],
        },
        "num_image_views": config.get("num_image_views"),
    }
    (dst / "metaworld_rewrite.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"assets/{dst_name}: {camera} {IMAGE_SHAPE} + state [4] "
        f"(was {list(before['input_features'])})"
    )
    return record


def main() -> int:
    """Rewrite both base checkpoints."""
    protocol = load_protocol()
    for model in BASES:
        rewrite(model, protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
