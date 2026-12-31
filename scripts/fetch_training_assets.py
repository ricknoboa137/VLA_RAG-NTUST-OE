"""Download the open weights and data of the Meta-World protocol into ``assets/``.

Run it in the training environment (see ``README.md``). Every entry is openly licensed,
ungated and pinned to a commit, so two fetches of the same name give the same
bytes. Do not add a gated repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

VLM_ASSET = "smolvlm2-500m-video-instruct"
TOKENIZER_ASSET = "bart-large-tokenizer"


@dataclass(frozen=True)
class Asset:
    """One Hugging Face repository snapshot, pinned to a commit."""

    repo: str
    revision: str
    licence: str
    repo_type: str = "model"
    # None fetches every file; otherwise only files matching these globs.
    allow_patterns: tuple[str, ...] | None = None
    # How the fetched checkpoint is pointed at local files: "smolvla", "xvla" or None.
    localise: str | None = None
    # A second, selective fetch after ``allow_patterns``: "metaworld" fetches only the
    # data files holding the tasks of training/metaworld/protocol.yaml.
    subset: str | None = None


@dataclass(frozen=True)
class UrlAsset:
    """One file outside the Hugging Face Hub, pinned by its SHA-256 prefix."""

    url: str
    # Where the file goes, relative to the asset's directory.
    path: str
    licence: str


# name -> asset. Kept in one place so the licence audit is a diff.
ASSETS: dict[str, Asset] = {
    # SmolVLA pretrained policy, about 0.45B parameters.
    "smolvla_base": Asset(
        repo="lerobot/smolvla_base",
        revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
        licence="Apache-2.0",
        allow_patterns=("*.json", "*.safetensors", "README.md"),
        localise="smolvla",
    ),
    # SmolVLA builds its VLM from this repo's config and processor. Its weights
    # come from smolvla_base, so the 7.5 GB of checkpoints here are skipped.
    VLM_ASSET: Asset(
        repo="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
        licence="Apache-2.0",
        allow_patterns=("*.json", "*.txt", "README.md"),
    ),
    # X-VLA pretrained policy, about 0.9B parameters: the base to fine-tune from.
    "xvla_base": Asset(
        repo="lerobot/xvla-base",
        revision="cdb7964e4fe842935d671bfab5a5ebe00a96648c",
        licence="Apache-2.0",
        allow_patterns=("*.json", "*.safetensors", "README.md"),
        localise="xvla",
    ),
    # X-VLA tokenises its instruction with BART's tokenizer. Only the tokenizer
    # files; the 1-2 GB weight files in four formats are not needed.
    TOKENIZER_ASSET: Asset(
        repo="facebook/bart-large",
        revision="cb48c1365bd826bd521f650dc2e0940aee54720c",
        licence="Apache-2.0",
        allow_patterns=(
            "config.json",
            "tokenizer*.json",
            "vocab.json",
            "merges.txt",
            "README.md",
        ),
    ),
    # Meta-World MT50 scripted demonstrations, 50 per task, one 480x480 camera
    # (training/metaworld/). The full dataset is 46 GB; only the metadata and the
    # data files of the protocol's ten tasks are fetched (about 10 GB).
    "metaworld_mt50": Asset(
        repo="lerobot/metaworld_mt50",
        revision="b46a1c185a2368660650a82ac5a5083a56722f48",
        licence="Apache-2.0",
        repo_type="dataset",
        allow_patterns=("meta/*", "README.md"),
        subset="metaworld",
    ),
}

# name -> file asset, fetched over HTTPS and checked against the hash in its name.
URL_ASSETS: dict[str, UrlAsset] = {
    # torchvision's ImageNet ResNet18, the backbone ACT starts from
    # (ResNet18_Weights.IMAGENET1K_V1). torchvision reads it from
    # $TORCH_HOME/hub/checkpoints, so the Meta-World scripts set TORCH_HOME=assets/torch.
    "resnet18_imagenet": UrlAsset(
        url="https://download.pytorch.org/models/resnet18-f37072fd.pth",
        path="hub/checkpoints/resnet18-f37072fd.pth",
        licence="BSD-3-Clause (torchvision)",
    ),
}
URL_ASSET_DIRS: dict[str, str] = {"resnet18_imagenet": "torch"}

METAWORLD_PROTOCOL = (
    Path(__file__).resolve().parents[1] / "training" / "metaworld" / "protocol.yaml"
)


def _metaworld_data_files(dest: Path) -> list[str]:
    """Data files of ``dest`` holding an episode of a protocol task.

    Reads the fetched ``meta/`` (episodes and their files) and the task list of
    ``training/metaworld/protocol.yaml``; each task is matched by its LeRobot
    instruction, which is how the dataset names tasks.
    """
    import pyarrow.parquet as pq
    import yaml
    from lerobot.envs.metaworld import TASK_DESCRIPTIONS

    tasks = yaml.safe_load(METAWORLD_PROTOCOL.read_text(encoding="utf-8"))["tasks"]
    wanted = {TASK_DESCRIPTIONS[task] for task in tasks}
    files: set[str] = set()
    found: set[str] = set()
    for meta in sorted((dest / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(
            meta, columns=["tasks", "data/chunk_index", "data/file_index"]
        )
        for row in table.to_pylist():
            task = row["tasks"][0]
            if task in wanted:
                found.add(task)
                files.add(
                    f"data/chunk-{row['data/chunk_index']:03d}/"
                    f"file-{row['data/file_index']:03d}.parquet"
                )
    missing = wanted - found
    if missing:
        raise RuntimeError(f"tasks not in the dataset: {sorted(missing)}")
    return sorted(files)


def _fetch_url(name: str, assets: Path) -> int:
    """Download one URL asset, checking the SHA-256 prefix torchvision puts in the name."""
    from torch.hub import download_url_to_file

    asset = URL_ASSETS[name]
    dest = assets / URL_ASSET_DIRS[name] / asset.path
    if dest.exists():
        print(f"{dest} already present")
        return 0
    prefix = dest.name.rsplit("-", 1)[1].split(".", 1)[0]
    print(f"fetching {asset.url} ({asset.licence}) -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    download_url_to_file(asset.url, str(dest), hash_prefix=prefix)
    print("done")
    return 0


def _localise_smolvla(dest: Path, vlm_dir: Path) -> None:
    """Point a fetched SmolVLA checkpoint at the local VLM instead of the Hub.

    Upstream names its VLM and tokenizer by Hub id and sets ``load_vlm_weights``,
    which downloads the full VLM at load time only to overwrite it with the
    policy's own weights. Rewriting the three fields lets training and inference
    run offline; the policy weights themselves are untouched and load strictly.
    """
    vlm = vlm_dir.as_posix()

    config_file = dest / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["vlm_model_name"] = vlm
    config["load_vlm_weights"] = False
    config_file.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")

    pre_file = dest / "policy_preprocessor.json"
    pre = json.loads(pre_file.read_text(encoding="utf-8"))
    for step in pre["steps"]:
        if step["registry_name"] == "tokenizer_processor":
            step["config"]["tokenizer_name"] = vlm
    pre_file.write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    print(f"localised {dest.name}: VLM and tokenizer read from {vlm}")


def _localise_xvla(dest: Path, tokenizer_dir: Path) -> None:
    """Point a fetched X-VLA checkpoint at the local BART tokenizer instead of the Hub.

    X-VLA builds its Florence-2 backbone from the config embedded in its own
    ``config.json``, so the tokenizer is the only thing it would download.
    """
    tokenizer = tokenizer_dir.as_posix()

    config_file = dest / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["tokenizer_name"] = tokenizer
    config_file.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")

    pre_file = dest / "policy_preprocessor.json"
    pre = json.loads(pre_file.read_text(encoding="utf-8"))
    for step in pre["steps"]:
        if "tokenizer_name" in step.get("config", {}):
            step["config"]["tokenizer_name"] = tokenizer
    pre_file.write_text(json.dumps(pre, indent=2) + "\n", encoding="utf-8")
    print(f"localised {dest.name}: tokenizer read from {tokenizer}")


def main() -> int:
    """Fetch the requested asset into ``assets/<name>``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=sorted(ASSETS) + sorted(URL_ASSETS), help="asset to fetch"
    )
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path("assets"),
        help="destination directory (gitignored)",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "run this from the training environment (training/README.md)",
            file=sys.stderr,
        )
        return 1

    if args.name in URL_ASSETS:
        return _fetch_url(args.name, args.assets)

    asset = ASSETS[args.name]
    dest = args.assets / args.name
    # A subset asset is complete only once its data files are in; its metadata
    # alone is not, so an interrupted fetch is resumed rather than skipped.
    if dest.exists() and (asset.subset is None or (dest / "data").exists()):
        print(f"{dest} already present")
        return 0

    print(f"fetching {asset.repo}@{asset.revision[:12]} ({asset.licence}) -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=asset.repo,
        repo_type=asset.repo_type,
        revision=asset.revision,
        allow_patterns=list(asset.allow_patterns) if asset.allow_patterns else None,
        local_dir=str(dest),
    )
    if asset.subset == "metaworld":
        files = _metaworld_data_files(dest)
        print(f"fetching {len(files)} data files of the protocol's tasks")
        snapshot_download(
            repo_id=asset.repo,
            repo_type=asset.repo_type,
            revision=asset.revision,
            allow_patterns=files,
            local_dir=str(dest),
        )
    if asset.localise == "smolvla":
        _localise_smolvla(dest, args.assets / VLM_ASSET)
    elif asset.localise == "xvla":
        _localise_xvla(dest, args.assets / TOKENIZER_ASSET)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
