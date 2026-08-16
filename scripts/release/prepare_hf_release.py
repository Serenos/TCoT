#!/usr/bin/env python3
"""Prepare the TCoT model and RLDS artifacts for Hugging Face upload.

The staging tree is intentionally ignored by Git. Large immutable files are
hard-linked when possible and copied otherwise, so the source artifacts are
never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
TRAIN_ROOT = WORKSPACE_ROOT / "embodied-CoT-train"
INFERENCE_ROOT = WORKSPACE_ROOT / "embodied-CoT-inference"

MODEL_SPECS = {
    "libero_spatial": (
        "TCoT-Single",
        "openvla-7b+libero_spatial_retry+tcot+GlobalLocalFullTrajv3_DetFailure2.1+cofintune0.3",
        30000,
    ),
    "libero_object": (
        "TCoT-Single",
        "openvla-7b+libero_object_retry+tcot+GlobalLocalTrajecotryv3_DetFailure2.1_s3w+cofintune0.3",
        30000,
    ),
    "libero_goal": (
        "TCoT-Single",
        "openvla-7b+libero_goal_retry+tcot+GlobalLocalTrajecotryv3_DetFailure2.1_s3w+cofintune0.3",
        30000,
    ),
    "libero_long": (
        "TCoT-Single",
        "openvla-7b+libero_10_retry+tcot+GlobalLocalTrajecotryv3.1_DetFailure2.1+cofintune0.3",
        30000,
    ),
    "multi": (
        "TCoT-Multi",
        "openvla-7b+libero+tcot+multitask_tcotGL_s3w+cofintune0.3",
        110000,
    ),
}

DATASET_SPECS = {
    "liber_o10": TRAIN_ROOT / "datasets/libero_new/liber_o10/1.0.0",
    "libero_spatial": TRAIN_ROOT / "datasets/libero_new/libero_spatial/1.0.0",
    "libero_object": TRAIN_ROOT / "datasets/libero_new/libero_object/1.0.0",
    "libero_goal": TRAIN_ROOT / "datasets/libero_new/libero_goal/1.0.0",
    "libero_10_fail200try_end60": (
        INFERENCE_ROOT / "tensorflow_datasets/libero_10_fail200try_end60/1.0.0"
    ),
}

SINGLE_CARD = """---
base_model: openvla/openvla-7b
library_name: peft
tags:
- robotics
- vision-language-action
- libero
- lora
license: other
---

# TCoT-Single

LoRA adapters for the four single-task LIBERO suites reported in the TCoT
paper. Each suite directory contains a PEFT adapter and the normalization
statistics used for training and inference.

The adapters require the `openvla/openvla-7b` base model. See the
[TCoT repository](https://github.com/Serenos/TCoT) for evaluation commands,
dataset preparation, exact checkpoints, and paper results.
"""

MULTI_CARD = """---
base_model: openvla/openvla-7b
library_name: peft
tags:
- robotics
- vision-language-action
- libero
- lora
license: other
---

# TCoT-Multi

The multi-task TCoT LoRA adapter evaluated across LIBERO-Spatial,
LIBERO-Object, LIBERO-Goal, and LIBERO-Long. This is checkpoint step 110000
and requires the `openvla/openvla-7b` base model.

See the [TCoT repository](https://github.com/Serenos/TCoT) for evaluation
commands, dataset preparation, and paper results.
"""

DATASET_CARD = """---
pretty_name: TCoT LIBERO RLDS
tags:
- robotics
- rlds
- libero
- imitation-learning
license: other
---

# TCoT LIBERO RLDS

RLDS/TFDS training data used by the released TCoT experiments. It contains
the four filtered successful-demonstration suites and the terminal windows of
failed/retry rollouts used by `libero_10_end60_retry`.

The historical dataset name `liber_o10` is intentional. Each dataset is stored
under `<dataset>/1.0.0/` and can be loaded by pointing TFDS `data_dir` at the
repository root. See the [TCoT data documentation](https://github.com/Serenos/TCoT/blob/main/docs/data.md)
for generation, alignment, and validation instructions.
"""


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source.resolve(), destination)
    except OSError:
        shutil.copy2(source.resolve(), destination)


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    for item in source.rglob("*"):
        if item.is_file():
            link_or_copy(item, destination / item.relative_to(source))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums(root: Path) -> None:
    entries = []
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and path.name != "SHA256SUMS"
            and ".cache" not in path.relative_to(root).parts
        ):
            entries.append(f"{sha256(path)}  {path.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(entries) + "\n")


def prepare_models(staging: Path, checksums: bool = True) -> None:
    model_root = INFERENCE_ROOT / "openvla/exp_model/lora_model"
    run_root = TRAIN_ROOT / "runs"
    for public_name, (repo_name, run_id, step) in MODEL_SPECS.items():
        source = model_root / run_id / f"step_{step}"
        destination = staging / "models" / repo_name
        if repo_name == "TCoT-Single":
            destination /= public_name
        destination.mkdir(parents=True, exist_ok=True)

        link_or_copy(source / "adapter_model.safetensors", destination / "adapter_model.safetensors")
        config = json.loads((source / "adapter_config.json").read_text())
        config["base_model_name_or_path"] = "openvla/openvla-7b"
        (destination / "adapter_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n"
        )
        shutil.copy2(run_root / run_id / "dataset_statistics.json", destination)

    single_root = staging / "models/TCoT-Single"
    multi_root = staging / "models/TCoT-Multi"
    (single_root / "README.md").write_text(SINGLE_CARD)
    (multi_root / "README.md").write_text(MULTI_CARD)
    if checksums:
        write_checksums(single_root)
        write_checksums(multi_root)


def prepare_datasets(staging: Path, checksums: bool = True) -> None:
    destination = staging / "datasets/TCoT-LIBERO-RLDS"
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in DATASET_SPECS.items():
        copy_tree(source, destination / name / "1.0.0")
    (destination / "README.md").write_text(DATASET_CARD)
    shutil.copy2(REPO_ROOT / "release/data_manifest.json", destination)
    if checksums:
        write_checksums(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "release_staging",
        help="Staging directory (default: %(default)s)",
    )
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()

    prepare_models(args.output, checksums=not args.skip_checksums)
    prepare_datasets(args.output, checksums=not args.skip_checksums)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
