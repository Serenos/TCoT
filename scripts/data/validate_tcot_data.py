"""Validate RLDS episode-to-trajectory annotation alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow_datasets as tfds


def portable_name(value: str) -> str:
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Path to one TFDS version directory.")
    parser.add_argument("--annotation-json", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    annotation_path = args.annotation_json.expanduser().resolve()
    with annotation_path.open() as stream:
        raw_annotations = json.load(stream)

    annotations = {}
    duplicate_keys = []
    for source_path, episodes in raw_annotations.items():
        source_name = portable_name(source_path)
        for episode_id, episode in episodes.items():
            key = (source_name, int(episode_id))
            if key in annotations:
                duplicate_keys.append(key)
            annotations[key] = episode
    if duplicate_keys:
        raise ValueError(f"Duplicate portable annotation keys: {duplicate_keys[:5]}")

    builder = tfds.builder_from_directory(dataset_dir)
    dataset = builder.as_dataset(split="train")
    seen = set()
    errors = []
    for example in tfds.as_numpy(dataset):
        metadata = example["episode_metadata"]
        source_name = portable_name(metadata["file_path"].decode())
        episode_id = int(metadata["episode_id"])
        key = (source_name, episode_id)
        seen.add(key)
        if key not in annotations:
            errors.append(f"missing annotation: {source_name} demo_{episode_id}")
            continue
        rlds_steps = len(example["steps"])
        trajectory_steps = len(annotations[key]["trajectory_points"])
        if rlds_steps != trajectory_steps:
            errors.append(
                f"length mismatch: {source_name} demo_{episode_id}: "
                f"RLDS={rlds_steps}, trajectory={trajectory_steps}"
            )

    unused = sorted(set(annotations) - seen)
    if unused:
        errors.append(f"{len(unused)} annotation episodes are absent from RLDS; first={unused[:3]}")
    if errors:
        raise ValueError("TCoT data validation failed:\n- " + "\n- ".join(errors[:20]))
    print(f"Validated {len(seen)} episodes from {builder.name}: all annotation keys and lengths match.")


if __name__ == "__main__":
    main()
