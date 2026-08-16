"""Convert regenerated LIBERO HDF5 demonstrations to TFDS/RLDS.

This is the reference converter used by the public TCoT pipeline. It supports
the four successful LIBERO suites and the terminal-window failure dataset used
by ``libero_10_end60_retry``.

Example:
    python scripts/data/libero_hdf5_to_rlds.py \
        --dataset-name liber_o10 \
        --hdf5-dir /path/to/libero_10_no_noops \
        --output-dir /path/to/tfds
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple, Type

import h5py
import numpy as np
import tensorflow_datasets as tfds
from tensorflow_datasets.core.utils import gcs_utils

gcs_utils._is_gcs_disabled = True


@dataclass(frozen=True)
class DatasetSpec:
    failure: bool = False
    terminal_window: int | None = None


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "libero_spatial": DatasetSpec(),
    "libero_object": DatasetSpec(),
    "libero_goal": DatasetSpec(),
    "liber_o10": DatasetSpec(),
    # Paper training mixture: liber_o10 (1.0) + this dataset (0.1).
    "libero_10_fail200try_end60": DatasetSpec(failure=True, terminal_window=60),
}


def _instruction_from_filename(path: Path) -> str:
    stem = path.name
    if stem.endswith("_demo.hdf5"):
        stem = stem[: -len("_demo.hdf5")]
    words = stem.split("_")
    # LIBERO-10 prefixes filenames with e.g. KITCHEN_SCENE3. The task text
    # starts after that token; the other suites have no SCENE token.
    for index, word in enumerate(words):
        if "SCENE" in word:
            words = words[index + 1 :]
            break
    return " ".join(words)


def _demo_ids(data: h5py.Group) -> list[int]:
    ids = []
    for key in data.keys():
        if key.startswith("demo_"):
            ids.append(int(key.removeprefix("demo_")))
    return sorted(ids)


def _features() -> tfds.features.FeaturesDict:
    return tfds.features.FeaturesDict(
        {
            "steps": tfds.features.Dataset(
                {
                    "observation": tfds.features.FeaturesDict(
                        {
                            "image": tfds.features.Image(
                                shape=(256, 256, 3), dtype=np.uint8, encoding_format="jpeg"
                            ),
                            "wrist_image": tfds.features.Image(
                                shape=(256, 256, 3), dtype=np.uint8, encoding_format="jpeg"
                            ),
                            "state": tfds.features.Tensor(shape=(8,), dtype=np.float32),
                            "joint_state": tfds.features.Tensor(shape=(7,), dtype=np.float32),
                        }
                    ),
                    "action": tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }
            ),
            "episode_metadata": tfds.features.FeaturesDict(
                {
                    "file_path": tfds.features.Text(
                        doc="Portable source HDF5 basename used to join trajectory annotations."
                    ),
                    "episode_id": tfds.features.Scalar(dtype=np.int32),
                }
            ),
        }
    )


class _LiberoHdf5Builder(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Reference TCoT LIBERO HDF5-to-RLDS conversion."}

    source_dir: Path
    dataset_spec: DatasetSpec

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description=(
                "LIBERO demonstrations converted from regenerated 256x256 HDF5 files "
                "for TCoT training. Images are rotated by 180 degrees."
            ),
            features=_features(),
            homepage="https://github.com/Serenos/TCoT",
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        del dl_manager
        paths = sorted(self.source_dir.glob("*.hdf5"))
        if not paths:
            raise FileNotFoundError(f"No .hdf5 files found under {self.source_dir}")
        return {"train": self._generate_examples(paths)}

    def _generate_examples(self, paths: list[Path]) -> Iterator[Tuple[str, dict]]:
        for episode_path in paths:
            with h5py.File(episode_path, "r") as source:
                if "data" not in source:
                    raise KeyError(f"Missing 'data' group in {episode_path}")
                demo_ids = _demo_ids(source["data"])

            for demo_id in demo_ids:
                yield self._parse_episode(episode_path, demo_id)

    def _parse_episode(self, episode_path: Path, demo_id: int) -> Tuple[str, dict]:
        with h5py.File(episode_path, "r") as source:
            demo = source["data"][f"demo_{demo_id}"]
            actions = demo["actions"][()]
            observations = demo["obs"]
            eef_states = observations["ee_states"][()]
            gripper_states = observations["gripper_states"][()]
            joint_states = observations["joint_states"][()]
            images = observations["agentview_rgb"][()]
            wrist_images = observations["eye_in_hand_rgb"][()]

        lengths = {
            len(actions),
            len(eef_states),
            len(gripper_states),
            len(joint_states),
            len(images),
            len(wrist_images),
        }
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent array lengths in {episode_path} demo_{demo_id}: {sorted(lengths)}")
        if not actions.shape[0]:
            raise ValueError(f"Empty episode in {episode_path} demo_{demo_id}")

        start = 0
        if self.dataset_spec.terminal_window is not None:
            start = max(0, actions.shape[0] - self.dataset_spec.terminal_window)

        instruction = _instruction_from_filename(episode_path)
        steps = []
        selected_indices = range(start, actions.shape[0])
        for selected_step, source_step in enumerate(selected_indices):
            is_last = source_step == actions.shape[0] - 1
            steps.append(
                {
                    "observation": {
                        # LIBERO renders were upside down on the data-generation platform.
                        "image": images[source_step][::-1, ::-1],
                        "wrist_image": wrist_images[source_step][::-1, ::-1],
                        "state": np.asarray(
                            np.concatenate((eef_states[source_step], gripper_states[source_step]), axis=-1),
                            dtype=np.float32,
                        ),
                        "joint_state": np.asarray(joint_states[source_step], dtype=np.float32),
                    },
                    "action": np.asarray(actions[source_step], dtype=np.float32),
                    "discount": np.float32(1.0),
                    "reward": np.float32(0.0 if self.dataset_spec.failure else is_last),
                    "is_first": selected_step == 0,
                    "is_last": is_last,
                    # The released end60 data treats the entire final window as
                    # terminal-phase failure supervision, not only its last frame.
                    "is_terminal": self.dataset_spec.failure or is_last,
                    "language_instruction": instruction,
                }
            )

        key = f"{episode_path.name}_{demo_id}"
        return key, {
            "steps": steps,
            "episode_metadata": {
                "file_path": episode_path.name,
                "episode_id": np.int32(demo_id),
            },
        }


class LiberoSpatial(_LiberoHdf5Builder):
    name = "libero_spatial"


class LiberoObject(_LiberoHdf5Builder):
    name = "libero_object"


class LiberoGoal(_LiberoHdf5Builder):
    name = "libero_goal"


class LiberO10(_LiberoHdf5Builder):
    name = "liber_o10"


class Libero10Fail200tryEnd60(_LiberoHdf5Builder):
    name = "libero_10_fail200try_end60"


BUILDERS: Dict[str, Type[_LiberoHdf5Builder]] = {
    "libero_spatial": LiberoSpatial,
    "libero_object": LiberoObject,
    "libero_goal": LiberoGoal,
    "liber_o10": LiberO10,
    "libero_10_fail200try_end60": Libero10Fail200tryEnd60,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", required=True, choices=sorted(BUILDERS))
    parser.add_argument("--hdf5-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--file-format",
        choices=("tfrecord", "array_record"),
        default="tfrecord",
        help="TFDS storage format; TCoT paper experiments used tfrecord.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = args.hdf5_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    builder_cls = BUILDERS[args.dataset_name]
    builder = builder_cls(data_dir=os.fspath(output_dir), file_format=args.file_format)
    builder.source_dir = source_dir
    builder.dataset_spec = DATASET_SPECS[args.dataset_name]

    expected_dir = output_dir / args.dataset_name / str(builder.VERSION)
    if expected_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing TFDS data at {expected_dir}. "
            "Choose a new output directory or move the existing dataset first."
        )

    builder.download_and_prepare()
    print(f"Built {args.dataset_name} at {builder.data_dir}")
    print(builder.info.splits)


if __name__ == "__main__":
    main()
