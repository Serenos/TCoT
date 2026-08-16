# Data preparation

TCoT training joins two sources at load time:

1. an RLDS demonstration dataset containing images, actions, language, rewards, and terminal flags;
2. a JSON file containing one tracked gripper trajectory per episode.

No machine-specific path is required. Pass the two roots with `--data_root_dir` and `--trajectory_data_dir`.

## Paper dataset inventory

The original LIBERO benchmark provides 500 source demonstrations per suite. Replaying demonstrations at 256x256, filtering no-op actions, and dropping unsuccessful replays leaves the following training episodes:

| TFDS name | Retained episodes |
|---|---:|
| `libero_spatial` | 432 |
| `libero_object` | 454 |
| `libero_goal` | 428 |
| `liber_o10` | 379 |
| `libero_10_fail200try_end60` | 115 failed terminal windows |

Download the complete release from [TCoT-LIBERO-RLDS](https://huggingface.co/datasets/Sereno/TCoT-LIBERO-RLDS). Machine-readable counts, repository subfolders, and annotation hashes are in [`release/data_manifest.json`](../release/data_manifest.json).

## RLDS directory layout

TensorFlow Datasets must be generated before training. A minimal LIBERO layout is:

```text
datasets/libero_new/
├── libero_spatial/1.0.0/
│   ├── dataset_info.json
│   ├── features.json
│   └── libero_spatial-train.tfrecord-*
├── libero_object/1.0.0/
├── libero_goal/1.0.0/
└── liber_o10/1.0.0/
```

`--data_root_dir` must point to `datasets/libero_new`, not to a suite or version directory. The historical key `liber_o10` is intentional and is used by the OXE registry and released annotation filename.

Each episode must provide the fields consumed by `prismatic/vla/datasets/rlds/dataset.py`:

```text
steps/observation/image
steps/observation/wrist_image
steps/observation/state
steps/action
steps/language_instruction
steps/reward
steps/is_terminal
episode_metadata/file_path
episode_metadata/episode_id
```

The exact TFDS feature nesting may include additional fields. The configured image, state, action, and language keys are listed in `prismatic/vla/datasets/rlds/oxe/configs.py`.

## Successful demonstrations: HDF5 to RLDS

Download the official LIBERO demonstrations using LIBERO's dataset tooling. The original files contain simulator states and actions. Replay them to record 256x256 RGB observations, remove no-op actions, and retain only successful episodes:

The reference environment uses LIBERO commit `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`; simulation package versions are pinned in `experiments/robot/libero/libero_requirements.txt`.

```bash
python3 third_party/LIBERO/benchmark_scripts/download_libero_datasets.py \
  --datasets all \
  --download-dir /path/to/LIBERO/libero/datasets
```

At the pinned revision, `libero_100` contains the LIBERO-90 and LIBERO-10 suites; the downloader extracts the suite directories consumed below.

```bash
python3 experiments/robot/libero/regenerate_libero_dataset.py \
  --libero_task_suite libero_10 \
  --libero_raw_data_dir /path/to/LIBERO/libero/datasets/libero_10 \
  --libero_target_dir /path/to/regenerated/libero_10_no_noops
```

Episode group names such as `demo_266` are preserved even when other demonstrations fail replay. Do not renumber them: the numeric ID is part of the trajectory-annotation join key.

Convert the regenerated HDF5 files into the exact RLDS schema used by training:

```bash
python3 scripts/data/libero_hdf5_to_rlds.py \
  --dataset-name liber_o10 \
  --hdf5-dir /path/to/regenerated/libero_10_no_noops \
  --output-dir /path/to/datasets/libero_new
```

Repeat with the corresponding source directory and `--dataset-name` for `libero_spatial`, `libero_object`, and `libero_goal`. The converter sorts HDF5 files and numeric demo IDs, rotates both RGB views by 180 degrees, records the portable source basename, and refuses to overwrite an existing TFDS directory.

## Trajectory annotation layout

The default annotation directory is:

```text
scripts/generate_trajectory/trajectory_data/
├── full_trajectory_v3.1_libero_spatial.json
├── full_trajectory_v3.1_libero_object.json
├── full_trajectory_v3.1_libero_goal.json
└── full_trajectory_v3.1_liber_o10.json
```

Each file has this logical structure:

```json
{
  "source/demo/file": {
    "0": {
      "episode_id": 0,
      "file_path": "source/demo/file",
      "trajectory_points": [[128, 45], [130, 47]]
    }
  }
}
```

The loader joins annotations with RLDS frames using:

```text
basename(episode_metadata.file_path) + episode_metadata.episode_id + timestep
```

The basename and `episode_id` must match the JSON entry. The directory portion is deliberately ignored because the released annotations retain paths from the machine that generated them. LIBERO HDF5 task filenames must therefore remain unchanged during conversion. Renaming a source file or assigning episode IDs in a different order produces empty trajectory strings and invalid supervision.

Two-dimensional points encode `[x, y]`. Four-dimensional variants encode `[x, y, depth, gripper_state]`.

Implementation note: the released OpenVLA adapters were trained with a global trajectory sampled from the start of the full episode, so it is constant across frames from the same episode. The local trajectory starts at the current frame. This records the checkpoint-compatible behavior explicitly; changing global sampling to a current-centered window changes the training target and requires retraining.

## Generate trajectory annotations

The CoTracker script expects a locally cloned CoTracker repository and an existing RLDS suite:

```bash
git clone https://github.com/facebookresearch/co-tracker.git third_party/co-tracker

TCOT_SUITE=libero_spatial \
TCOT_DATA_ROOT=/path/to/libero_rlds \
TCOT_OUTPUT_ROOT=./scripts/generate_trajectory \
COTRACKER_REPO=./third_party/co-tracker \
TCOT_DEVICE=cuda:0 \
python3 scripts/generate_trajectory/scripts/generate_trajectory.py
```

The script writes `full_trajectory_v3_<suite>.json`. Inspect the result and rename/version it deliberately before training; the released loader defaults to the reviewed `v3.1` files.

Depth and gripper-state augmentation is experimental:

```bash
TCOT_SUITE=libero_spatial \
TCOT_DATA_ROOT=/path/to/libero_rlds \
TCOT_OUTPUT_ROOT=./scripts/generate_trajectory \
TCOT_DEVICE=cuda:0 \
python3 scripts/generate_trajectory/scripts/generate_depth_states.py
```

## Failure and recovery datasets

The available mixture names are defined in `prismatic/vla/datasets/rlds/oxe/mixtures.py`. They include:

- `libero_spatial_retry`
- `libero_object_retry`
- `libero_goal_retry`
- `libero_10_retry`
- `libero_10_end60_retry`

These mixtures require both the successful suite and the corresponding failure TFDS directory under the same data root. In this codebase, “retry” means instruction tuning on a mixture of successful demonstrations and failed terminal-phase observations. It does not mean that the RLDS dataset stores a second, successful retry rollout.

Failure datasets use rewards and terminal flags for success/failure supervision; they do not require a trajectory JSON because their registered names contain `fail`.

Generate failure demonstrations with:

```bash
python3 experiments/robot/libero/generate_libero_failure_dataset.py \
  --pretrained_checkpoint openvla/openvla-7b \
  --adapter_path /path/to/openvla-libero-10-adapter \
  --dataset_statistics_path /path/to/dataset_statistics.json \
  --task_suite_name libero_10 \
  --num_trials_per_task 20 \
  --libero_target_dir /path/to/libero_10_failure_200try
```

There are ten LIBERO-10 tasks, so 20 initial states per task produce 200 attempted rollouts. Only unsuccessful rollouts are written to HDF5. The paper artifact contains 115 failures from those attempts.

Convert each failed episode's last 60 frames:

```bash
python3 scripts/data/libero_hdf5_to_rlds.py \
  --dataset-name libero_10_fail200try_end60 \
  --hdf5-dir /path/to/libero_10_failure_200try \
  --output-dir /path/to/datasets/libero_new
```

For checkpoint compatibility, every retained frame in this terminal window has `reward=0` and `is_terminal=True`. The `libero_10_end60_retry` mixture combines `liber_o10` at weight 1.0 and `libero_10_fail200try_end60` at weight 0.1.

The exact number of failures depends on the base adapter, base-model revision, LIBERO/robosuite versions, initial states, and seed. Record all of them in a data card if regenerating rather than downloading the paper artifact.

## Validation

Before training, verify that every successful RLDS episode has a matching annotation basename and episode ID, and that its number of steps equals the number of `trajectory_points`. The converter preserves these IDs; `release/data_manifest.json` provides hashes for the reviewed annotation files.

```bash
python3 scripts/data/validate_tcot_data.py \
  --dataset-dir /path/to/datasets/libero_new/liber_o10/1.0.0 \
  --annotation-json scripts/generate_trajectory/trajectory_data/full_trajectory_v3.1_liber_o10.json
```

## AIRBOT data

AIRBOT training uses the same TFDS/RLDS interface. Registered datasets include `airbot_mix_pick_cup`, `airbot_mix_pick_cube`, `airbot_mix_stack_bowl`, `airbot_mix_stack_cube`, `airbot_mix_grasp_spoon`, and `airbot_mix_use_spoon`. Place generated TFDS directories under one root and pass it through `DATA_ROOT_DIR` or `--data_root_dir`.

The AIRBOT SDK, raw recording format, calibration, and camera drivers are hardware-specific and are not redistributed here.
