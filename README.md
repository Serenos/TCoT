# TCoT: Trajectory Chain-of-Thoughts for Robotic Manipulation

TCoT is a vision-language-action framework that represents manipulation reasoning with hierarchical gripper trajectories. A global trajectory describes a goal-oriented plan, a local trajectory supports short-horizon correction, and terminal-frame supervision enables failure detection and recovery.

This implementation is built on [OpenVLA](https://github.com/openvla/openvla) and [Embodied-CoT](https://github.com/MichalZawalski/embodied-CoT).

![TCoT framework](media/framework_v6.png)

## Repository layout

- `prismatic/`: model, training, and RLDS data pipeline.
- `vla-scripts/`: LoRA fine-tuning, checkpoint merging, and launch scripts.
- `scripts/generate_trajectory/`: trajectory extraction and the released LIBERO annotations.
- `experiments/robot/libero/`: OpenVLA and TCoT evaluation in LIBERO.
- `experiments/robot/airbot/`: AIRBOT client/server deployment code.
- `docs/data.md`: required RLDS schema, directory layout, and annotation preparation.
- `release/`: machine-readable model/data artifact manifests.

## Installation

Python 3.10 or newer is required. Create an isolated environment, then install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[eval,trajectory]"
```

Install FlashAttention after PyTorch if the GPU supports it:

```bash
python3 -m pip install "flash-attn==2.5.5" --no-build-isolation
```

LIBERO is an external dependency and must be installed separately for simulation evaluation:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
python3 -m pip install -e third_party/LIBERO
python3 -m pip install -r experiments/robot/libero/libero_requirements.txt
```

AIRBOT clients additionally require the vendor SDK and camera drivers; these cannot be installed from this repository.

## Data preparation

Training consumes TensorFlow Datasets in RLDS format. The expected default layout is:

```text
datasets/libero_new/
├── libero_spatial/1.0.0/
├── libero_object/1.0.0/
├── libero_goal/1.0.0/
└── liber_o10/1.0.0/
```

The complete RLDS release is available from [TCoT-LIBERO-RLDS](https://huggingface.co/datasets/Sereno/TCoT-LIBERO-RLDS). The released trajectory annotations are stored in `scripts/generate_trajectory/trajectory_data/`. Dataset names and annotation filenames must match; notably, the historical dataset key is `liber_o10`.

See [docs/data.md](docs/data.md) for the complete schema, failure-dataset layout, annotation join keys, and regeneration commands.

## Model release status

The paper's discrete-action release consists of four suite-specific TCoT LoRA adapters in [TCoT-Single](https://huggingface.co/Sereno/TCoT-Single) and one multi-task adapter in [TCoT-Multi](https://huggingface.co/Sereno/TCoT-Multi). Their exact checkpoint steps, paper metrics, and SHA-256 hashes are listed in [docs/models.md](docs/models.md) and [release/model_manifest.json](release/model_manifest.json).

TCoT-OFT is not included because its implementation and weights are not present in the repositories used to prepare this release.

## Fine-tuning

The default launcher uses one GPU, `openvla/openvla-7b`, the `libero_spatial` dataset, and the released trajectory annotations:

```bash
bash vla-scripts/finetune_tcot.sh
```

Paths and process count can be overridden without editing source files:

```bash
VLA_PATH=/path/to/openvla-7b \
DATA_ROOT_DIR=/path/to/rlds \
TRAJECTORY_DATA_DIR=/path/to/trajectory_data \
CUDA_VISIBLE_DEVICES=0,1 \
NPROC_PER_NODE=2 \
bash vla-scripts/finetune_tcot.sh
```

Weights & Biases is disabled by default. Enable it only after authenticating locally:

```bash
wandb login
USE_WANDB=True WANDB_ENTITY=my-team bash vla-scripts/finetune_tcot.sh
```

Important training options:

- `--method tcot`: train trajectory-plus-action and terminal success prompts.
- `--cofintune_pro 0.3`: probability of action-only co-fine-tuning.
- `--trajectory_data_dir`: directory containing `full_trajectory_v3.1_<dataset>.json`.
- `--data_root_dir`: TFDS/RLDS root, not an individual `1.0.0` directory.

## LIBERO evaluation

Evaluate a merged TCoT checkpoint:

```bash
python3 experiments/robot/libero/run_libero_eval_tcot_globallocal.py \
  --pretrained_checkpoint /path/to/merged-tcot-model \
  --task_suite_name libero_spatial \
  --num_trials_per_task 50
```

Evaluate a base model plus LoRA adapter:

```bash
python3 experiments/robot/libero/run_libero_eval_tcot_globallocal.py \
  --pretrained_checkpoint openvla/openvla-7b \
  --adapter_path /path/to/adapter/step_10000 \
  --dataset_statistics_path /path/to/run/dataset_statistics.json \
  --task_suite_name libero_spatial \
  --num_trials_per_task 50
```

The baseline entry point accepts the same model arguments:

```bash
python3 experiments/robot/libero/run_libero_eval_openvla.py \
  --pretrained_checkpoint openvla/openvla-7b \
  --adapter_path /path/to/openvla-adapter \
  --task_suite_name libero_spatial
```

## AIRBOT deployment

Start the TCoT inference server:

```bash
python3 experiments/robot/airbot/deploy_tcot.py \
  --openvla_path openvla/openvla-7b \
  --adapter_path /path/to/airbot-adapter \
  --dataset_statistics_path /path/to/run/dataset_statistics.json \
  --host 0.0.0.0 \
  --port 8000
```

Then run `experiments/robot/airbot/airbot_client_aug_tcot.py` on the robot client after installing its SDK and configuring the robot and camera.

## Merge a LoRA checkpoint

```bash
python3 vla-scripts/merge_lora_model.py \
  --vla-path openvla/openvla-7b \
  --adapter-path /path/to/adapter/step_10000 \
  --dataset-statistics /path/to/run/dataset_statistics.json \
  --output-dir /path/to/merged-tcot-model
```

## Released trajectory annotations

- `full_trajectory_v3.1_libero_spatial.json`
- `full_trajectory_v3.1_libero_object.json`
- `full_trajectory_v3.1_libero_goal.json`
- `full_trajectory_v3.1_liber_o10.json`

## Security

Never place Hugging Face or W&B tokens in source files or launch scripts. Use `huggingface-cli login`, `wandb login`, environment variables, or a local `.env` file. `.env` and common credential files are ignored by Git.

If a credential was committed previously, revoke it before removing it from the repository; deleting it from the current branch does not invalidate the credential or erase Git history.

## License

Code in this repository is released under the MIT License. Model weights may inherit additional restrictions from their base models.
