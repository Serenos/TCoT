# Model release map

The paper reports three model labels, but they do not correspond to two interchangeable checkpoint files.

## Discrete-action OpenVLA models

`TCoT` in Table 1 uses four suite-specific LoRA adapters, one for each LIBERO suite. `TCoT-Multi` uses one adapter trained across all four suites. The exact checkpoint steps, paper metrics, and SHA-256 hashes are recorded in [`release/model_manifest.json`](../release/model_manifest.json).

Each published adapter directory must contain:

```text
adapter_config.json
adapter_model.safetensors
README.md
dataset_statistics.json
```

The model card must also identify the base model as `openvla/openvla-7b`, record its immutable Hugging Face revision, and include the evaluation command and random seeds. A LoRA adapter alone is insufficient because action un-normalization requires `dataset_statistics.json`.

The verified adapters are published in [TCoT-Single](https://huggingface.co/Sereno/TCoT-Single) and [TCoT-Multi](https://huggingface.co/Sereno/TCoT-Multi). The single-task repository uses the `libero_spatial`, `libero_object`, `libero_goal`, and `libero_long` subfolders recorded in the manifest.

## Continuous-action model

`TCoT-OFT` in Table 2 is not included in this release: its OpenVLA-OFT implementation and checkpoint are not present in the training, inference, or public repositories audited for this cleanup. It should not be described as downloadable from this repository.

## Loading a released adapter

After replacing the pending manifest entry with a real model ID:

```bash
python3 experiments/robot/libero/run_libero_eval_tcot_globallocal.py \
  --pretrained_checkpoint openvla/openvla-7b \
  --adapter_path /path/to/downloaded-adapter \
  --dataset_statistics_path /path/to/downloaded-adapter/dataset_statistics.json \
  --task_suite_name libero_spatial \
  --num_trials_per_task 50
```

Verify `adapter_model.safetensors` against the manifest before evaluating it.
