# Release checklist

The JSON files in this directory are the source of truth for public artifacts. A resource is not released while its `hf_repo` is `null`.

## Models

For every entry in `model_manifest.json`:

1. Locate `legacy_run_id/step_<checkpoint_step>` in the private experiment archive.
2. Copy `adapter_config.json`, `adapter_model.safetensors`, and the run's `dataset_statistics.json` into one staging directory.
3. Rewrite `base_model_name_or_path` in `adapter_config.json` to `openvla/openvla-7b`; do not publish a local path.
4. Include a model card containing the base-model revision, dataset manifest revision, evaluation command, LIBERO/robosuite versions, and seeds.
5. Verify the adapter SHA-256 value against `model_manifest.json` before upload and after download.
6. Upload the artifact, set `hf_repo`, change `status` to `released`, and replace README examples only after the link works without local credentials.

The four suite-specific entries may be subdirectories in one `TCoT-Single` repository. The multi-task entry should be published as `TCoT-Multi`.

## Data

Publish the five TFDS directories listed in `data_manifest.json`, including `dataset_info.json`, `features.json`, and every shard. Preserve the dataset/version layout and record per-file SHA-256 hashes in the dataset card.

The standard suites can also be rebuilt from official LIBERO HDF5 data using `docs/data.md`. The failure dataset cannot be reconstructed bit-for-bit without the exact baseline adapter and software environment, so publishing `libero_10_fail200try_end60` is required for paper-level reproducibility.
