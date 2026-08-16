CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC_PER_NODE:-1}" vla-scripts/finetune.py \
  --vla_path "${VLA_PATH:-openvla/openvla-7b}" \
  --data_root_dir "${DATA_ROOT_DIR:-./datasets/libero_new}" \
  --dataset_name "${DATASET_NAME:-libero}" \
  --run_root_dir ./runs \
  --adapter_tmp_dir ./adapter-tmp \
  --lora_rank 32 \
  --batch_size 1  \
  --grad_accumulation_steps 16 \
  --learning_rate 5e-4 \
  --image_aug True \
  --wandb_project openvla-libero \
  --wandb_entity "${WANDB_ENTITY:-}" \
  --use_wandb "${USE_WANDB:-False}" \
  --max_steps 30000 \
  --save_steps 5000 \
  --run_id_note openvla-baseline \
  --cofintune_pro 0.3 \
  --method openvla \
  # --use_quantization True
