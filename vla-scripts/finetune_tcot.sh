CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC_PER_NODE:-1}" vla-scripts/finetune.py \
  --vla_path "${VLA_PATH:-openvla/openvla-7b}" \
  --data_root_dir "${DATA_ROOT_DIR:-./datasets/libero_new}" \
  --trajectory_data_dir "${TRAJECTORY_DATA_DIR:-./scripts/generate_trajectory/trajectory_data}" \
  --dataset_name "${DATASET_NAME:-libero_spatial}" \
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
  --run_id_note "${RUN_ID_NOTE:-tcot-libero-spatial}" \
  --cofintune_pro 0.3 \
  --method tcot \
  # --use_quantization True


#--dataset_name
#[libero_spatial, libero_object, libero_goal, liber_o10, libero, libero_spatial_retry] \

#--cofintune_pro 0.3 0.5

#--method tcot
