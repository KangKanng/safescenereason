#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"
source .venv/bin/activate

VARIANT="${1:?Usage: $0 <cot|no_cot> [additional swift arguments...]}"
shift
if [[ "${VARIANT}" != "cot" && "${VARIANT}" != "no_cot" ]]; then
  echo "Variant must be cot or no_cot: ${VARIANT}" >&2
  exit 2
fi

MODEL_PATH="${MODEL_PATH:-/path/to/pretrained_model}"
DATA_ROOT="${DATA_ROOT:-/path/to/cdc_safety_sft_v1}"
DATA_DIR="${DATA_ROOT}/${VARIANT}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/qwen3_5-9b-cdc-safety-${VARIANT}-lora}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
REPORT_TO="${REPORT_TO:-none}"
WANDB_PROJECT="${WANDB_PROJECT:-cdc-safety-sft}"
WANDB_NAME="${WANDB_NAME:-qwen3_5-9b-cdc-safety-${VARIANT}}"

export CUDA_VISIBLE_DEVICES NPROC_PER_NODE WANDB_PROJECT WANDB_NAME

for path in "${MODEL_PATH}/config.json" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/validation.jsonl"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required path does not exist: ${path}" >&2
    exit 1
  fi
done

GPU_COUNT="$(python -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${GPU_COUNT}" -ne "${NPROC_PER_NODE}" ]]; then
  echo "Expected ${NPROC_PER_NODE} visible GPUs, but PyTorch sees ${GPU_COUNT}." >&2
  exit 1
fi

exec swift sft \
  --model "${MODEL_PATH}" \
  --model_type qwen3_5 \
  --template qwen3_5 \
  --dataset "${DATA_DIR}/train.jsonl" \
  --val_dataset "${DATA_DIR}/validation.jsonl" \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --warmup_ratio 0.03 \
  --max_length 4096 \
  --gradient_checkpointing true \
  --dataset_num_proc 8 \
  --dataloader_num_workers 4 \
  --eval_strategy steps \
  --eval_steps 250 \
  --save_strategy steps \
  --save_steps 250 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --report_to "${REPORT_TO}" \
  --run_name "${WANDB_NAME}" \
  --output_dir "${OUTPUT_DIR}" \
  "$@"
