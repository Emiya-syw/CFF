#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_DATA:?Set TRAIN_DATA to the training JSONL path}"
: "${TRAIN_IMAGE_ROOT:?Set TRAIN_IMAGE_ROOT to the image directory}"

METHOD=${METHOD:-aitf}
MODEL=${MODEL:-ViT-L-14}
PRETRAINED=${PRETRAINED:-openai}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs}
RUN_NAME=${RUN_NAME:-${METHOD}_run}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}

case "$METHOD" in
  erase|aitf) ;;
  *) echo "Unsupported METHOD: $METHOD" >&2; exit 2 ;;
esac

args=(
  --dataset-type vaw
  --train-data "$TRAIN_DATA"
  --train-image-root "$TRAIN_IMAGE_ROOT"
  --model "$MODEL"
  --pretrained "$PRETRAINED"
  --"$METHOD"
  --seed 42
  --epochs "${EPOCHS:-6}"
  --batch-size "${BATCH_SIZE:-32}"
  --workers "${WORKERS:-4}"
  --lr "${LR:-1e-5}"
  --lbase "${LBASE:-1.0}"
  --lpos "${LPOS:-1.0}"
  --k "${TOPK:-3}"
  --logs "$OUTPUT_DIR"
  --name "$RUN_NAME"
)

args+=(--distill-model "$MODEL" --distill-pretrained "$PRETRAINED")

torchrun --standalone --nproc-per-node "$NPROC_PER_NODE" -m open_clip_train.main "${args[@]}"
