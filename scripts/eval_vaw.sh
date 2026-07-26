#!/usr/bin/env bash
set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT to a model checkpoint}"
: "${VAL_DATA:?Set VAL_DATA to a VAW evaluation file or directory}"
: "${VAL_IMAGE_ROOT:?Set VAL_IMAGE_ROOT to the validation image directory}"

python -m open_clip_eval.vaw_retrieval \
  --model "${MODEL:-ViT-L-14}" \
  --pretrained "$CHECKPOINT" \
  --val-data "$VAL_DATA" \
  --val-image-root "$VAL_IMAGE_ROOT" \
  --output-dir "${OUTPUT_DIR:-./results}" \
  --name "${RUN_NAME:-aitf_eval}"
