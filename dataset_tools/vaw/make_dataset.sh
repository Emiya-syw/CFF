#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

: "${VAW_SOURCE_DIR:?Set VAW_SOURCE_DIR to the directory containing filtered VAW JSON/JSONL files}"

PYTHON=${PYTHON:-python3}
VAW_OUTPUT_DIR=${VAW_OUTPUT_DIR:-$REPO_ROOT/data/vaw}
SPACY_MODEL=${SPACY_MODEL:-en_core_web_sm}
SEED=${SEED:-41}

test_data=$VAW_SOURCE_DIR/test_filter.jsonl
attribute_types=$VAW_SOURCE_DIR/attribute_types.json
train_part1=$VAW_SOURCE_DIR/train_part1_filter.jsonl
train_part2=$VAW_SOURCE_DIR/train_part2_filter.jsonl

for input in "$test_data" "$attribute_types" "$train_part1" "$train_part2"; do
  if [[ ! -f "$input" ]]; then
    echo "Missing required input: $input" >&2
    exit 2
  fi
done

pairs=(
    "standing|man"
    "wooden|fence"
    "blue|shirt"
    "red|bus"
    "brown|dog"
    "brown|wall"
    "gray|pants"
    "red|building"
    "wooden|post"
    "blue|umbrella"
    "yellow|line"
    "white|dog"
    "blue|sign"
    "gray|car"
    "gray|floor"
    "gray|ground"
    "blue|chair"
    "white|door"
    "black|cat"
    "white|horse"
    "black|pole"
    "gray|cat"
    "white|surfboard"
    "yellow|train"
    "brown|grass"
    "red|shirt"
    "blue|jacket"
    "talking|man"
    "black|hair"
    "blue|wall"
    "blue|pants"
)

failed=()

for pair in "${pairs[@]}"; do
  IFS='|' read -r att obj <<< "$pair"

  echo "======================================"
  echo "Processing: att=${att}, obj=${obj}"
  echo "======================================"

  if ! "$PYTHON" "$SCRIPT_DIR/S21_get_test_data.py" \
    --forget-att "$att" \
    --forget-obj "$obj" \
    --test-data "$test_data" \
    --attribute-types "$attribute_types" \
    --output-root "$VAW_OUTPUT_DIR" \
    --spacy-model "$SPACY_MODEL" \
    --seed "$SEED"; then
    echo "[FAILED] S21: ${att} ${obj}"
    failed+=("S21:${att} ${obj}")
    continue
  fi

  if ! "$PYTHON" "$SCRIPT_DIR/S22_get_tri_pair_train_data.py" \
    --forget-att "$att" \
    --forget-obj "$obj" \
    --train-data "$train_part1" "$train_part2" \
    --output-root "$VAW_OUTPUT_DIR" \
    --spacy-model "$SPACY_MODEL" \
    --seed "$((SEED + 1))"; then
    echo "[FAILED] S22: ${att} ${obj}"
    failed+=("S22:${att} ${obj}")
    continue
  fi
done

echo "======================================"
echo "Finished."
echo "Failed cases:"
printf '%s\n' "${failed[@]}"

if ((${#failed[@]} > 0)); then
  exit 1
fi
