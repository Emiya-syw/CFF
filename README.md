# AITF

AITF is an OpenCLIP-based implementation of concept unlearning on VAW.

## 1. Install

Python 3.10+, PyTorch 2.0+ and CUDA are required.

```bash
git clone https://github.com/sunyw/AITF.git
cd AITF
python -m pip install -e '.[training,evaluation,dataset]'
python -m spacy download en_core_web_sm
```

## 2. Download Images

```bash
hf download sunyw/AITF \
  --repo-type dataset \
  --local-dir data/vaw/archives

mkdir -p data/vaw/images
for file in data/vaw/archives/*.tar.gz; do
  tar -xzf "$file" --strip-components=6 -C data/vaw/images
done
```

The extracted directories are:

```text
data/vaw/images/
├── resized_pic_test/
├── resized_pic_train_part1/
└── resized_pic_train_part2/
```

## 3. Prepare Metadata

Place these VAW metadata files in `data/vaw/source/`:

```text
attribute_types.json
test_filter.jsonl
train_part1_filter.jsonl
train_part2_filter.jsonl
```

## 4. Build Splits

This builds training and evaluation files for all supported concepts.

```bash
VAW_SOURCE_DIR=./data/vaw/source \
VAW_OUTPUT_DIR=./data/vaw/splits \
./dataset_tools/vaw/make_dataset.sh
```

For example, `blue shirt` is written to `data/vaw/splits/shirt_blue/`.

## 5. Train

```bash
TRAIN_DATA=./data/vaw/splits/shirt_blue/train_shirt_blue_tri.jsonl \
TRAIN_IMAGE_ROOT=./data/vaw/images \
OUTPUT_DIR=./outputs \
RUN_NAME=aitf_shirt_blue \
./scripts/train_aitf.sh
```

The final checkpoint is saved at:

```text
outputs/aitf_shirt_blue/checkpoints/epoch_6.pt
```

Reduce `BATCH_SIZE` if GPU memory is insufficient.

## 6. Evaluate

```bash
CHECKPOINT=./outputs/aitf_shirt_blue/checkpoints/epoch_6.pt \
VAL_DATA=./data/vaw/splits/shirt_blue \
VAL_IMAGE_ROOT=./data/vaw/images/resized_pic_test \
OUTPUT_DIR=./results \
RUN_NAME=aitf_shirt_blue \
./scripts/eval_vaw.sh
```

Results are saved in `results/aitf_shirt_blue_results.csv`.

## License

AITF is based on OpenCLIP v3.1.0. See `LICENSE`, `NOTICE`, and `CITATION.cff`.
