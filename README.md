# BLIP Dual Regressor (AIGC IQA)

Official code for dual-head (Quality + Alignment) regression on an ImageReward / BLIP backbone.

**Not included in this release:** dataset images and ImageReward pretrained weights.  
**Included:** label splits under `Database/` for AGIQA-3K, AIGCIQA2023, PKU-I2I, and EvalMi-50K.

## Layout

```text
.
├── blip_dual_regressor.py          # model
├── ImageDataset.py / utils.py      # data loading
├── train_blip_dual_regressor*.py   # 3k / 2023 / pku / 50k trainers
├── cross_dataset_blip.py           # cross-dataset protocol
├── Database/                       # 10-split labels (+ full/ for cross)
├── ImageReward/                    # local ImageReward dependency
├── models/bert-base-uncased/       # BLIP tokenizer files (no pytorch_model.bin)
├── scripts/                        # launchers with relative paths
├── results/                        # reference train_test.log (10-split means)
└── data/                           # put / symlink images here (see data/README.md)
```

## Environment

Python 3.8+ recommended. Example:

```bash
conda create -n aigc_iqa python=3.8 -y
conda activate aigc_iqa

# Install a CUDA build of torch that matches your machine, then:
pip install -r requirements.txt
```

`requirements.txt` installs the local `./ImageReward` package in editable mode.

### ImageReward pretrained weights (required at runtime)

`BLIPDualRegressor` calls `ImageReward.load("ImageReward-v1.0")`, which downloads to `~/.cache/ImageReward/` when missing:

- `ImageReward.pt`
- `med_config.json`

From Hugging Face: [THUDM/ImageReward](https://huggingface.co/THUDM/ImageReward).

### BLIP tokenizer

`ImageReward/.../BLIP/blip.py` resolves the tokenizer in this order:

1. env `BLIP_BERT_TOKENIZER`
2. `./models/bert-base-uncased` (shipped tokenizer files)
3. HuggingFace id `bert-base-uncased`

Only tokenizer files are shipped (no `pytorch_model.bin`); that is enough for `BertTokenizer`.

## Data

| Dataset | Labels in package | Default image root |
|---------|-------------------|--------------------|
| AGIQA-3K | `Database/AGIQA-3k/{1..10}` | `data/AGIQA-3k/Image` |
| AIGCIQA2023 | `Database/AIGCIQA2023/{1..10}` | `data/AIGCIQA2023/Image` |
| PKU-I2I | `Database/pkuI2I/{1..10}` | `data/PKU-AIGIQA-4K/I2I/Generated_image/All` |
| EvalMi-50K | `Database/50K/{1..10}` | `data/EvalMi-50K` |
| Cross full | `Database/full/*.csv` + `Database/full/EvalMi50K_full.jsonl` | same image roots via `cross_dataset_blip.py` |

All in-dataset folds are indexed **`1..10`**.

## Train

```bash
bash scripts/run_three_datasets_10splits.sh
```

Hyper-parameters match the reference runs (AGIQA-3K uses `--early_stop 20`; AIGCIQA2023 / PKU use `--early_stop 10`).

Single-dataset example:

```bash
python -u train_blip_dual_regressor.py \
  --database_root ./Database/AGIQA-3k \
  --image_root ./data/AGIQA-3k/Image \
  --output_dir ./outputs_blip_dual_10splits_3k \
  --device cuda:0 \
  --epochs 100 --batch_size 8 \
  --train_patch 8 --val_patch 15 \
  --backbone_lr 1e-5 --new_lr 2e-5 \
  --freeze_mode partial --fix_rate 0.5 \
  --num_sessions 10 --session_start 1 --session_end 10 \
  --early_stop 20
```

### EvalMi-50K

```text
Database/full/EvalMi50K_full.jsonl   # full labels for cross-dataset
Database/50K/
├── all.jsonl -> ../full/EvalMi50K_full.jsonl
├── split_meta.json
└── {1..10}/train.jsonl,val.jsonl
```

```bash
python -u train_blip_dual_regressor_50k.py \
  --database_root ./Database/50K \
  --image_root ./data/EvalMi-50K \
  --output_dir ./outputs_blip_dual_10splits_50k \
  --device cuda:0 \
  --epochs 30 --batch_size 8 \
  --train_patch 8 --val_patch 15 \
  --backbone_lr 1e-5 --new_lr 2e-5 \
  --freeze_mode partial --fix_rate 0.5 \
  --num_sessions 10 --session_start 1 --session_end 10
```

Reference log: `results/50k/train_test.log`.

## Cross-dataset

```bash
bash scripts/run_cross_dataset.sh
# or only one source:
TRAIN_DATASET=3k bash scripts/run_cross_dataset.sh
```

`--train_dataset eval` uses `Database/full/EvalMi50K_full.jsonl`.

## Reference results

End-of-log 10-split averages under `results/*/train_test.log`:

| Dataset | Quality SRCC / PLCC | Alignment SRCC / PLCC |
|---------|---------------------|------------------------|
| AGIQA-3K | 0.8913 / 0.9294 | 0.8627 / 0.9187 |
| AIGCIQA2023 | 0.8673 / 0.8855 | 0.8188 / 0.8129 |
| PKU-I2I | 0.7415 / 0.7516 | 0.8149 / 0.8488 |
| EvalMi-50K | 0.9028 / 0.9240 | 0.8911 / 0.9041 |
