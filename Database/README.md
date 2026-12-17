# Label splits
Images are **not** included. Place or symlink them under `../data/` (see `../data/README.md`).

| Dataset | Path | Fold ids | Files per fold |
|---------|------|----------|----------------|
| AGIQA-3K | `AGIQA-3k/` | `1..10` | `train.csv`, `val.csv` |
| AIGCIQA2023 | `AIGCIQA2023/` | `1..10` | `train.csv`, `val.csv` |
| PKU-I2I | `pkuI2I/` | `1..10` | `train.csv`, `val.csv` |
| EvalMi-50K | `50K/` | `1..10` | `train.jsonl`, `val.jsonl` (labels need separate download due to large size) |
| Cross full | `full/` | — | `*_full.csv` + `EvalMi50K_full.jsonl` |

EvalMi-50K:

- `full/EvalMi50K_full.jsonl`: full labels for cross-dataset training, needs separate download as the dataset is large
- `50K/all.jsonl`: symlink to `../full/EvalMi50K_full.jsonl`
- `50K/split_meta.json`: split metadata for the packaged 10 folds