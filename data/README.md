# Image data layout (not packaged)

Place dataset images here (or symlink). Training scripts default to these relative paths:

```text
data/
├── AGIQA-3k/Image/                  # AGIQA-3K images
├── AIGCIQA2023/Image/               # AIGCIQA2023 images (subfolders per category)
├── PKU-AIGIQA-4K/I2I/Generated_image/All/   # PKU-I2I images
└── EvalMi-50K/                      # EvalMi-50K images (labels are under Database/50K/)
```

You can also override paths via CLI `--image_root` or the env vars in `scripts/run_three_datasets_10splits.sh`.
