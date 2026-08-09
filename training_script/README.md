# SFT Training Script

This package contains the anonymized training launcher used for the CDC safety
SFT experiments.

Provide the model and dataset locations through environment variables:

```bash
export MODEL_PATH="/path/to/pretrained_model"
export DATA_ROOT="/path/to/cdc_safety_sft_v1"
```

The expected dataset layout is:

```text
DATA_ROOT/
├── cot/
│   ├── train.jsonl
│   └── validation.jsonl
└── no_cot/
    ├── train.jsonl
    └── validation.jsonl
```

Run either experiment variant:

```bash
bash train_cdc_safety_sft.sh cot
bash train_cdc_safety_sft.sh no_cot
```

The script expects an activated environment at `.venv/` containing PyTorch and
MS-SWIFT. Hardware and logging settings can be overridden with
`CUDA_VISIBLE_DEVICES`, `NPROC_PER_NODE`, `REPORT_TO`, `WANDB_PROJECT`, and
`WANDB_NAME`.
