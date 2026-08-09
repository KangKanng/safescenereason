# AAAI Supplementary Source Code

This archive contains the source code required to inspect and reproduce the
ScienceFlow SFT data-construction pipeline described in the accompanying
submission.

## Contents

- `run_scienceflow_sft.py`: command-line entry point.
- `configs/latest.yaml`: the latest anonymized submission configuration.
- `dataflow/`: configuration, model-routing, sample-loading, and prompt utilities.
- `domain/`: typed pipeline data models.
- `operators/`: pipeline stages and validation logic.
- `prompts/`: prompts used by each stage.
- `runner/`: single-figure and multi-figure orchestration.
- `tests/`: core pipeline contract and regression tests.
- `docs/`: data-construction method descriptions.

## Setup and verification

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
```

Set API credentials through environment variables; do not write credentials
into configuration files:

```bash
export LLM_API_KEY="..."
export LLM_BASE_URL="https://api.example.com/v1"
export LLM_MODEL="your-model"
```

Dataset files, generated samples, run logs, model outputs, utility scripts,
caches, local environment files, and version-control metadata are intentionally excluded.
Configuration endpoints and machine-specific paths have been replaced with
portable placeholders.
