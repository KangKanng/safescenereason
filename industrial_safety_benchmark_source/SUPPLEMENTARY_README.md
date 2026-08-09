# AAAI Supplementary Source Code

This archive contains the anonymized core implementation of the industrial
safety reasoning VQA benchmark pipeline.

## Contents

- `src/industrial_safety_benchmark/`: benchmark construction and verification.
- `configs/latest.json`: latest anonymized submission configuration.
- `tests/`: core pipeline tests.
- `docs/`: data-synthesis method descriptions.
- `pyproject.toml`: environment specification.

## Setup and verification

```bash
uv sync
uv run python -m unittest discover -s tests -v
```

Set the dataset root in `configs/latest.json`. Optional model-backed stages read
credentials from `VLM_API_KEY` or `LLM_API_KEY` environment variables.

Dataset files, examples, utility scripts, caches, run outputs, local environment
files, and version-control metadata are intentionally excluded. Machine-specific
paths have been replaced with portable placeholders.
