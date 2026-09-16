# SafeSceneReason

This repository contains source code and text data for safety reasoning
benchmarks and supervised fine-tuning (SFT).

## Contents

- `scienceflow_sft_source/`: core ScienceFlow SFT construction source code.
- `industrial_safety_benchmark_source/`: core industrial-safety benchmark code.
- `training_script/`: SFT training launcher.
- `evaluation_data_1k/`: full `bench.json`, a 200-record inspection subset,
  and the subset's compressed images.
- `training_text_data/`: COT and no-COT training/validation JSONL files.

The source-code packages contain only their latest configuration and
exclude utility scripts. Dataset and script paths are portable placeholders or
relative references.

The full benchmark text contains 1,000 records. To keep the package compact,
`bench_sample_200.json` selects every fifth record and only its 514 referenced
images are included. These images are resized to a maximum side length of 448
pixels and encoded as optimized progressive JPEGs at quality 45. Training
images and base64-encoded images are not included.
