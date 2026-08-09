# AAAI Supplementary Submission Package

This directory collects the anonymized code and text data prepared for
supplementary review.

## Contents

- `scienceflow_sft_source/`: core ScienceFlow SFT construction source code.
- `industrial_safety_benchmark_source/`: core industrial-safety benchmark code.
- `training_script/`: anonymized SFT training launcher.
- `evaluation_data_1k/`: full `bench.json`, a 200-record inspection subset,
  and the subset's compressed images.
- `training_text_data/`: COT and no-COT training/validation JSONL files.
- `MANIFEST.sha256`: SHA-256 checksums for every included file.

The source-code packages contain only their latest anonymized configuration and
exclude utility scripts. Dataset and script paths are portable placeholders or
relative references.

The full benchmark text contains 1,000 records. To keep the package compact,
`bench_sample_200.json` selects every fifth record and only its 514 referenced
images are included. These images are resized to a maximum side length of 448
pixels and encoded as optimized progressive JPEGs at quality 45. Training
images and base64-encoded images are not included.
