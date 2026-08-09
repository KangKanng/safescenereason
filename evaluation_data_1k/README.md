# Anonymized Evaluation Dataset

This directory contains `bench.json` with all 1,000 evaluation records and
`bench_sample_200.json`, a deterministic inspection subset selecting every
fifth record.

The JSON records retain questions, answer options, answers, reasoning,
provenance labels, quality scores, and selection metadata. Machine-specific
absolute paths have been replaced as follows:

- Source images use `images/<filename>`.
- Evaluation provenance files use `evaluation_artifacts/<filename>`.

The `images/` directory contains the 514 unique images referenced by the
200-record subset. Images for the other 800 records are not included. Each
included image is encoded as an optimized progressive JPEG at quality 45 with a
maximum side length of 448 pixels. Evaluation artifact files are not included.
