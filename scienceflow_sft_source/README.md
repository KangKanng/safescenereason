# scienceflow-sft

Lightweight ScienceFlow pipeline for generating visually grounded SFT QA data from scientific figures.

The pipeline runs one admission gate followed by five generation stages:

1. `assess_figure` verifies that the image is a substantive article/report figure and filters logos, icons, decorations, page artifacts, blank crops, and other non-content assets.
2. `extract_evidence` extracts visual units and figure-level control signals.
3. `induce_rrels` induces relational reasoning links from the extracted evidence.
4. `compose_path` builds a reasoning path and a boundary-aware `question_spec`.
5. `generate_sft_qa` generates a question, a long `reasoning_process`, and a separately verifiable final answer under the `question_spec`. It prefers four-option multiple choice and falls back to an answer of at most eight words when MCQ distractors would be ambiguous.
6. `judge_quality` scores the reasoning and final answer and applies the final export gate.

Only attempts that pass both quality scoring and boundary checking are marked exportable.
Images rejected by the admission gate stop before evidence extraction and retain an
auditable classification under `00_assess_figure/` and `00_meta/admission_rejection.json`.

Exported records retain `reasoning_process`, `answer_type`, `options`, and
`correct_option` as structured fields. The assistant message contains only the short
final answer, making exact-match accuracy checks straightforward.

## Repository Layout

```text
configs/                 Runtime configuration template
domain/                  Shared data models
operators/               Pipeline operators
prompts/                 Prompt builders for each stage
runner/                  End-to-end orchestration
tests/                   Contract and guardrail tests
run_scienceflow_sft.py   CLI entrypoint
```


## Configuration

The default config is `configs/latest.yaml`.

Required environment variables:

```bash
export LLM_API_KEY="..."
```

Optional environment variables:

```bash
export LLM_BASE_URL="https://api.example.com/v1"
export LLM_MODEL="qwen3.5-plus"
export JUDGE_API_KEY="..."
export JUDGE_BASE_URL="https://api.example.com/v1"
export JUDGE_MODEL="qwen3.5-plus"
```

If `JUDGE_API_KEY` is not set, the runner can fall back to the main LLM key without persisting resolved secrets in run metadata.

## Usage

Run one sample:

```bash
python3 run_scienceflow_sft.py run sample_000
```

Resume an existing run:

```bash
python3 run_scienceflow_sft.py resume sample_000_YYYYMMDD_HHMMSS sample_000
```

Run a batch:

```bash
python3 run_scienceflow_sft.py batch sample_000 sample_001 sample_002 -w 4
```

For large datasets, read IDs from a file instead of shell command substitution:

```bash
python3 run_scienceflow_sft.py batch --sample-id-file ../data/my_dataset/sample_ids.txt -w 8
```

### PDF/document multi-figure QA

Generate one genuine multi-figure QA from one document. Candidate images are first
passed through the article-figure gate, then 2-4 necessary images are selected and
jointly judged with an image-removal test.
If exactly one figure survives admission, the document automatically falls back to
the normal single-image generation and quality-gating path. Documents with no
admitted figures produce no QA.
New multi-figure generations use four-option multiple choice. The correct choice
must require evidence from at least two selected images; the judge rejects items
whose distractors can all be eliminated from a single image.
All document images are assessed individually; rejected logos and page artifacts
are never sent to figure-set selection. At most eight admitted images are attached
to one selection request by default.

```bash
python3 run_scienceflow_sft.py document 22KY097 \
  --config configs/latest.yaml
```

Run multiple documents:

```bash
python3 run_scienceflow_sft.py document-batch 22KY097 19MA058 -w 2 \
  --config configs/latest.yaml
```

Run every document found in the configured manifest (no intermediate ID file needed):

```bash
python3 run_scienceflow_sft.py document-batch --all-documents -w 4 \
  --config configs/latest.yaml
```

By default document-level outputs are written next to the single-image run root
with a `_multifigure` suffix, for example
`runs/cdc_face_image_caption_kimi_relay_v2_test_multifigure/`.

Export accepted multi-figure samples:

```bash
python3 tools/export_multifigure_sft.py \
  --runs-dir runs/cdc_face_image_caption_kimi_relay_v2_test_multifigure \
  --output-json runs/cdc_face_multifigure_sft.json
```

### SH17 images + YOLO annotations

Convert the official SH17 train/validation lists into pipeline samples. Images are
referenced in place; they are not copied. Each sample includes the original image,
YOLO normalized boxes, derived pixel boxes, class names, counts, and source metadata.

```bash
python3 tools/build_sh17_yolo_samples.py
```

Smoke-test one generated sample:

```bash
SAMPLE_ID=$(head -n 1 ../data/sh17_yolo/sample_ids.txt)
python3 run_scienceflow_sft.py run "$SAMPLE_ID" \
  --config configs/latest.yaml
```

Run the training split with four workers:

```bash
python3 run_scienceflow_sft.py batch \
  $(cat ../data/sh17_yolo/train_sample_ids.txt) \
  --config configs/latest.yaml -w 4
```

Use `--split train`, `--split val`, or `--limit N` on the conversion command when
building a subset. The default output is `../data/sh17_yolo`, and pipeline runs are
written under `runs/sh17_yolo_kimi_relay`.

### CDC safety-domain corpus

Convert the PDF-level domain selection and MinerU outputs into a shared ScienceFlow
sample store. Static deduplication, size/aspect filtering, caption/context recovery,
and a per-document candidate cap happen locally; the normal visual admission gate
still runs before QA generation.

```bash
python3 tools/build_cdc_safety_domain_samples.py \
  --selection-jsonl /path/to/workspace/parser/pdf-get/cdc_safety_domain_selection.jsonl \
  --mineru-root /path/to/workspace/parser/mineru \
  --output-dir ../data/cdc_safety_domains \
  --max-images-per-doc 32
```

Build or test one domain only with `--domain construction`; add `--max-docs 10`
for a smoke subset.

Run single-image generation for one domain:

```bash
python3 run_scienceflow_sft.py batch \
  --sample-id-file ../data/cdc_safety_domains/sample_ids_by_domain/construction.txt \
  --config configs/latest.yaml -w 8
```

Run all single-image candidates by changing the ID file to
`../data/cdc_safety_domains/sample_ids.txt`. Run document-level multi-image
generation for one domain or the complete manifest:

```bash
python3 run_scienceflow_sft.py document-batch \
  $(cat ../data/cdc_safety_domains/doc_ids_by_domain/construction.txt) \
  --config configs/latest.yaml -w 4

python3 run_scienceflow_sft.py document-batch --all-documents \
  --config configs/latest.yaml -w 4
```

For the standalone accident-report CSV, use the same builder in CSV mode and the
isolated accident-report configuration:

```bash
python3 tools/build_cdc_safety_domain_samples.py \
  --accident-reports-csv /path/to/workspace/parser/pdf-get/cdc_accident_reports.csv \
  --output-dir ../data/cdc_accident_reports --max-images-per-doc 32

python3 run_scienceflow_sft.py batch \
  --sample-id-file ../data/cdc_accident_reports/sample_ids.txt \
  --config configs/latest.yaml -w 8

python3 run_scienceflow_sft.py document-batch --all-documents \
  --config configs/latest.yaml -w 4
```

## Tests

```bash
python3 -m unittest discover -s tests
```

## Secret Hygiene

Before sharing any run artifacts outside the local workspace, redact stored metadata:

```bash
python3 tools/redact_run_secrets.py runs
```
