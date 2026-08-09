# Industrial Safety Reasoning VQA Benchmark

This repository builds auditable industrial-safety VQA benchmarks from site
images and YOLO ground truth. Answers are computed by executable programs over
a safety scene graph. VLMs may add semantics and LLMs may paraphrase questions,
but neither is trusted to set the benchmark answer.

## Pipeline

```text
Image + YOLO GT
  -> parsed detections
  -> deterministic object graph (bbox + spatial + person association)
  -> optional VLM augmentation (attribute + action + relation)
  -> safety graph (state + rule + hazard)
  -> programmatic QA
  -> optional LLM paraphrasing
  -> symbolic and grounding verification
  -> benchmark.jsonl
```

The current SH17 rules only assert missing PPE when the corresponding body part
is visible and confidently associated with a person. Missing detections without
visible body-part evidence remain `unknown`, not violations.

## Setup

The core pipeline only adds Pillow for API image resizing; orchestration and
data processing otherwise use the Python standard library.

```bash
cd /path/to/industrial_safety_benchmark
uv sync
```

The CLI automatically reads `.env` from the project root. API-backed stages use:

```dotenv
VLM_API_KEY=...
VLM_BASE_URL=https://api.example.com/v1
VLM_MODEL=...
LLM_API_KEY=...
LLM_BASE_URL=https://api.example.com/v1
LLM_MODEL=...
```

## Run

Smoke test on 10 SH17 validation images:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --limit 10 \
  --output runs/sh17_val_smoke
```

Full validation benchmark:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --output runs/sh17_val
```

VLM semantic augmentation, VLM QA synthesis, and LLM paraphrasing:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --vlm \
  --llm-paraphrase \
  --workers 4 \
  --cache-dir cache/vlm \
  --llm-cache-dir cache/llm \
  --output runs/sh17_val_api
```

Both API stages cache responses. Re-running the command resumes from cache and
only requests missing items. By default the LLM rewrites at most four
programmatic questions per image; VLM-synthesized questions are already natural
language. The manifest reports exact paraphrase coverage.

Full training-derived set:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split train \
  --output runs/sh17_train
```

### SFCHD

SFCHD is read directly from its COCO train/validation annotations. Its safety
rules cover both visible-head helmet use and worker safety-clothing use.

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --limit 10 \
  --output runs/sfchd_val_smoke
```

Remove `--limit 10` for a full run, or select `--split train`. Add `--vlm`,
`--llm-paraphrase`, worker count, and separate cache directories in the same
way as SH17.

### DsLMF

DsLMF is a collection of six independent COCO datasets rather than six aligned
annotation layers. The adapter therefore namespaces and concatenates their
frames; equal numeric COCO filenames across topics are not merged. This avoids
mixing unrelated images from the miner, helmet, behavior, towline, large-coal,
and hydraulic-support datasets.

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --limit 10 \
  --output runs/dslmf_val_smoke
```

The deterministic DsLMF categories include perception, counting, spatial,
direct-hazard compliance, hazard composition, causal reasoning, and corrective
counterfactuals. Direct rules cover explicitly annotated worker falls, unsafe
climb-over actions, oversized coal, and abnormal hydraulic-support guard-plate
states. Run with `--vlm` to add conservative attribute, action, and relation
questions. No missing-helmet compliance rule is asserted across the separate
miner and helmet subsets, because their boxes are not annotations of the same
frames.

Run tests:

```bash
uv run python -m unittest discover -s tests -v
```

## Artifacts

Every run preserves stage boundaries:

| File | Content |
|---|---|
| `01_parsed.jsonl` | YOLO GT converted to absolute `xyxy` boxes |
| `02_object_graphs.jsonl` | deterministic geometry and associations |
| `03_augmented_graphs.jsonl` | graph after optional VLM overlay |
| `04_safety_graphs.jsonl` | PPE checks and supported hazards |
| `05_qa_candidates.jsonl` | executable QA before language rewriting |
| `06_paraphrased.jsonl` | final wording before verification |
| `07_verification.jsonl` | per-sample hard-gate results |
| `benchmark.jsonl` | accepted benchmark samples |
| `manifest.json` | counts, configuration, and provenance |

Each benchmark item contains its image, category, difficulty, question, answer,
executable `program`, `reasoning_steps`, `evidence_ids`, and verification report.

## Optional semantic augmentation

Provide JSONL keyed by `image_id` using the structure in
`examples/vlm_augmentation.jsonl`:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --augmentation path/to/vlm_augmentation.jsonl \
  --output runs/sh17_val_augmented
```

Object patches may add `attributes` and `actions`. Relations must identify
existing object IDs and should include model confidence and provenance. The
pipeline retains this provenance in the scene graph.

## Optional LLM paraphrasing

Export `05_qa_candidates.jsonl`, ask an LLM to rewrite only the `question`, and
provide JSONL keyed by QA `id`, following `examples/llm_paraphrases.jsonl`:

```bash
uv run isbench build \
  --config configs/latest.json \
  --split val \
  --paraphrases path/to/paraphrases.jsonl \
  --output runs/sh17_val_paraphrased
```

Programs, evidence, reasoning, and answers are retained from the deterministic
candidate. Symbolic replay rejects any inconsistent answer.

## Current QA categories

- `perception`: positive and negative object existence
- `counting`: exact counts from YOLO GT
- `spatial`: unambiguous left/above relations
- `compliance`: visible-evidence PPE checks
- `compositional`: worker + body part + PPE rule composition
- `causal`: evidence-supported reason a missing PPE item is hazardous
- `counterfactual`: whether adding the missing PPE resolves that violation

This first version deliberately avoids unsupported action, intent, and global
site-policy claims. Add them through reviewed semantic augmentation and explicit
rules rather than deriving them from box geometry alone.
