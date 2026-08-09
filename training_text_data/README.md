# CDC Safety SFT Text Data

This package contains the text-only SFT training and validation splits used by
`train_cdc_safety_sft.sh`.

| Variant | Training | Validation |
|---|---:|---:|
| `cot` | 8,783 | 185 |
| `no_cot` | 8,810 | 180 |

Each JSONL record retains its `images` field so it can be paired with separately
distributed visual assets. Machine-specific absolute paths were replaced with
portable references in the form `images/<filename>`.

No image binaries or base64-encoded images are included.
