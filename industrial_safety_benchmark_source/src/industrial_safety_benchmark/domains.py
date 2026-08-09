from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .api_client import OpenAICompatibleClient
from .io_utils import load_json, read_jsonl, write_json, write_jsonl
from .vlm import _extract_json, _image_data_url, make_vlm_client


DOMAINS = (
    "construction",
    "manufacturing",
    "welding",
    "mining",
    "medical",
    "laboratory",
    "vehicle_operation",
    "manual_work",
    "non_industrial",
    "uncertain",
)

DOMAIN_LABELS_ZH = {
    "construction": "建筑施工与工程作业",
    "manufacturing": "工厂、制造和维修",
    "welding": "焊接、切割及金属加工",
    "mining": "矿业与煤炭开采作业",
    "medical": "医疗与卫生防护",
    "laboratory": "实验室或技术操作",
    "vehicle_operation": "车辆和机械操作",
    "manual_work": "手工作业、搬运和工具使用",
    "non_industrial": "普通生活或非工业场景",
    "uncertain": "无法确定",
}

SYSTEM_PROMPT = """You are a conservative visual domain classifier.
Classify the primary scene shown in the image, not merely the worker's PPE.
Return strict JSON only. Use mining only for visible underground/open-pit mining,
coal handling, mine machinery, mine tunnels, or other clear mining evidence.
When evidence does not support one domain, select uncertain."""


def _prompt(sample: dict) -> str:
    labels = sorted({obj["label"] for obj in sample.get("objects", [])})
    return f"""Choose exactly one primary domain from:
{json.dumps(DOMAINS)}

Ground-truth detection labels present: {json.dumps(labels)}

Definitions:
- construction: building, civil engineering, roadwork, or construction site
- manufacturing: factory production, assembly, machining, or industrial maintenance
- welding: welding, cutting, grinding, or hot-work scene
- mining: mine, coal handling, mine tunnel, mine machinery, or extraction operation
- medical: clinical care, healthcare, or medical PPE use
- laboratory: scientific laboratory or controlled experimental work
- vehicle_operation: driving or operating vehicle/mobile machinery controls
- manual_work: visually evident hands-on craft, repair, handling, or tool work not better covered above
- non_industrial: ordinary daily-life scene without a work/safety context
- uncertain: insufficient or ambiguous evidence

Return:
{{"domain":"one allowed value","confidence":0.0,"evidence":["short visual cue"]}}
"""


def _classify_one(
    sample: dict,
    config: dict,
    client: OpenAICompatibleClient,
    cache_dir: Path,
) -> dict:
    cache_path = cache_dir / f"{sample['split']}_{sample['image_id']}.json"
    if cache_path.exists():
        return load_json(cache_path)
    vlm = config["vlm"]
    image_url = _image_data_url(
        Path(sample["image_path"]),
        int(vlm.get("max_image_side", 1280)),
        int(vlm.get("jpeg_quality", 85)),
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": _prompt(sample)},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]},
    ]
    raw = client.chat(messages, temperature=0.0, max_tokens=256)
    result = _extract_json(raw)
    domain = str(result.get("domain", "")).strip().lower()
    if domain not in DOMAINS:
        raise ValueError(f"invalid domain {domain!r}")
    confidence = float(result.get("confidence", 0.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"invalid domain confidence {confidence}")
    evidence = result.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("domain evidence must be a list")
    row = {
        "image_id": sample["image_id"],
        "image": sample["image_path"],
        "split": sample["split"],
        "source": sample.get("source"),
        "domain": domain,
        "confidence": confidence,
        "evidence": [str(item) for item in evidence],
        "provider": "openai_compatible",
        "model": client.model,
    }
    write_json(cache_path, row)
    return row


def classify_domains(
    config_path: Path,
    inputs: list[Path],
    output_dir: Path,
    cache_dir: Path,
    workers: int = 4,
    limit: int | None = None,
) -> dict:
    config = load_json(config_path)
    samples = []
    seen = set()
    for input_path in inputs:
        for row in read_jsonl(input_path):
            key = (row.get("split"), row["image_id"])
            if key in seen:
                continue
            seen.add(key)
            samples.append(row)
    samples.sort(key=lambda row: (str(row.get("split", "")), row["image_id"]))
    if limit is not None:
        samples = samples[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = make_vlm_client(config)
    rows = []
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_classify_one, sample, config, client, cache_dir): sample
            for sample in samples
        }
        total = len(futures)
        for completed, future in enumerate(as_completed(futures), 1):
            sample = futures[future]
            try:
                row = future.result()
                rows.append({**row, "domain_zh": DOMAIN_LABELS_ZH[row["domain"]]})
            except Exception as exc:  # noqa: BLE001
                errors.append({
                    "image_id": sample["image_id"],
                    "split": sample.get("split"),
                    "error": str(exc),
                })
            if completed % 50 == 0 or completed == total:
                print(f"[domains] {completed}/{total}, errors={len(errors)}", flush=True)

    rows.sort(key=lambda row: (row["split"], row["image_id"]))
    distribution = Counter(row["domain"] for row in rows)
    split_distribution: dict[str, Counter] = {}
    for row in rows:
        split_distribution.setdefault(row["split"], Counter())[row["domain"]] += 1
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [str(path.resolve()) for path in inputs],
        "requested_images": len(samples),
        "classified_images": len(rows),
        "errors": len(errors),
        "domains": list(DOMAINS),
        "domain_labels_zh": DOMAIN_LABELS_ZH,
        "distribution": dict(sorted(distribution.items())),
        "distribution_zh": {
            DOMAIN_LABELS_ZH[domain]: count
            for domain, count in sorted(distribution.items())
        },
        "split_distribution": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(split_distribution.items())
        },
        "split_distribution_zh": {
            split: {
                DOMAIN_LABELS_ZH[domain]: count
                for domain, count in sorted(counts.items())
            }
            for split, counts in sorted(split_distribution.items())
        },
    }
    write_jsonl(output_dir / "domain_annotations.jsonl", rows)
    write_jsonl(output_dir / "domain_errors.jsonl", errors)
    write_json(output_dir / "domain_distribution.json", summary)
    return summary
