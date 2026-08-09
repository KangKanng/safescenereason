from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from .graph import apply_semantic_augmentation, build_object_graph
from .io_utils import load_json, read_jsonl, write_json, write_jsonl
from .llm import make_llm_client, paraphrase_image_samples
from .qa import generate_qa, generate_vlm_qa
from .safety import apply_safety_rules
from .verify import verify_sample
from .yolo import parse_dataset
from .vlm import make_vlm_client, run_vlm


def _index(rows: list[dict], key: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        value = str(row.get(key, ""))
        if not value or value in result:
            raise ValueError(f"Rows must contain unique non-empty {key}: {value!r}")
        result[value] = row
    return result


def _apply_paraphrases(samples: list[dict], path: Path | None) -> list[dict]:
    if path is None:
        return samples
    overlays = _index(read_jsonl(path), "id")
    for sample in samples:
        overlay = overlays.get(sample["id"])
        if not overlay:
            continue
        question = str(overlay.get("question", "")).strip()
        if not question:
            continue
        sample["original_question"] = sample["question"]
        sample["question"] = question
        sample["paraphrase"] = {
            "provider": overlay.get("provider", "external_llm"),
            "model": overlay.get("model"),
        }
    return samples


def build(
    config_path: Path,
    split: str,
    output_dir: Path,
    limit: int | None = None,
    augmentation_path: Path | None = None,
    paraphrase_path: Path | None = None,
    use_vlm: bool = False,
    workers: int = 1,
    cache_dir: Path | None = None,
    use_llm_paraphrase: bool = False,
    llm_cache_dir: Path | None = None,
) -> dict:
    config = load_json(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    parsed = parse_dataset(config, split, limit)
    write_jsonl(output_dir / "01_parsed.jsonl", parsed)

    object_graphs = [build_object_graph(sample, config) for sample in parsed]
    write_jsonl(output_dir / "02_object_graphs.jsonl", object_graphs)

    vlm_qa_specs: dict[str, list[dict]] = {}
    vlm_errors: list[dict] = []
    if use_vlm:
        client = make_vlm_client(config)
        effective_cache = cache_dir or (output_dir.parent / "cache" / "vlm")
        responses: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            future_to_graph = {
                executor.submit(run_vlm, graph, config, client, effective_cache): graph
                for graph in object_graphs
            }
            total = len(future_to_graph)
            for completed, future in enumerate(as_completed(future_to_graph), 1):
                graph = future_to_graph[future]
                try:
                    responses[graph["image_id"]] = future.result()
                except Exception as exc:
                    vlm_errors.append({"image_id": graph["image_id"], "error": str(exc)})
                if completed % 50 == 0 or completed == total:
                    print(f"[vlm] {completed}/{total}, errors={len(vlm_errors)}", flush=True)
        augmentations = responses
        vlm_qa_specs = {
            image_id: row.get("qa_specs", [])
            if isinstance(row, dict) and isinstance(row.get("qa_specs", []), list)
            else []
            for image_id, row in responses.items()
        }
        write_jsonl(output_dir / "03_vlm_errors.jsonl", vlm_errors)
    else:
        augmentations = _index(read_jsonl(augmentation_path), "image_id") if augmentation_path else {}
    augmented = [apply_semantic_augmentation(graph, augmentations.get(graph["image_id"])) for graph in object_graphs]
    write_jsonl(output_dir / "03_augmented_graphs.jsonl", augmented)

    safety_graphs = [apply_safety_rules(graph, config) for graph in augmented]
    write_jsonl(output_dir / "04_safety_graphs.jsonl", safety_graphs)

    candidates = []
    for graph in safety_graphs:
        candidates.extend(generate_qa(graph, config))
        candidates.extend(generate_vlm_qa(graph, vlm_qa_specs.get(graph["image_id"], []), config))
    write_jsonl(output_dir / "05_qa_candidates.jsonl", candidates)

    llm_errors: list[dict] = []
    if use_llm_paraphrase:
        client = make_llm_client(config)
        effective_cache = llm_cache_dir or (output_dir.parent / "cache" / "llm")
        grouped: dict[str, list[dict]] = {}
        for sample in candidates:
            grouped.setdefault(sample["image_id"], []).append(sample)
        # Index items from every prior per-image or batch cache. This makes resume
        # independent of batch boundaries and safely reuses caches after tuning batch_size.
        overlay_by_id = {}
        for cached in effective_cache.glob("*.json"):
            response = load_json(cached)
            for item in response.get("items", []):
                if isinstance(item, dict) and item.get("id"):
                    overlay_by_id[item["id"]] = {
                        **item,
                        "provider": response.get("provider", "openai_compatible"),
                        "model": response.get("model", client.model),
                    }
        pending = []
        target_limit = max(0, int(config["llm"].get("max_questions_per_image", 4)))
        for image_id, samples in grouped.items():
            targets = [sample for sample in samples if sample.get("provenance") == "programmatic"][:target_limit]
            missing_samples = [sample for sample in targets if sample["id"] not in overlay_by_id]
            if missing_samples:
                pending.append((image_id, missing_samples))
        batch_size = max(1, int(config["llm"].get("batch_size", 5)))
        batches = []
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            image_ids = [image_id for image_id, _ in chunk]
            digest = hashlib.sha1("|".join(image_ids).encode()).hexdigest()[:16]
            batches.append((f"batch_{digest}", image_ids, [sample for _, samples in chunk for sample in samples]))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {
                executor.submit(paraphrase_image_samples, batch_id, samples, config, client, effective_cache): (batch_id, image_ids)
                for batch_id, image_ids, samples in batches
            }
            total = len(futures)
            for completed, future in enumerate(as_completed(futures), 1):
                batch_id, image_ids = futures[future]
                try:
                    response = future.result()
                    for item in response.get("items", []):
                        if isinstance(item, dict):
                            overlay_by_id[item["id"]] = {
                                **item, "provider": response["provider"], "model": response["model"]
                            }
                except Exception as exc:
                    llm_errors.append({"batch_id": batch_id, "image_ids": image_ids, "error": str(exc)})
                if completed % 50 == 0 or completed == total:
                    print(f"[llm] batches {completed}/{total}, errors={len(llm_errors)}", flush=True)
        generated_paraphrases = output_dir / "06_llm_paraphrases.jsonl"
        write_jsonl(generated_paraphrases, overlay_by_id.values())
        write_jsonl(output_dir / "06_llm_errors.jsonl", llm_errors)
        paraphrased = _apply_paraphrases(candidates, generated_paraphrases)
    else:
        paraphrased = _apply_paraphrases(candidates, paraphrase_path)
    write_jsonl(output_dir / "06_paraphrased.jsonl", paraphrased)

    graph_by_id = {graph["image_id"]: graph for graph in safety_graphs}
    seen_questions: set[str] = set()
    seen_ids: set[str] = set()
    accepted, verification_rows = [], []
    for sample in paraphrased:
        ok, report = verify_sample(
            sample, graph_by_id[sample["image_id"]], seen_questions, config, seen_ids
        )
        verification_rows.append({"id": sample["id"], **report})
        if ok:
            accepted.append({**sample, "verification": report})
    write_jsonl(output_dir / "07_verification.jsonl", verification_rows)
    write_jsonl(output_dir / "benchmark.jsonl", accepted)

    category_counts = Counter(sample["category"] for sample in accepted)
    answer_counts = Counter(sample["answer"] for sample in accepted)
    paraphrased_count = sum("original_question" in sample for sample in accepted)
    manifest = {
        "pipeline": "industrial-safety-benchmark",
        "version": "0.1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path.resolve()),
        "split": split,
        "input_images": len(parsed),
        "candidate_qa": len(candidates),
        "accepted_qa": len(accepted),
        "rejected_qa": len(candidates) - len(accepted),
        "categories": dict(sorted(category_counts.items())),
        "answers": dict(sorted(answer_counts.items())),
        "semantic_augmentation": str(augmentation_path.resolve()) if augmentation_path else None,
        "vlm_enabled": use_vlm,
        "vlm_successes": len(augmentations) if use_vlm else 0,
        "vlm_errors": len(vlm_errors),
        "paraphrasing": str(paraphrase_path.resolve()) if paraphrase_path else None,
        "llm_paraphrase_enabled": use_llm_paraphrase,
        "llm_errors": len(llm_errors),
        "paraphrased_qa": paraphrased_count,
        "paraphrase_coverage": round(paraphrased_count / max(len(accepted), 1), 4),
        "artifacts": [
            "01_parsed.jsonl", "02_object_graphs.jsonl", "03_augmented_graphs.jsonl",
            "04_safety_graphs.jsonl", "05_qa_candidates.jsonl", "06_paraphrased.jsonl",
            "07_verification.jsonl", "benchmark.jsonl"
        ],
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
