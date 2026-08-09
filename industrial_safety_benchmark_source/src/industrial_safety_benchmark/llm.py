from __future__ import annotations

import json
import os
from pathlib import Path

from .api_client import OpenAICompatibleClient
from .io_utils import load_json, write_json
from .vlm import _extract_json


def make_llm_client(config: dict) -> OpenAICompatibleClient:
    llm = config["llm"]
    return OpenAICompatibleClient(
        api_key=os.environ.get("LLM_API_KEY", ""),
        base_url=os.environ.get("LLM_BASE_URL", ""),
        model=os.environ.get("LLM_MODEL", ""),
        timeout=int(llm.get("timeout_seconds", 180)),
        max_retries=int(llm.get("max_retries", 3)),
    )


def paraphrase_image_samples(
    image_id: str,
    samples: list[dict],
    config: dict,
    client: OpenAICompatibleClient,
    cache_dir: Path,
) -> dict:
    cache_path = cache_dir / f"{image_id}.json"
    if cache_path.exists():
        return load_json(cache_path)
    items = [
        {"id": sample["id"], "category": sample["category"], "question": sample["question"], "program": sample["program"]}
        for sample in samples
    ]
    prompt = f"""Rewrite these industrial-safety VQA questions into concise, natural English.
Return strict JSON: {{"items":[{{"id":"unchanged","question":"rewritten"}}]}}.
Keep every ID, bounding-box coordinate, object reference, polarity, and program meaning unchanged.
Do not add facts, answers, explanations, or assumptions. Ensure the rewritten question explicitly
contains the tested attribute, action, or relation named by its program.

Items: {json.dumps(items, ensure_ascii=False)}"""
    llm = config["llm"]
    raw = client.chat(
        [{"role": "system", "content": "You rewrite benchmark questions without changing semantics. Return JSON only."},
         {"role": "user", "content": prompt}],
        temperature=float(llm.get("temperature", 0.2)),
        max_tokens=int(llm.get("max_tokens", 4096)),
    )
    try:
        result = _extract_json(raw)
    except (ValueError, json.JSONDecodeError):
        repair = client.chat(
            [{"role": "system", "content": "Repair malformed output into strict JSON. Return JSON only."},
             {"role": "user", "content": f"Return {{\"items\":[{{\"id\":\"...\",\"question\":\"...\"}}]}} and repair:\n{raw}"}],
            temperature=0.0,
            max_tokens=int(llm.get("max_tokens", 4096)),
        )
        result = _extract_json(repair)
    result["image_id"] = image_id
    result["provider"] = "openai_compatible"
    result["model"] = client.model
    write_json(cache_path, result)
    return result
