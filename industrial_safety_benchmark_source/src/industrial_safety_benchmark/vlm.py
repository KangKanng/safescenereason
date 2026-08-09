from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

from PIL import Image

from .api_client import OpenAICompatibleClient
from .io_utils import load_json, write_json


SYSTEM_PROMPT = """You are a conservative industrial-safety visual annotator.
Use the image as primary evidence and the supplied YOLO objects only as grounded anchors.
Never invent an object. Return strict JSON only. If visual evidence is ambiguous, omit the claim.
Object IDs in every relation and QA program must come from the supplied object list.
Use canonical relation direction: person wearing PPE; person holding/using/carrying tools;
body-part part_of person. Never reverse subject and object.
Do not decide final QA answers; downstream symbolic execution computes them."""


def _prompt(graph: dict, max_qa: int) -> str:
    objects = [
        {"id": obj["id"], "label": obj["label"], "bbox": obj["bbox"]}
        for obj in graph["objects"]
    ]
    return f"""Analyze this industrial-site image and grounded objects.
Image size: {graph['width']}x{graph['height']}.
Objects: {json.dumps(objects, ensure_ascii=False)}

Return exactly one JSON object with this schema:
{{
  "objects": [{{"id":"obj_000","attributes":["visible attribute"],"actions":["visible action"]}}],
  "relations": [{{"id":"rel_vlm_001","subject":"obj_001","predicate":"wearing|holding|using|carrying|near|part_of","object":"obj_000","confidence":0.0,"provenance":"vlm"}}],
  "qa_specs": [{{
    "category":"attribute|action|relation|semantic_reasoning",
    "question":"a visually necessary question with an unambiguous object reference or bbox",
    "program":{{"op":"attribute_has|action_has|relation","args":{{}}}},
    "reasoning_steps":["ground evidence","derive conclusion"],
    "evidence_ids":["obj_000","rel_vlm_001"]
  }}]
}}

Program argument schemas:
- attribute_has: {{"object_id":"obj_...","attribute":"exact emitted attribute"}}
- action_has: {{"object_id":"obj_...","action":"exact emitted action"}}
- relation: {{"subject":"obj_...","predicate":"exact emitted predicate","object":"obj_..."}}

The question must test exactly what its program executes. For example, a question about wearing
must use a wearing relation program, not an attribute_has program for "visible". A positive
reasoning trace must not accompany a program that evaluates false.

Generate at most {max_qa} QA specs. Prefer questions about PPE wearing, tool use, worker action,
and multi-object safety relations. Do not infer missing PPE from mere absence. Do not emit generic
scene descriptions, hidden intent, identity, or unsupported hazards."""


def _image_data_url(path: Path, max_side: int, quality: int) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_json(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("VLM response does not contain a JSON object")
        value = json.loads(stripped[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("VLM response must be a JSON object")
    return value


def make_vlm_client(config: dict) -> OpenAICompatibleClient:
    vlm = config["vlm"]
    return OpenAICompatibleClient(
        api_key=os.environ.get("VLM_API_KEY", ""),
        base_url=os.environ.get("VLM_BASE_URL", ""),
        model=os.environ.get("VLM_MODEL", ""),
        timeout=int(vlm.get("timeout_seconds", 180)),
        max_retries=int(vlm.get("max_retries", 3)),
    )


def run_vlm(graph: dict, config: dict, client: OpenAICompatibleClient, cache_dir: Path) -> dict:
    cache_path = cache_dir / f"{graph['image_id']}.json"
    if cache_path.exists():
        return load_json(cache_path)
    vlm = config["vlm"]
    image_url = _image_data_url(
        Path(graph["image_path"]), int(vlm.get("max_image_side", 1280)), int(vlm.get("jpeg_quality", 85))
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": _prompt(graph, int(vlm.get("max_qa_per_image", 4)))},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]},
    ]
    raw = client.chat(messages, temperature=float(vlm.get("temperature", 0.1)), max_tokens=int(vlm.get("max_tokens", 4096)))
    try:
        result = _extract_json(raw)
    except (ValueError, json.JSONDecodeError):
        repair_messages = [
            {"role": "system", "content": "Repair malformed model output into strict JSON. Return JSON only."},
            {"role": "user", "content": f"Required schema is objects[], relations[], qa_specs[]. Repair this output:\n{raw}"},
        ]
        result = _extract_json(client.chat(repair_messages, temperature=0.0, max_tokens=int(vlm.get("max_tokens", 4096))))
    result["image_id"] = graph["image_id"]
    result["provider"] = "openai_compatible"
    result["model"] = client.model
    write_json(cache_path, result)
    return result
