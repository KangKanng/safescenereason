"""Language-only MCQ shortcut audit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from dataflow.infra.model_router import ModelRouter
from dataflow.operators.common import invoke_prompt
from domain import SFTQAResult
from prompts.text_only_shortcut import TEXT_ONLY_SHORTCUT_PROMPT


def run_text_only_shortcut(
    sft_qa: SFTQAResult,
    *,
    router: ModelRouter,
    operator_dir: Path,
    prompt_snapshot_enabled: bool,
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> dict[str, Any]:
    if sft_qa.answer_type != "multiple_choice" or len(sft_qa.options) != 4:
        return {
            "checked": False,
            "predicted_option": "",
            "confidence": 0.0,
            "shortcut_description": "",
        }

    raw = invoke_prompt(
        template=TEXT_ONLY_SHORTCUT_PROMPT,
        payload={"question": sft_qa.question, "options": sft_qa.options},
        image_base64=None,
        operator_name="text_only_shortcut",
        prompt_name="text_only_shortcut",
        prompt_dir=operator_dir,
        router=router,
        prompt_snapshot_enabled=prompt_snapshot_enabled,
        max_retries=max_retries,
        base_delay=base_delay,
    )
    data = raw.get("text_only_shortcut_output") or {}
    predicted = str(data.get("predicted_option") or "").strip().upper()
    try:
        confidence = float(data.get("confidence"))
    except (TypeError, ValueError):
        confidence = -1.0
    if predicted not in {"A", "B", "C", "D"}:
        raise ValueError("text-only shortcut prediction must be A, B, C, or D")
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("text-only shortcut confidence must be between 0 and 1")
    return {
        "checked": True,
        "predicted_option": predicted,
        "confidence": confidence,
        "shortcut_description": str(data.get("shortcut_description") or "").strip(),
    }
