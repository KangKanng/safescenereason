"""Deterministic MCQ option-order utilities."""

from __future__ import annotations

import hashlib
import random
from typing import Any


def reorder_mcq_options(
    options: list[str], correct_option: str, answer: str, *, seed: str, target_index: int | None = None
) -> tuple[list[str], str]:
    cleaned = [str(x).strip() for x in options]
    letter = str(correct_option or "").strip().upper()
    if len(cleaned) != 4 or letter not in {"A", "B", "C", "D"}:
        raise ValueError("expected four MCQ options and correct_option A-D")
    original_index = ord(letter) - ord("A")
    correct_text = cleaned[original_index]
    if str(answer or "").strip().casefold() != correct_text.casefold():
        raise ValueError("answer does not match the original correct option")
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    if target_index is None:
        target_index = digest[0] % 4
    if target_index not in range(4):
        raise ValueError("target_index must be between 0 and 3")
    distractors = [value for index, value in enumerate(cleaned) if index != original_index]
    random.Random(int.from_bytes(digest[1:9], "big")).shuffle(distractors)
    reordered = list(distractors)
    reordered.insert(target_index, correct_text)
    return reordered, chr(ord("A") + target_index)


def reorder_qa_dict(qa: dict[str, Any], *, seed: str, target_index: int | None = None) -> bool:
    if str(qa.get("answer_type") or "") != "multiple_choice":
        return False
    options, correct = reorder_mcq_options(
        list(qa.get("options") or []), str(qa.get("correct_option") or ""),
        str(qa.get("answer") or ""), seed=seed, target_index=target_index,
    )
    qa["options"] = options
    qa["correct_option"] = correct
    return True
