from __future__ import annotations

import re

from .programs import execute, render_answer


QUESTION_NORMALIZER = re.compile(r"[^a-z0-9]+")


def _program_alignment(sample: dict) -> bool:
    question = sample["question"].lower()
    program = sample["program"]
    args = program.get("args", {})
    if program["op"] == "attribute_has":
        return str(args.get("attribute", "")).replace("_", " ").lower() in question
    if program["op"] == "action_has":
        return str(args.get("action", "")).replace("_", " ").lower() in question
    if program["op"] == "relation":
        predicate = str(args.get("predicate", ""))
        terms = {
            "wearing": ("wear", "worn"), "holding": ("hold", "held"),
            "using": ("us",), "carrying": ("carry", "carried"),
            "part_of": ("part", "belong"), "near": ("near", "close"),
            "left_of": ("left",), "above": ("above", "over"),
        }.get(predicate, (predicate.replace("_", " "),))
        return any(term in question for term in terms)
    return True


def _reasoning_consistency(sample: dict) -> bool:
    if sample["answer"] != "no":
        return True
    reasoning = " ".join(sample.get("reasoning_steps", [])).lower()
    for term in ("establish ", "confirm that", "is present", "verify that"):
        position = reasoning.find(term)
        if position < 0:
            continue
        context = reasoning[max(0, position - 20):position + len(term) + 60]
        if not any(negation in context for negation in (" no ", " not ", "none", "absent", "fails", "without")):
            return False
    return True


def verify_sample(
    sample: dict, graph: dict, seen_questions: set[str], config: dict, seen_ids: set[str] | None = None
) -> tuple[bool, dict]:
    checks = {}
    if seen_ids is None:
        seen_ids = set()
    checks["unique_id"] = sample["id"] not in seen_ids
    seen_ids.add(sample["id"])
    checks["no_internal_ids"] = re.search(r"\b(?:obj|rel)_\w+", sample["question"], re.IGNORECASE) is None
    expected = render_answer(execute(sample["program"], graph))
    checks["symbolic_replay"] = expected == sample["answer"]
    valid_evidence = {f"image:{graph['image_id']}"}
    valid_evidence |= {obj["id"] for obj in graph["objects"]}
    valid_evidence |= {rel["id"] for rel in graph["relations"]}
    valid_evidence |= {hazard["id"] for hazard in graph["safety"]["hazards"]}
    checks["visual_grounding"] = bool(sample["evidence_ids"]) and all(
        evidence_id in valid_evidence for evidence_id in sample["evidence_ids"]
    )
    checks["answer_consistency"] = bool(sample["answer"].strip())
    checks["program_alignment"] = _program_alignment(sample)
    checks["reasoning_consistency"] = _reasoning_consistency(sample)
    checks["visual_necessity"] = bool(sample["program"].get("args")) and bool(sample["evidence_ids"])
    normalized = QUESTION_NORMALIZER.sub(" ", sample["question"].lower()).strip()
    question_key = f"{graph['image_id']}:{normalized}"
    checks["language_bias"] = question_key not in seen_questions
    if config["verification"].get("reject_duplicate_questions", True):
        seen_questions.add(question_key)
    required = [
        "unique_id", "no_internal_ids", "symbolic_replay", "answer_consistency",
        "program_alignment", "reasoning_consistency", "visual_necessity"
    ]
    if config["verification"].get("require_visual_evidence", True):
        required.append("visual_grounding")
    if config["verification"].get("reject_duplicate_questions", True):
        required.append("language_bias")
    accepted = all(checks[name] for name in required)
    report = {"accepted": accepted, "checks": checks, "replayed_answer": expected}
    return accepted, report
