from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict

from .programs import execute, render_answer


def _qid(image_id: str, category: str, signature: str) -> str:
    digest = hashlib.sha1(f"{image_id}|{category}|{signature}".encode()).hexdigest()[:12]
    return f"{image_id}_{category}_{digest}"


def _sample(graph: dict, category: str, question: str, program: dict, evidence: list[str], reasoning: list[str], difficulty: str) -> dict:
    value = execute(program, graph)
    return {
        "id": _qid(graph["image_id"], category, repr(program)),
        "image_id": graph["image_id"],
        "image": graph["image_path"],
        "split": graph["split"],
        "category": category,
        "difficulty": difficulty,
        "question": question,
        "answer": render_answer(value),
        "answer_type": "short_answer",
        "choices": [],
        "program": program,
        "reasoning_steps": reasoning,
        "evidence_ids": list(dict.fromkeys(evidence)),
        "provenance": "programmatic",
    }


def _adding_phrase(label: str) -> str:
    if label in {"gloves", "shoes", "ear-mufs", "glasses"}:
        return f"added {label}"
    article = "an" if label[:1].lower() in "aeiou" else "a"
    return f"added {article} {label}"


def _humanize(value: str) -> str:
    return value.replace("_", " ").replace("-", " ")


def generate_qa(graph: dict, config: dict) -> list[dict]:
    rng = random.Random(f"{config['qa'].get('seed', 42)}:{graph['image_id']}")
    enabled = set(config["qa"]["categories"])
    limit = int(config["qa"].get("max_per_category_per_image", 2))
    objects = graph["objects"]
    counts = Counter(obj["label"] for obj in objects)
    by_label = defaultdict(list)
    for obj in objects:
        by_label[obj["label"]].append(obj)
    candidates: dict[str, list[dict]] = defaultdict(list)
    image_evidence_id = f"image:{graph['image_id']}"

    for label, label_objects in sorted(by_label.items()):
        if "perception" in enabled:
            obj = label_objects[0]
            candidates["perception"].append(_sample(
                graph, "perception", f"Is there a {label} visible in the image?",
                {"op": "exists", "args": {"label": label}}, [obj["id"]],
                [f"Locate the grounded {label} instance.", "Confirm that at least one matching box exists."], "easy"
            ))
        if "counting" in enabled:
            candidates["counting"].append(_sample(
                graph, "counting", f"How many {label} instances are visible?",
                {"op": "count", "args": {"label": label}}, [obj["id"] for obj in label_objects],
                [f"Select all boxes labeled {label}.", f"Count the {counts[label]} selected boxes."], "easy"
            ))

    absent_labels = sorted(set(config["dataset"]["class_names"]) - set(by_label))
    if absent_labels and "perception" in enabled:
        label = rng.choice(absent_labels)
        candidates["perception"].append(_sample(
            graph, "perception", f"Is there a {label} visible in the image?",
            {"op": "exists", "args": {"label": label}}, [image_evidence_id],
            [f"Inspect all grounded detections for the label {label}.", "Confirm that no matching box exists."], "easy"
        ))

    spatial = [r for r in graph["relations"] if r["predicate"] in {"left_of", "above"}]
    object_by_id = {obj["id"]: obj for obj in objects}
    for relation in spatial:
        first, second = object_by_id[relation["subject"]], object_by_id[relation["object"]]
        if first["label"] == second["label"] or counts[first["label"]] != 1 or counts[second["label"]] != 1:
            continue
        phrase = "to the left of" if relation["predicate"] == "left_of" else "above"
        candidates["spatial"].append(_sample(
            graph, "spatial", f"Is the {first['label']} {phrase} the {second['label']}?",
            {"op": "relation", "args": {"subject": first["id"], "predicate": relation["predicate"], "object": second["id"]}},
            [first["id"], second["id"], relation["id"]],
            [f"Ground the {first['label']} and {second['label']} boxes.", f"Compare their centers to test {relation['predicate']}."], "medium"
        ))
        candidates["spatial"].append(_sample(
            graph, "spatial", f"Is the {second['label']} {phrase} the {first['label']}?",
            {"op": "relation", "args": {"subject": second["id"], "predicate": relation["predicate"], "object": first["id"]}},
            [first["id"], second["id"], relation["id"]],
            [f"Ground the {first['label']} and {second['label']} boxes.", f"Compare their centers and test the reversed {relation['predicate']} claim."], "medium"
        ))

    for assessment in graph["safety"]["assessments"]:
        person_id = assessment["person_id"]
        person = object_by_id[person_id]
        person_ref = f"the worker in bounding box {person['bbox']}"
        known_checks = [check for check in assessment["checks"] if check["status"] != "unknown"]
        evidence = [person_id] + [e for check in known_checks for e in check["evidence_ids"]]
        if known_checks and "compliance" in enabled:
            candidates["compliance"].append(_sample(
                graph, "compliance", f"Based only on visible PPE evidence, is {person_ref} compliant with the applicable checks?",
                {"op": "compliance", "args": {"person_id": person_id}}, evidence,
                ["Associate visible body parts and PPE with the worker.", "Apply only checks supported by visible evidence.", "Mark non-compliant if any applicable PPE is missing."], "medium"
            ))
        if assessment["missing_ppe"] and "compositional" in enabled:
            candidates["compositional"].append(_sample(
                graph, "compositional", f"Which required protective equipment is visibly missing from {person_ref}?",
                {"op": "missing_ppe", "args": {"person_id": person_id}}, evidence,
                ["Identify the worker's visible body parts.", "Check associated PPE for each visible body part.", "Return PPE required by the rule but not associated with the worker."], "hard"
            ))

    direct_hazards = [
        hazard for hazard in graph["safety"]["hazards"]
        if hazard.get("type") == "direct_state"
    ]
    direct_rules = config["safety"].get("direct_hazards", {})
    if direct_rules and "compliance" in enabled:
        candidates["compliance"].append(_sample(
            graph, "compliance", "Is this scene free of directly annotated safety hazards?",
            {"op": "direct_hazard_free", "args": {"scope": "direct_annotations"}},
            [hazard["object_id"] for hazard in direct_hazards] or [image_evidence_id],
            ["Inspect the grounded annotations covered by direct safety rules.",
             "Return no if any configured hazardous state is explicitly annotated."], "medium"
        ))
    if direct_hazards and "compositional" in enabled:
        candidates["compositional"].append(_sample(
            graph, "compositional", "Which directly annotated safety hazards are visible?",
            {"op": "direct_hazard_labels", "args": {"scope": "direct_annotations"}},
            [item for hazard in direct_hazards for item in [hazard["id"], hazard["object_id"]]],
            ["Collect objects whose labels activate configured direct safety rules.",
             "Return the unique hazard types supported by those grounded annotations."], "hard"
        ))

    for hazard in graph["safety"]["hazards"]:
        if hazard.get("type") == "direct_state":
            obj = object_by_id[hazard["object_id"]]
            hazard_name = _humanize(hazard["hazard_type"])
            object_name = _humanize(hazard["object_label"])
            if "causal" in enabled:
                candidates["causal"].append(_sample(
                    graph, "causal",
                    f"Why is the annotated {object_name} at bounding box {obj['bbox']} a safety hazard?",
                    {"op": "hazard_reason", "args": {"hazard_id": hazard["id"]}},
                    [hazard["id"], hazard["object_id"]],
                    [f"Ground the explicit {object_name} annotation.",
                     f"Apply the configured {hazard_name} safety rule.",
                     hazard["reason"]], "hard"
                ))
            if "counterfactual" in enabled:
                candidates["counterfactual"].append(_sample(
                    graph, "counterfactual",
                    f"If the response '{_humanize(hazard['remediation'])}' were completed, would it resolve this specific {hazard_name} hazard?",
                    {"op": "direct_would_resolve", "args": {
                        "hazard_id": hazard["id"], "remediation": hazard["remediation"]
                    }},
                    [hazard["id"], hazard["object_id"]],
                    [f"Identify the current {hazard_name} hazard.",
                     "Apply its configured corrective response.",
                     "Re-evaluate the same direct-state rule."], "hard"
                ))
            continue
        person = object_by_id[hazard["person_id"]]
        person_ref = f"the worker in bounding box {person['bbox']}"
        if "causal" in enabled:
            candidates["causal"].append(_sample(
                graph, "causal", f"Why is the missing {hazard['ppe']} flagged as a safety hazard for {person_ref}?",
                {"op": "hazard_reason", "args": {"hazard_id": hazard["id"]}},
                [hazard["person_id"], hazard["id"], *hazard["evidence_ids"]],
                [f"The associated {hazard['body_part']} is visible.", f"The configured safety rule requires {hazard['ppe']} for that body part.", f"No confidently associated {hazard['ppe']} is present."], "hard"
            ))
        if "counterfactual" in enabled:
            candidates["counterfactual"].append(_sample(
                graph, "counterfactual", f"If {person_ref} {_adding_phrase(hazard['ppe'])}, would it resolve this specific PPE violation?",
                {"op": "would_resolve", "args": {"hazard_id": hazard["id"], "ppe": hazard["ppe"]}},
                [hazard["id"], *hazard["evidence_ids"]],
                [f"The current violation is missing {hazard['ppe']}.", f"Add {hazard['ppe']} in the hypothetical state.", "Re-evaluate the same rule."], "hard"
            ))
            alternatives = sorted(set(config["safety"]["requirements"].values()) - {hazard["ppe"]})
            if alternatives:
                alternative = rng.choice(alternatives)
                candidates["counterfactual"].append(_sample(
                    graph, "counterfactual", f"If {person_ref} {_adding_phrase(alternative)}, would it resolve this specific missing-{hazard['ppe']} violation?",
                    {"op": "would_resolve", "args": {"hazard_id": hazard["id"], "ppe": alternative}},
                    [hazard["id"], *hazard["evidence_ids"]],
                    [f"The current violation is specifically missing {hazard['ppe']}.", f"Add {alternative} in the hypothetical state.", "The required PPE remains absent, so re-evaluation fails."], "hard"
                ))

    selected = []
    for category in sorted(enabled):
        pool = candidates.get(category, [])
        rng.shuffle(pool)
        yes = [sample for sample in pool if sample["answer"] == "yes"]
        no = [sample for sample in pool if sample["answer"] == "no"]
        category_samples = []
        if yes and no and limit >= 2:
            category_samples.extend([yes[0], no[0]])
        used = {sample["id"] for sample in category_samples}
        category_samples.extend(sample for sample in pool if sample["id"] not in used)
        selected.extend(category_samples[:limit])
    return selected


def generate_vlm_qa(graph: dict, qa_specs: list[dict], config: dict) -> list[dict]:
    allowed_ops = {"attribute_has", "action_has", "relation"}
    valid_objects = {obj["id"] for obj in graph["objects"]}
    valid_relations = {relation["id"] for relation in graph["relations"]}
    valid_evidence = valid_objects | valid_relations | {f"image:{graph['image_id']}"}
    maximum = int(config["vlm"].get("max_qa_per_image", 4))
    samples = []
    for spec in qa_specs[:maximum]:
        if not isinstance(spec, dict):
            continue
        program = spec.get("program") or {}
        if program.get("op") not in allowed_ops or not isinstance(program.get("args"), dict):
            continue
        args = program["args"]
        referenced = [args.get(key) for key in ("object_id", "subject", "object") if args.get(key)]
        if any(object_id not in valid_objects for object_id in referenced):
            continue
        evidence = [str(item) for item in spec.get("evidence_ids", [])]
        if not evidence or any(item not in valid_evidence for item in evidence):
            continue
        question = str(spec.get("question", "")).strip()
        reasoning = [str(step).strip() for step in spec.get("reasoning_steps", []) if str(step).strip()]
        if not question or not reasoning:
            continue
        try:
            sample = _sample(
                graph,
                str(spec.get("category") or "semantic_reasoning"),
                question,
                program,
                evidence,
                reasoning,
                "hard" if len(reasoning) >= 3 else "medium",
            )
        except (KeyError, ValueError):
            continue
        sample["provenance"] = "vlm_synthesized"
        sample["vlm_model"] = graph.get("semantic_augmentation", {}).get("model")
        samples.append(sample)
    return samples
