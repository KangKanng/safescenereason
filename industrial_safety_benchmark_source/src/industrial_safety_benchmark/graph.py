from __future__ import annotations

from .geometry import area, center, ioa, iou, normalized_distance


def _relation(subject: str, predicate: str, object_id: str, confidence: float, provenance: str) -> dict:
    return {
        "id": f"rel_{subject}_{predicate}_{object_id}",
        "subject": subject,
        "predicate": predicate,
        "object": object_id,
        "confidence": round(confidence, 4),
        "provenance": provenance,
    }


def build_object_graph(sample: dict, config: dict) -> dict:
    width, height = sample["width"], sample["height"]
    objects = sample["objects"]
    margin = float(config["graph"].get("spatial_margin", 0.03))
    body_parts = set(config["graph"]["body_parts"])
    ppe = set(config["graph"]["ppe"])
    relations: list[dict] = []

    for obj in objects:
        obj["center"] = [round(v, 2) for v in center(obj["bbox"])]
        obj["area_ratio"] = round(area(obj["bbox"]) / (width * height), 6)

    # Deterministic pairwise spatial relations are restricted to non-contained boxes.
    for i, first in enumerate(objects):
        for second in objects[i + 1:]:
            b1, b2 = first["bbox"], second["bbox"]
            c1, c2 = center(b1), center(b2)
            if ioa(b1, b2) < 0.8 and ioa(b2, b1) < 0.8:
                if c1[0] + margin * width < c2[0]:
                    relations.append(_relation(first["id"], "left_of", second["id"], 1.0, "geometry"))
                elif c2[0] + margin * width < c1[0]:
                    relations.append(_relation(second["id"], "left_of", first["id"], 1.0, "geometry"))
                if c1[1] + margin * height < c2[1]:
                    relations.append(_relation(first["id"], "above", second["id"], 1.0, "geometry"))
                elif c2[1] + margin * height < c1[1]:
                    relations.append(_relation(second["id"], "above", first["id"], 1.0, "geometry"))

    persons = [obj for obj in objects if obj["label"] == "person"]
    for obj in objects:
        if obj["label"] not in body_parts | ppe or not persons:
            continue
        candidates = []
        for person in persons:
            containment = ioa(obj["bbox"], person["bbox"])
            distance = normalized_distance(obj["bbox"], person["bbox"], width, height)
            score = 0.75 * containment + 0.25 * max(0.0, 1.0 - 3.0 * distance)
            candidates.append((score, person))
        score, person = max(candidates, key=lambda pair: pair[0])
        if score >= float(config["graph"].get("association_min_score", 0.25)):
            predicate = "part_of" if obj["label"] in body_parts else "associated_with"
            relations.append(_relation(obj["id"], predicate, person["id"], score, "geometry"))

    return {**sample, "relations": _deduplicate(relations), "semantic_augmentation": {"status": "not_run"}}


def _deduplicate(relations: list[dict]) -> list[dict]:
    best = {}
    for relation in relations:
        key = (relation["subject"], relation["predicate"], relation["object"])
        if key not in best or relation["confidence"] > best[key]["confidence"]:
            best[key] = relation
    return list(best.values())


def apply_semantic_augmentation(graph: dict, augmentation: dict | None) -> dict:
    if not augmentation:
        return graph
    if not isinstance(augmentation, dict):
        graph["semantic_augmentation"] = {
            "status": "rejected",
            "rejected_patches": [{"kind": "response", "reason": "augmentation is not an object"}],
        }
        return graph
    by_id = {obj["id"]: obj for obj in graph["objects"]}
    rejected = []
    object_patches = augmentation.get("objects", [])
    if not isinstance(object_patches, list):
        rejected.append({"kind": "objects", "reason": "objects is not a list"})
        object_patches = []
    for index, patch in enumerate(object_patches):
        if not isinstance(patch, dict):
            rejected.append({"kind": "object", "index": index, "reason": "patch is not an object"})
            continue
        if patch.get("id") in by_id:
            obj = by_id[patch["id"]]
            attributes = patch.get("attributes", [])
            actions = patch.get("actions", [])
            if not isinstance(attributes, list) or not isinstance(actions, list):
                rejected.append({"kind": "object", "index": index, "reason": "attributes/actions must be lists"})
                continue
            obj["attributes"] = sorted(set(obj["attributes"] + [str(item) for item in attributes]))
            obj["actions"] = sorted(set(obj["actions"] + [str(item) for item in actions]))
        else:
            rejected.append({"kind": "object", "index": index, "reason": "unknown object id"})
    relation_patches = augmentation.get("relations", [])
    if not isinstance(relation_patches, list):
        rejected.append({"kind": "relations", "reason": "relations is not a list"})
        relation_patches = []
    valid_ids = set(by_id)
    ppe = {"ear-mufs", "face-guard", "face-mask-medical", "glasses", "gloves", "helmet", "medical-suit", "shoes", "safety-suit", "safety-vest"}
    body_parts = {"ear", "face", "foot", "hands", "head"}
    role_rules = {
        "wearing": lambda s, o: s == "person" and o in ppe,
        "holding": lambda s, o: s == "person" and o == "tools",
        "using": lambda s, o: s == "person" and o == "tools",
        "carrying": lambda s, o: s == "person" and o == "tools",
        "part_of": lambda s, o: s in body_parts and o == "person",
        "near": lambda s, o: s != o,
    }
    validated_relations = []
    for index, relation in enumerate(relation_patches):
        if not isinstance(relation, dict):
            rejected.append({"kind": "relation", "index": index, "reason": "patch is not an object"})
            continue
        required = {"id", "subject", "predicate", "object", "confidence", "provenance"}
        missing = required - set(relation)
        if missing:
            rejected.append({
                "kind": "relation", "index": index,
                "reason": f"missing fields: {', '.join(sorted(missing))}",
            })
            continue
        if relation["subject"] not in valid_ids or relation["object"] not in valid_ids:
            rejected.append({"kind": "relation", "index": index, "reason": "unknown object reference"})
            continue
        try:
            confidence = float(relation["confidence"])
        except (TypeError, ValueError):
            rejected.append({"kind": "relation", "index": index, "reason": "invalid confidence"})
            continue
        if not 0.0 <= confidence <= 1.0:
            rejected.append({"kind": "relation", "index": index, "reason": "confidence outside [0, 1]"})
            continue
        predicate = relation["predicate"]
        subject_label = by_id[relation["subject"]]["label"]
        object_label = by_id[relation["object"]]["label"]
        if predicate not in role_rules or not role_rules[predicate](subject_label, object_label):
            rejected.append({"kind": "relation", "index": index, "reason": "unsupported semantic roles"})
            continue
        validated_relations.append({**relation, "confidence": confidence})
    graph["relations"] = _deduplicate(graph["relations"] + validated_relations)
    graph["semantic_augmentation"] = {
        "status": "applied",
        "provider": augmentation.get("provider", "external_vlm"),
        "model": augmentation.get("model"),
        "accepted_relations": len(validated_relations),
        "rejected_patch_count": len(rejected),
        "rejected_patches": rejected,
    }
    return graph
