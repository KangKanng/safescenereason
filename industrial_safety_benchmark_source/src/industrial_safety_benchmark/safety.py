from __future__ import annotations


def _related_to_person(graph: dict, label: str, person_id: str, predicates: set[str]) -> list[tuple[dict, dict]]:
    objects = {obj["id"]: obj for obj in graph["objects"]}
    found = []
    for relation in graph["relations"]:
        direct = (
            relation["object"] == person_id
            and relation["predicate"] in predicates
            and objects.get(relation["subject"], {}).get("label") == label
        )
        conventional_wearing = (
            relation["subject"] == person_id
            and relation["predicate"] == "wearing"
            and objects.get(relation["object"], {}).get("label") == label
        )
        if direct:
            found.append((objects[relation["subject"]], relation))
        elif conventional_wearing:
            found.append((objects[relation["object"]], relation))
    return found


def apply_safety_rules(graph: dict, config: dict) -> dict:
    requirements = config["safety"]["requirements"]
    threshold = float(config["safety"].get("minimum_rule_confidence", 0.55))
    persons = [obj for obj in graph["objects"] if obj["label"] == "person"]
    assessments = []
    hazards = []

    direct_rules = config["safety"].get("direct_hazards", {})
    for obj in graph["objects"]:
        rule = direct_rules.get(obj["label"])
        if not rule:
            continue
        hazards.append({
            "id": f"hazard_{obj['id']}_{rule['type']}",
            "type": "direct_state",
            "hazard_type": rule["type"],
            "object_id": obj["id"],
            "object_label": obj["label"],
            "severity": rule.get("severity", "high"),
            "confidence": 1.0,
            "evidence_ids": [obj["id"]],
            "rule": rule["rule"],
            "reason": rule["reason"],
            "remediation": rule["remediation"],
        })

    for person in persons:
        checks = []
        for body_part, required_ppe in requirements.items():
            body_matches = (
                [(person, {"id": person["id"], "confidence": 1.0})]
                if body_part == "person"
                else _related_to_person(graph, body_part, person["id"], {"part_of"})
            )
            ppe_matches = _related_to_person(
                graph, required_ppe, person["id"], {"associated_with", "wearing"}
            )
            body_confidence = max((rel["confidence"] for _, rel in body_matches), default=0.0)
            ppe_confidence = max((rel["confidence"] for _, rel in ppe_matches), default=0.0)
            if ppe_confidence >= threshold:
                status = "present"
                confidence = ppe_confidence
                evidence = [ppe_matches[0][0]["id"], ppe_matches[0][1]["id"]]
            elif body_confidence >= threshold:
                status = "missing"
                confidence = body_confidence
                evidence = [body_matches[0][0]["id"], body_matches[0][1]["id"]]
            else:
                status = "unknown"
                confidence = max(body_confidence, ppe_confidence)
                evidence = []
            check = {
                "body_part": body_part,
                "required_ppe": required_ppe,
                "status": status,
                "confidence": round(confidence, 4),
                "evidence_ids": evidence,
            }
            checks.append(check)
            if status == "missing":
                hazards.append({
                    "id": f"hazard_{person['id']}_missing_{required_ppe}",
                    "type": "missing_ppe",
                    "person_id": person["id"],
                    "body_part": body_part,
                    "ppe": required_ppe,
                    "severity": "high" if required_ppe == "helmet" else "medium",
                    "confidence": round(confidence, 4),
                    "evidence_ids": evidence,
                    "rule": f"visible {body_part} requires {required_ppe}",
                })
        known = [check for check in checks if check["status"] != "unknown"]
        missing = [check["required_ppe"] for check in checks if check["status"] == "missing"]
        assessments.append({
            "person_id": person["id"],
            "checks": checks,
            "missing_ppe": missing,
            "compliance": "non_compliant" if missing else ("compliant" if known else "unknown"),
        })

    graph["safety"] = {
        "assessments": assessments,
        "hazards": hazards,
        "rule_scope": (
            "PPE absence requires confidently associated evidence; direct hazards require an "
            "explicit dataset label configured in safety.direct_hazards"
        ),
    }
    return graph
