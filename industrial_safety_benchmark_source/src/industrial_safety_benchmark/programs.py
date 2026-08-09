from __future__ import annotations


def execute(program: dict, graph: dict) -> object:
    op = program["op"]
    args = program.get("args", {})
    objects = graph["objects"]
    by_id = {obj["id"]: obj for obj in objects}
    if op == "exists":
        return any(obj["label"] == args["label"] for obj in objects)
    if op == "count":
        return sum(obj["label"] == args["label"] for obj in objects)
    if op == "label":
        return by_id[args["object_id"]]["label"]
    if op == "attribute_has":
        return args["attribute"] in by_id[args["object_id"]].get("attributes", [])
    if op == "action_has":
        return args["action"] in by_id[args["object_id"]].get("actions", [])
    if op == "relation":
        return any(
            rel["subject"] == args["subject"]
            and rel["predicate"] == args["predicate"]
            and rel["object"] == args["object"]
            for rel in graph["relations"]
        )
    if op == "missing_ppe":
        assessment = next(a for a in graph["safety"]["assessments"] if a["person_id"] == args["person_id"])
        return sorted(assessment["missing_ppe"])
    if op == "compliance":
        assessment = next(a for a in graph["safety"]["assessments"] if a["person_id"] == args["person_id"])
        return assessment["compliance"]
    if op == "hazard_count":
        return len(graph["safety"]["hazards"])
    if op == "direct_hazard_present":
        return any(
            hazard.get("type") == "direct_state"
            and hazard.get("hazard_type") == args["hazard_type"]
            for hazard in graph["safety"]["hazards"]
        )
    if op == "direct_hazard_free":
        return not any(hazard.get("type") == "direct_state" for hazard in graph["safety"]["hazards"])
    if op == "direct_hazard_labels":
        return sorted({
            hazard["hazard_type"]
            for hazard in graph["safety"]["hazards"]
            if hazard.get("type") == "direct_state"
        })
    if op == "hazard_reason":
        hazard = next(h for h in graph["safety"]["hazards"] if h["id"] == args["hazard_id"])
        if hazard.get("type") == "direct_state":
            return hazard["reason"]
        verb = "require" if hazard["body_part"] in {"hands"} else "requires"
        return f"the visible {hazard['body_part']} {verb} {hazard['ppe']}"
    if op == "would_resolve":
        hazard = next(h for h in graph["safety"]["hazards"] if h["id"] == args["hazard_id"])
        return args["ppe"] == hazard["ppe"]
    if op == "direct_would_resolve":
        hazard = next(h for h in graph["safety"]["hazards"] if h["id"] == args["hazard_id"])
        return hazard.get("type") == "direct_state" and args["remediation"] == hazard["remediation"]
    raise ValueError(f"Unknown program operation: {op}")


def render_answer(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(item).replace("_", " ") for item in value) if value else "none"
    return str(value).replace("_", " ")
