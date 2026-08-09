from __future__ import annotations


def area(box: list[int]) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def center(box: list[int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def intersection(box1: list[int], box2: list[int]) -> float:
    return max(0, min(box1[2], box2[2]) - max(box1[0], box2[0])) * max(
        0, min(box1[3], box2[3]) - max(box1[1], box2[1])
    )


def ioa(inner: list[int], outer: list[int]) -> float:
    return intersection(inner, outer) / max(area(inner), 1)


def iou(box1: list[int], box2: list[int]) -> float:
    inter = intersection(box1, box2)
    return inter / max(area(box1) + area(box2) - inter, 1)


def normalized_distance(box1: list[int], box2: list[int], width: int, height: int) -> float:
    c1, c2 = center(box1), center(box2)
    dx = (c1[0] - c2[0]) / max(width, 1)
    dy = (c1[1] - c2[1]) / max(height, 1)
    return (dx * dx + dy * dy) ** 0.5
