from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def _image_size_and_voc_labels(path: Path) -> tuple[int, int, list[str]]:
    root = ET.parse(path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {path}")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {path}: {width}x{height}")
    return width, height, [obj.findtext("name", "") for obj in root.findall("object")]


def parse_yolo_dataset(config: dict, split: str, limit: int | None = None) -> list[dict]:
    dataset = config["dataset"]
    root = Path(dataset["root"]).resolve()
    class_names = dataset["class_names"]
    split_path = root / dataset["split_pattern"].format(split=split)
    filenames = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
    if limit is not None:
        filenames = filenames[:limit]

    samples = []
    for filename in filenames:
        image_path = root / dataset["images_dir"] / filename
        stem = Path(filename).stem
        label_path = root / dataset["labels_dir"] / f"{stem}.txt"
        voc_path = root / dataset["voc_dir"] / f"{stem}.xml"
        for path in (image_path, label_path, voc_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        width, height, voc_labels = _image_size_and_voc_labels(voc_path)
        objects = []
        for index, line in enumerate(label_path.read_text().splitlines()):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"{label_path}:{index + 1}: expected five columns")
            class_id = int(fields[0])
            if not 0 <= class_id < len(class_names):
                raise ValueError(f"{label_path}:{index + 1}: invalid class {class_id}")
            xc, yc, bw, bh = map(float, fields[1:])
            if not all(math.isfinite(v) for v in (xc, yc, bw, bh)) or bw <= 0 or bh <= 0:
                raise ValueError(f"{label_path}:{index + 1}: invalid box")
            x1 = max(0, min(width, round((xc - bw / 2) * width)))
            y1 = max(0, min(height, round((yc - bh / 2) * height)))
            x2 = max(0, min(width, round((xc + bw / 2) * width)))
            y2 = max(0, min(height, round((yc + bh / 2) * height)))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"{label_path}:{index + 1}: collapsed box")
            objects.append({
                "id": f"obj_{index:03d}",
                "label": class_names[class_id],
                "class_id": class_id,
                "bbox": [x1, y1, x2, y2],
                "confidence": 1.0,
                "attributes": [],
                "actions": [],
                "source": "yolo_gt",
            })
        if [obj["label"] for obj in objects] != voc_labels:
            raise ValueError(f"YOLO/VOC class mismatch for {filename}")
        samples.append({
            "image_id": stem,
            "image_path": str(image_path.resolve()),
            "width": width,
            "height": height,
            "objects": objects,
            "source": dataset["name"],
            "split": split,
        })
    return samples


def _coco_sources(dataset: dict, split: str) -> list[dict]:
    root = Path(dataset["root"]).resolve()
    if dataset.get("format") == "coco_multi":
        sources = dataset["sources"]
    else:
        sources = [{
            "name": dataset["name"],
            "root": ".",
            "annotation_pattern": dataset["annotation_pattern"],
            "images_pattern": dataset["images_pattern"],
            "label_map": dataset.get("label_map", {}),
        }]
    resolved = []
    for source in sources:
        source_root = root / source.get("root", ".")
        resolved.append({
            **source,
            "root_path": source_root,
            "annotation_path": source_root / source["annotation_pattern"].format(split=split),
            "images_path": source_root / source["images_pattern"].format(split=split),
        })
    return resolved


def parse_coco_dataset(config: dict, split: str, limit: int | None = None) -> list[dict]:
    dataset = config["dataset"]
    class_names = dataset["class_names"]
    class_ids = {name: index for index, name in enumerate(class_names)}
    merged: dict[str, dict] = {}
    annotations_by_file: dict[str, list[dict]] = defaultdict(list)
    multi_source = dataset.get("format") == "coco_multi"

    for source in _coco_sources(dataset, split):
        annotation_path = source["annotation_path"]
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        categories = {int(row["id"]): str(row["name"]) for row in payload["categories"]}
        images = {int(row["id"]): row for row in payload["images"]}
        label_map = source.get("label_map", {})

        for image in images.values():
            filename = str(image["file_name"])
            sample_key = f"{source['name']}:{filename}" if multi_source else filename
            image_path = source["images_path"] / filename
            current = merged.setdefault(sample_key, {
                "image_id": (
                    f"{source['name']}_{Path(filename).stem}"
                    if multi_source else Path(filename).stem
                ),
                "image_path": str(image_path.resolve()),
                "width": int(image["width"]),
                "height": int(image["height"]),
            })
            if not Path(current["image_path"]).is_file() and image_path.is_file():
                current["image_path"] = str(image_path.resolve())
            if (current["width"], current["height"]) != (int(image["width"]), int(image["height"])):
                raise ValueError(f"COCO source size mismatch for {filename}")

        for annotation in payload["annotations"]:
            image = images.get(int(annotation["image_id"]))
            if image is None or annotation.get("iscrowd", 0):
                continue
            raw_label = categories[int(annotation["category_id"])]
            label = label_map.get(raw_label, raw_label).strip().lower().replace(" ", "_")
            if label not in class_ids:
                raise ValueError(f"Unmapped COCO category {raw_label!r} -> {label!r} in {annotation_path}")
            x, y, width, height = map(float, annotation["bbox"])
            image_width, image_height = int(image["width"]), int(image["height"])
            x1 = max(0, min(image_width, round(x)))
            y1 = max(0, min(image_height, round(y)))
            x2 = max(0, min(image_width, round(x + width)))
            y2 = max(0, min(image_height, round(y + height)))
            if x2 <= x1 or y2 <= y1:
                continue
            filename = str(image["file_name"])
            sample_key = f"{source['name']}:{filename}" if multi_source else filename
            annotations_by_file[sample_key].append({
                "label": label,
                "class_id": class_ids[label],
                "bbox": [x1, y1, x2, y2],
                "confidence": 1.0,
                "attributes": [],
                "actions": [],
                "source": f"coco_gt:{source['name']}",
            })

    filenames = sorted(merged)
    if limit is not None:
        filenames = filenames[:limit]
    samples = []
    for filename in filenames:
        sample = merged[filename]
        image_path = Path(sample["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        objects = []
        seen = set()
        for row in annotations_by_file.get(filename, []):
            key = (row["label"], *row["bbox"])
            if key in seen:
                continue
            seen.add(key)
            objects.append({"id": f"obj_{len(objects):03d}", **row})
        samples.append({
            **sample,
            "objects": objects,
            "source": dataset["name"],
            "split": split,
        })
    return samples


def parse_dataset(config: dict, split: str, limit: int | None = None) -> list[dict]:
    annotation_format = config["dataset"].get("format", "yolo_voc")
    if annotation_format == "yolo_voc":
        return parse_yolo_dataset(config, split, limit)
    if annotation_format in {"coco", "coco_multi"}:
        return parse_coco_dataset(config, split, limit)
    raise ValueError(f"Unsupported dataset format: {annotation_format}")
