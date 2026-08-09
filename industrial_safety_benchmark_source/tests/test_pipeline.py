from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from industrial_safety_benchmark.pipeline import build
from industrial_safety_benchmark.graph import build_object_graph
from industrial_safety_benchmark.graph import apply_semantic_augmentation
from industrial_safety_benchmark.qa import generate_qa
from industrial_safety_benchmark.safety import apply_safety_rules
from industrial_safety_benchmark.verify import verify_sample


ROOT = Path(__file__).resolve().parents[1]


class PipelineTest(unittest.TestCase):
    def test_dataset_end_to_end(self) -> None:
        data_root = Path("/path/to/dataset")
        if not data_root.exists():
            self.skipTest("dataset is not mounted")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = build(ROOT / "configs/latest.json", "val", output, limit=3)
            self.assertEqual(manifest["input_images"], 3)
            self.assertGreater(manifest["candidate_qa"], 0)
            self.assertGreater(manifest["accepted_qa"], 0)
            benchmark = [json.loads(line) for line in (output / "benchmark.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["verification"]["accepted"] for row in benchmark))
            self.assertTrue(all(Path(row["image"]).is_file() for row in benchmark))

    def test_dslmf_direct_hazard_rules(self) -> None:
        config = json.loads((ROOT / "configs/latest.json").read_text())
        graph = {
            "image_id": "synthetic_tumble",
            "image_path": "/tmp/synthetic_tumble.jpg",
            "width": 1000,
            "height": 600,
            "objects": [{
                "id": "obj_000",
                "label": "tumble",
                "class_id": 11,
                "bbox": [100, 100, 400, 500],
                "confidence": 1.0,
                "attributes": [],
                "actions": [],
                "source": "test",
            }],
            "source": "DsLMF",
            "split": "val",
        }
        graph = apply_safety_rules(build_object_graph(graph, config), config)
        self.assertEqual(graph["safety"]["hazards"][0]["hazard_type"], "worker_fall")
        samples = generate_qa(graph, config)
        by_category = {sample["category"]: sample for sample in samples}
        self.assertEqual(by_category["compliance"]["answer"], "no")
        self.assertEqual(by_category["compositional"]["answer"], "worker fall")
        self.assertEqual(by_category["counterfactual"]["answer"], "yes")
        for sample in samples:
            accepted, _ = verify_sample(sample, graph, set(), config, set())
            self.assertTrue(accepted)

    def test_malformed_vlm_relation_is_rejected_without_aborting(self) -> None:
        graph = {
            "objects": [{
                "id": "obj_000", "label": "person", "bbox": [0, 0, 10, 10],
                "attributes": [], "actions": [],
            }],
            "relations": [],
            "semantic_augmentation": {"status": "not_run"},
        }
        result = apply_semantic_augmentation(graph, {
            "objects": [],
            "relations": [{
                "id": "rel_bad", "subject": "obj_000", "predicate": "near",
                "confidence": 0.8, "provenance": "vlm",
            }],
            "provider": "test",
            "model": "test-model",
        })
        self.assertEqual(result["relations"], [])
        self.assertEqual(result["semantic_augmentation"]["rejected_patch_count"], 1)
        self.assertIn("object", result["semantic_augmentation"]["rejected_patches"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
