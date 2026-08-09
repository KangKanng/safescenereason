"""Document-level pipeline for genuine multi-figure SFT QA generation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from dataflow.infra import ModelRouter, load_config, load_sample
from dataflow.operators.common import invoke_prompt
from dataflow.operators.mcq import reorder_qa_dict
from operators.assess_figure import run_assess_figure
from prompts.multifigure import (
    GENERATE_MULTIFIGURE_QA_PROMPT,
    JUDGE_MULTIFIGURE_QA_PROMPT,
    SELECT_FIGURE_SET_PROMPT,
)
from runner.scienceflow_sft_runner import ScienceflowSFTRunner


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _figure_metadata(samples: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "image_number": index,
            "sample_id": sample.sample_id,
            "caption": sample.caption,
            "title": sample.title,
            "page_idx": sample.raw_record.get("page_idx"),
            "image_index": sample.raw_record.get("image_index"),
        }
        for index, sample in enumerate(samples, start=1)
    ]


def _validate_selection(raw: dict[str, Any], allowed: set[str], max_images: int) -> tuple[list[str], dict[str, Any]]:
    selection = raw.get("selection") if isinstance(raw.get("selection"), dict) else {}
    ids = [str(x) for x in (selection.get("selected_sample_ids") or [])]
    ids = list(dict.fromkeys(ids))
    if ids and (len(ids) < 2 or len(ids) > max_images):
        raise ValueError(f"multi-figure selection must contain 2-{max_images} unique images")
    unknown = [sid for sid in ids if sid not in allowed]
    if unknown:
        raise ValueError(f"selection contains unknown sample IDs: {unknown}")
    return ids, dict(selection.get("cross_figure_plan") or {})


def _validate_qa(qa: dict[str, Any], selected_ids: list[str]) -> None:
    for field in ("question", "reasoning_process", "answer"):
        if not str(qa.get(field) or "").strip():
            raise ValueError(f"multi-figure QA missing {field}")
    usage = qa.get("evidence_usage") if isinstance(qa.get("evidence_usage"), dict) else {}
    if any(not str(usage.get(sid) or "").strip() for sid in selected_ids):
        raise ValueError("multi-figure QA must explain the necessary use of every selected image")
    cited: set[str] = set()
    for step in qa.get("reasoning_steps") or []:
        if isinstance(step, dict):
            cited.update(str(x) for x in (step.get("source_sample_ids") or []))
    if not set(selected_ids).issubset(cited):
        raise ValueError("multi-figure reasoning steps must cite every selected image")
    if str(qa.get("answer_type") or "").strip() != "multiple_choice":
        raise ValueError("multi-figure QA must use answer_type=multiple_choice")
    options = [str(x).strip() for x in (qa.get("options") or [])]
    if len(options) != 4:
        raise ValueError("multi-figure MCQ must contain exactly four options")
    if not all(options) or len({x.casefold() for x in options}) != 4:
        raise ValueError("multi-figure MCQ options must be non-empty and unique")
    if any(x.lower().startswith(("a.", "b.", "c.", "d.")) for x in options):
        raise ValueError("multi-figure MCQ options must not contain letter prefixes")
    if any("all of the above" in x.casefold() or "none of the above" in x.casefold() for x in options):
        raise ValueError("multi-figure MCQ must not use all/none of the above")
    correct = str(qa.get("correct_option") or "").strip().upper()
    if correct not in {"A", "B", "C", "D"}:
        raise ValueError("multi-figure MCQ correct_option must be A, B, C, or D")
    expected = options[ord(correct) - ord("A")]
    if str(qa.get("answer") or "").strip().casefold() != expected.casefold():
        raise ValueError("multi-figure MCQ answer must equal the correct option text")


class MultifigureSFTRunner:
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.config_dir = Path(self.config["_meta"]["config_dir"])
        self.data_dir = (self.config_dir / self.config["init"]["data_dir"]).resolve()
        base_output = (self.config_dir / self.config["run"]["output_dir"]).resolve()
        multi_cfg = self.config.get("multifigure") or {}
        configured_output = multi_cfg.get("output_dir")
        self.output_root = (
            (self.config_dir / configured_output).resolve()
            if configured_output
            else base_output.with_name(base_output.name + "_multifigure")
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.max_candidates = int(multi_cfg.get("max_candidate_images", 8))
        self.max_selected = min(4, max(2, int(multi_cfg.get("max_selected_images", 4))))
        self.max_generation_retries = int(multi_cfg.get("max_generation_retries", 2))
        self.accept_threshold = float(multi_cfg.get("accept_threshold", 0.75))
        self.api_retries = int(self.config.get("init", {}).get("api_max_retries", 3))
        self.api_delay = float(self.config.get("init", {}).get("api_base_delay", 2.0))
        self.snapshot = self.config.get("init", {}).get("prompt_snapshot", True)
        self.router = ModelRouter(self.config)

    def all_document_ids(self) -> list[str]:
        manifest = self.data_dir / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"document mode requires manifest.jsonl under {self.data_dir}")
        ids: set[str] = set()
        with manifest.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc_id = str(item.get("doc_id") or "").strip()
                if doc_id:
                    ids.add(doc_id)
        return sorted(ids)

    def _document_sample_ids(self, doc_id: str) -> list[str]:
        manifest = self.data_dir / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"document mode requires manifest.jsonl under {self.data_dir}")
        ids: list[str] = []
        with manifest.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(item.get("doc_id") or "") == doc_id and item.get("sample_id"):
                    ids.append(str(item["sample_id"]))
        if not ids:
            raise FileNotFoundError(f"no samples found for document {doc_id!r}")
        return ids

    def run(self, doc_id: str, *, run_id: str | None = None) -> dict[str, Any]:
        resolved_run_id = run_id or f"{doc_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir = self.output_root / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        samples = [load_sample(str(self.data_dir), sid) for sid in self._document_sample_ids(doc_id)]
        admitted = []
        assessments: dict[str, Any] = {}
        for sample in samples:
            assess_dir = run_dir / "01_assess_figures" / sample.sample_id
            result_path = assess_dir / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                should_generate = bool((result.get("figure_profile") or {}).get("should_generate"))
            else:
                assessed = run_assess_figure(
                    sample, router=self.router, operator_dir=assess_dir,
                    prompt_snapshot_enabled=self.snapshot, max_retries=self.api_retries,
                    base_delay=self.api_delay,
                )
                result = assessed.to_dict()
                should_generate = assessed.figure_profile.should_generate
                _write_json(result_path, result)
            assessments[sample.sample_id] = result
            if should_generate:
                admitted.append(sample)
        _write_json(run_dir / "00_meta" / "document.json", {
            "doc_id": doc_id,
            "candidate_sample_ids": [s.sample_id for s in samples],
            "admitted_sample_ids": [s.sample_id for s in admitted],
        })
        if not admitted:
            final = {
                "run_id": resolved_run_id,
                "doc_id": doc_id,
                "generation_mode": "none",
                "export_to_sft": False,
                "failure_mode": "no_admitted_figures",
            }
            _write_json(run_dir / "final_result.json", final)
            return final
        if len(admitted) == 1:
            sample = admitted[0]
            single_runner = ScienceflowSFTRunner(self.config["_meta"]["config_path"])
            fallback_run_id = f"{resolved_run_id}_single_fallback"
            fallback_dir = single_runner.run_store.create_run_dir(sample.sample_id, fallback_run_id)
            # Reuse the admission result already paid for by the document pipeline.
            _write_json(
                fallback_dir / "00_assess_figure" / "result.json",
                assessments[sample.sample_id],
            )
            single_result = single_runner.run(
                sample.sample_id, run_id=fallback_run_id, resume=True
            )
            final = {
                "run_id": resolved_run_id,
                "doc_id": doc_id,
                "generation_mode": "single_figure_fallback",
                "selected_sample_ids": [sample.sample_id],
                "images": [sample.image_path],
                "sft_qa": single_result.get("sft_qa") or {},
                "judge_result": single_result.get("judge_result") or {},
                "single_figure_run_id": single_result.get("run_id"),
                "export_to_sft": bool(single_result.get("export_to_sft")),
            }
            _write_json(run_dir / "final_result.json", final)
            return final

        # Bound only the joint vision request; every figure in the PDF has still
        # passed through admission, so fallback decisions use the complete document.
        admitted = admitted[: self.max_candidates]

        metadata = _figure_metadata(admitted)
        selection_raw = invoke_prompt(
            template=SELECT_FIGURE_SET_PROMPT, payload={"figures": metadata},
            image_base64=[s.image_base64 for s in admitted if s.image_base64],
            operator_name="select_figure_set", prompt_name="select_figure_set",
            prompt_dir=run_dir / "02_select_figure_set", router=self.router,
            prompt_snapshot_enabled=self.snapshot, max_retries=self.api_retries, base_delay=self.api_delay,
        )
        selected_ids, plan = _validate_selection(selection_raw, {s.sample_id for s in admitted}, self.max_selected)
        _write_json(run_dir / "02_select_figure_set" / "result.json", selection_raw)
        if not selected_ids:
            final = {"doc_id": doc_id, "export_to_sft": False, "failure_mode": "no_genuine_multifigure_set"}
            _write_json(run_dir / "final_result.json", final)
            return final
        by_id = {s.sample_id: s for s in admitted}
        selected = [by_id[sid] for sid in selected_ids]
        selected_meta = _figure_metadata(selected)
        images = [s.image_base64 for s in selected if s.image_base64]
        feedback = ""
        chosen_qa: dict[str, Any] = {}
        chosen_judge: dict[str, Any] = {}
        for attempt in range(self.max_generation_retries + 1):
            qa_raw = invoke_prompt(
                template=GENERATE_MULTIFIGURE_QA_PROMPT,
                payload={"figures": selected_meta, "plan": plan, "feedback": feedback},
                image_base64=images, operator_name="generate_multifigure_qa",
                prompt_name="generate_multifigure_qa", prompt_dir=run_dir / "03_generate" / f"attempt_{attempt}",
                router=self.router, prompt_snapshot_enabled=self.snapshot,
                max_retries=self.api_retries, base_delay=self.api_delay,
            )
            qa = qa_raw.get("multifigure_qa") if isinstance(qa_raw.get("multifigure_qa"), dict) else {}
            try:
                _validate_qa(qa, selected_ids)
            except ValueError as exc:
                feedback = f"Local contract failure: {exc}. Regenerate the complete MCQ JSON."
                _write_json(
                    run_dir / "03_generate" / f"attempt_{attempt}" / "contract_error.json",
                    {"message": str(exc), "feedback": feedback},
                )
                continue
            reorder_qa_dict(qa, seed=f"{doc_id}:{attempt}")
            _write_json(run_dir / "03_generate" / f"attempt_{attempt}" / "result.json", qa)
            judge_raw = invoke_prompt(
                template=JUDGE_MULTIFIGURE_QA_PROMPT, payload={"figures": selected_meta, "qa": qa},
                image_base64=images, operator_name="judge_multifigure_qa",
                prompt_name="judge_multifigure_qa", prompt_dir=run_dir / "04_judge" / f"attempt_{attempt}",
                router=self.router, prompt_snapshot_enabled=self.snapshot,
                max_retries=self.api_retries, base_delay=self.api_delay,
            )
            judge = judge_raw.get("multifigure_judgment") if isinstance(judge_raw.get("multifigure_judgment"), dict) else {}
            _write_json(run_dir / "04_judge" / f"attempt_{attempt}" / "result.json", judge)
            chosen_qa, chosen_judge = qa, judge
            used = {str(x) for x in (judge.get("used_sample_ids") or [])}
            hard_pass = (
                bool(judge.get("accepted")) and bool(judge.get("all_images_necessary"))
                and float(judge.get("overall_score") or 0) >= self.accept_threshold
                and float(judge.get("factual_correctness") or 0) >= 0.8
                and float(judge.get("cross_figure_necessity") or 0) >= 0.8
                and float(judge.get("option_quality") or 0) >= 0.8
                and bool(judge.get("single_image_shortcut_free"))
                and set(selected_ids).issubset(used)
            )
            if hard_pass:
                break
            feedback = str(judge.get("feedback") or "; ".join(judge.get("reject_reasons") or []))
        exportable = bool(chosen_judge) and bool(chosen_judge.get("accepted")) and bool(chosen_judge.get("all_images_necessary")) and bool(chosen_judge.get("single_image_shortcut_free")) and float(chosen_judge.get("overall_score") or 0) >= self.accept_threshold and float(chosen_judge.get("factual_correctness") or 0) >= 0.8 and float(chosen_judge.get("cross_figure_necessity") or 0) >= 0.8 and float(chosen_judge.get("option_quality") or 0) >= 0.8 and set(selected_ids).issubset({str(x) for x in (chosen_judge.get("used_sample_ids") or [])})
        final = {
            "run_id": resolved_run_id, "doc_id": doc_id, "generation_mode": "multifigure",
            "selected_sample_ids": selected_ids,
            "images": [s.image_path for s in selected], "multifigure_qa": chosen_qa,
            "judge_result": chosen_judge, "export_to_sft": exportable,
        }
        _write_json(run_dir / "final_result.json", final)
        return final
