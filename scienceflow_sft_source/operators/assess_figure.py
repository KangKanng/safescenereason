"""assess_figure operator."""

from __future__ import annotations

from pathlib import Path

from dataflow.infra.model_router import ModelRouter
from dataflow.operators.common import invoke_prompt

from domain import AssessFigureResult, SampleInput
from prompts.assess_figure import ASSESS_FIGURE_PROMPT


_ARTICLE_TYPES = {
    "plot", "diagram", "table", "documentary_photo", "multi_panel", "map",
    "microscopy", "other_article_figure",
}


def normalize_and_validate_assess_result(result: AssessFigureResult) -> AssessFigureResult:
    """Normalize the admission decision and fail closed on an invalid classification."""
    profile = result.figure_profile
    profile.content_type = profile.content_type.strip().lower()
    profile.confidence = min(1.0, max(0.0, profile.confidence))
    classification_pass = profile.is_article_figure and profile.content_type in _ARTICLE_TYPES
    if not classification_pass:
        profile.is_article_figure = False
        profile.should_generate = False
        if not profile.rejection_reasons:
            profile.rejection_reasons = ["image is not confidently classified as an article figure"]
    return result


def run_assess_figure(
    sample: SampleInput,
    *,
    router: ModelRouter,
    operator_dir: Path,
    prompt_snapshot_enabled: bool,
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> AssessFigureResult:
    raw = invoke_prompt(
        template=ASSESS_FIGURE_PROMPT,
        payload={
            "caption": sample.caption,
            "raw_caption": sample.raw_caption,
            "context": sample.context,
            "title": sample.title,
            "subfigure_infos": sample.subfigure_infos,
            "raw_subject": sample.raw_subject,
        },
        image_base64=sample.image_base64,
        operator_name="assess_figure",
        prompt_name="assess_figure",
        prompt_dir=operator_dir,
        router=router,
        prompt_snapshot_enabled=prompt_snapshot_enabled,
        max_retries=max_retries,
        base_delay=base_delay,
    )
    return normalize_and_validate_assess_result(
        AssessFigureResult.from_dict(raw.get("assess_output") or {})
    )
