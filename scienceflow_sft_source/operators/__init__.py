"""SFT pipeline operators."""

from .compose_path import run_compose_path
from .assess_figure import run_assess_figure
from .extract_evidence import run_extract_evidence
from .generate_sft_qa import run_generate_sft_qa
from .induce_rrels import run_induce_rrels
from .judge_quality import run_judge_quality
from .text_only_shortcut import run_text_only_shortcut

__all__ = [
    "run_compose_path",
    "run_extract_evidence",
    "run_generate_sft_qa",
    "run_induce_rrels",
    "run_judge_quality",
    "run_text_only_shortcut",
]
