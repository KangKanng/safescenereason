from __future__ import annotations

import argparse
import json
from pathlib import Path

from .env import load_project_env
from .domains import classify_domains
from .pipeline import build


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="isbench", description="Industrial safety reasoning VQA benchmark pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("build", help="run all benchmark construction stages")
    command.add_argument("--config", type=Path, default=Path("configs/latest.json"))
    command.add_argument("--split", choices=("train", "val"), default="val")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--limit", type=int)
    command.add_argument("--augmentation", type=Path, help="optional VLM augmentation JSONL")
    command.add_argument("--paraphrases", type=Path, help="optional LLM paraphrase JSONL")
    command.add_argument("--vlm", action="store_true", help="call the configured VLM for semantic augmentation and QA synthesis")
    command.add_argument("--workers", type=int, default=1, help="parallel VLM requests")
    command.add_argument("--cache-dir", type=Path, help="persistent VLM response cache")
    command.add_argument("--llm-paraphrase", action="store_true", help="paraphrase the configured per-image subset with the LLM")
    command.add_argument("--llm-cache-dir", type=Path, help="persistent LLM response cache")
    domains = subparsers.add_parser("domains", help="classify and summarize image domains")
    domains.add_argument("--config", type=Path, default=Path("configs/latest.json"))
    domains.add_argument("--input", type=Path, action="append", required=True, help="parsed JSONL; repeat for multiple splits")
    domains.add_argument("--output", type=Path, required=True)
    domains.add_argument("--cache-dir", type=Path, required=True)
    domains.add_argument("--workers", type=int, default=4)
    domains.add_argument("--limit", type=int)
    return parser


def main() -> None:
    load_project_env()
    args = _parser().parse_args()
    if args.command == "build":
        manifest = build(
            config_path=args.config,
            split=args.split,
            output_dir=args.output,
            limit=args.limit,
            augmentation_path=args.augmentation,
            paraphrase_path=args.paraphrases,
            use_vlm=args.vlm,
            workers=args.workers,
            cache_dir=args.cache_dir,
            use_llm_paraphrase=args.llm_paraphrase,
            llm_cache_dir=args.llm_cache_dir,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "domains":
        summary = classify_domains(
            config_path=args.config,
            inputs=args.input,
            output_dir=args.output,
            cache_dir=args.cache_dir,
            workers=args.workers,
            limit=args.limit,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
