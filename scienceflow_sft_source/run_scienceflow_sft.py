#!/usr/bin/env python3
"""CLI entrypoint for scienceflow-sft — SFT training data pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _ensure_repo_imports() -> None:
    here = Path(__file__).resolve().parent
    # Bundle-local imports: domain/operators/prompts/runner and vendored dataflow/.
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


def _print_result(result: dict) -> None:
    print(f"Run ID: {result.get('run_id')}")
    if result.get("filtered"):
        summary = result.get("final_summary") or {}
        print(f"Filtered: True ({summary.get('content_type', 'unknown')})")
        print(f"Reason: {summary.get('why') or '; '.join(summary.get('rejection_reasons') or [])}")
        return
    sft_qa = result.get("sft_qa") or {}
    judge_result = result.get("judge_result") or {}

    print(f"Question: {sft_qa.get('question', '')[:240]}")
    print(f"Answer: {sft_qa.get('answer', '')[:240]}...")
    print(f"Accepted: {judge_result.get('accepted')}")
    print(f"Overall score: {judge_result.get('overall_score')}")
    print(f"Retry count: {result.get('retry_count')}")
    print(f"Rejected after retries: {result.get('final_summary', {}).get('rejected_after_retries')}")


def _resolve_worker_count(requested: int, total: int) -> int:
    if total <= 0:
        return 1
    if requested > 0:
        return requested
    cpu_count = os.cpu_count() or 1
    return max(1, min(total, max(32, cpu_count * 8)))


def _run_batch(sample_ids: list[str], *, config_path: str, resume: bool, workers: int) -> None:
    from runner.scienceflow_sft_runner import ScienceflowSFTRunner

    total = len(sample_ids)
    resolved_workers = _resolve_worker_count(workers, total)
    runner = ScienceflowSFTRunner(config_path)
    results_summary: list[tuple[str, str, str]] = [None] * total  # type: ignore[assignment]

    def _run_one(idx: int, sid: str) -> tuple[int, str, dict | None, Exception | None]:
        try:
            result = runner.run(sid, resume=resume)
            return idx, sid, result, None
        except Exception as e:
            return idx, sid, None, e

    print(f"[batch] Running {total} samples with {resolved_workers} workers")
    with ThreadPoolExecutor(max_workers=resolved_workers, thread_name_prefix="scienceflow-batch") as pool:
        futures = {pool.submit(_run_one, i, sid): i for i, sid in enumerate(sample_ids)}
        for future in as_completed(futures):
            idx, sid, result, exc = future.result()
            if exc:
                print(f"[batch] {sid} FAILED: {exc}")
                results_summary[idx] = (sid, "FAILED", str(exc))
                continue

            if result.get("filtered"):
                summary = result.get("final_summary") or {}
                content_type = summary.get("content_type", "unknown")
                results_summary[idx] = (sid, "FILTERED", str(content_type))
                print(f"[batch] {sid}: FILTERED ({content_type})")
                continue
            judge = result.get("judge_result") or {}
            accepted = judge.get("accepted", False)
            score = judge.get("overall_score", 0)
            results_summary[idx] = (sid, "ACCEPTED" if accepted else "REJECTED", f"score={score}")
            print(f"[batch] {sid}: {'ACCEPTED' if accepted else 'REJECTED'} (score={score})")

    ok = sum(1 for _, s, _ in results_summary if s == "ACCEPTED")
    failed = sum(1 for _, s, _ in results_summary if s == "FAILED")
    filtered = sum(1 for _, s, _ in results_summary if s == "FILTERED")
    rejected = total - ok - failed - filtered

    print(f"\n{'='*60}")
    print(f"[batch] Done: {total} total, {ok} accepted, {filtered} filtered, {rejected} rejected, {failed} failed")
    print(f"{'='*60}")
    for sid, status, detail in results_summary:
        print(f"  {sid}: {status} ({detail})")


def _run_document_batch(
    doc_ids: list[str], *, config_path: str, workers: int, all_documents: bool = False
) -> None:
    from runner.multifigure_sft_runner import MultifigureSFTRunner

    runner = MultifigureSFTRunner(config_path)
    if all_documents:
        doc_ids = runner.all_document_ids()
    if not doc_ids:
        raise ValueError("provide at least one doc_id or use --all-documents")
    resolved_workers = _resolve_worker_count(workers, len(doc_ids))
    print(f"[document-batch] Running {len(doc_ids)} documents with {resolved_workers} workers")
    with ThreadPoolExecutor(max_workers=resolved_workers, thread_name_prefix="multifigure-batch") as pool:
        futures = {pool.submit(runner.run, doc_id): doc_id for doc_id in doc_ids}
        for future in as_completed(futures):
            doc_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"[document-batch] {doc_id}: FAILED ({exc})")
                continue
            status = "ACCEPTED" if result.get("export_to_sft") else "REJECTED"
            mode = result.get("generation_mode", "multifigure")
            print(f"[document-batch] {doc_id}: {status} ({mode}, {len(result.get('selected_sample_ids') or [])} images)")


def main() -> None:
    _ensure_repo_imports()
    from runner.scienceflow_sft_runner import run_scienceflow_sft

    parser = argparse.ArgumentParser(description="Run the scienceflow-sft admission gate and five-stage SFT pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    default_config = str(Path(__file__).resolve().parent / "configs" / "default.yaml")

    run_parser = subparsers.add_parser("run", help="Start a new scienceflow-sft run")
    run_parser.add_argument("sample_id", help="Sample ID, e.g. sample_020")
    run_parser.add_argument("--config", default=default_config, help="Path to config YAML")
    run_parser.add_argument("--run-id", default=None, help="Optional run ID")
    run_parser.add_argument("--no-resume", action="store_true", help="Disable resume")

    resume_parser = subparsers.add_parser("resume", help="Resume an existing scienceflow-sft run")
    resume_parser.add_argument("run_id", help="Existing run ID under runs/")
    resume_parser.add_argument("sample_id", help="Sample ID, e.g. sample_020")
    resume_parser.add_argument("--config", default=default_config, help="Path to config YAML")

    batch_parser = subparsers.add_parser("batch", help="Run multiple samples in parallel")
    batch_parser.add_argument("sample_ids", nargs="*", help="Sample IDs, e.g. sample_000 sample_001")
    batch_parser.add_argument(
        "--sample-id-file", type=Path,
        help="Read sample IDs from a newline-delimited file (recommended for large datasets)",
    )
    batch_parser.add_argument("--config", default=default_config, help="Path to config YAML")
    batch_parser.add_argument("--no-resume", action="store_true", help="Disable resume")
    batch_parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Parallel workers. Use 0 for auto high-throughput mode (default: 4)",
    )

    document_parser = subparsers.add_parser("document", help="Generate one multi-figure QA from one PDF/document")
    document_parser.add_argument("doc_id", help="Document ID, e.g. 16CA001")
    document_parser.add_argument("--config", default=default_config, help="Path to config YAML")
    document_parser.add_argument("--run-id", default=None, help="Optional run ID")

    document_batch_parser = subparsers.add_parser("document-batch", help="Run multiple PDF/documents in parallel")
    document_batch_parser.add_argument("doc_ids", nargs="*", help="Document IDs")
    document_batch_parser.add_argument(
        "--all-documents", action="store_true",
        help="Read all unique document IDs from the configured manifest.jsonl",
    )
    document_batch_parser.add_argument("--config", default=default_config, help="Path to config YAML")
    document_batch_parser.add_argument("-w", "--workers", type=int, default=2, help="Parallel document workers")

    args = parser.parse_args()

    if args.command == "document-batch":
        _run_document_batch(
            args.doc_ids, config_path=args.config, workers=args.workers,
            all_documents=args.all_documents,
        )
    elif args.command == "document":
        from runner.multifigure_sft_runner import MultifigureSFTRunner
        result = MultifigureSFTRunner(args.config).run(args.doc_id, run_id=args.run_id)
        qa = result.get("multifigure_qa") or result.get("sft_qa") or {}
        print(f"Run ID: {result.get('run_id')}")
        print(f"Selected images: {len(result.get('selected_sample_ids') or [])}")
        print(f"Generation mode: {result.get('generation_mode')}")
        print(f"Question: {str(qa.get('question') or '')[:240]}")
        print(f"Answer: {str(qa.get('answer') or '')[:240]}")
        print(f"Exportable: {result.get('export_to_sft')}")
    elif args.command == "batch":
        sample_ids = list(args.sample_ids)
        if args.sample_id_file:
            sample_ids.extend(
                line.strip() for line in args.sample_id_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        sample_ids = list(dict.fromkeys(sample_ids))
        if not sample_ids:
            parser.error("batch requires sample_ids or --sample-id-file")
        _run_batch(sample_ids, config_path=args.config, resume=not args.no_resume, workers=args.workers)
    elif args.command == "run":
        result = run_scienceflow_sft(
            args.sample_id, config_path=args.config, run_id=args.run_id,
            resume=not args.no_resume,
        )
        _print_result(result)
    else:
        result = run_scienceflow_sft(
            args.sample_id, config_path=args.config, run_id=args.run_id,
            resume=True,
        )
        _print_result(result)


if __name__ == "__main__":
    main()
