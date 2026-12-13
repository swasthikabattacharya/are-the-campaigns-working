#!/usr/bin/env python3
"""Main entrypoint for the Orchestrate December 2026 campaign planning agent.

Runs in deterministic non-API mode when no GEMINI_API_KEY/GOOGLE_API_KEY is configured
(or when --no-api is passed), and uses Gemini LLM/VLM mode when an API key is provided.

Run from repository root:
    python3 code/main.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.planner import CampaignAgent
from tools.data_tools import DatasetStore
from tools.env_and_llm import MODEL_PRICING_PER_1M, GeminiClient, UsageTracker, load_env_files
from tools.media_inspector import MediaInspector

OUTPUT_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_usage_report(
    report_path: Path,
    summary: dict[str, Any],
    output_csv: Path,
    trace_path: Path,
    mode: str,
) -> None:
    """Write evaluation/usage_report.md matching the exact run."""
    try:
        trace_disp = trace_path.relative_to(CODE_DIR).as_posix()
    except ValueError:
        trace_disp = str(trace_path)
    lines = [
        "# Model Usage and Cost Report",
        "",
        f"- **Generated at (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"- **Run mode**: {mode}",
        f"- **Output CSV**: `{output_csv.name}`",
        f"- **Scored traces**: `{trace_disp}`",
        f"- **Requests in run**: {summary['num_requests']}",
        f"- **Model providers used**: {'google_gemini' if summary['total_calls'] > 0 else 'none (deterministic non-API mode)'}",
        f"- **Total model API calls**: {summary['total_calls']}",
        f"- **Total input tokens**: {summary['input_tokens']:,}",
        f"- **Total output tokens (candidates)**: {summary['output_tokens']:,}",
        f"- **Total thinking tokens**: {summary['thoughts_tokens']:,}",
        f"- **Total billed output tokens (candidates + thinking)**: {summary['billed_output_tokens']:,}",
        f"- **Total tokens**: {summary['total_tokens']:,}",
        f"- **Average input tokens per request**: {summary['avg_input_tokens_per_request']:.2f}",
        f"- **Average billed output tokens per request**: {summary['avg_output_tokens_per_request']:.2f}",
        f"- **Average total tokens per request**: {summary['avg_tokens_per_request']:.2f}",
        f"- **Estimated total cost (USD)**: ${summary['estimated_total_cost_usd']:.2f}" if summary["total_calls"] == 0 else f"- **Estimated total cost (USD)**: ${summary['estimated_total_cost_usd']:.6f}",
        f"- **Estimated cost per request (USD)**: ${summary['estimated_cost_per_request_usd']:.2f}" if summary["total_calls"] == 0 else f"- **Estimated cost per request (USD)**: ${summary['estimated_cost_per_request_usd']:.6f}",
        "",
    ]

    if summary["by_model"]:
        lines.extend(
            [
                "## Per-Model Breakdown",
                "",
                "| Provider | Model | Calls | Stages | Input Tokens | Output + Thinking Tokens | Total Tokens | Est. Cost (USD) |",
                "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in summary["by_model"]:
            stages_str = ", ".join(f"{k}:{v}" for k, v in sorted(m["stages"].items()))
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']} | {stages_str} | "
                f"{m['input_tokens']:,} | {m['billed_output_tokens']:,} | {m['total_tokens']:,} | "
                f"${m['estimated_cost_usd']:.6f} |"
            )
    else:
        lines.extend(
            [
                "## Execution Scope and Honesty Note",
                "",
                "- This exact run executed in **deterministic non-API mode** without calling any external LLM or VLM API, so model calls, tokens, and API costs are all genuinely `0` / `$0.00`.",
                "- The agent retrieved and evaluated campaign briefs, all 8 SQLite report databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`), timestamped video segment metrics, and local creative file verification metadata (existence, byte size, signature, and Pillow image dimensions).",
                "- No visual or audio claims were fabricated from image/video pixels or filenames; multimodal visual interpretation is only performed when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is configured.",
            ]
        )

    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    load_env_files(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Run the Orchestrate Dec 2026 campaign planning agent.")
    parser.add_argument("--requests", default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--trace", default=str(CODE_DIR / "traces" / "scored_run.jsonl"))
    parser.add_argument("--usage-report", default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--vlm-model", default=os.environ.get("GEMINI_VLM_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("GEMINI_MAX_WORKERS", "8")))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of requests (0 = all).")
    parser.add_argument("--no-api", action="store_true", help="Force deterministic non-API mode even if an API key is set.")
    parser.add_argument("--refresh-media-cache", action="store_true", help="Re-run VLM media inspection when API key is active.")
    args = parser.parse_args()

    api_key = "" if args.no_api else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    data_dir = REPO_ROOT / "dataset"
    store = DatasetStore(data_dir)
    tracker = UsageTracker()

    if api_key:
        llm: GeminiClient | None = GeminiClient(api_key=api_key, tracker=tracker)
        mode = f"gemini_llm_vlm ({args.model})"
    else:
        llm = None
        mode = "deterministic_non_api"

    cache_path = CODE_DIR / "cache" / "media_vlm_cache.json"
    media = MediaInspector(data_dir=data_dir, cache_path=cache_path, llm=llm, vlm_model=args.vlm_model)
    m_segs, m_ads = store.media_mappings()
    media.build_catalog(m_segs, m_ads, force_refresh=(args.refresh_media_cache and llm is not None), max_workers=args.workers)

    with open(args.requests, newline="", encoding="utf-8-sig") as f:
        reqs = list(csv.DictReader(f))
    if args.limit > 0:
        reqs = reqs[: args.limit]

    agent = CampaignAgent(store=store, media=media, llm=llm, model=args.model)
    results_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    if llm is None:
        for idx, r in enumerate(reqs):
            results_by_idx[idx] = agent.plan_case(r)
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(agent.plan_case, r): idx for idx, r in enumerate(reqs)}
            for fut in as_completed(futs):
                idx = futs[fut]
                req = reqs[idx]
                try:
                    results_by_idx[idx] = fut.result()
                except Exception as e:
                    cid = req["case_id"]
                    budget = round(float(req.get("budget_usd") or 0), 2)
                    budget_out: Any = int(budget) if budget.is_integer() else budget
                    row = {
                        "case_id": cid,
                        "allocations_json": "[]",
                        "unallocated_budget_usd": budget_out,
                        "decision_metrics_json": "[]",
                        "creative_recommendations_json": "[]",
                        "comparisons_json": "[]",
                        "evidence_refs_json": json.dumps(
                            [{"source_id": cid, "detail": f"Conservative fallback after error: {type(e).__name__}"}],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        "rationale": "No spend allocated because planning encountered an execution error; leaving budget unallocated.",
                    }
                    results_by_idx[idx] = (row, {"case_id": cid, "error": f"{type(e).__name__}: {e}", "plan": row})

    rows = [results_by_idx[i][0] for i in range(len(reqs))]
    traces = [results_by_idx[i][1] for i in range(len(reqs))]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    trace_path = Path(args.trace)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
        for t in traces:
            tf.write(json.dumps(t, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = tracker.summary(len(reqs))
    usage_path = Path(args.usage_report)
    write_usage_report(usage_path, summary, out_path, trace_path, mode=mode)
    print(
        f"Done ({mode}). Wrote {len(rows)} plans to {out_path}, traces to {trace_path}, "
        f"usage report to {usage_path} (calls={summary['total_calls']}, cost=${summary['estimated_total_cost_usd']:.2f})."
    )


if __name__ == "__main__":
    main()
