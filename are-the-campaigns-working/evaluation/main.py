#!/usr/bin/env python3
"""Comprehensive whole-agent evaluator for Orchestrate December 2026.

Checks schema/JSON validity, 500 case_id coverage, UTF-8/LF formatting, budget reconciliation,
scope eligibility & caps, ad_limits, as_of cutoff compliance, secondary limits, evidence retrieval
& trace auditing, A/B comparison & test design logic, and decision/creative alignment.

Run from repository root:
    python3 code/evaluation/main.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.data_tools import DatasetStore, _num

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]
VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def parse_json_array(cell: str, col_name: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    if "\n" in cell or "\r" in cell:
        return None, f"{col_name}:contains_newline"
    try:
        val = json.loads(cell)
    except Exception as e:
        return None, f"{col_name}:invalid_json({e})"
    if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
        return None, f"{col_name}:not_array_of_objects"
    return val, None


def evaluate_run(
    requests_path: Path,
    output_path: Path,
    trace_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    data_dir = REPO_ROOT / "dataset"
    store = DatasetStore(data_dir)

    raw_bytes = output_path.read_bytes()
    has_crlf = b"\r\n" in raw_bytes
    try:
        raw_text = raw_bytes.decode("utf-8")
        valid_utf8 = True
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        valid_utf8 = False

    with requests_path.open(newline="", encoding="utf-8-sig") as f:
        requests = list(csv.DictReader(f))
    req_map = {r["case_id"]: r for r in requests}

    with output_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    with output_path.open(newline="", encoding="utf-8") as f:
        plans = list(csv.DictReader(f))

    traces_by_case: dict[str, dict[str, Any]] = {}
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("case_id"):
                    traces_by_case[obj["case_id"]] = obj
            except Exception:
                pass

    seen_ids = [p.get("case_id", "") for p in plans]
    dup_count = len(seen_ids) - len(set(seen_ids))
    missing_ids = sorted(set(req_map) - set(seen_ids))
    extra_ids = sorted(set(seen_ids) - set(req_map))

    agg = {
        "requests": len(requests),
        "output_rows": len(plans),
        "header_exact": header == EXPECTED_HEADER,
        "valid_utf8": valid_utf8,
        "lf_only_no_crlf": not has_crlf,
        "duplicate_case_ids": dup_count,
        "missing_case_ids": len(missing_ids),
        "unexpected_case_ids": len(extra_ids),
        "json_schema_failures": 0,
        "budget_reconciliation_failures": 0,
        "scope_eligibility_or_peer_failures": 0,
        "scope_or_ad_cap_failures": 0,
        "cutoff_or_secondary_limit_failures": 0,
        "evidence_or_citation_failures": 0,
        "comparison_or_test_logic_warnings": 0,
        "creative_or_decision_alignment_warnings": 0,
        "trace_missing_or_error": 0,
        "pass_count": 0,
        "warn_count": 0,
        "fail_count": 0,
    }

    verdicts: list[tuple[str, str, str, str]] = []
    plan_by_case = {p.get("case_id"): p for p in plans}

    for r in requests:
        cid = r["case_id"]
        p = plan_by_case.get(cid)
        if p is None:
            agg["fail_count"] += 1
            verdicts.append((cid, "FAIL", "missing_output_row", "No row found in output.csv"))
            continue

        hard_errors: list[str] = []
        warnings: list[str] = []

        # 1. JSON parsing & compact single-line check
        parsed: dict[str, list[dict[str, Any]]] = {}
        for col in JSON_COLUMNS:
            arr, err = parse_json_array(p.get(col, ""), col)
            if err:
                hard_errors.append(err)
                parsed[col] = []
            else:
                parsed[col] = arr or []

        if any(col in e for e in hard_errors for col in JSON_COLUMNS):
            agg["json_schema_failures"] += 1

        # 2. Evidence packet & trace check
        ev_packet = store.build_case_evidence(r)
        cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in ev_packet["candidates"]}
        scope_map = {s["scope_id"]: s for s in ev_packet["scopes"]}

        trace = traces_by_case.get(cid)
        if trace is None or trace.get("error"):
            agg["trace_missing_or_error"] += 1
            warnings.append("trace_missing_or_error")

        # 3. Budget reconciliation & allocations
        budget = max(0.0, _num(r.get("budget_usd"), 0.0) or 0.0)
        allocs = parsed["allocations_json"]
        total_alloc = 0.0
        by_scope: dict[str, float] = defaultdict(float)
        funded_pairs: set[tuple[str, str]] = set()

        for idx, a in enumerate(allocs):
            aid = a.get("ad_variant_id")
            sc = a.get("scope")
            sid = sc.get("scope_id") if isinstance(sc, dict) else None
            amt = _num(a.get("allocation_usd"))
            if not aid or not sid or amt is None or amt < 0:
                hard_errors.append(f"invalid_allocation[{idx}]")
                continue
            total_alloc += amt
            by_scope[sid] += amt
            funded_pairs.add((aid, sid))

            ad = store.ads.get(aid)
            s = scope_map.get(sid)
            if not ad or ad["campaign_id"] != r["campaign_id"] or ad["ad_source"] != "campaign":
                agg["scope_eligibility_or_peer_failures"] += 1
                hard_errors.append(f"peer_or_wrong_campaign_ad:{aid}")
            if not s or int(s.get("eligible") or 0) != 1:
                agg["scope_eligibility_or_peer_failures"] += 1
                hard_errors.append(f"ineligible_or_foreign_scope:{sid}")

            cand = cand_map.get((aid, sid))
            if not cand:
                agg["cutoff_or_secondary_limit_failures"] += 1
                hard_errors.append(f"no_cutoff_evidence:{aid}@{sid}")
            else:
                if cand["primary"]["status"] not in ("confirmed", "projected"):
                    agg["cutoff_or_secondary_limit_failures"] += 1
                    hard_errors.append(f"unconfirmed_primary:{aid}@{sid}({cand['primary']['status']})")
                if cand["secondary"]["status"] != "confirmed" or cand["secondary"]["meets_limit"] is not True:
                    agg["cutoff_or_secondary_limit_failures"] += 1
                    hard_errors.append(f"secondary_limit_not_passed:{aid}@{sid}")
                eff_cap = cand.get("effective_max_spend_usd")
                if eff_cap is not None and amt > eff_cap + 0.011:
                    agg["scope_or_ad_cap_failures"] += 1
                    hard_errors.append(f"exceeds_effective_cap:{aid}@{sid}({amt}>{eff_cap})")

        for sid, s_amt in by_scope.items():
            s = scope_map.get(sid)
            if s and s.get("max_spend_usd") is not None and s_amt > float(s["max_spend_usd"]) + 0.011:
                agg["scope_or_ad_cap_failures"] += 1
                hard_errors.append(f"exceeds_scope_cap:{sid}")

        unalloc = _num(p.get("unallocated_budget_usd"))
        if total_alloc > budget + 0.011 or unalloc is None or abs((budget - total_alloc) - unalloc) > 0.021:
            agg["budget_reconciliation_failures"] += 1
            hard_errors.append(f"budget_reconciliation_mismatch(alloc={total_alloc},unalloc={unalloc},budget={budget})")

        # 4. decision_metrics_json validity & alignment
        dmetrics = parsed["decision_metrics_json"]
        dm_pairs = set()
        for idx, dm in enumerate(dmetrics):
            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
            if aid and sid:
                dm_pairs.add((aid, sid))
            for role in ("primary", "secondary"):
                m = dm.get(role)
                if not isinstance(m, dict) or m.get("status") not in VALID_METRIC_STATUSES:
                    hard_errors.append(f"invalid_metric_status:{idx}.{role}")
                elif m.get("status") in ("pending", "unavailable") and m.get("value") is not None:
                    hard_errors.append(f"non_null_pending_value:{idx}.{role}")
                elif role == "secondary" and m.get("status") in ("pending", "unavailable") and m.get("meets_limit") is not None:
                    hard_errors.append(f"non_null_pending_meets_limit:{idx}")

        if funded_pairs and not funded_pairs.issubset(dm_pairs):
            agg["creative_or_decision_alignment_warnings"] += 1
            warnings.append("funded_pair_missing_from_decision_metrics")

        # 5. Comparisons & test design checks
        comps = parsed["comparisons_json"]
        expected_cids = {c["comparison_id"] for c in ev_packet["ab_comparisons"]}
        analyzed_cids = set()
        for idx, cp in enumerate(comps):
            st = cp.get("status")
            if st not in ("analyzed", "proposed"):
                agg["comparison_or_test_logic_warnings"] += 1
                warnings.append(f"invalid_comparison_status[{idx}]")
            for k in ("arms", "varied", "held_fixed"):
                if not isinstance(cp.get(k), list) or not all(isinstance(x, str) for x in cp[k]):
                    agg["comparison_or_test_logic_warnings"] += 1
                    warnings.append(f"comparison_{k}_not_string_list[{idx}]")
            if st == "analyzed":
                if cp.get("comparison_id"):
                    analyzed_cids.add(cp["comparison_id"])
                if not str(cp.get("finding") or "").strip():
                    agg["comparison_or_test_logic_warnings"] += 1
                    warnings.append(f"analyzed_missing_finding[{idx}]")
            elif st == "proposed":
                if cp.get("comparison_id") is not None:
                    agg["comparison_or_test_logic_warnings"] += 1
                    warnings.append(f"proposed_non_null_id[{idx}]")
                if not str(cp.get("decision_rule") or "").strip():
                    agg["comparison_or_test_logic_warnings"] += 1
                    warnings.append(f"proposed_missing_decision_rule[{idx}]")
                if "estimated_cost_usd" in cp and "available_for_test_usd" in cp:
                    est = _num(cp.get("estimated_cost_usd"))
                    avail = _num(cp.get("available_for_test_usd"))
                    if est is not None and avail is not None and "fits_budget" in cp:
                        if cp["fits_budget"] is not (est <= avail + 0.011):
                            agg["comparison_or_test_logic_warnings"] += 1
                            warnings.append(f"proposed_fits_budget_mismatch[{idx}]")
        if expected_cids and not expected_cids.issubset(analyzed_cids):
            agg["comparison_or_test_logic_warnings"] += 1
            warnings.append(f"missing_analyzed_ab_tests:{sorted(expected_cids - analyzed_cids)}")

        # 6. Creative recommendations alignment
        for idx, cr in enumerate(parsed["creative_recommendations_json"]):
            aid = cr.get("ad_variant_id")
            if aid is not None and aid not in store.ads:
                agg["creative_or_decision_alignment_warnings"] += 1
                warnings.append(f"unknown_creative_ad[{idx}]:{aid}")
            if not str(cr.get("element") or "").strip() or not str(cr.get("proposed_change") or "").strip():
                agg["creative_or_decision_alignment_warnings"] += 1
                warnings.append(f"incomplete_creative_rec[{idx}]")

        # 7. Evidence citations & rationale
        evrefs = parsed["evidence_refs_json"]
        if not evrefs or any(not e.get("source_id") or not e.get("detail") for e in evrefs):
            agg["evidence_or_citation_failures"] += 1
            hard_errors.append("missing_or_incomplete_evidence_refs")

        rationale = (p.get("rationale") or "").strip()
        if not rationale:
            agg["creative_or_decision_alignment_warnings"] += 1
            hard_errors.append("empty_rationale")

        if hard_errors:
            verdict = "FAIL"
            agg["fail_count"] += 1
            reason = "; ".join(hard_errors + warnings)
        elif warnings:
            verdict = "WARN"
            agg["warn_count"] += 1
            reason = "; ".join(warnings)
        else:
            verdict = "PASS"
            agg["pass_count"] += 1
            reason = "Schema, budget, eligibility/caps, cutoff, secondary limit, evidence, and alignment checks passed."

        tool_cnt = len((trace or {}).get("tool_calls") or [])
        ev_summary = f"scopes={len(ev_packet['scopes'])}, cands={len(ev_packet['candidates'])}, ab={len(ev_packet['ab_comparisons'])}, tools={tool_cnt}, refs={len(evrefs)}"
        verdicts.append((cid, verdict, ev_summary, reason))

    # Write evaluation.md
    lines = [
        "# Evaluation Report",
        "",
        "## Aggregate Checks",
        "",
    ]
    for k, v in agg.items():
        lines.append(f"- **{k}**: {v}")
    if missing_ids:
        lines.append(f"- **missing_ids_sample**: {missing_ids[:10]}")
    if extra_ids:
        lines.append(f"- **extra_ids_sample**: {extra_ids[:10]}")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | verdict | retrieval_and_trace | reason |",
            "| --- | --- | --- | --- |",
        ]
    )
    for cid, verdict, ev_sum, reason in verdicts:
        safe_reason = reason.replace("|", "/").replace("\n", " ")
        lines.append(f"| {cid} | {verdict} | {ev_sum} | {safe_reason} |")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Orchestrate Dec 2026 output.csv and traces.")
    parser.add_argument("--requests", default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--trace", default=str(CODE_DIR / "traces" / "scored_run.jsonl"))
    parser.add_argument("--report", default=str(EVAL_DIR / "evaluation.md"))
    args = parser.parse_args()

    agg = evaluate_run(
        requests_path=Path(args.requests),
        output_path=Path(args.output),
        trace_path=Path(args.trace),
        report_path=Path(args.report),
    )
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
