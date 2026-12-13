"""SQLite evidence retrieval, A/B & video reconstruction, and deterministic plan verification."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from tools.media_inspector import format_ms


def _num(x: Any, default: float | None = None) -> float | None:
    try:
        if x in (None, ""):
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def _r2(x: float | None) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    val = round(float(x), 2)
    return 0.0 if val == 0 else val


def _load_table(db_path: Path, table: str) -> list[dict[str, Any]]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    con.close()
    return rows


def _extract_question_per_ad_values(question: str) -> dict[str, float]:
    """Parse per-ad dollar terms like '$22 per qualifying unit for ad_09 and $25 for ad_11'."""
    out: dict[str, float] = {}
    # Match paired pattern: $X ... for ad_N and $Y for ad_M
    for m in re.finditer(
        r"\$([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:per\s+[^.;]{0,80}?for\s+)?\b(ad_\d+)\b",
        question,
        flags=re.IGNORECASE,
    ):
        out[m.group(2)] = float(m.group(1).replace(",", ""))
    # Also handle: "$22 per qualifying unit for ad_09 and $25 for ad_11" where 'for ad_11' follows 'and $25'
    for m in re.finditer(
        r"\band\s+\$([0-9][0-9,]*(?:\.[0-9]+)?)\s+for\s+\b(ad_\d+)\b",
        question,
        flags=re.IGNORECASE,
    ):
        out[m.group(2)] = float(m.group(1).replace(",", ""))
    return out


def _extract_ad_limit_contribution(reason: str) -> float | None:
    """Parse signed finance contribution like 'Contribution is $9.20 per qualifying order'."""
    m = re.search(
        r"contribution\s+(?:is\s+)?\$([0-9][0-9,]*(?:\.[0-9]+)?)\s+per\s+qualifying",
        reason or "",
        flags=re.IGNORECASE,
    )
    if m:
        return float(m.group(1).replace(",", ""))
    return None


class DatasetStore:
    """In-memory index over all supplied SQLite databases and campaign briefs."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.ads: dict[str, dict[str, Any]] = {
            r["ad_id"]: r for r in _load_table(data_dir / "ads.sqlite", "ads")
        }
        self.scopes_all: list[dict[str, Any]] = _load_table(data_dir / "case_scopes.sqlite", "case_scopes")
        self.scope_by_id: dict[str, dict[str, Any]] = {s["scope_id"]: s for s in self.scopes_all}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in self.scopes_all:
            if s.get("case_id"):
                self.scopes_by_case[s["case_id"]].append(s)

        self.deliveries_all: list[dict[str, Any]] = _load_table(data_dir / "delivery_report.sqlite", "delivery_report")
        self.delivery_by_id: dict[str, dict[str, Any]] = {d["delivery_id"]: d for d in self.deliveries_all}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in self.deliveries_all:
            self.deliveries_by_scope[d["scope_id"]].append(d)

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for o in _load_table(data_dir / "outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[o["delivery_id"]].append(o)

        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in _load_table(data_dir / "secondary_reports.sqlite", "secondary_reports"):
            self.secondary_by_delivery[s["delivery_id"]].append(s)

        self.limits_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for l in _load_table(data_dir / "ad_limits.sqlite", "ad_limits"):
            self.limits_by_key[(l["scope_id"], l["ad_id"])].append(l)
            self.limits_by_scope[l["scope_id"]].append(l)

        self.ab_tests_all: list[dict[str, Any]] = _load_table(data_dir / "ab_tests.sqlite", "ab_tests")
        self.ab_by_comparison: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in self.ab_tests_all:
            self.ab_by_comparison[t["comparison_id"]].append(t)
            self.ab_by_delivery[t["delivery_id"]].append(t)

        self.video_segs_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in _load_table(data_dir / "video_segment_metrics.sqlite", "video_segment_metrics"):
            self.video_segs_by_delivery[v["delivery_id"]].append(v)

        # Index briefs by campaign_id
        self.briefs_by_campaign: dict[str, dict[str, str]] = {}
        briefs_dir = data_dir / "campaign_briefs"
        if briefs_dir.is_dir():
            for p in sorted(briefs_dir.glob("*.md")):
                txt = p.read_text(encoding="utf-8")
                m = re.search(r"Campaign ID\*\*[^`]*`(campaign_\d+)`", txt)
                if m:
                    self.briefs_by_campaign[m.group(1)] = {
                        "source_id": f"campaign_brief:{p.name}",
                        "filename": p.name,
                        "text": txt,
                    }

    def media_mappings(self) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[dict[str, str]]]]:
        """Map each relative media_path to known video segment windows and ad metadata."""
        media_to_segments: dict[str, list[tuple[int, int]]] = defaultdict(list)
        media_to_ads: dict[str, list[dict[str, str]]] = defaultdict(list)
        for ad in self.ads.values():
            mp = (ad.get("media_path") or "").replace("\\", "/")
            if mp:
                media_to_ads[mp].append(
                    {
                        "ad_id": ad["ad_id"],
                        "brand": ad["brand"],
                        "cta": ad.get("cta") or "",
                        "ad_copy": (ad.get("ad_copy") or "")[:240],
                    }
                )
        for d in self.deliveries_all:
            ad = self.ads.get(d["ad_id"])
            if not ad:
                continue
            mp = (ad.get("media_path") or "").replace("\\", "/")
            if not mp:
                continue
            for v in self.video_segs_by_delivery.get(d["delivery_id"], []):
                media_to_segments[mp].append((int(v["segment_start_ms"]), int(v["segment_end_ms"])))
        return media_to_segments, media_to_ads

    def _latest_outcome(self, delivery_id: str, event: str, cutoff: str) -> dict[str, Any] | None:
        rows = [
            o
            for o in self.outcomes_by_delivery.get(delivery_id, [])
            if o["event"] == event and o["reported_on"] <= cutoff
        ]
        if not rows:
            return None
        return max(rows, key=lambda x: (x["reported_on"], x["report_id"]))

    def _latest_funnel_events(self, delivery_id: str, cutoff: str) -> list[dict[str, Any]]:
        by_evt: dict[str, dict[str, Any]] = {}
        for o in self.outcomes_by_delivery.get(delivery_id, []):
            if o["reported_on"] <= cutoff:
                prev = by_evt.get(o["event"])
                if prev is None or (o["reported_on"], o["report_id"]) > (prev["reported_on"], prev["report_id"]):
                    by_evt[o["event"]] = o
        return sorted(by_evt.values(), key=lambda x: (x["stage"], x["event"]))

    def _latest_secondary(self, delivery_id: str, metric: str, cutoff: str) -> dict[str, Any] | None:
        rows = [
            s
            for s in self.secondary_by_delivery.get(delivery_id, [])
            if s["metric"] == metric and s["reported_on"] <= cutoff
        ]
        if not rows:
            return None
        return max(rows, key=lambda x: (x["reported_on"], x["report_id"]))

    def _eval_secondary(
        self, sr: dict[str, Any] | None, metric: str, op: str, limit: float, cutoff: str
    ) -> dict[str, Any]:
        if sr is None:
            return {
                "name": metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": op,
                "limit": limit,
                "meets_limit": None,
            }
        settles = sr.get("settles_on")
        if sr["numerator"] is None or (settles and settles > cutoff):
            return {
                "name": metric,
                "value": None,
                "unit": "percent",
                "status": "pending",
                "operator": op,
                "limit": limit,
                "meets_limit": None,
                "settles_on": settles,
                "report_id": sr["report_id"],
                "reported_on": sr["reported_on"],
            }
        den = sr["denominator"]
        if not den:
            return {
                "name": metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": op,
                "limit": limit,
                "meets_limit": None,
                "report_id": sr["report_id"],
            }
        raw_pct = 100.0 * sr["numerator"] / den
        meets = (raw_pct <= limit) if op == "<=" else (raw_pct >= limit)
        return {
            "name": metric,
            "value": _r2(raw_pct),
            "raw_value": raw_pct,
            "unit": "percent",
            "status": "confirmed",
            "operator": op,
            "limit": limit,
            "meets_limit": meets,
            "numerator": sr["numerator"],
            "denominator": den,
            "window_days": sr["window_days"],
            "report_id": sr["report_id"],
            "reported_on": sr["reported_on"],
        }

    def get_delivery_record(
        self,
        delivery_id: str,
        cutoff: str,
        success_event: str | None = None,
        secondary_metric: str | None = None,
        secondary_op: str = "<=",
        secondary_limit: float = 0.0,
    ) -> dict[str, Any] | None:
        """Retrieve complete delivery, scope, ad, funnel/outcome, and secondary evidence by cutoff."""
        d = self.delivery_by_id.get(delivery_id)
        if not d or d["delivery_date"] > cutoff:
            return None
        scope = self.scope_by_id.get(d["scope_id"], {})
        ad = self.ads.get(d["ad_id"], {})
        all_events = self._latest_funnel_events(delivery_id, cutoff)
        sec_rows = [
            s for s in self.secondary_by_delivery.get(delivery_id, []) if s["reported_on"] <= cutoff
        ]
        # Keep latest per metric
        sec_latest_by_metric: dict[str, dict[str, Any]] = {}
        for s in sec_rows:
            prev = sec_latest_by_metric.get(s["metric"])
            if prev is None or (s["reported_on"], s["report_id"]) > (prev["reported_on"], prev["report_id"]):
                sec_latest_by_metric[s["metric"]] = s

        sec_evaluated = None
        if secondary_metric:
            sec_evaluated = self._eval_secondary(
                sec_latest_by_metric.get(secondary_metric), secondary_metric, secondary_op, secondary_limit, cutoff
            )

        vsegs = [
            {
                "segment_report_id": v["segment_report_id"],
                "window": f"{format_ms(v['segment_start_ms'])}–{format_ms(v['segment_end_ms'])}",
                "segment_start_ms": v["segment_start_ms"],
                "segment_end_ms": v["segment_end_ms"],
                "playbacks_at_start": v["playbacks_at_start"],
                "playbacks_at_end": v["playbacks_at_end"],
                "cta_clicks": v["cta_clicks"],
                "cta_per_100_starts": _r2(
                    100.0 * (v["cta_clicks"] or 0) / v["playbacks_at_start"]
                )
                if v["playbacks_at_start"]
                else None,
                "reported_on": v["reported_on"],
            }
            for v in sorted(
                self.video_segs_by_delivery.get(delivery_id, []),
                key=lambda x: x["segment_start_ms"],
            )
            if v["reported_on"] <= cutoff
        ]

        return {
            "delivery_id": delivery_id,
            "scope_id": d["scope_id"],
            "scope": scope,
            "ad_id": d["ad_id"],
            "ad": ad,
            "delivery_date": d["delivery_date"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "interactions": d["interactions"],
            "video_starts": d["video_starts"],
            "spend_usd": d["spend_usd"],
            "events_by_cutoff": all_events,
            "requested_outcome": self._latest_outcome(delivery_id, success_event, cutoff) if success_event else None,
            "secondary_reports_by_cutoff": list(sec_latest_by_metric.values()),
            "requested_secondary": sec_evaluated,
            "video_segments": vsegs,
        }

    def build_case_evidence(self, req: dict[str, Any], media_inspector: Any = None) -> dict[str, Any]:
        """Build complete case-scoped evidence packet enforcing as_of cutoff."""
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        cutoff = req["as_of"]
        budget = max(0.0, _num(req.get("budget_usd"), 0.0) or 0.0)
        obj = req["objective"]
        event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = _num(req.get("secondary_limit_pct"), 0.0) or 0.0
        req_outcome_val = _num(req.get("outcome_value_usd"))
        req_incentive = _num(req.get("incentive_cost_usd"), 0.0) or 0.0
        question_per_ad_val = _extract_question_per_ad_values(req.get("question", ""))

        brief = self.briefs_by_campaign.get(campaign_id, {})
        scopes = self.scopes_by_case.get(case_id, [])

        # Also check all campaign ads so the agent knows every creative variant in the campaign
        campaign_ads = {
            aid: ad for aid, ad in self.ads.items() if ad["campaign_id"] == campaign_id
        }

        deliveries_detailed: list[dict[str, Any]] = []
        pooled_map: dict[tuple[str, str], dict[str, Any]] = {}
        case_delivery_ids: set[str] = set()
        involved_ad_ids: set[str] = set()

        for s in scopes:
            sid = s["scope_id"]
            is_eligible_scope = int(s.get("eligible") or 0) == 1
            scope_cap = _num(s.get("max_spend_usd"))

            for d in self.deliveries_by_scope.get(sid, []):
                if d["delivery_date"] > cutoff:
                    continue
                did = d["delivery_id"]
                case_delivery_ids.add(did)
                ad = self.ads.get(d["ad_id"], {})
                involved_ad_ids.add(d["ad_id"])
                is_campaign_ad = ad.get("ad_source") == "campaign" and ad.get("campaign_id") == campaign_id

                rec = self.get_delivery_record(
                    did,
                    cutoff,
                    success_event=event,
                    secondary_metric=sec_metric,
                    secondary_op=sec_op,
                    secondary_limit=sec_limit,
                )
                if rec:
                    rec["scope_eligible"] = is_eligible_scope
                    rec["is_campaign_ad"] = is_campaign_ad
                    deliveries_detailed.append(rec)

                # Active ad_limits by cutoff
                lim_rows = sorted(
                    [
                        l
                        for l in self.limits_by_key.get((sid, d["ad_id"]), [])
                        if l["effective_on"] <= cutoff and l["reported_on"] <= cutoff
                    ],
                    key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"]),
                )
                active_lim = lim_rows[-1] if lim_rows else None
                eff_cap: float | None = scope_cap if is_eligible_scope else 0.0
                if active_lim is not None and is_eligible_scope:
                    lim_max = _num(active_lim.get("max_spend_usd"))
                    if lim_max is not None:
                        eff_cap = min(eff_cap, lim_max) if eff_cap is not None else lim_max
                    if active_lim.get("remaining_capacity") == 0:
                        eff_cap = 0.0

                key = (d["ad_id"], sid)
                if key not in pooled_map:
                    pooled_map[key] = {
                        "ad_variant_id": d["ad_id"],
                        "scope_id": sid,
                        "region_or_country": s.get("region") or s.get("country"),
                        "platform": s.get("platform"),
                        "channel": s.get("channel"),
                        "audience": s.get("audience"),
                        "language": s.get("language"),
                        "scope_eligible": is_eligible_scope,
                        "scope_max_spend_usd": s.get("max_spend_usd"),
                        "is_campaign_ad": is_campaign_ad,
                        "ad_source": ad.get("ad_source"),
                        "active_ad_limit": active_lim,
                        "ad_limit_history_by_cutoff": lim_rows,
                        "effective_max_spend_usd": _r2(eff_cap),
                        "deliveries": [],
                        "spend_usd_total": 0.0,
                        "settled_spend_usd": 0.0,
                        "settled_outcomes": 0,
                        "has_pending_outcome": False,
                        "has_unavailable_outcome": False,
                        "pending_outcome_settles_on": [],
                        "outcome_report_ids": [],
                        "sec_num_total": 0,
                        "sec_den_total": 0,
                        "has_pending_secondary": False,
                        "has_unavailable_secondary": False,
                        "pending_secondary_settles_on": [],
                        "secondary_report_ids": [],
                        "video_segments": [],
                    }
                p = pooled_map[key]
                p["deliveries"].append(did)
                p["spend_usd_total"] += float(d["spend_usd"])
                if rec and rec["video_segments"]:
                    p["video_segments"].extend(rec["video_segments"])

                out_r = rec["requested_outcome"] if rec else None
                if out_r is None:
                    p["has_unavailable_outcome"] = True
                elif out_r["count"] is None or (out_r.get("settles_on") and out_r["settles_on"] > cutoff):
                    p["has_pending_outcome"] = True
                    if out_r.get("settles_on"):
                        p["pending_outcome_settles_on"].append(out_r["settles_on"])
                    p["outcome_report_ids"].append(out_r["report_id"])
                else:
                    p["settled_spend_usd"] += float(d["spend_usd"])
                    p["settled_outcomes"] += int(out_r["count"])
                    p["outcome_report_ids"].append(out_r["report_id"])

                sec_ev = rec["requested_secondary"] if rec else None
                if sec_ev is None or sec_ev["status"] == "unavailable":
                    p["has_unavailable_secondary"] = True
                    if sec_ev and sec_ev.get("report_id"):
                        p["secondary_report_ids"].append(sec_ev["report_id"])
                elif sec_ev["status"] == "pending":
                    p["has_pending_secondary"] = True
                    if sec_ev.get("settles_on"):
                        p["pending_secondary_settles_on"].append(sec_ev["settles_on"])
                    if sec_ev.get("report_id"):
                        p["secondary_report_ids"].append(sec_ev["report_id"])
                else:
                    p["sec_num_total"] += int(sec_ev["numerator"])
                    p["sec_den_total"] += int(sec_ev["denominator"])
                    p["secondary_report_ids"].append(sec_ev["report_id"])

        # Finalize pooled primary & secondary metrics for every (ad, scope)
        candidates: list[dict[str, Any]] = []
        for p in pooled_map.values():
            ad_id = p["ad_variant_id"]
            if p["has_pending_outcome"]:
                pri_status = "pending"
                pri_val = None
                q_out = None
            elif p["has_unavailable_outcome"] or p["settled_spend_usd"] <= 0:
                pri_status = "unavailable"
                pri_val = None
                q_out = None
            else:
                q_out = p["settled_outcomes"]
                spend = p["settled_spend_usd"]
                if obj == "cost_per_outcome":
                    if q_out > 0:
                        pri_val = spend / q_out
                        pri_status = "confirmed"
                    else:
                        pri_val = None
                        pri_status = "unavailable"
                    unit = "USD"
                elif obj == "max_confirmed_outcomes":
                    pri_val = float(q_out)
                    pri_status = "confirmed"
                    unit = "outcomes"
                elif obj == "net_value":
                    lim_reason = (p["active_ad_limit"] or {}).get("reason", "")
                    lim_contrib = _extract_ad_limit_contribution(lim_reason)
                    unit_val = question_per_ad_val.get(ad_id)
                    if unit_val is None and lim_contrib is not None:
                        unit_val = lim_contrib - req_incentive
                    elif unit_val is None and req_outcome_val is not None:
                        unit_val = req_outcome_val - req_incentive
                    if unit_val is not None:
                        pri_val = q_out * unit_val - spend
                        pri_status = "confirmed"
                    else:
                        pri_val = None
                        pri_status = "unavailable"
                    unit = "USD"
                else:
                    pri_val = (spend / q_out) if q_out > 0 else None
                    pri_status = "confirmed" if pri_val is not None else "unavailable"
                    unit = "USD"

            if obj == "max_confirmed_outcomes":
                unit = "outcomes"
            else:
                unit = "USD"

            if p["has_pending_secondary"]:
                sec_obj = {
                    "name": sec_metric,
                    "value": None,
                    "unit": "percent",
                    "status": "pending",
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": None,
                    "settles_on": sorted(set(p["pending_secondary_settles_on"])),
                }
            elif p["has_unavailable_secondary"] or p["sec_den_total"] <= 0:
                sec_obj = {
                    "name": sec_metric,
                    "value": None,
                    "unit": "percent",
                    "status": "unavailable",
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": None,
                }
            else:
                raw_sec = 100.0 * p["sec_num_total"] / p["sec_den_total"]
                meets = (raw_sec <= sec_limit) if sec_op == "<=" else (raw_sec >= sec_limit)
                sec_obj = {
                    "name": sec_metric,
                    "value": _r2(raw_sec),
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": meets,
                    "numerator": p["sec_num_total"],
                    "denominator": p["sec_den_total"],
                }

            p["spend_usd_total"] = _r2(p["spend_usd_total"])
            p["qualifying_outcomes"] = q_out
            p["primary"] = {
                "name": obj,
                "value": _r2(pri_val) if obj != "max_confirmed_outcomes" or pri_val is None else int(pri_val),
                "unit": unit,
                "status": pri_status,
            }
            p["secondary"] = sec_obj
            p["can_fund_baseline"] = (
                p["scope_eligible"]
                and p["is_campaign_ad"]
                and (p["effective_max_spend_usd"] is None or p["effective_max_spend_usd"] > 0)
                and pri_status == "confirmed"
                and sec_obj["status"] == "confirmed"
                and sec_obj["meets_limit"] is True
            )
            candidates.append(p)

        # Reconstruct A/B tests touching this case's deliveries
        comp_ids = {
            t["comparison_id"]
            for did in case_delivery_ids
            for t in self.ab_by_delivery.get(did, [])
            if t["reported_on"] <= cutoff
        }
        ab_comparisons: list[dict[str, Any]] = []
        for cid in sorted(comp_ids):
            rows = [t for t in self.ab_by_comparison[cid] if t["reported_on"] <= cutoff]
            arms: dict[str, dict[str, Any]] = {}
            for t in rows:
                aid = t["arm_id"]
                drec = self.get_delivery_record(
                    t["delivery_id"],
                    cutoff,
                    success_event=event,
                    secondary_metric=sec_metric,
                    secondary_op=sec_op,
                    secondary_limit=sec_limit,
                )
                arm = arms.setdefault(
                    aid,
                    {
                        "arm_id": aid,
                        "deliveries": [],
                        "ad_ids": set(),
                        "scope_ids": set(),
                        "spend_usd": 0.0,
                        "outcomes": 0,
                        "has_pending_outcome": False,
                        "sec_num": 0,
                        "sec_den": 0,
                        "has_pending_secondary": False,
                        "assignment_method": t["assignment_method"],
                        "changed_element": t["changed_element"],
                        "held_fixed": t["held_fixed"],
                        "reported_on": t["reported_on"],
                    },
                )
                arm["deliveries"].append(t["delivery_id"])
                if drec:
                    arm["ad_ids"].add(drec["ad_id"])
                    arm["scope_ids"].add(drec["scope_id"])
                    arm["spend_usd"] += float(drec["spend_usd"])
                    out_r = drec["requested_outcome"]
                    if not out_r or out_r["count"] is None or (out_r.get("settles_on") and out_r["settles_on"] > cutoff):
                        arm["has_pending_outcome"] = True
                    else:
                        arm["outcomes"] += int(out_r["count"])
                    sec_r = drec["requested_secondary"]
                    if not sec_r or sec_r["status"] != "confirmed":
                        arm["has_pending_secondary"] = True
                    else:
                        arm["sec_num"] += int(sec_r["numerator"])
                        arm["sec_den"] += int(sec_r["denominator"])

            arms_out = []
            for aid in sorted(arms):
                a = arms[aid]
                cpo = _r2(a["spend_usd"] / a["outcomes"]) if (not a["has_pending_outcome"] and a["outcomes"] > 0) else None
                sec_pct = _r2(100.0 * a["sec_num"] / a["sec_den"]) if (not a["has_pending_secondary"] and a["sec_den"] > 0) else None
                meets = None
                if sec_pct is not None:
                    raw_s = 100.0 * a["sec_num"] / a["sec_den"]
                    meets = (raw_s <= sec_limit) if sec_op == "<=" else (raw_s >= sec_limit)
                arms_out.append(
                    {
                        "arm_id": aid,
                        "deliveries": a["deliveries"],
                        "ad_ids": sorted(a["ad_ids"]),
                        "scope_ids": sorted(a["scope_ids"]),
                        "spend_usd": _r2(a["spend_usd"]),
                        "qualifying_outcomes": None if a["has_pending_outcome"] else a["outcomes"],
                        "cost_per_outcome_usd": cpo,
                        "secondary_rate_pct": sec_pct,
                        "secondary_numerator": None if a["has_pending_secondary"] else a["sec_num"],
                        "secondary_denominator": None if a["has_pending_secondary"] else a["sec_den"],
                        "meets_secondary_limit": meets,
                        "assignment_method": a["assignment_method"],
                        "changed_element": a["changed_element"],
                        "held_fixed": a["held_fixed"],
                        "reported_on": a["reported_on"],
                    }
                )
            ab_comparisons.append({"comparison_id": cid, "arms": arms_out})

        # Extract any referenced delivery_XXX or ad_XXX in the question
        referenced_deliveries: list[dict[str, Any]] = []
        for did in sorted(set(re.findall(r"\bdelivery_\d+\b", req.get("question", "")))):
            if did not in case_delivery_ids:
                drec = self.get_delivery_record(
                    did,
                    cutoff,
                    success_event=event,
                    secondary_metric=sec_metric,
                    secondary_op=sec_op,
                    secondary_limit=sec_limit,
                )
                if drec:
                    referenced_deliveries.append(drec)
                    involved_ad_ids.add(drec["ad_id"])
        for aid in sorted(set(re.findall(r"\bad_\d+\b", req.get("question", "")))):
            if aid in self.ads:
                involved_ad_ids.add(aid)

        # Attach creative copy, CTA, and VLM summaries for all involved campaign & referenced ads
        creatives: dict[str, Any] = {}
        for aid in sorted(involved_ad_ids | set(campaign_ads)):
            ad = self.ads.get(aid)
            if not ad:
                continue
            mp = (ad.get("media_path") or "").replace("\\", "/")
            media_info = media_inspector.get_summary(mp) if (media_inspector and mp) else {"media_path": mp}
            creatives[aid] = {
                "ad_id": aid,
                "ad_source": ad["ad_source"],
                "brand": ad["brand"],
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": mp,
                "media_inspection": media_info,
            }

        return {
            "request": {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "question": req["question"],
                "as_of": cutoff,
                "decision_deadline": req.get("decision_deadline"),
                "budget_usd": budget,
                "objective": obj,
                "success_event": event,
                "outcome_value_usd": req_outcome_val,
                "incentive_cost_usd": req_incentive if req.get("incentive_cost_usd") else None,
                "secondary_metric": sec_metric,
                "secondary_operator": sec_op,
                "secondary_limit_pct": sec_limit,
            },
            "campaign_brief": brief,
            "scopes": scopes,
            "candidates": candidates,
            "deliveries_detailed": deliveries_detailed,
            "ab_comparisons": ab_comparisons,
            "referenced_deliveries": referenced_deliveries,
            "creatives": creatives,
        }

    def verify_and_reconcile_plan(
        self, plan: dict[str, Any], req: dict[str, Any], evidence: dict[str, Any]
    ) -> dict[str, Any]:
        """Deterministically verify hard schema, eligibility, caps, secondary limits, and budget math."""
        errors: list[str] = []
        warnings: list[str] = []

        budget = max(0.0, _num(req.get("budget_usd"), 0.0) or 0.0)
        cutoff = req["as_of"]
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]

        # Map candidates by (ad_id, scope_id)
        cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in evidence["candidates"]}
        scope_map = {s["scope_id"]: s for s in evidence["scopes"]}

        allocs = plan.get("allocations_json")
        dmetrics = plan.get("decision_metrics_json")
        crecs = plan.get("creative_recommendations_json")
        comps = plan.get("comparisons_json")
        evrefs = plan.get("evidence_refs_json")
        rationale = plan.get("rationale")

        for field_name, val in [
            ("allocations_json", allocs),
            ("decision_metrics_json", dmetrics),
            ("creative_recommendations_json", crecs),
            ("comparisons_json", comps),
            ("evidence_refs_json", evrefs),
        ]:
            if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                errors.append(f"{field_name} must be a JSON array of objects.")

        if not isinstance(rationale, str) or not rationale.strip():
            errors.append("rationale must be a non-empty string.")

        if errors:
            return {"valid": False, "errors": errors, "warnings": warnings}

        total_spend = 0.0
        spend_by_scope: dict[str, float] = defaultdict(float)
        spend_by_pair: dict[tuple[str, str], float] = defaultdict(float)

        for idx, a in enumerate(allocs):
            aid = a.get("ad_variant_id")
            sc = a.get("scope")
            sid = sc.get("scope_id") if isinstance(sc, dict) else None
            amt = _num(a.get("allocation_usd"))
            if not aid or not sid or amt is None:
                errors.append(f"allocations_json[{idx}] missing ad_variant_id, scope.scope_id, or numeric allocation_usd.")
                continue
            if amt < 0:
                errors.append(f"allocations_json[{idx}] has negative allocation_usd={amt}.")
                continue
            if amt == 0:
                warnings.append(f"allocations_json[{idx}] has zero allocation_usd; omit $0 allocations.")

            ad = self.ads.get(aid)
            if not ad or ad["campaign_id"] != campaign_id or ad["ad_source"] != "campaign":
                errors.append(f"allocations_json[{idx}] uses non-campaign or peer ad {aid}.")
            s = scope_map.get(sid)
            if not s or s.get("case_id") != case_id or int(s.get("eligible") or 0) != 1:
                errors.append(f"allocations_json[{idx}] uses ineligible or foreign scope {sid}.")

            cand = cand_map.get((aid, sid))
            if cand is None:
                errors.append(f"allocations_json[{idx}] ({aid}, {sid}) has no delivery evidence by {cutoff}.")
            else:
                if cand["primary"]["status"] not in ("confirmed", "projected"):
                    errors.append(
                        f"allocations_json[{idx}] ({aid}, {sid}) has primary status {cand['primary']['status']} (not confirmed)."
                    )
                if cand["secondary"]["status"] != "confirmed" or cand["secondary"]["meets_limit"] is not True:
                    errors.append(
                        f"allocations_json[{idx}] ({aid}, {sid}) failed or unconfirmed secondary check ({cand['secondary']})."
                    )
                eff_cap = cand.get("effective_max_spend_usd")
                if eff_cap is not None and amt > eff_cap + 0.011:
                    errors.append(
                        f"allocations_json[{idx}] ({aid}, {sid}) allocation ${amt} exceeds effective cap ${eff_cap}."
                    )

            total_spend += amt
            spend_by_scope[sid] += amt
            spend_by_pair[(aid, sid)] += amt

        for sid, s_tot in spend_by_scope.items():
            s = scope_map.get(sid)
            if s and s.get("max_spend_usd") is not None and s_tot > float(s["max_spend_usd"]) + 0.011:
                errors.append(f"Scope {sid} total allocation ${s_tot:.2f} exceeds scope cap ${s['max_spend_usd']}.")

        if total_spend > budget + 0.011:
            errors.append(f"Total allocation ${total_spend:.2f} exceeds request budget ${budget:.2f}.")

        expected_unalloc = round(max(0.0, budget - total_spend), 2)
        given_unalloc = _num(plan.get("unallocated_budget_usd"))
        if given_unalloc is None or abs(given_unalloc - expected_unalloc) > 0.021:
            warnings.append(
                f"unallocated_budget_usd adjusted from {given_unalloc} to {expected_unalloc} to reconcile budget."
            )
            plan["unallocated_budget_usd"] = expected_unalloc

        # Check decision_metrics_json structure & pending/zero rules
        valid_statuses = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
        for idx, dm in enumerate(dmetrics):
            for role in ("primary", "secondary"):
                m = dm.get(role)
                if not isinstance(m, dict):
                    errors.append(f"decision_metrics_json[{idx}] missing {role} object.")
                    continue
                st = m.get("status")
                if st not in valid_statuses:
                    errors.append(f"decision_metrics_json[{idx}].{role}.status invalid: {st}")
                if st in ("pending", "unavailable") and m.get("value") is not None:
                    errors.append(f"decision_metrics_json[{idx}].{role}.value must be null when status={st}.")
                if role == "secondary" and st in ("pending", "unavailable") and m.get("meets_limit") is not None:
                    errors.append(f"decision_metrics_json[{idx}].secondary.meets_limit must be null when status={st}.")

        # Check comparisons_json structure
        valid_comp_ids = {c["comparison_id"] for c in evidence["ab_comparisons"]}
        for idx, cp in enumerate(comps):
            st = cp.get("status")
            if st not in ("analyzed", "proposed"):
                errors.append(f"comparisons_json[{idx}].status must be 'analyzed' or 'proposed', got {st}.")
            for k in ("arms", "varied", "held_fixed"):
                v = cp.get(k)
                if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
                    errors.append(f"comparisons_json[{idx}].{k} must be a list of strings.")
            if st == "analyzed":
                if cp.get("comparison_id") not in valid_comp_ids:
                    warnings.append(f"comparisons_json[{idx}] comparison_id {cp.get('comparison_id')} not in case ab_tests.")
            elif st == "proposed":
                if cp.get("comparison_id") is not None:
                    errors.append(f"comparisons_json[{idx}] proposed test must have comparison_id: null.")
                if "estimated_cost_usd" in cp and "available_for_test_usd" in cp:
                    est = _num(cp["estimated_cost_usd"])
                    avail = _num(cp["available_for_test_usd"])
                    if avail is not None and abs(avail - expected_unalloc) > 0.021:
                        warnings.append(
                            f"comparisons_json[{idx}].available_for_test_usd ({avail}) differs from unallocated ({expected_unalloc})."
                        )
                    if est is not None and avail is not None and "fits_budget" in cp:
                        expected_fit = est <= avail + 0.011
                        if cp["fits_budget"] is not expected_fit:
                            errors.append(
                                f"comparisons_json[{idx}].fits_budget={cp['fits_budget']} contradicts est={est} vs avail={avail}."
                            )

        if not evrefs:
            errors.append("evidence_refs_json must not be empty.")
        else:
            for idx, ev in enumerate(evrefs):
                if not ev.get("source_id") or not ev.get("detail"):
                    errors.append(f"evidence_refs_json[{idx}] must have non-empty source_id and detail.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "expected_unallocated_budget_usd": expected_unalloc,
            "total_allocated_usd": round(total_spend, 2),
        }
