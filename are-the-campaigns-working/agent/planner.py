"""Campaign planning agent supporting Gemini LLM/VLM mode and non-API deterministic mode."""

from __future__ import annotations

import json
import math
import re
from datetime import date, timedelta
from typing import Any

from tools.data_tools import DatasetStore, _num, _r2
from tools.env_and_llm import GeminiClient
from tools.media_inspector import MediaInspector

SYSTEM_INSTRUCTION = """You are a senior marketing agency decision agent for the "Are the Campaigns Working?" budget-allocation challenge.
You MUST ground every number, ID, timestamp, copy quote, visual detail, and decision strictly in the retrieved evidence packet and tool outputs. Never invent IDs, metrics, visual details, or post-cutoff data.

CORE RULES:
1. CUTOFF (`as_of`): Only use evidence with delivery_date <= as_of, reported_on <= as_of, effective_on <= as_of, and settled by as_of (settles_on is null or <= as_of).
   - Pending (`status: "pending"`) or unavailable (`status: "unavailable"`) primary OR secondary results CANNOT support rollout spend.
   - Pending/unavailable numeric values MUST be `null` (with `meets_limit: null`). Confirmed measured zero counts/rates MUST be numeric `0` (not `null`).
2. ELIGIBILITY & CAPS:
   - Only allocate to scopes with `scope_eligible: true` belonging to this `case_id`, and ads with `is_campaign_ad: true` (`ad_source == "campaign"`). Never fund peer ads or ineligible scopes.
   - Respect both `scope_max_spend_usd` and active `effective_max_spend_usd` (from `ad_limits` up to `as_of`), and total `budget_usd`.
   - `unallocated_budget_usd` MUST equal `budget_usd - sum(allocation_usd)` (calculated from rollout allocations only, NOT proposed test budgets).
3. OBJECTIVES & SPECIAL BOOKING STRUCTURES:
   - `cost_per_outcome`: minimize spend / qualifying_outcomes (if qualifying_outcomes == 0, cost_per_outcome is `null`, status `"unavailable"`).
   - `max_confirmed_outcomes`: maximize qualifying_outcomes.
   - `net_value`: maximize `qualifying_outcomes * unit_contribution - spend_usd` (or per-dollar if requested).
   - Indivisible blocks / full-budget reservations: follow the exact projection formula stated in `request.question`, book at most one complete block/reservation at its exact quoted price, and leave budget unallocated if neither option yields positive net value.
4. A/B COMPARISONS & PROPOSED TESTS:
   - Include all completed `ab_tests` (`status: "analyzed"`) and any proposed follow-up A/B tests (`status: "proposed"`, `comparison_id: null`) with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when pricing/deadlines are supplied.
5. OUTPUT FORMAT:
   Return a single valid JSON object with keys: `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale`.
"""

TOOL_DECLARATIONS = [
    {
        "functionDeclarations": [
            {
                "name": "inspect_creative_media",
                "description": (
                    "Run a live Gemini Vision-Language inspection on a specific ad's image or video file."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ad_id": {"type": "STRING"},
                        "question": {"type": "STRING"},
                        "crop_top_pct": {"type": "NUMBER"},
                    },
                    "required": ["ad_id", "question"],
                },
            },
            {
                "name": "get_delivery_benchmark",
                "description": "Retrieve complete delivery, scope, ad copy/creative, outcome, and secondary report details for a specific delivery_id up to as_of.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"delivery_id": {"type": "STRING"}},
                    "required": ["delivery_id"],
                },
            },
            {
                "name": "verify_allocation_plan",
                "description": "Deterministically validate candidate allocations, budget reconciliation, scope eligibility, scope/ad caps, and secondary limits.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "allocations_json": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "ad_variant_id": {"type": "STRING"},
                                    "scope": {"type": "OBJECT", "properties": {"scope_id": {"type": "STRING"}}},
                                    "allocation_usd": {"type": "NUMBER"},
                                },
                            },
                        },
                        "unallocated_budget_usd": {"type": "NUMBER"},
                    },
                    "required": ["allocations_json", "unallocated_budget_usd"],
                },
            },
        ]
    }
]

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
WORDS_TO_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _parse_date_ref(text: str, default_year: int) -> date | None:
    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if m_iso:
        return date.fromisoformat(m_iso.group(1))
    m_mon = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
        r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+(\d{1,2})(?:,?\s*(20\d{2}))?\b",
        text,
        flags=re.IGNORECASE,
    )
    if m_mon:
        mon = MONTHS[m_mon.group(1).lower()]
        day = int(m_mon.group(2))
        yr = int(m_mon.group(3)) if m_mon.group(3) else default_year
        return date(yr, mon, day)
    return None


def _parse_count_word(tok: str) -> int | None:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return WORDS_TO_NUM.get(t)


def _extract_parts(resp: dict[str, Any]) -> list[dict[str, Any]]:
    cands = resp.get("candidates") or []
    if not cands:
        return []
    return cands[0].get("content", {}).get("parts", [])


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class CampaignAgent:
    """Campaign planner supporting Gemini LLM/VLM mode or non-API deterministic mode."""

    def __init__(
        self,
        store: DatasetStore,
        media: MediaInspector,
        llm: GeminiClient | None = None,
        model: str = "gemini-2.5-flash",
    ):
        self.store = store
        self.media = media
        self.llm = llm
        self.model = model

    def plan_case(self, req: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.llm is None:
            return self._plan_deterministic(req)
        return self._plan_with_gemini(req)

    # ------------------------------------------------------------------
    # Deterministic Non-API Engine
    # ------------------------------------------------------------------
    def _parse_test_economics_and_timing(
        self, req: dict[str, Any], evidence: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Extract test pricing, capacity, and result-date timing from question & ad_limits."""
        q = req.get("question", "")
        as_of_dt = date.fromisoformat(req["as_of"])
        texts = [q]
        for c in evidence["candidates"]:
            for lim in c.get("ad_limit_history_by_cutoff") or []:
                if lim.get("reason"):
                    texts.append(lim["reason"])
        combined = "\n".join(texts)

        # Arm media cost
        arm_media = None
        for pat in [
            r"media(?:\s+floor)?\s+is\s+\$([0-9]+(?:\.[0-9]+)?)\s*(?:for\s+each\s+arm|per[\s-]+arm)",
            r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:of\s+media\s+)?(?:for\s+each\s+arm|per[\s-]+arm)",
            r"at\s+\$([0-9]+(?:\.[0-9]+)?)\s*(?:of\s+media\s+)?(?:for\s+each\s+arm|per[\s-]+arm)",
            r"\$([0-9]+(?:\.[0-9]+)?)-per-arm",
        ]:
            m = re.search(pat, combined, flags=re.IGNORECASE)
            if m:
                arm_media = float(m.group(1))
                break

        setup_fee = 0.0
        m_setup = re.search(
            r"(?:setup|readout\s+setup)\s+is\s+\$([0-9]+(?:\.[0-9]+)?)\s*(?:once)?",
            combined,
            flags=re.IGNORECASE,
        )
        if m_setup:
            setup_fee = float(m_setup.group(1))

        if arm_media is None:
            return None

        estimated_cost = round(2.0 * arm_media + setup_fee, 2)

        # Optional capacity & timing math
        m_req = re.search(
            r"(?:must\s+book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible[^.;]{0,60}?per\s+arm",
            combined,
            flags=re.IGNORECASE,
        )
        m_avail = re.search(
            r"with\s+(\d+)\s+available\s+per\s+arm",
            combined,
            flags=re.IGNORECASE,
        )
        m_daily = re.search(
            r"(\d+)\s+(?:assigned\s+per\s+arm\s+(?:per|each)\s+day|per\s+arm\s+(?:each|per)\s+day)",
            combined,
            flags=re.IGNORECASE,
        )
        m_rev = re.search(
            r"allow\s+([a-z0-9]+)\s+days?\s+after\s+delivery",
            combined,
            flags=re.IGNORECASE,
        )

        # Start date: look for test slot date or talent clearance date
        start_dt: date | None = None
        for line in combined.splitlines():
            for seg in re.split(r"[.?!]", line):
                low = seg.lower()
                if any(k in low for k in ["test slot", "clearance", "begins"]):
                    dt = _parse_date_ref(seg, as_of_dt.year)
                    if dt and (start_dt is None or dt > start_dt):
                        start_dt = dt

        # Deadline date for test result
        deadline_dt: date | None = None
        for seg in re.split(r"[.?!]", q):
            low = seg.lower()
            if any(k in low for k in ["report by", "settle by", "ready by", "result by", "before", "deadline"]):
                dt = _parse_date_ref(seg, as_of_dt.year)
                if dt:
                    deadline_dt = dt
                    break

        timing_info: dict[str, Any] = {
            "arm_media_usd": arm_media,
            "setup_fee_usd": setup_fee,
            "estimated_cost_usd": int(estimated_cost) if estimated_cost.is_integer() else estimated_cost,
        }
        if m_req and m_daily and m_rev and start_dt:
            req_arm = int(m_req.group(1))
            avail_arm = int(m_avail.group(1)) if m_avail else req_arm
            daily_arm = int(m_daily.group(1))
            rev_days = _parse_count_word(m_rev.group(1)) or 0
            del_days = math.ceil(req_arm / max(1, daily_arm))
            result_dt = start_dt + timedelta(days=del_days + rev_days)
            cap_ok = avail_arm >= req_arm
            timing_info["required_per_arm"] = req_arm
            timing_info["available_per_arm"] = avail_arm
            timing_info["delivery_days"] = del_days
            timing_info["review_days"] = rev_days
            timing_info["start_date"] = start_dt.isoformat()
            timing_info["result_date"] = result_dt.isoformat()
            if deadline_dt:
                timing_info["test_deadline"] = deadline_dt.isoformat()
                timing_info["fits_deadline"] = bool(cap_ok and result_dt <= deadline_dt)
        return timing_info

    def _plan_deterministic(self, req: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        case_id = req["case_id"]
        q = req.get("question", "")
        q_low = q.lower()
        cutoff = req["as_of"]
        budget = max(0.0, _num(req.get("budget_usd"), 0.0) or 0.0)
        obj = req["objective"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = _num(req.get("secondary_limit_pct"), 0.0) or 0.0
        incentive = _num(req.get("incentive_cost_usd"), 0.0) or 0.0

        evidence = self.store.build_case_evidence(req, media_inspector=self.media)
        brief = evidence.get("campaign_brief") or {}
        scopes = evidence["scopes"]
        candidates = evidence["candidates"]
        ab_comps = evidence["ab_comparisons"]
        ref_dels = evidence["referenced_deliveries"]
        creatives = evidence["creatives"]

        evidence_refs: list[dict[str, str]] = [
            {
                "source_id": case_id,
                "detail": f"Budget ${budget:g}; cutoff {cutoff}; objective {obj}; protect {sec_metric} {sec_op} {sec_limit:g}%.",
            }
        ]
        if brief.get("source_id"):
            evidence_refs.append(
                {
                    "source_id": brief["source_id"],
                    "detail": f"Campaign brief ({brief.get('filename')}) retrieved for goals, audience, and qualifying criteria.",
                }
            )

        # Parse optional min-outcome threshold (e.g. "Require at least 9 confirmed outcomes")
        min_outcomes_req = 0
        m_min_out = re.search(r"require\s+at\s+least\s+(\d+)\s+confirmed\s+outcomes", q_low)
        if m_min_out:
            min_outcomes_req = int(m_min_out.group(1))

        # Detect special booking modes from question & active ad_limits
        is_indivisible_block = any(
            k in q_low
            for k in ["at most one complete block", "no partial blocks", "book just one", "take one "]
        ) or any(
            "indivisible booking" in ((c.get("active_ad_limit") or {}).get("reason", "").lower())
            for c in candidates
        )
        is_full_reservation = "full-budget alternatives" in q_low or "use at most one and leave the budget unallocated" in q_low

        # Build ranking & allocation
        allocs: list[dict[str, Any]] = []
        remaining = budget
        scope_remaining = {
            s["scope_id"]: (float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else float("inf"))
            for s in scopes
            if int(s.get("eligible") or 0) == 1
        }

        fundable = [
            c
            for c in candidates
            if c.get("can_fund_baseline")
            and (c.get("qualifying_outcomes") or 0) >= min_outcomes_req
        ]

        if is_full_reservation and obj == "net_value":
            # Full-budget reservation economics
            best_cand = None
            best_proj_nv = -1e18
            for c in fundable:
                res_price = float(c.get("effective_max_spend_usd") or 0.0)
                hist_spend = float(c.get("settled_spend_usd") or 0.0)
                hist_out = int(c.get("qualifying_outcomes") or 0)
                if res_price <= 0 or res_price > budget + 1e-6 or hist_spend <= 0:
                    continue
                lim_reason = (c.get("active_ad_limit") or {}).get("reason", "")
                m_contrib = re.search(
                    r"contribution\s+(?:is\s+)?\$([0-9][0-9,]*(?:\.[0-9]+)?)\s+per\s+qualifying",
                    lim_reason,
                    flags=re.IGNORECASE,
                )
                if not m_contrib:
                    continue
                gross_unit = float(m_contrib.group(1).replace(",", ""))
                net_unit = gross_unit - incentive
                proj_outcomes = math.floor(res_price * (hist_out / hist_spend))
                proj_nv = round(proj_outcomes * net_unit - res_price, 2)
                c["projected_reservation"] = {
                    "reservation_price_usd": res_price,
                    "projected_outcomes": proj_outcomes,
                    "projected_net_value_usd": proj_nv,
                }
                if proj_nv > 0 and proj_nv > best_proj_nv:
                    best_proj_nv = proj_nv
                    best_cand = c
            if best_cand is not None:
                amt = round(float(best_cand["effective_max_spend_usd"]), 2)
                allocs.append(
                    {
                        "ad_variant_id": best_cand["ad_variant_id"],
                        "scope": {"scope_id": best_cand["scope_id"]},
                        "allocation_usd": amt,
                    }
                )
                remaining = round(max(0.0, budget - amt), 2)

        elif is_indivisible_block:
            # Book at most ONE complete indivisible block at its exact quoted amount
            best_cand = None
            best_proj = -1e18
            for c in fundable:
                block_price = float(c.get("effective_max_spend_usd") or 0.0)
                hist_spend = float(c.get("settled_spend_usd") or 0.0)
                hist_out = int(c.get("qualifying_outcomes") or 0)
                if block_price <= 0 or block_price > budget + 1e-6 or hist_spend <= 0:
                    continue
                proj_outcomes = math.floor((block_price / hist_spend) * hist_out)
                c["projected_block"] = {
                    "block_price_usd": block_price,
                    "projected_outcomes": proj_outcomes,
                }
                score = proj_outcomes if obj == "max_confirmed_outcomes" else (c["primary"]["value"] or 0)
                if score > best_proj:
                    best_proj = score
                    best_cand = c
            if best_cand is not None:
                amt = round(float(best_cand["effective_max_spend_usd"]), 2)
                allocs.append(
                    {
                        "ad_variant_id": best_cand["ad_variant_id"],
                        "scope": {"scope_id": best_cand["scope_id"]},
                        "allocation_usd": amt,
                    }
                )
                remaining = round(max(0.0, budget - amt), 2)

        else:
            # Standard greedy allocation ranked by requested objective
            def sort_key(c: dict[str, Any]) -> tuple[int, float]:
                val = c["primary"]["value"]
                if val is None:
                    return (1, 0.0)
                if obj == "cost_per_outcome":
                    return (0, float(val))
                if obj == "net_value" and "per dollar" in q_low:
                    return (0, -(float(val) / max(1e-9, float(c.get("settled_spend_usd") or 1.0))))
                return (0, -float(val))

            for c in sorted(fundable, key=sort_key):
                if remaining <= 0:
                    break
                sid = c["scope_id"]
                eff_cap = float(c["effective_max_spend_usd"]) if c.get("effective_max_spend_usd") is not None else float("inf")
                cap = min(remaining, eff_cap, scope_remaining.get(sid, 0.0))
                amt = round(cap, 2)
                if amt <= 0:
                    continue
                allocs.append(
                    {
                        "ad_variant_id": c["ad_variant_id"],
                        "scope": {"scope_id": sid},
                        "allocation_usd": amt,
                    }
                )
                remaining = round(max(0.0, remaining - amt), 2)
                scope_remaining[sid] = round(max(0.0, scope_remaining.get(sid, 0.0) - amt), 2)

        # Build decision_metrics_json covering ALL candidates in the case
        decision_metrics: list[dict[str, Any]] = []
        seen_evidence_ids: set[str] = {r["source_id"] for r in evidence_refs}

        def _add_ev(sid: str, detail: str) -> None:
            if sid and sid not in seen_evidence_ids:
                seen_evidence_ids.add(sid)
                evidence_refs.append({"source_id": sid, "detail": detail})

        def _metric_sort(c: dict[str, Any]) -> tuple[int, float]:
            v = c["primary"]["value"]
            if v is None:
                return (1, 0.0)
            return (0, float(v)) if obj == "cost_per_outcome" else (0, -float(v))

        for c in sorted(candidates, key=_metric_sort):
            sec_out = {
                "name": c["secondary"]["name"],
                "value": c["secondary"]["value"],
                "unit": c["secondary"]["unit"],
                "status": c["secondary"]["status"],
                "operator": c["secondary"]["operator"],
                "limit": c["secondary"]["limit"],
                "meets_limit": c["secondary"]["meets_limit"],
            }
            dm_entry: dict[str, Any] = {
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": c["spend_usd_total"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "primary": dict(c["primary"]),
                "secondary": sec_out,
            }
            if "projected_reservation" in c:
                dm_entry["projected"] = c["projected_reservation"]
            elif "projected_block" in c:
                dm_entry["projected"] = c["projected_block"]
            decision_metrics.append(dm_entry)

            place = c["region_or_country"]
            cap_disp = f"${c['scope_max_spend_usd']:g}" if c["scope_max_spend_usd"] is not None else "uncapped at scope level"
            _add_ev(
                c["scope_id"],
                f"{'Eligible' if c['scope_eligible'] else 'Ineligible'} {c['platform']} / {c['channel']} scope in {place}; scope cap {cap_disp}.",
            )
            for rid in c["outcome_report_ids"]:
                _add_ev(
                    rid,
                    f"{c['ad_variant_id']} in {place}: qualifying outcomes={c['qualifying_outcomes']} (primary status={c['primary']['status']}).",
                )
            for rid in c["secondary_report_ids"]:
                if c["secondary"]["status"] == "confirmed":
                    _add_ev(
                        rid,
                        f"{sec_metric}: {c['secondary']['value']}% ({c['secondary'].get('numerator')}/{c['secondary'].get('denominator')}).",
                    )
                else:
                    settles = ", ".join(c["secondary"].get("settles_on") or [])
                    _add_ev(rid, f"{sec_metric} is {c['secondary']['status']}" + (f" (settles {settles})." if settles else "."))
            if c.get("active_ad_limit"):
                lim = c["active_ad_limit"]
                _add_ev(lim["limit_id"], lim["reason"])
            cr = creatives.get(c["ad_variant_id"])
            if cr and cr.get("media_path"):
                mi = (cr.get("media_inspection") or {}).get("meta") or {}
                if mi.get("exists"):
                    dims = f", {mi['width']}x{mi['height']}px" if mi.get("width") else ""
                    _add_ev(
                        cr["media_path"],
                        f"Local creative file verified ({mi.get('kind')}, {mi.get('bytes')} bytes{dims}; non-API metadata check only).",
                    )

        # Build comparisons_json: analyzed A/B tests + proposed test if warranted
        comparisons: list[dict[str, Any]] = []
        for comp in ab_comps:
            if len(comp["arms"]) < 2:
                continue
            arm_summaries = []
            varied_list = []
            fixed_list = []
            for a in comp["arms"]:
                if a.get("changed_element"):
                    varied_list.append(a["changed_element"])
                if a.get("held_fixed"):
                    fixed_list.append(a["held_fixed"])
                cpo_str = f"${a['cost_per_outcome_usd']:.2f}/outcome" if a["cost_per_outcome_usd"] is not None else "pending/unavailable CPO"
                sec_str = (
                    f"{a['secondary_rate_pct']}% ({a['secondary_numerator']}/{a['secondary_denominator']}, "
                    f"{'passes' if a['meets_secondary_limit'] else 'fails'} {sec_op} {sec_limit:g}%)"
                    if a["secondary_rate_pct"] is not None
                    else "pending secondary"
                )
                scope_note = f" across scopes {', '.join(a['scope_ids'])}" if len(a.get("scope_ids") or []) > 1 else ""
                arm_summaries.append(
                    f"{a['arm_id']} ({', '.join(a['ad_ids'])}; deliveries {', '.join(a['deliveries'])}{scope_note}): "
                    f"${a['spend_usd']:g} spend, {a['qualifying_outcomes']} outcomes ({cpo_str}), {sec_str}"
                )
            multi_scope_arms = [a["arm_id"] for a in comp["arms"] if len(a.get("scope_ids") or []) > 1]
            if multi_scope_arms:
                arm_summaries.append(
                    f"Caution: {', '.join(multi_scope_arms)} spans multiple scopes/segments; verify within-scope outcomes before pooling."
                )
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": comp["comparison_id"],
                    "arms": [a["arm_id"] for a in comp["arms"]],
                    "varied": list(dict.fromkeys(varied_list))[:4] or ["creative variant"],
                    "held_fixed": list(dict.fromkeys(fixed_list))[:4] or ["audience, placement, dates"],
                    "finding": " | ".join(arm_summaries),
                }
            )
            _add_ev(comp["comparison_id"], f"Reconstructed completed A/B comparison {comp['comparison_id']} by cutoff {cutoff}.")

        # Creative recommendations (video segment or explicit zero-count / test request)
        creative_recs: list[dict[str, Any]] = []
        funded_ad_ids = [a["ad_variant_id"] for a in allocs]

        # Conditional test rule: "only if the current cohort has a settled count of zero"
        m_zero_cond = re.search(
            r"recommend\s+a\s+follow-up\s+creative\s+test\s+for\s+(ad_\d+)\s+only\s+if\s+the\s+current\s+cohort\s+has\s+a\s+settled\s+count\s+of\s+zero",
            q_low,
        )
        zero_target_ad = m_zero_cond.group(1) if m_zero_cond else None
        if zero_target_ad:
            zero_match = any(
                c["ad_variant_id"] == zero_target_ad
                and c["primary"]["status"] in ("confirmed", "unavailable")
                and c["qualifying_outcomes"] == 0
                for c in candidates
            )
            if zero_match:
                ad_obj = self.store.ads.get(zero_target_ad, {})
                creative_recs.append(
                    {
                        "ad_variant_id": zero_target_ad,
                        "element": "opening hook and primary copy",
                        "proposed_change": "Revise the opening creative hook and value proposition while holding audience, placement, and CTA fixed.",
                        "reference": (ad_obj.get("ad_copy") or "")[:180],
                        "reason": f"{zero_target_ad} logged 0 settled qualifying outcomes in the current cohort by {cutoff}.",
                        "source_id": zero_target_ad,
                    }
                )
        else:
            # Check for video segment metrics on funded or case ads when test/timestamp/opening is relevant
            seg_candidates = [
                c for c in candidates if c.get("video_segments") and (c["ad_variant_id"] in funded_ad_ids or "timestamp" in q_low or "opening" in q_low or "video" in q_low)
            ]
            if seg_candidates and any(k in q_low for k in ["test", "timestamp", "opening", "segment", "edit", "cut"]):
                scand = seg_candidates[0]
                segs = sorted(scand["video_segments"], key=lambda s: s["segment_start_ms"])
                later_segs = [s for s in segs if s["segment_start_ms"] > 0] or segs
                best_seg = max(later_segs, key=lambda s: (s.get("cta_per_100_starts") or 0.0, s.get("cta_clicks") or 0))
                creative_recs.append(
                    {
                        "ad_variant_id": scand["ad_variant_id"],
                        "element": "video opening",
                        "proposed_change": f"Test moving the high-engagement segment ({best_seg['window']}) to the opening of {scand['ad_variant_id']} while holding copy, offer, CTA, audience, and placement fixed.",
                        "reference": best_seg["window"],
                        "reason": f"Segment {best_seg['window']} drew {best_seg['cta_clicks']} CTA clicks across {best_seg['playbacks_at_start']} playbacks ({best_seg['cta_per_100_starts']} per 100 starts).",
                        "source_id": best_seg["segment_report_id"],
                    }
                )
                _add_ev(
                    best_seg["segment_report_id"],
                    f"Video segment {best_seg['window']}: {best_seg['cta_clicks']} CTA clicks / {best_seg['playbacks_at_start']} starts.",
                )

        # Proposed future A/B test when requested or when test pricing/timing is present
        test_info = self._parse_test_economics_and_timing(req, evidence)
        needs_proposed = bool(test_info) or any(
            k in q_low for k in ["propose", "follow-up test", "future test", "what to test next", "sketch the two-arm"]
        )
        if needs_proposed and not (zero_target_ad and not creative_recs):
            target_ad = (
                creative_recs[0]["ad_variant_id"]
                if creative_recs
                else (funded_ad_ids[0] if funded_ad_ids else (candidates[0]["ad_variant_id"] if candidates else "incumbent"))
            )
            prop: dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"Current {target_ad}", f"Edited {target_ad} (single isolated change)"],
                "varied": [creative_recs[0]["element"] if creative_recs else "isolated creative element"],
                "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
                "decision_rule": f"Switch to the treatment only if it improves {obj} and {sec_metric} satisfies {sec_op} {sec_limit:g}% after both arms settle.",
            }
            if test_info:
                prop["estimated_cost_usd"] = test_info["estimated_cost_usd"]
                prop["available_for_test_usd"] = round(remaining, 2)
                prop["fits_budget"] = bool(test_info["estimated_cost_usd"] <= remaining + 1e-6)
                if "fits_deadline" in test_info:
                    prop["fits_deadline"] = test_info["fits_deadline"]
            comparisons.append(prop)

        # Include referenced peer/past deliveries in evidence_refs_json
        for rd in ref_dels:
            ad = rd.get("ad") or {}
            sc = rd.get("scope") or {}
            out_r = rd.get("requested_outcome")
            out_cnt = out_r["count"] if out_r else None
            _add_ev(
                rd["delivery_id"],
                f"Referenced {ad.get('ad_source', 'unknown')} delivery ({ad.get('brand')}, {ad.get('ad_id')}) in {sc.get('region') or sc.get('country')} on {sc.get('platform')}/{sc.get('os')}: spend ${rd['spend_usd']:g}, outcomes={out_cnt}.",
            )

        # Build clear grounded rationale
        rat_parts: list[str] = []
        if allocs:
            booked_desc = []
            for a in allocs:
                sc = next((s for s in scopes if s["scope_id"] == a["scope"]["scope_id"]), {})
                booked_desc.append(f"{a['ad_variant_id']} in {sc.get('region') or sc.get('country')} (${a['allocation_usd']:g})")
            rat_parts.append(f"Fund {', '.join(booked_desc)} based on settled evidence by {cutoff} passing {sec_metric} {sec_op} {sec_limit:g}%.")
        else:
            rat_parts.append(f"Allocate $0 by {cutoff}; no eligible campaign placement had settled qualifying outcomes, passing {sec_metric} ({sec_op} {sec_limit:g}%), and positive economic/cap room.")
        rat_parts.append(f"${remaining:g} remains unallocated.")
        if test_info:
            fit_str = "fits" if test_info["estimated_cost_usd"] <= remaining + 1e-6 else "exceeds"
            t_msg = f"Proposed two-arm test costs ${test_info['estimated_cost_usd']:g} vs ${remaining:g} available ({fit_str} budget"
            if "fits_deadline" in test_info:
                t_msg += f"; result date {test_info['result_date']} vs deadline {test_info.get('test_deadline')}, fits_deadline={test_info['fits_deadline']}"
            t_msg += ")."
            rat_parts.append(t_msg)
        if ref_dels:
            rd = ref_dels[0]
            ad = rd.get("ad") or {}
            rat_parts.append(
                f"Referenced {rd['delivery_id']} ({ad.get('ad_source')}, {ad.get('brand')}) is treated only as a directional benchmark unless goal, audience, platform/OS, and measurement window match."
            )

        plan_obj = {
            "allocations_json": allocs,
            "unallocated_budget_usd": round(remaining, 2),
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": creative_recs,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": " ".join(rat_parts),
        }
        verification = self.store.verify_and_reconcile_plan(plan_obj, req, evidence)
        if not verification["valid"]:
            plan_obj = self._safe_sanitize(plan_obj, req, evidence)
            verification = self.store.verify_and_reconcile_plan(plan_obj, req, evidence)

        row = self._to_csv_row(case_id, plan_obj)
        trace = {
            "case_id": case_id,
            "mode": "deterministic_non_api",
            "model": "none",
            "request": evidence["request"],
            "tool_calls": [
                {"tool": "get_case_evidence", "scopes": len(scopes), "candidates": len(candidates), "ab_tests": len(ab_comps), "referenced_deliveries": len(ref_dels)},
                {"tool": "verify_and_reconcile_plan", "valid": verification["valid"], "warnings": verification["warnings"]},
            ],
            "verification": verification,
            "plan": plan_obj,
        }
        return row, trace

    # ------------------------------------------------------------------
    # Gemini LLM/VLM Tool-Calling Engine (used when API key is provided)
    # ------------------------------------------------------------------
    def _compact_evidence_for_prompt(self, evidence: dict[str, Any]) -> dict[str, Any]:
        brief = evidence.get("campaign_brief") or {}
        brief_text = brief.get("text", "")
        if len(brief_text) > 1800:
            brief_text = brief_text[:1800] + "\n...[truncated]"
        return {
            "request": evidence["request"],
            "campaign_brief": {"source_id": brief.get("source_id"), "text": brief_text},
            "scopes": evidence["scopes"],
            "candidates": evidence["candidates"],
            "deliveries_detailed": [
                {
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "ad_id": d["ad_id"],
                    "delivery_date": d["delivery_date"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "interactions": d["interactions"],
                    "video_starts": d["video_starts"],
                    "spend_usd": d["spend_usd"],
                    "scope_eligible": d.get("scope_eligible"),
                    "is_campaign_ad": d.get("is_campaign_ad"),
                    "events_by_cutoff": d["events_by_cutoff"],
                    "secondary_reports_by_cutoff": d["secondary_reports_by_cutoff"],
                    "video_segments": d["video_segments"],
                }
                for d in evidence["deliveries_detailed"]
            ],
            "ab_comparisons": evidence["ab_comparisons"],
            "referenced_deliveries": evidence["referenced_deliveries"],
            "creatives": evidence["creatives"],
        }

    def _execute_tool(
        self, name: str, args: dict[str, Any], req: dict[str, Any], evidence: dict[str, Any]
    ) -> dict[str, Any]:
        case_id = req["case_id"]
        cutoff = req["as_of"]
        if name == "inspect_creative_media":
            ad_id = str(args.get("ad_id", ""))
            question = str(args.get("question", "Describe all visual and text details."))
            crop_pct = args.get("crop_top_pct")
            ad = self.store.ads.get(ad_id)
            if not ad:
                return {"error": f"Unknown ad_id: {ad_id}"}
            mp = ad.get("media_path") or ""
            if not mp:
                return {"ad_id": ad_id, "media_path": "", "ad_copy": ad.get("ad_copy"), "cta": ad.get("cta"), "note": "Text-only ad."}
            res = self.media.inspect_targeted(mp, question=question, crop_top_pct=float(crop_pct) if crop_pct is not None else None, case_id=case_id)
            res["ad_id"] = ad_id
            res["ad_copy"] = ad.get("ad_copy")
            res["cta"] = ad.get("cta")
            return res
        if name == "get_delivery_benchmark":
            did = str(args.get("delivery_id", ""))
            drec = self.store.get_delivery_record(did, cutoff, success_event=req["success_event"], secondary_metric=req["secondary_metric"], secondary_op=req["secondary_operator"], secondary_limit=float(req["secondary_limit_pct"]))
            if not drec:
                return {"error": f"Delivery {did} not found or after cutoff {cutoff}."}
            mp = (drec.get("ad") or {}).get("media_path") or ""
            if mp:
                drec["media_inspection"] = self.media.get_summary(mp)
            return drec
        if name == "verify_allocation_plan":
            mock_plan = {
                "allocations_json": args.get("allocations_json") or [],
                "unallocated_budget_usd": args.get("unallocated_budget_usd"),
                "decision_metrics_json": [], "creative_recommendations_json": [], "comparisons_json": [],
                "evidence_refs_json": [{"source_id": case_id, "detail": "pre-check"}], "rationale": "pre-check",
            }
            return self.store.verify_and_reconcile_plan(mock_plan, req, evidence)
        return {"error": f"Unknown tool: {name}"}

    def _plan_with_gemini(self, req: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.llm is not None
        case_id = req["case_id"]
        evidence = self.store.build_case_evidence(req, media_inspector=self.media)
        compact = self._compact_evidence_for_prompt(evidence)
        user_prompt = (
            "Analyze the case evidence below and produce the optimal compliant campaign plan JSON.\n"
            f"CASE_EVIDENCE_JSON:\n{json.dumps(compact, ensure_ascii=False)}"
        )
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        tool_trace: list[dict[str, Any]] = []
        final_obj: dict[str, Any] | None = None

        for turn in range(5):
            use_tools = TOOL_DECLARATIONS if turn < 4 else None
            mime = None if use_tools else "application/json"
            resp = self.llm.generate_content(
                model=self.model, contents=contents, system_instruction=SYSTEM_INSTRUCTION,
                tools=use_tools, response_mime_type=mime, temperature=0.0, max_output_tokens=8192,
                thinking_budget=1024 if "2.5" in self.model else None, stage="agent_plan", case_id=case_id,
            )
            parts = _extract_parts(resp)
            if not parts:
                raise RuntimeError(f"Empty model response on {case_id}")
            contents.append({"role": "model", "parts": parts})
            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if fn_calls:
                fn_responses = []
                for fc in fn_calls:
                    fresult = self._execute_tool(fc["name"], fc.get("args") or {}, req, evidence)
                    tool_trace.append({"turn": turn, "tool": fc["name"], "args": fc.get("args") or {}, "result": fresult})
                    fn_responses.append({"functionResponse": {"name": fc["name"], "response": {"result": fresult}}})
                contents.append({"role": "user", "parts": fn_responses})
                continue
            text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
            try:
                final_obj = _parse_json_object(text)
                break
            except Exception as e:
                if turn < 4:
                    contents.append({"role": "user", "parts": [{"text": f"Invalid JSON ({e}). Return ONLY the 7-key JSON object."}]})
                else:
                    raise

        if final_obj is None:
            resp = self.llm.generate_content(
                model=self.model, contents=contents + [{"role": "user", "parts": [{"text": "Output ONLY the final 7-key JSON object now."}]}],
                system_instruction=SYSTEM_INSTRUCTION, response_mime_type="application/json", temperature=0.0,
                max_output_tokens=8192, thinking_budget=1024 if "2.5" in self.model else None, stage="agent_plan_finalize", case_id=case_id,
            )
            final_obj = _parse_json_object("".join(p.get("text", "") for p in _extract_parts(resp) if "text" in p).strip())

        verification = self.store.verify_and_reconcile_plan(final_obj, req, evidence)
        if not verification["valid"]:
            contents.append({"role": "user", "parts": [{"text": "Fix these constraint errors:\n" + "\n".join(verification["errors"])}]})
            resp = self.llm.generate_content(
                model=self.model, contents=contents, system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json", temperature=0.0, max_output_tokens=8192,
                thinking_budget=1024 if "2.5" in self.model else None, stage="agent_plan_repair", case_id=case_id,
            )
            final_obj = _parse_json_object("".join(p.get("text", "") for p in _extract_parts(resp) if "text" in p).strip())
            verification = self.store.verify_and_reconcile_plan(final_obj, req, evidence)

        if not verification["valid"]:
            final_obj = self._safe_sanitize(final_obj, req, evidence)
            verification = self.store.verify_and_reconcile_plan(final_obj, req, evidence)

        return self._to_csv_row(case_id, final_obj), {
            "case_id": case_id, "mode": "gemini_llm_vlm", "model": self.model,
            "request": evidence["request"], "tool_calls": tool_trace, "verification": verification, "plan": final_obj,
        }

    def _safe_sanitize(self, plan: dict[str, Any], req: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
        budget = max(0.0, float(req["budget_usd"]))
        cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in evidence["candidates"]}
        scope_rem = {
            s["scope_id"]: (float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else float("inf"))
            for s in evidence["scopes"]
            if int(s.get("eligible") or 0) == 1
        }
        rem_budget = budget
        clean_allocs = []
        for a in plan.get("allocations_json") or []:
            if not isinstance(a, dict):
                continue
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
            cand = cand_map.get((aid, sid))
            if not cand or not cand.get("can_fund_baseline"):
                continue
            try:
                req_amt = float(a.get("allocation_usd", 0))
            except (TypeError, ValueError):
                continue
            eff_cap = float(cand["effective_max_spend_usd"]) if cand.get("effective_max_spend_usd") is not None else float("inf")
            cap = min(rem_budget, scope_rem.get(sid, 0.0), eff_cap)
            amt = round(min(max(0.0, req_amt), cap), 2)
            if amt > 0:
                clean_allocs.append({"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": amt})
                rem_budget = round(max(0.0, rem_budget - amt), 2)
                scope_rem[sid] = round(max(0.0, scope_rem[sid] - amt), 2)

        plan["allocations_json"] = clean_allocs
        plan["unallocated_budget_usd"] = round(rem_budget, 2)
        if not isinstance(plan.get("decision_metrics_json"), list):
            plan["decision_metrics_json"] = []
        if not isinstance(plan.get("creative_recommendations_json"), list):
            plan["creative_recommendations_json"] = []
        if not isinstance(plan.get("comparisons_json"), list):
            plan["comparisons_json"] = []
        if not isinstance(plan.get("evidence_refs_json"), list) or not plan["evidence_refs_json"]:
            plan["evidence_refs_json"] = [{"source_id": req["case_id"], "detail": "Sanitized conservative plan."}]
        if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
            plan["rationale"] = "Conservative constraint-reconciled allocation based on settled evidence by cutoff."
        return plan

    @staticmethod
    def _to_csv_row(case_id: str, obj: dict[str, Any]) -> dict[str, Any]:
        def compact_json(v: Any) -> str:
            return json.dumps(v if isinstance(v, list) else [], ensure_ascii=False, separators=(",", ":"))

        unalloc = obj.get("unallocated_budget_usd", 0.0)
        try:
            unalloc_num = round(float(unalloc), 2)
            unalloc_out: Any = int(unalloc_num) if unalloc_num.is_integer() else unalloc_num
        except (TypeError, ValueError):
            unalloc_out = 0

        rationale = str(obj.get("rationale") or "").replace("\r", " ").replace("\n", " ").strip()
        return {
            "case_id": case_id,
            "allocations_json": compact_json(obj.get("allocations_json")),
            "unallocated_budget_usd": unalloc_out,
            "decision_metrics_json": compact_json(obj.get("decision_metrics_json")),
            "creative_recommendations_json": compact_json(obj.get("creative_recommendations_json")),
            "comparisons_json": compact_json(obj.get("comparisons_json")),
            "evidence_refs_json": compact_json(obj.get("evidence_refs_json")),
            "rationale": rationale,
        }
