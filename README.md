 ## Overview

This solution implements an evidence-grounded marketing campaign planning agent and whole-agent evaluator in `code/` for the **Are the Campaigns Working?** challenge.

- **Default Non-API Deterministic Mode (no API key required):** Runs directly against `dataset/` without external network or API dependencies (`0` model calls, `$0.00` cost), retrieving all campaign briefs, SQLite tables, A/B test assignments, video segment metrics, and local media file metadata (existence, byte size, signature, and Pillow dimensions).
- **Optional Gemini LLM/VLM Mode:** When `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set in the environment, `CampaignAgent` automatically switches to multi-turn Gemini function-calling + native VLM media inspection (`gemini-2.5-flash`) with the same deterministic constraint verifier.

### Architecture
- **`code/main.py`**: CLI entrypoint that selects non-API deterministic mode (default when no key is set or with `--no-api`) or Gemini LLM/VLM mode, generates `output.csv`, writes per-case traces to `code/traces/scored_run.jsonl`, and writes `code/evaluation/usage_report.md`.
- **`code/agent/planner.py`**: Implements `CampaignAgent` with both the deterministic planner (supporting `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`, per-ad contribution/incentive parsing, indivisible blocks, full-budget reservations, minimum outcome thresholds, A/B reconstruction, video segment recommendations, and test cost/deadline math) and the optional Gemini tool-calling loop.
- **`code/tools/data_tools.py`**: Loads all 8 SQLite databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment##_metrics`) and 30 `dataset/campaign_briefs/*.md` files. Enforces strict `as_of` cutoffs, snapshot selection, multi-delivery pooling, scope/ad caps (including uncapped `max_spend_usd = NULL` scopes), peer-ad exclusion, and deterministic plan verification.
- **`code/tools/media_inspector.py`**: Verifies local creative files in `dataset/media/` (file presence, byte size, signature, Pillow dimensions) without inventing visual claims in non-API mode, and supports Gemini VLM inspection + Pillow image cropping when an API key is active.
- **`code/tools/env_and_llm.py`**: Environment loader, Gemini REST client, and thread-safe token/cost `UsageTracker`.
- **`code/evaluation/main.py`**: Whole-agent evaluator auditing CSV header, UTF-8/LF encoding, all 500 `case_id`s, compact single-line JSON arrays, `null` vs `0` semantics, budget reconciliation, scope eligibility, non-peer ad enforcement, scope & `ad_limits` caps, `as_of` cutoff compliance, secondary limits, trace auditing, A/B comparison & proposed test logic, and decision/creative alignment.

<img width="1536" height="1024" alt="Campaign Planning Agent Architecture" src="https://github.com/user-attachments/assets/445369d3-0c4e-47ef-8288-5a2e4079559d" />

## Setup

1. Python 3.10+ (tested on Python 3.14.3).
2. Install optional image dependency (`pillow` is used for image dimension verification; core deterministic execution also works with Python's standard library):
   ```bash
   pip install -r code/requirements.txt
   ```
3. *(Optional)* Only if you wish to enable Gemini LLM/VLM mode, export `GEMINI_API_KEY` (see `code/.env.example`). No API key is needed for the submitted non-API run.

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root with one command to reproduce `output.csv`, `code/traces/scored_run.jsonl`, and `code/evaluation/usage_report.md` in deterministic non-API mode:

```bash
python3 code/main.py
```

(On Windows, use `python code/main.py` or add `--no-api` to force non-API mode even if an API key is present in the environment.)

Then run the whole-agent evaluator to regenerate `code/evaluation/evaluation.md`:

```bash
python3 code/evaluation/main.py
```

## How Comparisons Are Used

- **Completed A/B comparisons (`ab_tests.sqlite`)**: Joined to `delivery_report`, `outcome_reports`, `secondary_reports`, `ads`, and `case_scopes` up to `as_of`. Each arm is evaluated on spend, qualifying outcomes, primary metric, and secondary metric pass/fail (`numerator/denominator`). Multiple deliveries within an arm are pooled, and cross-scope arms explicitly emit a Simpson's paradox / multi-scope caution in `finding`.
- **Proposed future tests**: When the request or `ad_limits` calls for a follow-up test (e.g., timestamped video-segment opening test, settled-zero-count creative revision, or priced two-arm experiment), the agent emits a `status: "proposed"` entry (`comparison_id: null`) with `arms`, `varied`, `held_fixed`, and `decision_rule`. When arm/setup pricing or result deadlines are supplied, it computes `estimated_cost_usd`, `available_for_test_usd` (unallocated rollout budget), `fits_budget`, and `fits_deadline`.
- **Peer & historical benchmarks**: Referenced `delivery_XXXX` records are retrieved up to `as_of`, cited in `evidence_refs_json`, and noted as directional benchmarks rather than direct allocation evidence unless goal, audience, platform/OS, and measurement window align.

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` checks both `output.csv` and `code/traces/scored_run.jsonl` across:
1. Header exactness, UTF-8/LF encoding, 500 unique `case_id` coverage, and single-line compact JSON arrays (`null` for pending/unavailable, `0` for confirmed zero).
2. Rollout-only budget reconciliation (`unallocated_budget_usd == budget_usd - sum(allocation_usd)`).
3. Scope eligibility (`eligible == 1` for the matching `case_id`), campaign-only ad enforcement (`ad_source == "campaign"`), scope spend caps, and `ad_limits` caps effective by `as_of`.
4. Strict `as_of` cutoff and secondary metric compliance (`meets_limit == True`, settled counts only).
5. Evidence retrieval, citation validity, trace presence, A/B comparison coverage, proposed test budget consistency, and decision/creative alignment.

## Model Costs and Nondeterminism

- The submitted run executed in **deterministic non-API mode** (`0` model calls, `0` tokens, `$0.00` cost), making `output.csv`, `code/traces/scored_run.jsonl`, and `code/evaluation/usage_report.md` 100% deterministic and reproducible across machines without credentials.
- Because no external VLM was called in this non-API run, creative inspection relies on `ads.ad_copy`, `ads.cta`, `ad_limits.reason`, `video_segment_metrics`, and local file metadata without fabricating pixel/audio visual claims.
- Calibration on `dataset/sample_marketing_requests.csv` vs `dataset/sample_output.csv` achieved `37/37` exact allocation matches; full evaluation on `dataset/marketing_requests.csv` achieved `500/500 PASS` (`0` warnings, `0` failures).
