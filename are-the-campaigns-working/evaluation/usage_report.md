# Model Usage and Cost Report

- **Generated at (UTC)**: 2026-12-13T06:54:39Z
- **Run mode**: deterministic_non_api
- **Output CSV**: `output.csv`
- **Scored traces**: `traces/scored_run.jsonl`
- **Requests in run**: 500
- **Model providers used**: none (deterministic non-API mode)
- **Total model API calls**: 0
- **Total input tokens**: 0
- **Total output tokens (candidates)**: 0
- **Total thinking tokens**: 0
- **Total billed output tokens (candidates + thinking)**: 0
- **Total tokens**: 0
- **Average input tokens per request**: 0.00
- **Average billed output tokens per request**: 0.00
- **Average total tokens per request**: 0.00
- **Estimated total cost (USD)**: $0.00
- **Estimated cost per request (USD)**: $0.00

## Execution Scope and Honesty Note

- This exact run executed in **deterministic non-API mode** without calling any external LLM or VLM API, so model calls, tokens, and API costs are all genuinely `0` / `$0.00`.
- The agent retrieved and evaluated campaign briefs, all 8 SQLite report databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`), timestamped video segment metrics, and local creative file verification metadata (existence, byte size, signature, and Pillow image dimensions).
- No visual or audio claims were fabricated from image/video pixels or filenames; multimodal visual interpretation is only performed when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is configured.
