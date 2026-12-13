"""Environment loading, Gemini REST client, and thread-safe token/cost usage tracking."""

from __future__ import annotations

import base64
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Official Google AI Gemini Developer API standard pricing (USD per 1M tokens).
# Thinking tokens on Gemini 2.5 models are billed at the output token rate.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


def load_env_files(repo_root: Path) -> None:
    """Load key=value pairs from local .env files if not already in os.environ."""
    candidates = [repo_root / ".env", repo_root / "code" / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


def get_gemini_api_key(repo_root: Path | None = None) -> str:
    """Retrieve Gemini API key from environment variables (or local .env)."""
    if repo_root is not None:
        load_env_files(repo_root)
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key.strip():
        raise RuntimeError(
            "Missing GEMINI_API_KEY or GOOGLE_API_KEY environment variable. "
            "Export your API key in the environment (or place it in a local untracked .env file) before running."
        )
    return key.strip()


def estimate_cost_usd(model: str, input_tokens: int, output_and_thought_tokens: int) -> float:
    """Estimate USD cost for a single Gemini API call."""
    rates = MODEL_PRICING_PER_1M.get(model)
    if rates is None:
        for known, r in MODEL_PRICING_PER_1M.items():
            if model.startswith(known):
                rates = r
                break
    if rates is None:
        rates = MODEL_PRICING_PER_1M["gemini-2.5-flash"]
    return (input_tokens * rates["input"] + output_and_thought_tokens * rates["output"]) / 1_000_000.0


@dataclass
class UsageRecord:
    provider: str
    model: str
    stage: str
    case_id: str | None
    prompt_tokens: int
    output_tokens: int
    thoughts_tokens: int
    total_tokens: int
    latency_ms: int
    estimated_cost_usd: float


@dataclass
class UsageTracker:
    """Thread-safe accumulator for all LLM and VLM API calls in a run."""

    records: list[UsageRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, rec: UsageRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def snapshot(self) -> list[UsageRecord]:
        with self._lock:
            return list(self.records)

    def summary(self, num_requests: int) -> dict[str, Any]:
        recs = self.snapshot()
        by_model: dict[str, dict[str, Any]] = {}
        for r in recs:
            m = by_model.setdefault(
                r.model,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "billed_output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "stages": {},
                },
            )
            m["calls"] += 1
            m["input_tokens"] += r.prompt_tokens
            m["output_tokens"] += r.output_tokens
            m["thoughts_tokens"] += r.thoughts_tokens
            m["billed_output_tokens"] += r.output_tokens + r.thoughts_tokens
            m["total_tokens"] += r.total_tokens
            m["estimated_cost_usd"] += r.estimated_cost_usd
            m["stages"][r.stage] = m["stages"].get(r.stage, 0) + 1

        total_calls = sum(m["calls"] for m in by_model.values())
        total_in = sum(m["input_tokens"] for m in by_model.values())
        total_out = sum(m["output_tokens"] for m in by_model.values())
        total_thoughts = sum(m["thoughts_tokens"] for m in by_model.values())
        total_billed_out = sum(m["billed_output_tokens"] for m in by_model.values())
        total_tok = sum(m["total_tokens"] for m in by_model.values())
        total_cost = sum(m["estimated_cost_usd"] for m in by_model.values())
        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "thoughts_tokens": total_thoughts,
            "billed_output_tokens": total_billed_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": total_tok / denom,
            "avg_input_tokens_per_request": total_in / denom,
            "avg_output_tokens_per_request": total_billed_out / denom,
            "estimated_total_cost_usd": total_cost,
            "estimated_cost_per_request_usd": total_cost / denom,
            "by_model": list(by_model.values()),
        }


class GeminiClient:
    """Minimal, dependency-free Google Gemini REST API client with retries and usage logging."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, tracker: UsageTracker | None = None, timeout_s: int = 120):
        self.api_key = api_key
        self.tracker = tracker or UsageTracker()
        self.timeout_s = timeout_s

    def generate_content(
        self,
        *,
        model: str,
        contents: list[dict[str, Any]],
        system_instruction: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_mime_type: str | None = None,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
        thinking_budget: int | None = None,
        stage: str = "agent",
        case_id: str | None = None,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        url = f"{self.BASE_URL}/{model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type
        if response_schema:
            gen_cfg["responseSchema"] = response_schema
        if thinking_budget is not None and "2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if tools:
            payload["tools"] = tools

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                latency_ms = int((time.monotonic() - t0) * 1000)
                data = json.loads(raw)
                usage = data.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount") or 0)
                out_tok = int(usage.get("candidatesTokenCount") or 0)
                thought_tok = int(usage.get("thoughtsTokenCount") or 0)
                tot_tok = int(usage.get("totalTokenCount") or (in_tok + out_tok + thought_tok))
                cost = estimate_cost_usd(model, in_tok, out_tok + thought_tok)
                self.tracker.add(
                    UsageRecord(
                        provider="google_gemini",
                        model=model,
                        stage=stage,
                        case_id=case_id,
                        prompt_tokens=in_tok,
                        output_tokens=out_tok,
                        thoughts_tokens=thought_tok,
                        total_tokens=tot_tok,
                        latency_ms=latency_ms,
                        estimated_cost_usd=cost,
                    )
                )
                return data
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                last_err = RuntimeError(f"Gemini HTTP {e.code}: {err_body}")
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    delay = min(30.0, (1.8 ** attempt) + random.uniform(0.2, 1.0))
                    time.sleep(delay)
                    continue
                raise last_err
            except Exception as e:
                last_err = e
                if attempt + 1 < max_retries:
                    delay = min(20.0, (1.6 ** attempt) + random.uniform(0.2, 0.8))
                    time.sleep(delay)
                    continue
                raise
        raise last_err or RuntimeError("Gemini request failed after retries")


def inline_file_part(file_path: Path, mime_type: str | None = None) -> dict[str, Any]:
    """Encode a local image or video file as a Gemini inlineData part."""
    if mime_type is None:
        ext = file_path.suffix.lower()
        mime_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".mp4": "video/mp4",
        }.get(ext, "application/octet-stream")
    b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return {"inlineData": {"mimeType": mime_type, "data": b64}}


def inline_bytes_part(raw_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Encode raw bytes (e.g., cropped image PNG/JPEG) as a Gemini inlineData part."""
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return {"inlineData": {"mimeType": mime_type, "data": b64}}
