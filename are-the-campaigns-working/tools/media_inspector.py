"""Multimodal creative media inspection using Pillow and Google Gemini VLM."""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tools.env_and_llm import GeminiClient, inline_bytes_part, inline_file_part

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm"}


def format_ms(ms: int) -> str:
    """Format milliseconds as MM:SS or MM:SS.d matching dataset conventions."""
    sec = ms / 1000.0
    m = int(sec // 60)
    rem = sec - m * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{m:02d}:{int(round(rem)):02d}"
    return f"{m:02d}:{rem:04.1f}"


def _probe_file_meta(data_dir: Path, rel_path: str) -> dict[str, Any]:
    p = data_dir / rel_path
    if not p.is_file():
        return {"media_path": rel_path, "exists": False}
    meta: dict[str, Any] = {
        "media_path": rel_path,
        "exists": True,
        "bytes": p.stat().st_size,
        "kind": p.suffix.lower(),
    }
    try:
        with p.open("rb") as f:
            meta["signature_hex"] = f.read(16).hex()
        if p.suffix.lower() in IMAGE_EXTS:
            from PIL import Image

            with Image.open(p) as im:
                meta["width"], meta["height"] = im.size
    except Exception:
        pass
    return meta


class MediaInspector:
    """Manages VLM inspection of local dataset/media/ images and videos."""

    def __init__(
        self,
        data_dir: Path,
        cache_path: Path,
        llm: GeminiClient | None = None,
        vlm_model: str = "gemini-2.5-flash",
    ):
        self.data_dir = data_dir
        self.cache_path = cache_path
        self.llm = llm
        self.vlm_model = vlm_model
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path.is_file():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def _inspect_single_asset(
        self,
        rel_path: str,
        segment_windows: list[tuple[int, int]],
        ad_contexts: list[dict[str, str]],
    ) -> dict[str, Any]:
        meta = _probe_file_meta(self.data_dir, rel_path)
        if not meta.get("exists") or self.llm is None:
            return {"meta": meta, "vlm": None}

        full_path = self.data_dir / rel_path
        ext = full_path.suffix.lower()
        sample_ctx = ad_contexts[:2]
        ctx_str = json.dumps(sample_ctx, ensure_ascii=False)

        if ext in IMAGE_EXTS:
            prompt = (
                "Inspect this marketing creative image carefully for an agency compliance and performance audit.\n"
                f"Associated ad metadata (for context only; report ONLY what is actually visible in the image): {ctx_str}\n"
                "Return compact JSON with keys:\n"
                "- visual_summary: concise accurate description of the scene, objects, people, colors, and product.\n"
                "- visible_text: list of all exact text strings, headlines, labels, addresses, prices, or buttons visible in the image.\n"
                "- top_region_details: what appears in the top ~75% of the image.\n"
                "- bottom_region_details: what appears in the bottom ~25% of the image (e.g., footers, addresses, disclaimers, badges).\n"
                "- cta_or_ui_elements: any visible UI cards, buttons, QR codes, or product screens.\n"
                "Do not guess or invent anything not visible."
            )
        else:
            win_str = ", ".join(f"{format_ms(s)}-{format_ms(e)}" for s, e in sorted(set(segment_windows)))
            prompt = (
                "Inspect this marketing creative video carefully for an agency compliance and performance audit.\n"
                f"Associated ad metadata (context only; report ONLY what is actually visible/audible): {ctx_str}\n"
                f"Known playback segment windows: {win_str or 'full video'}.\n"
                "Return compact JSON with keys:\n"
                "- visual_summary: concise description of the entire video, product, people, clothing/colors, and story.\n"
                "- opening_shot: what appears in the first 2-3 seconds.\n"
                "- segments: array of {window, visual_description, on_screen_text} covering each known window (or major scene transitions with MM:SS-MM:SS timestamps).\n"
                "- visible_text: list of all exact on-screen text overlays, title cards, captions, or labels.\n"
                "- audio_or_dialogue_summary: brief summary of spoken lines or audio cues if present, else empty string.\n"
                "Do not invent timestamps or text not actually present in the video."
            )

        resp = self.llm.generate_content(
            model=self.vlm_model,
            contents=[{"role": "user", "parts": [inline_file_part(full_path), {"text": prompt}]}],
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=2048,
            thinking_budget=0,
            stage="vlm_media_catalog",
            case_id=None,
        )
        text = self._extract_text(resp)
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = {"raw_description": text}
        return {"meta": meta, "vlm": parsed}

    @staticmethod
    def _extract_text(resp: dict[str, Any]) -> str:
        cands = resp.get("candidates") or []
        if not cands:
            return ""
        parts = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if "text" in p).strip()

    def build_catalog(
        self,
        media_to_segments: dict[str, list[tuple[int, int]]],
        media_to_ads: dict[str, list[dict[str, str]]],
        force_refresh: bool = False,
        max_workers: int = 8,
    ) -> dict[str, dict[str, Any]]:
        """Inspect all media assets referenced in dataset/media/ via Gemini VLM."""
        media_root = self.data_dir / "media"
        all_paths = sorted(
            {
                str(p.relative_to(self.data_dir)).replace("\\", "/")
                for p in media_root.rglob("*")
                if p.is_file()
            }
        )
        to_run = [
            rel
            for rel in all_paths
            if force_refresh or rel not in self.cache or not self.cache[rel].get("vlm")
        ]

        if to_run and self.llm is not None:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        self._inspect_single_asset,
                        rel,
                        media_to_segments.get(rel, []),
                        media_to_ads.get(rel, []),
                    ): rel
                    for rel in to_run
                }
                for fut in as_completed(futs):
                    rel = futs[fut]
                    try:
                        self.cache[rel] = fut.result()
                    except Exception as e:
                        self.cache[rel] = {
                            "meta": _probe_file_meta(self.data_dir, rel),
                            "vlm": {"error": f"{type(e).__name__}: {e}"},
                        }
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            for rel in all_paths:
                if rel not in self.cache:
                    self.cache[rel] = {"meta": _probe_file_meta(self.data_dir, rel), "vlm": None}
        return self.cache

    def get_summary(self, media_path: str) -> dict[str, Any]:
        norm = media_path.replace("\\", "/")
        return self.cache.get(norm) or {"meta": _probe_file_meta(self.data_dir, norm), "vlm": None}

    def inspect_targeted(
        self,
        media_path: str,
        question: str,
        crop_top_pct: float | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a live targeted Gemini VLM check on an image (optionally cropped) or video."""
        norm = media_path.replace("\\", "/")
        full_path = self.data_dir / norm
        if not full_path.is_file():
            return {"exists": False, "error": f"Media file not found: {norm}"}
        if self.llm is None:
            return {"exists": True, "cached": self.get_summary(norm), "note": "LLM client not configured"}

        ext = full_path.suffix.lower()
        parts: list[dict[str, Any]] = []
        applied_crop = None

        if ext in IMAGE_EXTS and crop_top_pct is not None and 0 < crop_top_pct < 100:
            from PIL import Image

            with Image.open(full_path) as im:
                w, h = im.size
                crop_h = max(1, int(round(h * (crop_top_pct / 100.0))))
                cropped = im.crop((0, 0, w, crop_h))
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                parts.append(inline_bytes_part(buf.getvalue(), "image/png"))
                applied_crop = f"top {crop_top_pct:g}% ({w}x{crop_h} of {w}x{h})"
        else:
            parts.append(inline_file_part(full_path))

        prompt = (
            "Answer the following creative compliance / visual inspection question using ONLY what is visible in this media"
            + (f" (cropped to {applied_crop})" if applied_crop else "")
            + ".\n"
            f"Question: {question}\n"
            "Return JSON with keys: {visual_answer, exact_visible_text_or_timestamps, compliance_pass_or_fail_note}."
        )
        parts.append({"text": prompt})
        resp = self.llm.generate_content(
            model=self.vlm_model,
            contents=[{"role": "user", "parts": parts}],
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=1024,
            thinking_budget=0,
            stage="vlm_targeted_check",
            case_id=case_id,
        )
        raw = self._extract_text(resp)
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"visual_answer": raw}
        return {
            "media_path": norm,
            "applied_crop": applied_crop,
            "targeted_vlm_result": parsed,
        }
