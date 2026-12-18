"""Fast small-model Intent & Commercial Parameter Extractor for Studio UI Mode 1 (Smart Parse & Confirm).

Parses a natural-language commercial video prompt (Chinese or English) into:
  - understood scene summary & commercial goal
  - structured CommercialAdSpec mapped 1-to-1 to Studio UI controls
  - explicit list of extracted fields vs. assumed defaults for customer confirmation

Supports lightweight decision models (Gemini Flash-Lite, Unsloth Studio local small models,
OpenAI gpt-4o-mini, DeepSeek) with automatic graceful fallback to deterministic parsing.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from . import telemetry_otel
from .commercial_spec import CommercialAdSpec, parse_brand_spec_document

load_dotenv(override=False)
logger = logging.getLogger(__name__)

DEFAULT_EXTRACTOR_TIMEOUT_SEC = 45
DEFAULT_LOCAL_EXTRACTOR_TIMEOUT_SEC = 600
DEFAULT_UNSLOTH_EXTRACTOR_TIMEOUT_SEC = 600
MAX_EXTRACTOR_TIMEOUT_SEC = 3600

_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "unsloth": "http://127.0.0.1:8888/v1",
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai_compatible": "http://127.0.0.1:8888/v1",
}

_PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-flash-lite-latest",
    "unsloth": "default",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "openai_compatible": "default",
    "heuristic": "deterministic_rules",
}

EXTRACTOR_SYSTEM_INSTRUCTION = """You are a fast Commercial 3D Ad Pre-vis Intent & Parameter Extractor.
Given a customer's natural-language prompt (Chinese or English) describing a 3D product commercial video, extract:
1. `scene_summary`: concise 1-2 sentence summary of the product, environment, and visual mood (in the same language as the user's prompt).
2. `video_goal`: concise 1 sentence commercial objective / hero story beat (in the same language as the user's prompt).
3. `normalized_scene_prompt`: clean creative scene description preserving all artistic details while letting structured spec fields handle technical parameters.
4. `spec`: structured CommercialAdSpec mapping every parameter mentioned in the prompt (resolution/aspect_preset, fps, duration_seconds, safe_margin_ratio, camera_movement, product_action, motion_pacing, lens_mm, primary_hex/accent_hex/backdrop_hex, color_mood, view_look, hero_material_class, smoothness_preset/roughness_target, metallic_finish, lighting_rig, dof_policy, min_light_count, brand_name, product_name, physical_height_m, gates, mandatory_elements, forbidden_elements).
5. `extracted_fields`: concise list of parameter tags explicitly found in the prompt (e.g. ["9:16_vertical", "30fps", "8s", "cap_lift_reveal", "primary:#E08E26", "mirror_gloss"]).
6. `assumptions`: concise list of defaults you inferred because the prompt did not specify them (so the customer can review & adjust before generation).

CRITICAL RULES:
- Map named colors cleanly to realistic #RRGGBB hex codes (e.g. amber -> #E08E26, champagne gold -> #E2C058, obsidian dark -> #14171D, emerald -> #227056, titanium silver -> #A4ACB8, crimson -> #C82333, cyan -> #38BDF8).
- Strictly use valid enum values for all CommercialAdSpec fields.
- Return ONLY valid JSON matching the BriefExtractionResult schema."""


class BriefExtractionResult(BaseModel):
    """Structured extraction returned to Studio UI for customer review & confirmation."""

    scene_summary: str = Field(min_length=1)
    video_goal: str = Field(min_length=1)
    normalized_scene_prompt: str = Field(min_length=1)
    spec: CommercialAdSpec = Field(default_factory=CommercialAdSpec)
    extracted_fields: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ExtractorConfig:
    """Configuration for the lightweight Intent & Parameter Extractor model."""

    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    timeout_sec: int = DEFAULT_EXTRACTOR_TIMEOUT_SEC


def _is_local_url(url: str | None) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def resolve_extractor_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ExtractorConfig:
    """Resolve small/fast decision model configuration for prompt-to-spec extraction."""
    raw_provider = (
        provider if provider is not None else os.getenv("EXTRACTOR_PROVIDER", "gemini")
    ).strip().lower().replace("-", "_")
    if raw_provider in ("", "google", "gemini"):
        resolved_provider = "gemini"
    elif raw_provider in ("unsloth", "unsloth_studio", "qwen_local"):
        resolved_provider = "unsloth"
    elif raw_provider in ("openai", "deepseek", "openai_compatible", "heuristic"):
        resolved_provider = raw_provider
    else:
        resolved_provider = "openai_compatible"

    raw_base = (base_url if base_url is not None else os.getenv("EXTRACTOR_BASE_URL", "")).strip()
    resolved_base: str | None = None
    if resolved_provider not in ("gemini", "heuristic"):
        resolved_base = (
            raw_base or _PROVIDER_DEFAULT_BASE_URLS.get(resolved_provider, "http://127.0.0.1:8888/v1")
        ).rstrip("/")

    raw_model = (model if model is not None else os.getenv("EXTRACTOR_MODEL", "")).strip()
    if raw_model:
        resolved_model = raw_model
    elif resolved_provider == "gemini":
        resolved_model = (
            os.getenv("GEMINI_FALLBACK_MODEL", _PROVIDER_DEFAULT_MODELS["gemini"]).strip()
            or _PROVIDER_DEFAULT_MODELS["gemini"]
        )
    else:
        resolved_model = _PROVIDER_DEFAULT_MODELS.get(resolved_provider, "default")

    raw_key = (api_key if api_key is not None else os.getenv("EXTRACTOR_API_KEY", "")).strip()
    unsloth_token = (os.getenv("UNSLOTH_STUDIO_AUTH_TOKEN") or "").strip()
    if raw_key:
        resolved_key: str | None = raw_key
    elif resolved_provider == "gemini":
        resolved_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip() or None
    elif resolved_provider == "openai":
        resolved_key = (os.getenv("OPENAI_API_KEY") or "").strip() or None
    elif resolved_provider == "deepseek":
        ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        resolved_key = ds_key or (unsloth_token or "EMPTY" if _is_local_url(resolved_base) else None)
    elif resolved_provider == "heuristic":
        resolved_key = None
    else:
        resolved_key = unsloth_token or (os.getenv("OPENAI_API_KEY") or "").strip() or "EMPTY"

    if resolved_provider == "unsloth":
        default_timeout = DEFAULT_UNSLOTH_EXTRACTOR_TIMEOUT_SEC
    elif resolved_provider == "openai_compatible" or _is_local_url(resolved_base):
        default_timeout = DEFAULT_LOCAL_EXTRACTOR_TIMEOUT_SEC
    else:
        default_timeout = DEFAULT_EXTRACTOR_TIMEOUT_SEC
    raw_timeout = os.getenv("EXTRACTOR_TIMEOUT_SEC", "").strip()
    if raw_timeout:
        try:
            timeout_sec = max(15, min(int(raw_timeout), MAX_EXTRACTOR_TIMEOUT_SEC))
        except ValueError:
            timeout_sec = default_timeout
    else:
        timeout_sec = default_timeout

    return ExtractorConfig(
        provider=resolved_provider,
        model=resolved_model,
        base_url=resolved_base,
        api_key=resolved_key,
        timeout_sec=timeout_sec,
    )


def _strip_json_wrappers(raw_text: str) -> str:
    text = (raw_text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return text


def _extract_heuristic(prompt: str, fallback_reason: str | None = None) -> BriefExtractionResult:
    """Deterministic offline extractor for Chinese & English commercial briefs."""
    cleaned = prompt.strip()
    low = cleaned.lower()
    spec, _ = parse_brand_spec_document(cleaned, filename="prompt.md")
    extracted: list[str] = []
    assumptions: list[str] = []

    if fallback_reason:
        assumptions.append(f"Used deterministic parser ({fallback_reason}); review extracted parameters carefully.")

    # Resolution / aspect check
    if any(k in low for k in ("9:16", "1080x1920", "竖屏", "vertical", "抖音", "reels", "tiktok")):
        spec.deliverable.aspect_preset = "9:16_vertical"
        spec.deliverable.width, spec.deliverable.height = 1080, 1920
        extracted.append("format:9:16 (1080x1920)")
    elif any(k in low for k in ("1:1", "1080x1080", "方图", "square")):
        spec.deliverable.aspect_preset = "1:1_square"
        spec.deliverable.width, spec.deliverable.height = 1080, 1080
        extracted.append("format:1:1 (1080x1080)")
    elif any(k in low for k in ("4:5", "1080x1350")):
        spec.deliverable.aspect_preset = "4:5_social"
        spec.deliverable.width, spec.deliverable.height = 1080, 1350
        extracted.append("format:4:5 (1080x1350)")
    elif any(k in low for k in ("1920x1080", "1080p", "fhd", "全高清")):
        spec.deliverable.aspect_preset = "16:9_fhd"
        spec.deliverable.width, spec.deliverable.height = 1920, 1080
        extracted.append("format:16:9 FHD (1920x1080)")
    elif any(k in low for k in ("1280x720", "720p", "16:9")):
        extracted.append(f"format:{spec.deliverable.width}x{spec.deliverable.height}")
    else:
        assumptions.append(f"Resolution not specified; defaulted to {spec.deliverable.width}x{spec.deliverable.height}.")

    if re.search(r"\b(24|30|60)\s*(?:fps|帧)\b", low) or re.search(r"(24|30|60)\s*帧", cleaned):
        m_fps = re.search(r"(24|30|60)\s*(?:fps|帧)", low)
        if m_fps:
            spec.deliverable.fps = int(m_fps.group(1))  # type: ignore[assignment]
            extracted.append(f"fps:{spec.deliverable.fps}")
    else:
        assumptions.append(f"FPS not specified; defaulted to {spec.deliverable.fps}fps.")

    if re.search(r"\b\d+(?:\.\d+)?\s*(?:s\b|sec|seconds|秒)", low) or re.search(r"\d+(?:\.\d+)?\s*秒", cleaned):
        m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds|秒)", low)
        if m_dur:
            spec.deliverable.duration_seconds = max(3.0, min(15.0, float(m_dur.group(1))))
            extracted.append(f"duration:{spec.deliverable.duration_seconds:.0f}s")
    else:
        assumptions.append(f"Duration not specified; defaulted to {spec.deliverable.duration_seconds:.0f}s.")

    # Motion cues (Chinese + English)
    if any(k in low for k in ("环绕", "orbit")) and any(k in low for k in ("推近", "push-in", "push in", "拉近")):
        spec.motion.camera_movement = "orbit_then_push_in"
        extracted.append("camera:orbit_then_push_in")
    elif any(k in low for k in ("360", "转盘", "turntable")):
        spec.motion.camera_movement = "turntable_360"
        extracted.append("camera:turntable_360")
    elif any(k in low for k in ("微距", "macro", "推近", "push-in")):
        spec.motion.camera_movement = "macro_push_in"
        extracted.append("camera:macro_push_in")
    elif any(k in low for k in ("低机位", "扫镜", "sweep")):
        spec.motion.camera_movement = "low_angle_sweep"
        extracted.append("camera:low_angle_sweep")

    if any(k in low for k in ("爆炸", "exploded", "拆解")):
        spec.motion.product_action = "exploded_assembly"
        extracted.append("action:exploded_assembly")
    elif any(k in low for k in ("提盖", "拔盖", "升起", "cap lift", "dropper", "滴管")):
        spec.motion.product_action = "cap_lift_reveal"
        extracted.append("action:cap_lift_reveal")
    elif any(k in low for k in ("翻盖", "开盒", "lid open")):
        spec.motion.product_action = "lid_open_rise"
        extracted.append("action:lid_open_rise")

    # Named color fallback if no hex given
    if not re.findall(r"#[0-9A-Fa-f]{6}\b", cleaned):
        if any(k in low for k in ("琥珀", "amber")):
            spec.color.primary_hex = "#E08E26"
            extracted.append("primary:#E08E26 (amber)")
        elif any(k in low for k in ("祖母绿", "emerald", "翡翠")):
            spec.color.primary_hex = "#227056"
            extracted.append("primary:#227056 (emerald)")
        elif any(k in low for k in ("钛", "titanium", "银灰")):
            spec.color.primary_hex = "#A4ACB8"
            extracted.append("primary:#A4ACB8 (titanium)")
        if any(k in low for k in ("香槟金", "拉丝金", "金色", "gold")):
            spec.color.accent_hex = "#E2C058"
            extracted.append("accent:#E2C058 (gold)")
        elif any(k in low for k in ("玫瑰金", "rose gold")):
            spec.color.accent_hex = "#D69E7C"
            extracted.append("accent:#D69E7C (rose_gold)")
        elif any(k in low for k in ("青蓝", "冰蓝", "cyan")):
            spec.color.accent_hex = "#38BDF8"
            extracted.append("accent:#38BDF8 (cyan)")
    else:
        extracted.append(f"primary:{spec.color.primary_hex}")

    # Smoothness / roughness cues
    if any(k in low for k in ("镜面", "高光", "mirror", "crystal", "水晶")):
        spec.surface.smoothness_preset = "mirror_gloss"
        spec.surface.roughness_target = 0.04
        extracted.append("smoothness:mirror_gloss (0.04)")
    elif any(k in low for k in ("拉丝", "缎面", "brushed", "satin")):
        spec.surface.smoothness_preset = "satin_brushed"
        spec.surface.roughness_target = 0.22
        extracted.append("smoothness:satin_brushed (0.22)")
    elif any(k in low for k in ("哑光", "磨砂", "matte")):
        spec.surface.smoothness_preset = "velvet_matte"
        spec.surface.roughness_target = 0.48
        extracted.append("smoothness:velvet_matte (0.48)")

    # Quality gate numbers
    m_critic = re.search(r"(?:critic|评分|分数)\s*(?:>=|≥|不低于|大于等于)?\s*([345](?:\.\d)?)", low)
    if m_critic:
        spec.gates.min_critic_overall_score = max(1.0, min(5.0, float(m_critic.group(1))))
        extracted.append(f"critic_gate:>={spec.gates.min_critic_overall_score:.1f}")
    if any(k in low for k in ("零重大", "zero major", "forbid major", "不允许major")):
        spec.gates.forbid_major_issues = True
        extracted.append("gate:forbid_major_issues")

    first_sentence = re.split(r"[。.\n!?！？]", cleaned)[0].strip() or cleaned[:120]
    scene_summary = first_sentence[:180]
    video_goal = (
        f"Deliver a {spec.deliverable.width}x{spec.deliverable.height} @ {spec.deliverable.fps}fps "
        f"({spec.deliverable.duration_seconds:.0f}s) {spec.color.color_mood} commercial showcasing "
        f"{spec.motion.camera_movement} and {spec.motion.product_action}."
    )

    return BriefExtractionResult(
        scene_summary=scene_summary,
        video_goal=video_goal,
        normalized_scene_prompt=cleaned,
        spec=spec,
        extracted_fields=extracted or ["default_commercial_spec"],
        assumptions=assumptions,
    )


def _call_gemini_extractor(prompt: str, cfg: ExtractorConfig) -> BriefExtractionResult:
    if not cfg.api_key:
        raise RuntimeError("GOOGLE_API_KEY not configured")
    client = genai.Client(api_key=cfg.api_key)
    schema_hint = (
        "Return strict JSON matching fields: scene_summary, video_goal, normalized_scene_prompt, "
        "spec (deliverable, motion, color, surface, lighting, gates, brand_name, product_name, "
        "product_category, physical_height_m, mandatory_elements, forbidden_elements), "
        "extracted_fields, assumptions."
    )
    resp = client.models.generate_content(
        model=cfg.model,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=f"{schema_hint}\n\nCustomer Commercial Video Prompt:\n{prompt}"
                    )
                ],
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            system_instruction=EXTRACTOR_SYSTEM_INSTRUCTION,
        ),
    )
    raw = _strip_json_wrappers(resp.text or "")
    return BriefExtractionResult.model_validate_json(raw)


def _call_openai_compatible_extractor(prompt: str, cfg: ExtractorConfig) -> BriefExtractionResult:
    if not cfg.base_url:
        raise RuntimeError(f"EXTRACTOR_BASE_URL missing for provider {cfg.provider!r}")

    schema_hint = (
        "Return ONLY valid JSON with keys: scene_summary (str), video_goal (str), "
        "normalized_scene_prompt (str), spec (object matching CommercialAdSpec), "
        "extracted_fields (list[str]), assumptions (list[str])."
    )
    payload: dict[str, Any] = {
        "model": cfg.model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": EXTRACTOR_SYSTEM_INSTRUCTION + "\n\n" + schema_hint},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if cfg.api_key and cfg.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"
    http_timeout = httpx.Timeout(connect=30.0, read=float(cfg.timeout_sec), write=60.0, pool=30.0)
    with httpx.Client(timeout=http_timeout) as client:
        resp = client.post(endpoint, headers=headers, json=payload)
        if resp.status_code in (400, 422) and "response_format" in resp.text.lower():
            resp = client.post(
                endpoint,
                headers=headers,
                json={k: v for k, v in payload.items() if k != "response_format"},
            )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    raw = _strip_json_wrappers(str(content))
    return BriefExtractionResult.model_validate_json(raw)


def extract_commercial_spec(
    prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[BriefExtractionResult, str]:
    """Extract structured CommercialAdSpec + intent summary from a natural-language prompt.

    Uses a lightweight decision model (Gemini Flash-Lite / Unsloth / OpenAI / DeepSeek) and
    automatically falls back to deterministic extraction if unavailable.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    cfg = resolve_extractor_config(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
    )
    t0 = time.monotonic()
    with telemetry_otel.trace_span(
        "code2video.spec.extract",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": cfg.provider,
            "gen_ai.request.model": cfg.model,
            "code2video.extractor.provider": cfg.provider,
        },
    ) as span:
        if cfg.provider == "heuristic":
            res = _extract_heuristic(prompt)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            telemetry_otel.set_span_attributes(
                span,
                {
                    "code2video.extractor.fallback_used": False,
                    "code2video.extractor.extracted_field_count": len(res.extracted_fields),
                },
            )
            telemetry_otel.record_spec_extractor_duration(elapsed_ms, provider=cfg.provider, fallback=False)
            return res, "heuristic:deterministic_rules"

        try:
            if cfg.provider == "gemini":
                res = _call_gemini_extractor(prompt, cfg)
                used = f"gemini:{cfg.model}"
            else:
                res = _call_openai_compatible_extractor(prompt, cfg)
                used = f"{cfg.provider}:{cfg.model}"
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            telemetry_otel.set_span_attributes(
                span,
                {
                    "gen_ai.response.model": used,
                    "code2video.extractor.fallback_used": False,
                    "code2video.extractor.extracted_field_count": len(res.extracted_fields),
                },
            )
            telemetry_otel.record_spec_extractor_duration(elapsed_ms, provider=cfg.provider, fallback=False)
            return res, used
        except Exception as exc:
            logger.warning("Small-model extractor (%s:%s) failed (%s); falling back to heuristic.", cfg.provider, cfg.model, exc)
            span.add_event("code2video.extractor.fallback", {"error_type": type(exc).__name__})
            res = _extract_heuristic(
                prompt,
                fallback_reason=f"{cfg.provider}:{cfg.model} unavailable: {type(exc).__name__}",
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            telemetry_otel.set_span_attributes(
                span,
                {
                    "code2video.extractor.fallback_used": True,
                    "code2video.extractor.extracted_field_count": len(res.extracted_fields),
                },
            )
            telemetry_otel.record_spec_extractor_duration(elapsed_ms, provider=cfg.provider, fallback=True)
            return res, "deterministic_fallback"
