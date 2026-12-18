"""Dedicated multimodal Vision Critic tools and Reference-Conditioned 5x5 BARS evaluation."""

from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from google import genai
from google.adk.tools import ToolContext
from google.genai import errors as genai_errors
from google.genai import types

from . import code_governance, job_store, telemetry_otel
from .schemas import CriticEvaluation, CriticReport

load_dotenv(override=False)

logger = logging.getLogger(__name__)

RUBRIC_VERSION = "v2.0-commercial-bars"
DEFAULT_MAX_CRITIC_ROUNDS = 3
DEFAULT_CRITIC_PASS_SCORE = 4.0
DEFAULT_MIN_CRITERION_SCORE = 3
DEFAULT_CRITIC_TIMEOUT_SEC = 180
DEFAULT_LOCAL_CRITIC_TIMEOUT_SEC = 600
DEFAULT_UNSLOTH_CRITIC_TIMEOUT_SEC = 600
MAX_CRITIC_TIMEOUT_SEC = 3600
DEFAULT_LOCAL_CRITIC_IMAGE_MAX_DIM = 768
DEFAULT_LOCAL_CRITIC_JPEG_QUALITY = 80
DEFAULT_UNSLOTH_REASONING_EFFORT = "low"
SUPPORTED_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high"}

SUPPORTED_CRITIC_PROVIDERS = {
    "gemini",
    "unsloth",
    "openai",
    "deepseek",
    "qwen_local",
    "openai_compatible",
}

SUPPORTED_CRITIC_API_MODES = {"chat_completions", "responses"}

_PROVIDER_ALIASES: dict[str, str] = {
    "google": "gemini",
    "gemini": "gemini",
    "unsloth": "unsloth",
    "unsloth_studio": "unsloth",
    "openai": "openai",
    "gpt": "openai",
    "deepseek": "deepseek",
    "qwen": "qwen_local",
    "qwen_local": "qwen_local",
    "vllm": "openai_compatible",
    "ollama": "openai_compatible",
    "local": "openai_compatible",
    "openai_compatible": "openai_compatible",
}

_API_MODE_ALIASES: dict[str, str] = {
    "chat": "chat_completions",
    "chat_completions": "chat_completions",
    "completions": "chat_completions",
    "response": "responses",
    "responses": "responses",
}

_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "unsloth": "http://127.0.0.1:8888/v1",
    "qwen_local": "http://127.0.0.1:8888/v1",
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai_compatible": "http://127.0.0.1:8888/v1",
}

_PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-hydrogen",
    "unsloth": "default",
    "qwen_local": "default",
    "openai": "gpt-4o",
    "deepseek": "deepseek-vl2",
    "openai_compatible": "default",
}

_JSON_CONTRACT_APPENDIX = """

RETURN STRICT JSON ONLY (no markdown fences, no commentary outside JSON) matching this exact schema:
{
  "evidence": {
    "reference_and_design_fidelity": "<cite reference & frame filenames>",
    "framing_and_composition": "<cite frames & camera_view_ratio>",
    "lighting_and_materials": "<cite frames & exposure/material observations>",
    "motion_and_temporal_coherence": "<cite motion across frames & telemetry>",
    "geometry_and_downstream_readiness": "<cite geometry, scale & readiness telemetry>"
  },
  "scores": {
    "reference_and_design_fidelity": 1-5 integer,
    "framing_and_composition": 1-5 integer,
    "lighting_and_materials": 1-5 integer,
    "motion_and_temporal_coherence": 1-5 integer,
    "geometry_and_downstream_readiness": 1-5 integer
  },
  "overall_score": 1.0-5.0 float,
  "summary": "<concise summary>",
  "issues": [
    {
      "severity": "critical" | "major" | "minor",
      "category": "reference_fidelity" | "framing" | "lighting" | "materials" | "motion" | "geometry" | "downstream_readiness",
      "defect_class": "structural_code" | "visual_prior_only",
      "frame_refs": ["frame_0001.png"],
      "description": "<concrete defect>",
      "actionable_fix": "<target function and fix>"
    }
  ]
}"""


@dataclass(frozen=True)
class CriticConfig:
    """Resolved provider/model/endpoint configuration for the Vision Critic."""

    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    api_mode: str = "chat_completions"
    timeout_sec: int = DEFAULT_CRITIC_TIMEOUT_SEC
    send_images: str = "auto"
    image_max_dim: int | None = None
    image_jpeg_quality: int = DEFAULT_LOCAL_CRITIC_JPEG_QUALITY
    reasoning_effort: str | None = None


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


def normalize_critic_provider(raw: str | None) -> str:
    if not raw or not raw.strip():
        return ""
    key = raw.strip().lower().replace("-", "_")
    if key in _PROVIDER_ALIASES:
        return _PROVIDER_ALIASES[key]
    raise ValueError(
        f"Unsupported CRITIC_PROVIDER {raw!r}. Expected one of: {sorted(SUPPORTED_CRITIC_PROVIDERS)}"
    )


def normalize_critic_api_mode(raw: str | None) -> str:
    if not raw or not raw.strip():
        return "chat_completions"
    key = raw.strip().lower().replace("-", "_")
    if key in _API_MODE_ALIASES:
        return _API_MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported CRITIC_API_MODE {raw!r}. Expected one of: {sorted(SUPPORTED_CRITIC_API_MODES)}"
    )


def resolve_critic_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_mode: str | None = None,
    image_max_dim: int | None = None,
    reasoning_effort: str | None = None,
) -> CriticConfig:
    """Resolve active Vision Critic provider, model, base_url, api_key, api_mode, timeout, and image mode."""
    raw_provider = provider if provider is not None else os.getenv("CRITIC_PROVIDER", "")
    raw_base_url = (base_url if base_url is not None else os.getenv("CRITIC_BASE_URL", "")).strip()

    if raw_provider and raw_provider.strip():
        resolved_provider = normalize_critic_provider(raw_provider)
    elif raw_base_url:
        resolved_provider = "openai_compatible"
    else:
        resolved_provider = "gemini"

    resolved_base_url: str | None = None
    if resolved_provider != "gemini":
        resolved_base_url = (
            raw_base_url or _PROVIDER_DEFAULT_BASE_URLS.get(resolved_provider, "http://127.0.0.1:8888/v1")
        ).rstrip("/")

    raw_model = (model if model is not None else os.getenv("CRITIC_MODEL", "")).strip()
    if resolved_provider == "gemini" and raw_model.lower() == "default":
        raw_model = ""
    if raw_model:
        resolved_model = raw_model
    elif resolved_provider == "gemini":
        resolved_model = (
            os.getenv("GEMINI_CRITIC_MODEL", "").strip()
            or os.getenv("GEMINI_MODEL", _PROVIDER_DEFAULT_MODELS["gemini"]).strip()
            or _PROVIDER_DEFAULT_MODELS["gemini"]
        )
    else:
        resolved_model = _PROVIDER_DEFAULT_MODELS.get(resolved_provider, "default")

    raw_key = (api_key if api_key is not None else os.getenv("CRITIC_API_KEY", "")).strip()
    unsloth_token = (os.getenv("UNSLOTH_STUDIO_AUTH_TOKEN") or "").strip()
    if raw_key:
        resolved_key: str | None = raw_key
    elif resolved_provider == "gemini":
        resolved_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip() or None
    elif resolved_provider == "openai":
        resolved_key = (os.getenv("OPENAI_API_KEY") or "").strip() or None
    elif resolved_provider == "deepseek":
        ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if ds_key:
            resolved_key = ds_key
        elif _is_local_url(resolved_base_url):
            resolved_key = unsloth_token or "EMPTY"
        else:
            resolved_key = None
    else:
        # unsloth / qwen_local / openai_compatible
        resolved_key = unsloth_token or (os.getenv("OPENAI_API_KEY") or "").strip() or "EMPTY"

    raw_mode = api_mode if api_mode is not None else os.getenv("CRITIC_API_MODE", "chat_completions")
    resolved_api_mode = normalize_critic_api_mode(raw_mode)

    is_local_endpoint = (
        resolved_provider in ("unsloth", "qwen_local", "openai_compatible")
        or _is_local_url(resolved_base_url)
    )
    if resolved_provider == "unsloth":
        default_timeout = DEFAULT_UNSLOTH_CRITIC_TIMEOUT_SEC
    elif is_local_endpoint:
        default_timeout = DEFAULT_LOCAL_CRITIC_TIMEOUT_SEC
    else:
        default_timeout = DEFAULT_CRITIC_TIMEOUT_SEC
    raw_timeout = os.getenv("CRITIC_TIMEOUT_SEC", "").strip()
    if raw_timeout:
        try:
            timeout_sec = max(15, min(int(raw_timeout), MAX_CRITIC_TIMEOUT_SEC))
        except ValueError:
            timeout_sec = default_timeout
    else:
        timeout_sec = default_timeout

    send_images = os.getenv("CRITIC_SEND_IMAGES", "auto").strip().lower()
    if send_images not in ("auto", "true", "false"):
        send_images = "auto"

    default_image_max_dim = DEFAULT_LOCAL_CRITIC_IMAGE_MAX_DIM if is_local_endpoint else None
    if image_max_dim is not None:
        resolved_image_max_dim: int | None = (
            None if int(image_max_dim) <= 0 else max(256, min(int(image_max_dim), 2048))
        )
    else:
        raw_max_dim = os.getenv("CRITIC_IMAGE_MAX_DIM", "").strip().lower()
        if raw_max_dim in ("0", "none", "off", "false", "original"):
            resolved_image_max_dim = None
        elif raw_max_dim:
            try:
                parsed_dim = int(raw_max_dim)
                resolved_image_max_dim = None if parsed_dim <= 0 else max(256, min(parsed_dim, 2048))
            except ValueError:
                resolved_image_max_dim = default_image_max_dim
        else:
            resolved_image_max_dim = default_image_max_dim

    raw_jpeg_q = os.getenv("CRITIC_IMAGE_JPEG_QUALITY", "").strip()
    if raw_jpeg_q:
        try:
            resolved_jpeg_quality = max(40, min(int(raw_jpeg_q), 95))
        except ValueError:
            resolved_jpeg_quality = DEFAULT_LOCAL_CRITIC_JPEG_QUALITY
    else:
        resolved_jpeg_quality = DEFAULT_LOCAL_CRITIC_JPEG_QUALITY

    raw_effort = (
        reasoning_effort if reasoning_effort is not None else os.getenv("CRITIC_REASONING_EFFORT", "")
    ).strip().lower()
    if raw_effort in ("auto", "default", "off", "unset"):
        resolved_reasoning_effort: str | None = None
    elif raw_effort in SUPPORTED_REASONING_EFFORTS:
        resolved_reasoning_effort = raw_effort
    elif not raw_effort:
        resolved_reasoning_effort = (
            DEFAULT_UNSLOTH_REASONING_EFFORT if resolved_provider == "unsloth" else None
        )
    else:
        logger.warning("Ignoring unrecognized CRITIC_REASONING_EFFORT=%r", raw_effort)
        resolved_reasoning_effort = None

    return CriticConfig(
        provider=resolved_provider,
        model=resolved_model,
        base_url=resolved_base_url,
        api_key=resolved_key,
        api_mode=resolved_api_mode,
        timeout_sec=timeout_sec,
        send_images=send_images,
        image_max_dim=resolved_image_max_dim,
        image_jpeg_quality=resolved_jpeg_quality,
        reasoning_effort=resolved_reasoning_effort,
    )


def _read_png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    return None


def _prepare_critic_image(
    data: bytes,
    mime_type: str,
    max_dim: int | None,
    jpeg_quality: int = DEFAULT_LOCAL_CRITIC_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Optionally downscale and JPEG-compress images for local/Unsloth vision prefill efficiency."""
    if not data or not max_dim or max_dim <= 0:
        return data, mime_type

    dims = _read_png_dimensions(data)
    if dims is not None and max(dims) <= max_dim and len(data) <= 65536:
        return data, mime_type

    needs_resize = (dims is None) or (max(dims) > max_dim)

    # Backend 1: Pillow (optional dependency)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
            if max(rgb.size) > max_dim:
                rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            out_bytes = buf.getvalue()
            if out_bytes:
                return out_bytes, "image/jpeg"
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Pillow image compression skipped (%s); trying CLI fallback.", exc)

    # Backend 2: macOS built-in sips
    sips_bin = shutil.which("sips")
    if sips_bin:
        try:
            suffix = ".jpg" if "jpeg" in (mime_type or "").lower() or "jpg" in (mime_type or "").lower() else ".png"
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / f"in{suffix}"
                dst = Path(tmp) / "out.jpg"
                src.write_bytes(data)
                cmd = [sips_bin]
                if needs_resize:
                    cmd.extend(["-Z", str(max_dim)])
                cmd.extend(["-s", "format", "jpeg", "-s", "formatOptions", str(jpeg_quality), str(src), "--out", str(dst)])
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                if dst.is_file() and dst.stat().st_size > 0:
                    return dst.read_bytes(), "image/jpeg"
        except Exception as exc:
            logger.debug("sips image compression failed (%s); trying ffmpeg fallback.", exc)

    # Backend 3: ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            suffix = ".jpg" if "jpeg" in (mime_type or "").lower() or "jpg" in (mime_type or "").lower() else ".png"
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / f"in{suffix}"
                dst = Path(tmp) / "out.jpg"
                src.write_bytes(data)
                vf = f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease"
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", str(src), "-vf", vf, "-frames:v", "1", "-q:v", "4", str(dst)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                )
                if dst.is_file() and dst.stat().st_size > 0:
                    return dst.read_bytes(), "image/jpeg"
        except Exception as exc:
            logger.debug("ffmpeg image compression failed (%s); sending original bytes.", exc)

    return data, mime_type


def _extract_critic_json(raw_text: str) -> CriticEvaluation:
    """Parse CriticEvaluation JSON cleanly, stripping <think> blocks and markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Vision Critic returned an empty response.")

    # Strip reasoning blocks emitted by DeepSeek-R1 / Qwen3-Thinking models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Unwrap markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    return CriticEvaluation.model_validate_json(text)


def probe_critic_endpoint(cfg: CriticConfig) -> dict[str, Any]:
    """Probe a Critic provider endpoint (GET /models for OpenAI-compatible/Unsloth, config check for Gemini)."""
    if cfg.provider == "gemini":
        return {
            "ok": bool(cfg.api_key and cfg.api_key != "your_gemini_api_key_here"),
            "provider": cfg.provider,
            "model": cfg.model,
            "api_mode": "native",
            "base_url": None,
            "available_models": [cfg.model],
            "message": "Gemini API key configured." if cfg.api_key else "GOOGLE_API_KEY is not configured.",
        }

    assert cfg.base_url is not None
    headers: dict[str, str] = {}
    if cfg.api_key and cfg.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    url = f"{cfg.base_url.rstrip('/')}/models"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers)
        if resp.status_code == 401 and _is_local_url(cfg.base_url):
            return {
                "ok": False,
                "provider": cfg.provider,
                "model": cfg.model,
                "api_mode": cfg.api_mode,
                "base_url": cfg.base_url,
                "available_models": [],
                "message": (
                    "HTTP 401 Unauthorized from local Unsloth server. "
                    "Set UNSLOTH_STUDIO_AUTH_TOKEN (sk-unsloth-...) or CRITIC_API_KEY in .env."
                ),
            }
        if resp.status_code >= 400:
            return {
                "ok": False,
                "provider": cfg.provider,
                "model": cfg.model,
                "api_mode": cfg.api_mode,
                "base_url": cfg.base_url,
                "available_models": [],
                "message": f"Endpoint returned HTTP {resp.status_code}: {resp.text[:300]}",
            }
        payload = resp.json()
        models = [
            str(m.get("id"))
            for m in (payload.get("data") or [])
            if isinstance(m, dict) and m.get("id")
        ]
        return {
            "ok": True,
            "provider": cfg.provider,
            "model": cfg.model,
            "api_mode": cfg.api_mode,
            "base_url": cfg.base_url,
            "available_models": models[:50],
            "message": f"Connected via {cfg.api_mode} ({len(models)} model(s) listed).",
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": cfg.provider,
            "model": cfg.model,
            "api_mode": cfg.api_mode,
            "base_url": cfg.base_url,
            "available_models": [],
            "message": f"Connection failed: {type(exc).__name__}: {exc}",
        }

RUBRIC_ANCHORS: dict[str, dict[int, str]] = {
    "reference_and_design_fidelity": {
        1: "Rendered product completely contradicts attached reference image(s) or prompt/storyboard (wrong product category, silhouette, or colorway).",
        2: "Recognizable general object category, but major silhouette proportions, structural parts, or primary colorway deviate strongly from references/spec (including washed-out pastel/emissive color distortion).",
        3: "Core product form and primary colors match the brief/references, though secondary trim, surface finish, liquid depth, or specific shot beats feel generic or simplified.",
        4: "Faithfully reproduces reference silhouette, sub-assembly layout, saturated colorway palette, and requested commercial story beats across keyframes with zero major defects.",
        5: "Exceptional commercial design fidelity: signature proportions, crisp luxury finishes, rich accurate material palette, and hero beats match reference material cleanly.",
    },
    "framing_and_composition": {
        1: "Product missing, out of frame, severely cropped (>30% cut off), or camera faces empty space.",
        2: "Part of hero product or moving assembly clips frame edges in >=1 keyframe, product occupies <15% of frame width, or hero contours are blurry/out-of-focus.",
        3: "Entire product stays inside frame, but off-center, overly distant, staged at a flat angle, or thin bezels/edges show noticeable aliasing/softness.",
        4: "Razor-sharp hero focus, well-centered with comfortable margins across all keyframes (`min_camera_view_ratio >= 0.7`), clean backdrop without harsh horizon seams, and strong 3D commercial perspective.",
        5: "Studio-grade razor-sharp hero composition with balanced negative space, crisp silhouette readability, and deliberate cinematic angle progression.",
    },
    "lighting_and_materials": {
        1: "Pitch-black/blank frames, blown-out clipped white, or flat unlit silhouettes (mean < 0.03 or highlight_clip_ratio > 0.25).",
        2: "Transparent backface ghosting/sorting halos, heavy grainy shadows/refraction noise, flat plastic shaders, or blown-out grey floor breaking dark studio mood.",
        3: "Product is readable, but displays moderate refraction grain, washed-out/milky emissive tint on glass/liquid, weak rim separation, or uneven studio floor spill.",
        4: "Noise-free 3-point studio lighting (key/fill/rim) with crisp specular reflections, clean exposure (`exposure_ok == True`), clean dark studio floor/shadows, and distinct refractive/metallic/matte PBR separation.",
        5: "Luxury commercial lookdev quality: razor-sharp specular edge highlights, deep non-emissive translucent glass/liquid depth, noise-free shadows, and tactile material contrast.",
    },
    "motion_and_temporal_coherence": {
        1: "Static scene with zero visible camera or product motion between early and final keyframes (`motion_detected == False`).",
        2: "Barely perceptible camera/part shift, erratic camera jump, or misses requested animation/exploded/reveal beats.",
        3: "Visible progression from start to end keyframe, but pacing feels uneven or mechanical/product storytelling is minimal.",
        4: "Smooth, purposeful timeline progression across opening hero, orbit/reveal, and late showcase keyframes aligned with `plan.json`.",
        5: "Cinematic commercial choreography: every keyframe advances framing and mechanical/product storytelling smoothly, ready for downstream I2V/GPU handoff.",
    },
    "geometry_and_downstream_readiness": {
        1: "Broken/missing meshes, severe z-fighting, default `Cube`/`Sphere` placeholders, or extreme broken world scale (<0.02m or >15m).",
        2: "Noticeable mesh clipping/interpenetration, double-wall transparency artifacts, floating unattached components, missing PBR setup, or `downstream_readiness.cycles_ready == False`.",
        3: "Intact assembly, but overly simplistic/boxy low-poly primitives lacking wall thickness, glass base, collar/plaque craft, or showing sub-pixel bezel aliasing.",
        4: "Clean non-clipping multi-part commercial geometry at realistic meter scale (`scale_sanity == True`), authentic wall thickness/bevels, PBR `Principled BSDF` setup, and strong `downstream_readiness`.",
        5: "Production-grade crafted assembly with crisp multi-segment bevels, authentic glass wall thickness/internal details, plausible mechanical clearances, and full Cycles + I2V readiness.",
    },
}


def _build_critic_system_instruction() -> str:
    anchor_blocks: list[str] = []
    for idx, (criterion, levels) in enumerate(RUBRIC_ANCHORS.items(), start=1):
        lines = [f"{idx}. {criterion}:"]
        for score in range(1, 6):
            lines.append(f"   - {score}: {levels[score]}")
        anchor_blocks.append("\n".join(lines))

    return (
        "You are an uncompromising, luxury-commercial 3D Art Director and Vision Critic evaluating "
        "1280x720 Blender 5.3 preview keyframes and Downstream Readiness telemetry (for offline Cycles GPU "
        "rendering and generative I2V/V2V models such as Seedance).\n\n"
        "EVIDENCE-FIRST PROTOCOL (REQUIRED):\n"
        "First populate `evidence` for all 5 criteria by citing concrete observations from specific "
        "reference image filenames (if provided), keyframe filenames (e.g. frame_0001.png, frame_0120.png), "
        "and objective `downstream_readiness` / `telemetry` metrics. "
        "If NO reference images are attached, evaluate `reference_and_design_fidelity` strictly against "
        "the prompt and storyboard `design_spec`.\n"
        "Only after recording evidence, assign integer scores 1-5 strictly using the Behaviorally "
        "Anchored Rating Scale (BARS) and HARD SCORE CAPS below:\n\n"
        "MANDATORY HARD SCORE CAPS (DO NOT INFLATE SCORES):\n"
        "- Transparent alpha-blended ghosting / double-wall backface sorting halo on glass -> log `critical` or `major` issue and cap `lighting_and_materials <= 2` and `geometry_and_downstream_readiness <= 2`.\n"
        "- Washed-out emissive / chalky pastel / milky plastic look on glass or liquid (instead of deep saturated refraction) -> log `major` issue and cap `lighting_and_materials <= 3` and `reference_and_design_fidelity <= 3`.\n"
        "- Visible grainy/noisy shadows, speckled refraction noise, or over-lit washed-out bright grey floor breaking a dark luxury mood -> log `major` issue and cap `lighting_and_materials <= 3`.\n"
        "- Blurry/soft hero focus (excessive DOF blur) or broken/aliased thin bezels -> log `major` issue and cap `framing_and_composition <= 3`.\n"
        "- Boxy low-poly primitive look lacking physical glass wall thickness, heavy base, internal details, or crisp plaque/collar craft -> log `major` issue and cap `geometry_and_downstream_readiness <= 3`.\n"
        "- Reserve score `5` strictly for razor-sharp, noise-free, studio-commercial quality with zero major issues. Score `4` requires crisp edges, clean materials, and zero major defects.\n\n"
        + "\n\n".join(anchor_blocks)
        + "\n\nFor every issue found, specify severity (critical / major / minor), category, "
        "defect_class (`structural_code` for issues fixable in Blender Python code such as silhouette, "
        "interpenetration, floating/slipping contact, framing, camera trajectory, timing, missing PBR, "
        "alpha-blended ghosting, or emissive washout; vs `visual_prior_only` for photorealistic path-tracing "
        "or generative prior limitations beyond Eevee/procedural code such as multi-bounce glass caustics, "
        "micro-condensation droplets, organic skin/hair/foam/fabric fray, or fine film grain best delegated "
        "to offline Cycles GPU or generative I2V), affected frame filenames, a concrete description, and a "
        "specific actionable_fix referencing the target script function (e.g. setup_camera, "
        "setup_stage_and_lighting, build_product, setup_materials, animate_scene).\n"
        "Be strictly factual based only on the provided reference images, preview frames, storyboard, and telemetry."
    )


CRITIC_SYSTEM_INSTRUCTION = _build_critic_system_instruction()


def _get_max_critic_rounds() -> int:
    raw = os.getenv("CODE2VIDEO_MAX_CRITIC_ROUNDS", str(DEFAULT_MAX_CRITIC_ROUNDS))
    try:
        val = int(raw.strip())
    except ValueError:
        val = DEFAULT_MAX_CRITIC_ROUNDS
    return max(1, min(val, 5))


def _get_critic_pass_score() -> float:
    raw = os.getenv("CODE2VIDEO_CRITIC_PASS_SCORE", str(DEFAULT_CRITIC_PASS_SCORE))
    try:
        val = float(raw.strip())
    except ValueError:
        val = DEFAULT_CRITIC_PASS_SCORE
    return max(1.0, min(val, 5.0))


def _get_min_criterion_floor() -> int:
    raw = os.getenv("CODE2VIDEO_CRITIC_MIN_CRITERION_SCORE", str(DEFAULT_MIN_CRITERION_SCORE))
    try:
        val = int(raw.strip())
    except ValueError:
        val = DEFAULT_MIN_CRITERION_SCORE
    return max(1, min(val, 5))


def _select_best_revision(reports: list[dict[str, Any]]) -> str | None:
    if not reports:
        return None
    best_idx = 0
    best_score = -1.0
    for idx, rep in enumerate(reports):
        score = float(rep.get("overall_score", 0.0))
        if score >= best_score:
            best_score = score
            best_idx = idx
    return reports[best_idx].get("revision")


def evaluate_pass_gate(
    evaluation: CriticEvaluation,
    *,
    pass_threshold: float,
    min_criterion_floor: int,
    forbid_critical: bool = True,
    forbid_major: bool = False,
) -> tuple[float, int, bool]:
    """Compute overall_score, min_score_observed, and whether the pass gate passes."""
    scores = evaluation.scores
    score_values = (
        scores.reference_and_design_fidelity,
        scores.framing_and_composition,
        scores.lighting_and_materials,
        scores.motion_and_temporal_coherence,
        scores.geometry_and_downstream_readiness,
    )
    overall = round(sum(score_values) / 5.0, 2)
    min_score = min(score_values)
    has_critical = any(issue.severity == "critical" for issue in evaluation.issues)
    has_major = any(issue.severity == "major" for issue in evaluation.issues)
    passed = (
        (overall >= pass_threshold)
        and (min_score >= min_criterion_floor)
        and (not forbid_critical or not has_critical)
        and (not forbid_major or not has_major)
    )
    return overall, min_score, passed


def _call_gemini_vision_critic(
    items: list[dict[str, Any]],
    cfg: CriticConfig,
) -> tuple[CriticEvaluation, str]:
    api_key = cfg.api_key
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY (or GEMINI_API_KEY) is not configured.")

    primary_model = cfg.model
    fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-flash-lite-latest").strip()

    parts: list[types.Part] = []
    for item in items:
        if item["type"] == "text":
            parts.append(types.Part.from_text(text=item["text"]))
        elif item["type"] == "image" and cfg.send_images != "false":
            parts.append(types.Part.from_bytes(data=item["data"], mime_type=item["mime_type"]))

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=1.5,
                max_delay=8.0,
            )
        ),
    )
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=CriticEvaluation,
        system_instruction=CRITIC_SYSTEM_INSTRUCTION,
    )
    contents = [types.Content(role="user", parts=parts)]

    model_used = primary_model
    try:
        resp = client.models.generate_content(
            model=primary_model,
            contents=contents,
            config=config,
        )
    except genai_errors.ServerError as exc:
        if (
            getattr(exc, "code", None) == 503
            and fallback_model
            and fallback_model != primary_model
        ):
            logger.warning(
                "Vision Critic model %r returned 503 UNAVAILABLE; falling back to %r.",
                primary_model,
                fallback_model,
            )
            model_used = fallback_model
            resp = client.models.generate_content(
                model=fallback_model,
                contents=contents,
                config=config,
            )
        else:
            raise

    evaluation = _extract_critic_json(resp.text or "")
    return evaluation, model_used


def _extract_responses_api_text(data: dict[str, Any]) -> str:
    """Extract assistant text from OpenAI / Unsloth /v1/responses JSON payload."""
    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct

    chunks: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("text"), str) and item.get("type") in ("output_text", "text"):
            chunks.append(item["text"])
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("output_text", "text") and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return "\n".join(chunks).strip()


def _call_openai_responses_critic(
    items: list[dict[str, Any]],
    cfg: CriticConfig,
) -> tuple[CriticEvaluation, str]:
    """Call OpenAI or Unsloth Studio native Responses API (POST /v1/responses)."""
    if not cfg.base_url:
        raise RuntimeError(f"CRITIC_BASE_URL is required for provider {cfg.provider!r}.")
    if not cfg.api_key and not _is_local_url(cfg.base_url):
        raise RuntimeError(
            f"API key missing for critic provider {cfg.provider!r}. "
            "Set CRITIC_API_KEY (or OPENAI_API_KEY / DEEPSEEK_API_KEY / UNSLOTH_STUDIO_AUTH_TOKEN)."
        )

    include_images = cfg.send_images != "false"
    user_content: list[dict[str, Any]] = []
    raw_img_bytes_total = 0
    sent_img_bytes_total = 0
    for item in items:
        if item["type"] == "text":
            user_content.append({"type": "input_text", "text": item["text"]})
        elif item["type"] == "image" and include_images:
            raw_bytes = item["data"]
            raw_img_bytes_total += len(raw_bytes)
            img_bytes, img_mime = _prepare_critic_image(
                raw_bytes,
                item.get("mime_type", "image/png"),
                cfg.image_max_dim,
                cfg.image_jpeg_quality,
            )
            sent_img_bytes_total += len(img_bytes)
            b64 = base64.b64encode(img_bytes).decode("ascii")
            user_content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{img_mime};base64,{b64}",
                }
            )

    if raw_img_bytes_total > 0 and sent_img_bytes_total < raw_img_bytes_total:
        logger.info(
            "Compressed critic images for %s: %d -> %d bytes (max_dim=%s, q=%d).",
            cfg.provider,
            raw_img_bytes_total,
            sent_img_bytes_total,
            cfg.image_max_dim,
            cfg.image_jpeg_quality,
        )

    payload: dict[str, Any] = {
        "model": cfg.model,
        "instructions": CRITIC_SYSTEM_INSTRUCTION + _JSON_CONTRACT_APPENDIX,
        "input": [
            {
                "role": "user",
                "content": user_content,
            }
        ],
        "temperature": 0.0,
        "stream": False,
        "text": {"format": {"type": "json_object"}},
    }
    if cfg.reasoning_effort:
        payload["reasoning"] = {"effort": cfg.reasoning_effort}

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if cfg.api_key and cfg.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    endpoint = f"{cfg.base_url.rstrip('/')}/responses"
    http_timeout = httpx.Timeout(connect=30.0, read=float(cfg.timeout_sec), write=60.0, pool=30.0)
    with httpx.Client(timeout=http_timeout) as client:
        current_payload = dict(payload)
        resp = client.post(endpoint, headers=headers, json=current_payload)
        for _ in range(2):
            if resp.status_code not in (400, 422):
                break
            low = resp.text.lower()
            drop_keys: list[str] = []
            if "text" in current_payload and any(tok in low for tok in ("text", "format", "json_object")):
                drop_keys.append("text")
            if "reasoning" in current_payload and "reasoning" in low:
                drop_keys.append("reasoning")
            if not drop_keys:
                break
            logger.warning(
                "Responses endpoint %s rejected %s; retrying without those field(s).",
                endpoint,
                ", ".join(drop_keys),
            )
            current_payload = {k: v for k, v in current_payload.items() if k not in drop_keys}
            resp = client.post(endpoint, headers=headers, json=current_payload)

    if resp.status_code == 400 and include_images:
        err_lower = resp.text.lower()
        if any(tok in err_lower for tok in ("input_image", "image_url", "vision", "multimodal")):
            raise RuntimeError(
                f"Model {cfg.model!r} at {cfg.base_url} rejected multimodal input_image (HTTP 400). "
                "Load a Vision-Language model in Unsloth Studio (e.g. Qwen-VL / DeepSeek-VL) "
                "or set CRITIC_SEND_IMAGES=false for telemetry-only critique."
            )

    if resp.status_code >= 400:
        raise RuntimeError(
            f"Critic Responses endpoint {endpoint} returned HTTP {resp.status_code}: {resp.text[:500]}"
        )

    data = resp.json()
    try:
        from opentelemetry import trace as _otel_trace

        usage = data.get("usage") if isinstance(data, dict) else None
        usage_attrs: dict[str, Any] = {
            "code2video.critic.raw_image_bytes": raw_img_bytes_total,
            "code2video.critic.sent_image_bytes": sent_img_bytes_total,
        }
        if isinstance(usage, dict):
            if usage.get("input_tokens") is not None:
                usage_attrs["gen_ai.usage.input_tokens"] = int(usage["input_tokens"])
            if usage.get("output_tokens") is not None:
                usage_attrs["gen_ai.usage.output_tokens"] = int(usage["output_tokens"])
        telemetry_otel.set_span_attributes(_otel_trace.get_current_span(), usage_attrs)
    except Exception:
        pass
    raw_text = _extract_responses_api_text(data)
    evaluation = _extract_critic_json(raw_text)
    return evaluation, f"{cfg.provider}:{cfg.model}"


def _call_openai_chat_completions_critic(
    items: list[dict[str, Any]],
    cfg: CriticConfig,
) -> tuple[CriticEvaluation, str]:
    if not cfg.base_url:
        raise RuntimeError(f"CRITIC_BASE_URL is required for provider {cfg.provider!r}.")
    if not cfg.api_key and not _is_local_url(cfg.base_url):
        raise RuntimeError(
            f"API key missing for critic provider {cfg.provider!r}. "
            "Set CRITIC_API_KEY (or OPENAI_API_KEY / DEEPSEEK_API_KEY / UNSLOTH_STUDIO_AUTH_TOKEN)."
        )

    include_images = cfg.send_images != "false"
    user_content: list[dict[str, Any]] = []
    raw_img_bytes_total = 0
    sent_img_bytes_total = 0
    img_detail = "auto" if cfg.image_max_dim else "high"
    for item in items:
        if item["type"] == "text":
            user_content.append({"type": "text", "text": item["text"]})
        elif item["type"] == "image" and include_images:
            raw_bytes = item["data"]
            raw_img_bytes_total += len(raw_bytes)
            img_bytes, img_mime = _prepare_critic_image(
                raw_bytes,
                item.get("mime_type", "image/png"),
                cfg.image_max_dim,
                cfg.image_jpeg_quality,
            )
            sent_img_bytes_total += len(img_bytes)
            b64 = base64.b64encode(img_bytes).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{img_mime};base64,{b64}",
                        "detail": img_detail,
                    },
                }
            )

    if raw_img_bytes_total > 0 and sent_img_bytes_total < raw_img_bytes_total:
        logger.info(
            "Compressed critic images for %s: %d -> %d bytes (max_dim=%s, q=%d).",
            cfg.provider,
            raw_img_bytes_total,
            sent_img_bytes_total,
            cfg.image_max_dim,
            cfg.image_jpeg_quality,
        )

    if not include_images:
        user_payload_content: Any = "\n\n".join(c["text"] for c in user_content if c["type"] == "text")
    else:
        user_payload_content = user_content

    payload: dict[str, Any] = {
        "model": cfg.model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": CRITIC_SYSTEM_INSTRUCTION + _JSON_CONTRACT_APPENDIX,
            },
            {
                "role": "user",
                "content": user_payload_content,
            },
        ],
        "response_format": {"type": "json_object"},
    }
    if cfg.reasoning_effort:
        payload["reasoning_effort"] = cfg.reasoning_effort

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if cfg.api_key and cfg.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"
    http_timeout = httpx.Timeout(connect=30.0, read=float(cfg.timeout_sec), write=60.0, pool=30.0)
    with httpx.Client(timeout=http_timeout) as client:
        current_payload = dict(payload)
        resp = client.post(endpoint, headers=headers, json=current_payload)
        for _ in range(2):
            if resp.status_code not in (400, 422):
                break
            low = resp.text.lower()
            drop_keys = []
            if "response_format" in current_payload and "response_format" in low:
                drop_keys.append("response_format")
            if "reasoning_effort" in current_payload and "reasoning" in low:
                drop_keys.append("reasoning_effort")
            if not drop_keys:
                break
            logger.warning(
                "Critic endpoint %s rejected %s; retrying without those field(s).",
                endpoint,
                ", ".join(drop_keys),
            )
            current_payload = {k: v for k, v in current_payload.items() if k not in drop_keys}
            resp = client.post(endpoint, headers=headers, json=current_payload)

    if resp.status_code == 400 and include_images:
        err_lower = resp.text.lower()
        if any(tok in err_lower for tok in ("image_url", "vision", "multimodal", "unknown variant")):
            raise RuntimeError(
                f"Model {cfg.model!r} at {cfg.base_url} rejected multimodal image_url inputs (HTTP 400). "
                "Load a Vision-Language model in Unsloth Studio (e.g. Qwen-VL / DeepSeek-VL) "
                "or set CRITIC_SEND_IMAGES=false for telemetry-only critique."
            )

    if resp.status_code >= 400:
        raise RuntimeError(
            f"Critic endpoint {endpoint} returned HTTP {resp.status_code}: {resp.text[:500]}"
        )

    data = resp.json()
    try:
        from opentelemetry import trace as _otel_trace

        usage = data.get("usage") if isinstance(data, dict) else None
        usage_attrs = {
            "code2video.critic.raw_image_bytes": raw_img_bytes_total,
            "code2video.critic.sent_image_bytes": sent_img_bytes_total,
        }
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                usage_attrs["gen_ai.usage.input_tokens"] = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                usage_attrs["gen_ai.usage.output_tokens"] = int(usage["completion_tokens"])
        telemetry_otel.set_span_attributes(_otel_trace.get_current_span(), usage_attrs)
    except Exception:
        pass
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Critic endpoint returned zero choices: {str(data)[:300]}")
    msg_content = (choices[0].get("message") or {}).get("content", "")
    if isinstance(msg_content, list):
        raw_text = "\n".join(
            part.get("text", "") for part in msg_content if isinstance(part, dict) and part.get("text")
        )
    else:
        raw_text = str(msg_content or "")

    evaluation = _extract_critic_json(raw_text)
    return evaluation, f"{cfg.provider}:{cfg.model}"


def _call_vision_critic(
    items: list[dict[str, Any]],
    cfg: CriticConfig | None = None,
) -> tuple[CriticEvaluation, str]:
    resolved = cfg or resolve_critic_config()
    if resolved.provider == "gemini":
        return _call_gemini_vision_critic(items, resolved)
    if resolved.api_mode == "responses":
        return _call_openai_responses_critic(items, resolved)
    return _call_openai_chat_completions_critic(items, resolved)


async def _evaluate_preview_with_critic_impl(
    *,
    job_id: str,
    revision: Optional[str] = None,
    focus_notes: str = "",
    tool_context: Optional[ToolContext] = None,
    jobs_root: Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_mode: str | None = None,
) -> dict[str, Any]:
    """Internal implementation of Vision Critic evaluation supporting custom jobs_root & provider overrides."""
    try:
        rev_data = job_store.read_revision(job_id=job_id, revision=revision, jobs_root=jobs_root)
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    rev_name = rev_data["revision"]
    frame_paths = [Path(p) for p in rev_data.get("preview_frames") or [] if Path(p).is_file()]
    if not frame_paths:
        return {
            "status": "error",
            "job_id": job_id,
            "revision": rev_name,
            "error_summary": (
                f"Revision '{rev_name}' has no preview PNG frames. "
                "Run mode='preview' before calling evaluate_preview_with_critic."
            ),
        }

    plan_summary: dict[str, Any] | None = None
    try:
        plan_data = job_store.read_job_plan(job_id=job_id, jobs_root=jobs_root)
        plan_summary = plan_data.get("plan")
    except FileNotFoundError:
        plan_summary = None

    ref_records = job_store.list_reference_images(job_id=job_id, jobs_root=jobs_root)
    commercial_spec = job_store.read_commercial_spec(job_id=job_id, jobs_root=jobs_root)
    telemetry = rev_data.get("telemetry") or {}
    downstream_readiness = telemetry.get("downstream_readiness")

    existing_reports = job_store.list_critic_reports(job_id=job_id, jobs_root=jobs_root)
    critic_round = len(existing_reports) + 1
    max_rounds = _get_max_critic_rounds()
    spec_gates = (commercial_spec or {}).get("gates") or {}
    pass_threshold = float(spec_gates.get("min_critic_overall_score", _get_critic_pass_score()))
    min_floor = int(spec_gates.get("min_critic_criterion_score", _get_min_criterion_floor()))
    forbid_critical = bool(spec_gates.get("forbid_critical_issues", True))
    forbid_major = bool(spec_gates.get("forbid_major_issues", False))

    context_blob = {
        "job_id": job_id,
        "revision": rev_name,
        "critic_round": critic_round,
        "max_rounds": max_rounds,
        "focus_notes": focus_notes,
        "reference_count": len(ref_records),
        "commercial_spec": commercial_spec,
        "downstream_readiness": downstream_readiness,
        "telemetry": telemetry,
        "storyboard_plan": plan_summary,
    }
    items: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Evaluate these rendered Blender 5.3 preview keyframes against the 5-criterion "
                "commercial pre-vis rubric and return structured JSON feedback.\n\nContext:\n"
                + json.dumps(context_blob, indent=2)
            ),
        }
    ]

    evaluated_refs: list[str] = []
    if ref_records:
        for idx, ref in enumerate(ref_records, start=1):
            ref_path = Path(ref["stored_path"])
            label = (
                f"Reference Image {idx}: {ref['filename']} "
                f"(role={ref.get('role', 'product_hero')}, notes={ref.get('notes', '')})"
            )
            items.append({"type": "text", "text": label})
            items.append(
                {
                    "type": "image",
                    "data": ref_path.read_bytes(),
                    "mime_type": ref.get("mime_type", "image/png"),
                }
            )
            evaluated_refs.append(ref["filename"])
    else:
        items.append(
            {
                "type": "text",
                "text": (
                    "Reference Images: None attached. Evaluate reference_and_design_fidelity "
                    "against the storyboard plan's design_spec, product_name, materials_palette, and prompt."
                ),
            }
        )

    evaluated_names: list[str] = []
    for fp in frame_paths:
        items.append({"type": "text", "text": f"Rendered Preview Keyframe: {fp.name}"})
        items.append({"type": "image", "data": fp.read_bytes(), "mime_type": "image/png"})
        evaluated_names.append(fp.name)

    resolved_cfg = resolve_critic_config(
        provider=provider,
        model=model,
        base_url=base_url,
        api_mode=api_mode,
    )
    t_critic_start = time.monotonic()
    with telemetry_otel.trace_span(
        "gen_ai.chat.critic",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": resolved_cfg.provider,
            "gen_ai.request.model": resolved_cfg.model,
            "code2video.job_id": job_id,
            "code2video.revision": rev_name,
            "code2video.critic.api_mode": resolved_cfg.api_mode,
            "code2video.critic.round": critic_round,
            "code2video.critic.image_max_dim": resolved_cfg.image_max_dim,
            "code2video.critic.reasoning_effort": resolved_cfg.reasoning_effort,
            "code2video.critic.frame_count": len(evaluated_names),
            "code2video.critic.reference_count": len(evaluated_refs),
        },
    ) as critic_span:
        try:
            evaluation, model_used = await asyncio.to_thread(_call_vision_critic, items, resolved_cfg)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t_critic_start) * 1000.0
            critic_span.record_exception(exc)
            telemetry_otel.set_span_attributes(critic_span, {"code2video.status": "error"})
            telemetry_otel.record_critic_metrics(
                elapsed_ms,
                provider=resolved_cfg.provider,
                api_mode=resolved_cfg.api_mode,
                overall_score=None,
                passed=None,
            )
            return {
                "status": "error",
                "job_id": job_id,
                "revision": rev_name,
                "error_summary": f"Vision Critic evaluation failed: {exc}",
            }

        scores = evaluation.scores
        overall, min_score, passed = evaluate_pass_gate(
            evaluation,
            pass_threshold=pass_threshold,
            min_criterion_floor=min_floor,
            forbid_critical=forbid_critical,
            forbid_major=forbid_major,
        )
        previous_scores = [
            float(r["overall_score"])
            for r in existing_reports
            if r.get("overall_score") is not None
        ]
        early_stop = code_governance.evaluate_early_stop_policy(
            evaluation_issues=evaluation.issues,
            overall_score=overall,
            passed=passed,
            critic_round=critic_round,
            max_rounds=max_rounds,
            previous_scores=previous_scores,
            downstream_readiness=downstream_readiness,
        )
        next_action = early_stop["next_action"]
        elapsed_ms = (time.monotonic() - t_critic_start) * 1000.0
        telemetry_otel.set_span_attributes(
            critic_span,
            {
                "gen_ai.response.model": model_used,
                "code2video.critic.overall_score": overall,
                "code2video.critic.passed": passed,
                "code2video.critic.next_action": next_action,
                "code2video.critic.structural_issues": int(early_stop["structural_issue_count"]),
                "code2video.critic.visual_prior_issues": int(early_stop["visual_prior_issue_count"]),
                "code2video.critic.early_stop_triggered": bool(early_stop["early_stop_triggered"]),
                "code2video.status": "success",
            },
        )
        telemetry_otel.record_critic_metrics(
            elapsed_ms,
            provider=resolved_cfg.provider,
            api_mode=resolved_cfg.api_mode,
            overall_score=overall,
            passed=passed,
        )

    report = CriticReport(
        job_id=job_id,
        revision=rev_name,
        model_used=model_used,
        rubric_version=RUBRIC_VERSION,
        critic_round=critic_round,
        max_rounds=max_rounds,
        pass_threshold=pass_threshold,
        min_criterion_floor=min_floor,
        min_score_observed=min_score,
        passed=passed,
        next_action=next_action,
        early_stop_triggered=bool(early_stop["early_stop_triggered"]),
        early_stop_reason=early_stop["early_stop_reason"],
        recommended_downstream_handoff=early_stop["recommended_downstream_handoff"],
        score_delta_from_prev=early_stop["score_delta_from_prev"],
        structural_issue_count=int(early_stop["structural_issue_count"]),
        visual_prior_issue_count=int(early_stop["visual_prior_issue_count"]),
        evidence=evaluation.evidence,
        scores=scores,
        overall_score=overall,
        summary=evaluation.summary,
        issues=evaluation.issues,
        evaluated_frames=evaluated_names,
        evaluated_references=evaluated_refs,
        downstream_readiness_snapshot=downstream_readiness,
    )

    critic_path = job_store.save_critic_report(
        job_id=job_id,
        revision=rev_name,
        report_data=report.model_dump(),
        jobs_root=jobs_root,
    )

    all_reports = job_store.list_critic_reports(job_id=job_id, jobs_root=jobs_root)
    best_revision = _select_best_revision(all_reports) or rev_name

    critic_artifact: str | None = None
    if tool_context is not None:
        critic_artifact = f"{job_id}_{rev_name}_critic.md"
        await tool_context.save_artifact(
            filename=critic_artifact,
            artifact=types.Part.from_bytes(
                data=report.to_markdown().encode("utf-8"),
                mime_type="text/markdown",
            ),
        )

    return {
        "status": "success",
        "job_id": job_id,
        "revision": rev_name,
        "critic_path": str(critic_path),
        "critic_artifact": critic_artifact,
        "rounds_remaining": max(0, max_rounds - critic_round),
        "best_revision": best_revision,
        "report": report.model_dump(),
    }


async def evaluate_preview_with_critic(
    job_id: str,
    revision: Optional[str] = None,
    focus_notes: str = "",
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Run the Reference-Conditioned Vision Critic on rendered preview frames and persist critic.json.

    Args:
        job_id: Target job identifier.
        revision: Optional revision name (e.g. "rev_001"); defaults to the latest revision.
        focus_notes: Optional user constraints or specific aspects to scrutinize.
        tool_context: ADK ToolContext injected automatically for artifact storage.
    """
    return await _evaluate_preview_with_critic_impl(
        job_id=job_id,
        revision=revision,
        focus_notes=focus_notes,
        tool_context=tool_context,
    )


def read_critic_reports(job_id: str) -> dict[str, Any]:
    """Read all Vision Critic evaluation reports for a job across its revisions.

    Args:
        job_id: Target job identifier.
    """
    try:
        reports = job_store.list_critic_reports(job_id=job_id)
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    return {
        "status": "success",
        "job_id": job_id,
        "count": len(reports),
        "best_revision": _select_best_revision(reports),
        "reports": reports,
    }
