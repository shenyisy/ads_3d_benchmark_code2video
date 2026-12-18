"""Google ADK root_agent definition with reference image & preview artifact injection."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors as genai_errors
from google.genai import types

from . import telemetry_otel
from .asset_tools import (
    list_3d_assets,
    read_3d_asset_report,
    register_and_inspect_3d_asset,
)
from .blender_tools import (
    list_jobs,
    patch_job_script,
    read_job_script,
    render_final_revision,
    run_blender_script,
)
from .critic_tools import (
    evaluate_preview_with_critic,
    read_critic_reports,
)
from .plan_tools import (
    approve_storyboard_plan,
    read_storyboard_plan,
    save_storyboard_plan,
)
from .prompts import SYSTEM_INSTRUCTION
from .reference_tools import (
    list_reference_images,
    register_reference_image,
)

load_dotenv(override=False)

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
DEFAULT_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-flash-lite-latest")


async def inject_multimodal_artifacts_callback(
    callback_context: Context,
    llm_request: LlmRequest,
) -> None:
    """Inject newly registered reference images and preview keyframes into the next LLM turn."""
    pending_refs = callback_context.state.get("pending_reference_artifacts")
    if pending_refs:
        callback_context.state["pending_reference_artifacts"] = []
        ref_parts: list[types.Part] = [
            types.Part.from_text(
                text=(
                    "Commercial Product Reference Input — match the product silhouette, proportions, "
                    "material finishes, colorway palette, and lighting mood shown below:"
                )
            )
        ]
        ref_loaded = 0
        for item in pending_refs:
            artifact_name = item.get("artifact_name") if isinstance(item, dict) else str(item)
            role = item.get("role", "product_hero") if isinstance(item, dict) else "product_hero"
            notes = item.get("notes", "") if isinstance(item, dict) else ""
            try:
                part = await callback_context.load_artifact(artifact_name)
            except Exception:
                logger.exception("Failed loading reference artifact %s", artifact_name)
                continue
            if part is None:
                continue
            ref_parts.append(
                types.Part.from_text(
                    text=f"Reference image: {artifact_name} (role={role}, notes={notes})"
                )
            )
            ref_parts.append(part)
            ref_loaded += 1
        if ref_loaded > 0:
            llm_request.contents.append(types.Content(role="user", parts=ref_parts))
            try:
                from opentelemetry import trace as _otel_trace

                _otel_trace.get_current_span().add_event(
                    "code2video.artifacts_injected",
                    {"artifact_kind": "reference", "count": ref_loaded},
                )
            except Exception:
                pass

    pending_previews = callback_context.state.get("pending_preview_artifacts")
    if pending_previews:
        callback_context.state["pending_preview_artifacts"] = []
        preview_parts: list[types.Part] = [
            types.Part.from_text(
                text=(
                    "Visual self-check input — inspect these rendered preview keyframes "
                    "(reference fidelity, framing, lighting/materials, motion progression, and "
                    "downstream readiness) before calling evaluate_preview_with_critic or patching:"
                )
            )
        ]
        preview_loaded = 0
        for artifact_name in pending_previews:
            try:
                part = await callback_context.load_artifact(artifact_name)
            except Exception:
                logger.exception("Failed loading preview artifact %s", artifact_name)
                continue
            if part is None:
                continue
            preview_parts.append(types.Part.from_text(text=f"Preview frame: {artifact_name}"))
            preview_parts.append(part)
            preview_loaded += 1
        if preview_loaded > 0:
            llm_request.contents.append(types.Content(role="user", parts=preview_parts))
            try:
                from opentelemetry import trace as _otel_trace

                _otel_trace.get_current_span().add_event(
                    "code2video.artifacts_injected",
                    {"artifact_kind": "preview", "count": preview_loaded},
                )
            except Exception:
                pass


async def fallback_on_unavailable_callback(
    callback_context: Context,
    llm_request: LlmRequest,
    error: Exception,
) -> LlmResponse | None:
    """Fall back to GEMINI_FALLBACK_MODEL when the primary model returns 503 UNAVAILABLE."""
    if not isinstance(error, genai_errors.ServerError) or getattr(error, "code", None) != 503:
        return None

    fallback_id = os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    primary_id = llm_request.model or DEFAULT_GEMINI_MODEL
    if not fallback_id or fallback_id == primary_id:
        return None

    logger.warning(
        "Primary model %r returned 503 UNAVAILABLE; falling back to %r.",
        primary_id,
        fallback_id,
    )
    try:
        from opentelemetry import trace as _otel_trace

        _otel_trace.get_current_span().add_event(
            "gen_ai.model_fallback",
            {"primary_model": str(primary_id), "fallback_model": str(fallback_id), "http_status": 503},
        )
    except Exception:
        pass
    fallback_req = llm_request.model_copy(update={"model": fallback_id})
    fallback_llm = Gemini(
        model=fallback_id,
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=1.0,
            max_delay=5.0,
        ),
    )
    last_response: LlmResponse | None = None
    async for resp in fallback_llm.generate_content_async(fallback_req, stream=False):
        last_response = resp
    return last_response


def create_agent(model_name: str | None = None) -> Agent:
    """Construct an ads_video_agent instance configured for a specific Gemini generator model."""
    telemetry_otel.init_otel_telemetry()
    resolved_model = (model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()
    return Agent(
        name="ads_video_agent",
        model=Gemini(
            model=resolved_model,
            retry_options=types.HttpRetryOptions(
                attempts=3,
                initial_delay=2.0,
                max_delay=10.0,
            ),
        ),
        description=(
            "Creates and iteratively refines general commercial product 3D pre-vis videos "
            "using Blender 5.3 Python, conditioned on reference images and external 3D assets, "
            "and verified for Cycles GPU and generative I2V downstream readiness."
        ),
        instruction=SYSTEM_INSTRUCTION,
        tools=[
            register_reference_image,
            list_reference_images,
            save_storyboard_plan,
            read_storyboard_plan,
            approve_storyboard_plan,
            register_and_inspect_3d_asset,
            read_3d_asset_report,
            list_3d_assets,
            run_blender_script,
            evaluate_preview_with_critic,
            read_critic_reports,
            render_final_revision,
            patch_job_script,
            read_job_script,
            list_jobs,
        ],
        before_model_callback=inject_multimodal_artifacts_callback,
        on_model_error_callback=fallback_on_unavailable_callback,
    )


root_agent = create_agent()
