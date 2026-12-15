"""Google ADK tools for structured commercial storyboard planning and approval."""

from __future__ import annotations

from typing import Any, Optional

from google.adk.tools import ToolContext
from google.genai import types
from pydantic import ValidationError

from . import job_store
from .schemas import DownstreamTarget, ShotPlan, StoryboardPlan, VideoRequest


async def save_storyboard_plan(
    raw_prompt: str,
    goal: str,
    design_spec: str,
    scenes: list[ShotPlan],
    product_name: str = "consumer_product",
    product_category: str = "consumer_product",
    style: str = "cinematic commercial product visualization",
    duration_seconds: float = 10.0,
    fps: int = 24,
    resolution_width: int = 1280,
    resolution_height: int = 720,
    key_objects: Optional[list[str]] = None,
    materials_palette: Optional[list[str]] = None,
    downstream_targets: Optional[list[DownstreamTarget]] = None,
    constraints: Optional[list[str]] = None,
    require_approval: bool = False,
    job_id: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Validate and persist request.json, plan.json, and a Markdown storyboard artifact.

    Args:
        raw_prompt: Original natural-language request from the user.
        goal: Concise summary of the commercial story/visual goal.
        design_spec: Product form-factor, scale, and layout specification grounded in prompt/references.
        scenes: Ordered list of ShotPlan beats covering the video timeline.
        product_name: Specific product name or SKU (e.g. "amber_perfume_bottle").
        product_category: High-level product category (e.g. "fragrance_bottle", "audio_hardware", "wearable").
        style: Visual, lookdev, and lighting style description.
        duration_seconds: Target video duration in seconds (default 10.0).
        fps: Target frames per second (default 24).
        resolution_width: Target video width in pixels (default 1280).
        resolution_height: Target video height in pixels (default 720).
        key_objects: List of key 3D objects/sub-assemblies to construct or animate.
        materials_palette: List of primary PBR materials/colors in the scene.
        downstream_targets: Expected downstream handoff targets ("cycles_gpu", "generative_i2v", "standalone_eevee").
        constraints: Explicit user constraints or requirements.
        require_approval: Set True only if the user asked to review the storyboard before rendering.
        job_id: Optional existing job ID (e.g. from register_reference_image); omit to allocate a new job.
        tool_context: ADK ToolContext injected automatically for artifact storage.
    """
    if not scenes:
        return {
            "status": "error",
            "error_summary": "scenes must contain at least one ShotPlan.",
        }

    existing_refs: list[str] = []
    if job_id is not None:
        try:
            existing_refs = [
                r["filename"] for r in job_store.list_reference_images(job_id=job_id)
            ]
        except (ValueError, FileNotFoundError) as exc:
            return {"status": "error", "error_summary": str(exc)}

    targets: list[DownstreamTarget] = downstream_targets or ["cycles_gpu", "generative_i2v"]

    try:
        parsed_scenes = [
            s if isinstance(s, ShotPlan) else ShotPlan.model_validate(s) for s in scenes
        ]
        max_end_frame = max(s.end_frame for s in parsed_scenes)
        total_frames = min(360, max(int(round(duration_seconds * fps)), max_end_frame))

        request_model = VideoRequest(
            raw_prompt=raw_prompt,
            product_name=product_name,
            product_category=product_category,
            goal=goal,
            duration_seconds=duration_seconds,
            fps=fps,
            resolution=[resolution_width, resolution_height],
            style=style,
            downstream_targets=targets,
            reference_images=existing_refs,
            constraints=constraints or [],
        )
        plan_model = StoryboardPlan(
            product_name=product_name,
            product_category=product_category,
            design_spec=design_spec,
            duration_seconds=duration_seconds,
            fps=fps,
            resolution=[resolution_width, resolution_height],
            total_frames=total_frames,
            key_objects=key_objects or [],
            materials_palette=materials_palette or [],
            downstream_targets=targets,
            scenes=parsed_scenes,
            approval_status="draft" if require_approval else "auto_approved",
        )
    except (ValidationError, ValueError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    try:
        saved = job_store.save_job_plan(
            request_data=request_model.model_dump(),
            plan_data=plan_model.model_dump(),
            job_id=job_id,
        )
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    storyboard_md = plan_model.to_markdown(saved["job_id"])
    artifact_name: str | None = None
    if tool_context is not None:
        artifact_name = f"{saved['job_id']}_storyboard.md"
        await tool_context.save_artifact(
            filename=artifact_name,
            artifact=types.Part.from_bytes(
                data=storyboard_md.encode("utf-8"),
                mime_type="text/markdown",
            ),
        )

    return {
        "status": "success",
        "job_id": saved["job_id"],
        "request_path": saved["request_path"],
        "plan_path": saved["plan_path"],
        "approval_status": plan_model.approval_status,
        "reference_images": existing_refs,
        "preview_frame_targets": plan_model.preview_frame_targets(),
        "storyboard_artifact": artifact_name,
        "storyboard_markdown": storyboard_md,
        "plan": plan_model.model_dump(),
    }


def read_storyboard_plan(job_id: str) -> dict[str, Any]:
    """Read request.json and plan.json for a planned job.

    Args:
        job_id: Target job identifier.
    """
    try:
        data = job_store.read_job_plan(job_id=job_id)
        return {"status": "success", **data}
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}


def approve_storyboard_plan(job_id: str) -> dict[str, Any]:
    """Mark a draft storyboard plan as approved so code generation and rendering can proceed.

    Args:
        job_id: Target job identifier whose storyboard plan was approved by the user.
    """
    try:
        updated = job_store.update_plan_approval(job_id=job_id, approval_status="approved")
        return {"status": "success", **updated}
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}
