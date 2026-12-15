"""Google ADK tools for registering and inspecting commercial product reference images."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from google.adk.tools import ToolContext
from google.genai import types

from . import job_store


async def register_reference_image(
    source_path: str,
    job_id: Optional[str] = None,
    role: str = "product_hero",
    notes: str = "",
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Validate, persist, and attach a reference image (PNG/JPEG/WEBP) to a commercial job.

    If job_id is omitted, a new job directory is allocated and returned so subsequent
    planning and Blender script calls attach to the same job_id. Registered images are
    automatically injected into both the Generator Agent's next turn and the Vision Critic.

    Args:
        source_path: Local path (relative to workspace root or absolute) to PNG/JPEG/WEBP image.
        job_id: Optional existing job_id to attach this reference image to.
        role: One of product_hero, orthographic_sheet, material_finish, lighting_mood, composition, other.
        notes: Optional brief note describing what the agent/critic should take from this image.
        tool_context: ADK ToolContext injected automatically for multimodal artifact injection.
    """
    if not isinstance(source_path, str) or not source_path.strip():
        return {"status": "error", "error_summary": "source_path must be a non-empty file path."}

    candidate = Path(source_path.strip())
    if not candidate.is_absolute():
        repo_candidate = Path(__file__).resolve().parent.parent / candidate
        if repo_candidate.exists():
            candidate = repo_candidate

    try:
        stored = job_store.add_reference_image(
            job_id=job_id,
            source_path=candidate,
            role=role,
            notes=notes,
        )
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    resolved_job_id = stored["job_id"]
    record = stored["reference"]
    artifact_name: str | None = None

    if tool_context is not None:
        artifact_name = f"{resolved_job_id}_{record['filename']}"
        ref_bytes = Path(record["stored_path"]).read_bytes()
        await tool_context.save_artifact(
            filename=artifact_name,
            artifact=types.Part.from_bytes(
                data=ref_bytes,
                mime_type=record["mime_type"],
            ),
        )
        pending = list(tool_context.state.get("pending_reference_artifacts") or [])
        pending.append(
            {
                "artifact_name": artifact_name,
                "filename": record["filename"],
                "role": record["role"],
                "notes": record["notes"],
            }
        )
        tool_context.state["pending_reference_artifacts"] = pending

    return {
        "status": "success",
        "job_id": resolved_job_id,
        "reference": record,
        "artifact_name": artifact_name,
        "manifest_path": stored["manifest_path"],
    }


def list_reference_images(job_id: str) -> dict[str, Any]:
    """List all registered reference images for a job.

    Args:
        job_id: Target job identifier.
    """
    try:
        records = job_store.list_reference_images(job_id=job_id)
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    return {
        "status": "success",
        "job_id": job_id,
        "count": len(records),
        "references": records,
    }
