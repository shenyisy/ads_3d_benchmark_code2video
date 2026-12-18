"""Google ADK tools for executing, inspecting, and patching Blender 5.3 scripts."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import weakref
from pathlib import Path
from typing import Any, Optional

from google.adk.tools import ToolContext
from google.genai import types

from . import code_governance, job_store, telemetry_otel

RUNNER_PATH = Path(__file__).resolve().parent / "blender_runner.py"
DEFAULT_MACOS_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ALLOWED_ENV_KEYS = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")
MAX_SCRIPT_BYTES = 100_000
PREVIEW_TIMEOUT_SEC = 150
FINAL_TIMEOUT_SEC = 900
DEFAULT_FINAL_MAX_SAMPLES = 48
MIN_MP4_BYTES = 1024
MAX_MP4_ARTIFACT_BYTES = 50_000_000
DEFAULT_LOCAL_FFPROBE = "/Users/hike/.local/bin/ffprobe"


def _get_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    """Read and clamp an integer environment variable."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(val, max_val))


_LOOP_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def _get_render_lock() -> asyncio.Lock:
    """Return a per-event-loop asyncio.Lock to serialize Blender subprocess execution."""
    loop = asyncio.get_running_loop()
    lock = _LOOP_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _LOOP_LOCKS[loop] = lock
    return lock


def resolve_blender_bin() -> str:
    """Resolve Blender executable path from BLENDER_BIN, PATH, or default macOS app."""
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        return str(Path(env_bin).expanduser().resolve())
    on_path = shutil.which("blender")
    if on_path:
        return str(Path(on_path).resolve())
    if Path(DEFAULT_MACOS_BLENDER).exists():
        return DEFAULT_MACOS_BLENDER
    raise FileNotFoundError(
        "Blender binary not found. Set BLENDER_BIN or install Blender at "
        f"{DEFAULT_MACOS_BLENDER}."
    )


def build_sandboxed_env(output_dir: Path, mode: str) -> dict[str, str]:
    """Construct a strict allowlist environment for the Blender child process."""
    env = {key: os.environ[key] for key in ALLOWED_ENV_KEYS if key in os.environ}
    env["CODE2VIDEO_OUTPUT_DIR"] = str(output_dir)
    env["CODE2VIDEO_RENDER_MODE"] = mode
    env["CODE2VIDEO_FINAL_MAX_SAMPLES"] = str(
        _get_int_env("CODE2VIDEO_FINAL_MAX_SAMPLES", DEFAULT_FINAL_MAX_SAMPLES, 16, 128)
    )
    for opt_key in (
        "CODE2VIDEO_RENDER_ENGINE",
        "CODE2VIDEO_LOCAL_RENDER_PROFILE",
        "CODE2VIDEO_CYCLES_UPGRADE_GLASS",
        "CODE2VIDEO_HW_ENCODE",
        "CODE2VIDEO_METALRT",
        "CODE2VIDEO_PREVIEW_WIDTH",
        "CODE2VIDEO_PREVIEW_HEIGHT",
        "CODE2VIDEO_PREVIEW_SAMPLES",
        "CODE2VIDEO_VIDEO_CRF",
        "CODE2VIDEO_METRICS_CONFIG",
    ):
        val = os.environ.get(opt_key)
        if val is not None and val.strip():
            env[opt_key] = val.strip()
    return env


def resolve_ffprobe_bin() -> str | None:
    """Resolve ffprobe executable path from PATH or ~/.local/bin, or None if unavailable."""
    on_path = shutil.which("ffprobe")
    if on_path:
        return on_path
    local_bin = Path(DEFAULT_LOCAL_FFPROBE)
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def probe_mp4_metadata(mp4_path: Path) -> dict[str, Any] | None:
    """Inspect an MP4 video stream using ffprobe. Returns None if ffprobe is absent."""
    ffprobe_bin = resolve_ffprobe_bin()
    if ffprobe_bin is None:
        return None

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,duration,nb_frames,bit_rate",
        "-of",
        "json",
        str(mp4_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (subprocess.SubprocessError, OSError) as exc:
        return {"valid": False, "error": f"ffprobe failed to execute: {exc}"}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return {"valid": False, "error": err}

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return {"valid": False, "error": f"Invalid ffprobe JSON: {exc}"}

    streams = payload.get("streams") or []
    if not streams:
        return {"valid": False, "error": "No video stream found in MP4."}

    stream = streams[0]
    meta: dict[str, Any] = {
        "valid": True,
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]) if stream.get("width") is not None else 0,
        "height": int(stream["height"]) if stream.get("height") is not None else 0,
        "r_frame_rate": stream.get("r_frame_rate"),
    }
    if stream.get("duration") is not None:
        try:
            meta["duration"] = round(float(stream["duration"]), 3)
        except (TypeError, ValueError):
            pass
    if stream.get("nb_frames") is not None:
        try:
            meta["nb_frames"] = int(stream["nb_frames"])
        except (TypeError, ValueError):
            pass
    if stream.get("bit_rate") is not None:
        try:
            meta["bit_rate"] = int(stream["bit_rate"])
        except (TypeError, ValueError):
            pass
    return meta


def validate_script(script: str) -> None:
    """Validate script size, non-emptiness, and Python syntax before running Blender."""
    if not isinstance(script, str) or not script.strip():
        raise ValueError("Script must be a non-empty Python string.")
    encoded = script.encode("utf-8")
    if len(encoded) > MAX_SCRIPT_BYTES:
        raise ValueError(
            f"Script exceeds maximum size ({len(encoded)} > {MAX_SCRIPT_BYTES} bytes)."
        )
    try:
        compile(script, "<scene.py>", "exec")
    except SyntaxError as exc:
        raise ValueError(
            f"Python SyntaxError at line {exc.lineno}, column {exc.offset}: {exc.msg}"
        ) from exc


def extract_error_summary(stdout: str, stderr: str, max_lines: int = 40) -> str:
    """Extract a concise traceback or tail summary without flooding LLM context."""
    combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
    if not combined:
        return "Blender exited with non-zero status and produced no output."

    lines = combined.splitlines()
    tb_indices = [i for i, line in enumerate(lines) if "Traceback (most recent call last):" in line]
    if tb_indices:
        tb_slice = lines[tb_indices[-1] :]
        if len(tb_slice) > max_lines:
            tb_slice = tb_slice[-max_lines:]
        return "\n".join(tb_slice)

    non_empty = [line for line in lines if line.strip()]
    return "\n".join(non_empty[-max_lines:])


def verify_artifacts(rev_dir: Path, mode: str, telemetry: dict[str, Any] | None) -> dict[str, Any]:
    """Verify required outputs, telemetry sanity checks, and downstream readiness snapshot."""
    issues: list[str] = []
    video_metadata: dict[str, Any] | None = None
    downstream_readiness: dict[str, Any] | None = None

    if telemetry is None:
        issues.append("Missing telemetry.json output from blender_runner.")
    else:
        downstream_readiness = telemetry.get("downstream_readiness")
        if not telemetry.get("has_active_camera"):
            issues.append("Scene has no active camera (scene.camera is None).")
        if int(telemetry.get("object_count", 0)) <= 0:
            issues.append("Scene contains zero objects.")
        if int(telemetry.get("foreground_part_count", telemetry.get("mesh_object_count", 0))) <= 0:
            issues.append("Scene contains zero mesh objects.")
        if not telemetry.get("motion_detected") and int(telemetry.get("animated_object_count", 0)) <= 0:
            issues.append("No animated camera or foreground object motion found.")
        if float(telemetry.get("objects_in_camera_view_ratio", 0.0)) <= 0.0:
            issues.append(
                "No foreground mesh objects fall inside the camera view at frame_start."
            )

    blend_path = rev_dir / "final.blend"
    if not blend_path.is_file() or blend_path.stat().st_size == 0:
        issues.append("Missing or empty final.blend.")

    if mode == "preview":
        preview_dir = rev_dir / "preview"
        pngs = sorted(preview_dir.glob("frame_*.png")) if preview_dir.is_dir() else []
        non_empty_pngs = [p for p in pngs if p.is_file() and p.stat().st_size > 0]
        if not non_empty_pngs:
            issues.append("Preview mode produced no non-empty PNG frames.")
        if telemetry is not None and telemetry.get("preview_frames_non_blank") is False:
            issues.append(
                "One or more preview frames appear blank or uniform (check lighting/camera)."
            )
    elif mode == "final":
        mp4_path = rev_dir / "final.mp4"
        if not mp4_path.is_file() or mp4_path.stat().st_size < MIN_MP4_BYTES:
            issues.append("Missing or invalid final.mp4 output.")
        else:
            video_metadata = probe_mp4_metadata(mp4_path)
            if video_metadata is not None:
                if not video_metadata.get("valid"):
                    issues.append(
                        f"final.mp4 failed ffprobe validation: {video_metadata.get('error', 'unknown error')}"
                    )
                else:
                    if video_metadata.get("width", 0) <= 0 or video_metadata.get("height", 0) <= 0:
                        issues.append("final.mp4 has invalid video dimensions.")
                    nb_frames = video_metadata.get("nb_frames")
                    if nb_frames is not None:
                        if nb_frames <= 0:
                            issues.append("final.mp4 contains zero video frames.")
                        elif (
                            telemetry
                            and isinstance(telemetry.get("frame_range"), list)
                            and len(telemetry["frame_range"]) == 2
                        ):
                            expected_frames = int(telemetry["frame_range"][1]) - int(telemetry["frame_range"][0]) + 1
                            if nb_frames < expected_frames:
                                issues.append(
                                    f"final.mp4 appears truncated ({nb_frames} < expected {expected_frames} frames)."
                                )

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "video_metadata": video_metadata,
        "downstream_readiness": downstream_readiness,
    }


async def run_blender_script(
    script: str,
    mode: str = "preview",
    job_id: Optional[str] = None,
    revision_note: str = "",
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Save a Blender 5.3 Python script into a versioned revision and execute it.

    Args:
        script: Complete standalone-runnable Blender 5.3 Python script (defining build_scene()).
        mode: Execution mode, either "preview" (renders keyframes + readiness telemetry) or "final" (renders MP4 + .blend).
        job_id: Optional existing job ID to append a new revision to; omit for a new job.
        revision_note: Short description of what this revision builds or changes.
        tool_context: ADK ToolContext injected automatically for artifact storage.
    """
    if mode not in ("preview", "final"):
        return {
            "status": "error",
            "error_summary": f"Invalid mode {mode!r}. Expected 'preview' or 'final'.",
        }

    try:
        validate_script(script)
    except ValueError as exc:
        return {"status": "error", "error_summary": str(exc)}

    try:
        blender_bin = resolve_blender_bin()
    except FileNotFoundError as exc:
        return {"status": "error", "error_summary": str(exc)}

    try:
        rev_ctx = job_store.create_or_next_revision(
            script=script,
            mode=mode,
            job_id=job_id,
            revision_note=revision_note,
        )
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    m14_stats = code_governance.analyze_parameterization(script)
    m16_stats: dict[str, Any] | None = None
    if rev_ctx.parent_revision is not None:
        parent_script_path = rev_ctx.job_dir / "revisions" / rev_ctx.parent_revision / "scene.py"
        if parent_script_path.is_file():
            parent_script_txt = parent_script_path.read_text(encoding="utf-8")
            diff_txt = (
                rev_ctx.diff_path.read_text(encoding="utf-8")
                if rev_ctx.diff_path and rev_ctx.diff_path.is_file()
                else None
            )
            m16_stats = code_governance.analyze_refinement_step(
                parent_script_txt, script, diff_text=diff_txt
            )
    governance_snapshot: dict[str, Any] = {
        "M14_parameterization": m14_stats,
        **({"M16_refinement_step": m16_stats} if m16_stats is not None else {}),
    }

    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(RUNNER_PATH),
        "--",
        "--script",
        str(rev_ctx.script_path),
        "--mode",
        mode,
    ]
    timeout_sec = (
        _get_int_env("CODE2VIDEO_PREVIEW_TIMEOUT_SEC", PREVIEW_TIMEOUT_SEC, 15, 600)
        if mode == "preview"
        else _get_int_env("CODE2VIDEO_FINAL_TIMEOUT_SEC", FINAL_TIMEOUT_SEC, 60, 1800)
    )
    env = build_sandboxed_env(rev_ctx.rev_dir, mode=mode)

    lock = _get_render_lock()
    t_run_start = time.monotonic()
    with telemetry_otel.trace_span(
        "code2video.blender.run",
        {
            "code2video.job_id": rev_ctx.job_id,
            "code2video.revision": rev_ctx.revision,
            "code2video.render.mode": mode,
            "code2video.render.engine": env.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE"),
            "code2video.render.profile": env.get("CODE2VIDEO_LOCAL_RENDER_PROFILE", "balanced"),
            "code2video.l4.param_ratio": (m14_stats or {}).get("parameterization_ratio"),
            "code2video.l4.median_step_pct": (m16_stats or {}).get("median_step_pct"),
        },
    ) as span:
        async with lock:
            try:
                proc = await asyncio.to_thread(
                    subprocess.run,
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.monotonic() - t_run_start) * 1000.0
                stdout_txt = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                stderr_txt = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                log_path = rev_ctx.rev_dir / "blender.log"
                log_path.write_text(
                    f"=== STDOUT ===\n{stdout_txt}\n=== STDERR ===\n{stderr_txt}\n",
                    encoding="utf-8",
                )
                job_store.update_revision_status(rev_ctx, "timeout")
                telemetry_otel.set_span_attributes(span, {"code2video.status": "timeout"})
                telemetry_otel.record_blender_duration(
                    elapsed_ms,
                    mode=mode,
                    engine=env.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE"),
                    profile=env.get("CODE2VIDEO_LOCAL_RENDER_PROFILE", "balanced"),
                    status="timeout",
                )
                return {
                    "status": "error",
                    "job_id": rev_ctx.job_id,
                    "revision": rev_ctx.revision,
                    "error_summary": f"Blender execution timed out after {timeout_sec}s in {mode} mode.",
                    "log_path": str(log_path),
                }

        log_path = rev_ctx.rev_dir / "blender.log"
        log_path.write_text(
            f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
            encoding="utf-8",
        )

        if proc.returncode != 0:
            elapsed_ms = (time.monotonic() - t_run_start) * 1000.0
            summary = extract_error_summary(proc.stdout, proc.stderr)
            job_store.update_revision_status(
                rev_ctx,
                "error",
                extra={"exit_code": proc.returncode, "code_governance": governance_snapshot},
            )
            telemetry_otel.set_span_attributes(
                span, {"code2video.status": "error", "process.exit_code": proc.returncode}
            )
            telemetry_otel.record_blender_duration(
                elapsed_ms,
                mode=mode,
                engine=env.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE"),
                profile=env.get("CODE2VIDEO_LOCAL_RENDER_PROFILE", "balanced"),
                status="error",
            )
            return {
                "status": "error",
                "job_id": rev_ctx.job_id,
                "revision": rev_ctx.revision,
                "exit_code": proc.returncode,
                "error_summary": summary,
                "code_governance": governance_snapshot,
                "log_path": str(log_path),
            }

        telemetry_path = rev_ctx.rev_dir / "telemetry.json"
        telemetry = (
            json.loads(telemetry_path.read_text(encoding="utf-8"))
            if telemetry_path.is_file()
            else None
        )
        verification = verify_artifacts(rev_ctx.rev_dir, mode=mode, telemetry=telemetry)
        elapsed_ms = (time.monotonic() - t_run_start) * 1000.0
        tel_dict = telemetry or {}
        dr = verification.get("downstream_readiness") or {}
        telemetry_otel.set_span_attributes(
            span,
            {
                "code2video.render.engine": tel_dict.get("render_engine"),
                "code2video.render.backend": tel_dict.get("render_backend"),
                "code2video.render.profile": tel_dict.get("render_profile"),
                "code2video.render.elapsed_s": tel_dict.get("elapsed_seconds"),
                "code2video.l2.readiness_score": dr.get("readiness_score"),
                "code2video.l2.cycles_ready": dr.get("cycles_ready"),
                "code2video.l2.bvh_penetrations": tel_dict.get("bvh_penetration_count"),
                "code2video.status": "success" if verification["ok"] else "verification_failed",
            },
        )
        telemetry_otel.record_blender_duration(
            elapsed_ms,
            mode=mode,
            engine=str(tel_dict.get("render_engine") or env.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE")),
            backend=str(tel_dict.get("render_backend") or "unknown"),
            profile=str(tel_dict.get("render_profile") or env.get("CODE2VIDEO_LOCAL_RENDER_PROFILE", "balanced")),
            status="success" if verification["ok"] else "verification_failed",
        )
        if not verification["ok"]:
            job_store.update_revision_status(
                rev_ctx,
                "verification_failed",
                extra={"issues": verification["issues"], "code_governance": governance_snapshot},
            )
            return {
                "status": "verification_failed",
                "job_id": rev_ctx.job_id,
                "revision": rev_ctx.revision,
                "issues": verification["issues"],
                "telemetry": telemetry,
                "downstream_readiness": verification.get("downstream_readiness"),
                "code_governance": governance_snapshot,
                "log_path": str(log_path),
            }

    preview_dir = rev_ctx.rev_dir / "preview"
    preview_paths = sorted(preview_dir.glob("frame_*.png")) if preview_dir.is_dir() else []
    saved_artifacts: list[str] = []

    if tool_context is not None:
        if mode == "preview" and preview_paths:
            for p in preview_paths:
                artifact_name = f"{rev_ctx.job_id}_{rev_ctx.revision}_{p.name}"
                await tool_context.save_artifact(
                    filename=artifact_name,
                    artifact=types.Part.from_bytes(
                        data=p.read_bytes(),
                        mime_type="image/png",
                    ),
                )
                saved_artifacts.append(artifact_name)
            tool_context.state["pending_preview_artifacts"] = saved_artifacts
        elif mode == "final":
            tool_context.state["pending_preview_artifacts"] = []
            mp4_path = rev_ctx.rev_dir / "final.mp4"
            if mp4_path.is_file() and mp4_path.stat().st_size <= MAX_MP4_ARTIFACT_BYTES:
                mp4_artifact_name = f"{rev_ctx.job_id}_{rev_ctx.revision}_final.mp4"
                await tool_context.save_artifact(
                    filename=mp4_artifact_name,
                    artifact=types.Part.from_bytes(
                        data=mp4_path.read_bytes(),
                        mime_type="video/mp4",
                    ),
                )
                saved_artifacts.append(mp4_artifact_name)

    video_metadata = verification.get("video_metadata")
    downstream_readiness = verification.get("downstream_readiness")
    job_store.update_revision_status(
        rev_ctx,
        "success",
        extra={
            "mode": mode,
            "telemetry_path": str(telemetry_path),
            "code_governance": governance_snapshot,
            **({"downstream_readiness": downstream_readiness} if downstream_readiness is not None else {}),
            **({"video_metadata": video_metadata} if video_metadata is not None else {}),
        },
    )

    return {
        "status": "success",
        "job_id": rev_ctx.job_id,
        "revision": rev_ctx.revision,
        "parent_revision": rev_ctx.parent_revision,
        "mode": mode,
        "script_path": str(rev_ctx.script_path),
        "diff_path": str(rev_ctx.diff_path) if rev_ctx.diff_path else None,
        "blend_path": str(rev_ctx.rev_dir / "final.blend"),
        "video_path": str(rev_ctx.rev_dir / "final.mp4") if mode == "final" else None,
        "video_metadata": video_metadata,
        "downstream_readiness": downstream_readiness,
        "code_governance": governance_snapshot,
        "preview_frames": [str(p) for p in preview_paths],
        "saved_artifacts": saved_artifacts,
        "telemetry": telemetry,
        "log_path": str(log_path),
    }


async def render_final_revision(
    job_id: str,
    revision: Optional[str] = None,
    revision_note: str = "",
    require_critic: bool = True,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Render an already-verified preview revision directly to final.mp4 and final.blend.

    Enforces the mandatory Vision Critic stage by default (`require_critic=True`): refuses to
    render final video until `evaluate_preview_with_critic` has evaluated the target revision
    (and returned `render_final`, `handoff_downstream_early_stop`, or `max_rounds_reached`).

    Args:
        job_id: Existing job ID whose verified script should be rendered to MP4.
        revision: Optional revision name (e.g. "rev_002"); defaults to the active non-rolled-back revision.
        revision_note: Optional note describing this final render.
        require_critic: Hard-enforce that Vision Critic evaluated and cleared this revision (default True).
        tool_context: ADK ToolContext injected automatically for artifact storage.
    """
    try:
        current = (
            job_store.read_revision(job_id=job_id, revision=revision)
            if revision is not None
            else job_store.read_active_revision(job_id=job_id)
        )
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    critic_report = current.get("critic")
    if critic_report is None:
        all_reports = job_store.list_critic_reports(job_id=job_id)
        matching = [r for r in all_reports if r.get("revision") == current["revision"]]
        critic_report = matching[-1] if matching else None

    if require_critic:
        if critic_report is None:
            return {
                "status": "critic_required",
                "job_id": job_id,
                "revision": current["revision"],
                "error_summary": (
                    f"Vision Critic is a mandatory stage before final render. "
                    f"Revision '{current['revision']}' has not been evaluated yet — "
                    f"call evaluate_preview_with_critic(job_id='{job_id}', revision='{current['revision']}') first."
                ),
            }
        passed = bool(critic_report.get("passed", False))
        next_action = str(critic_report.get("next_action") or "")
        allowed_actions = {"render_final", "handoff_downstream_early_stop", "max_rounds_reached"}
        if not passed and next_action not in allowed_actions:
            return {
                "status": "critic_gate_blocked",
                "job_id": job_id,
                "revision": current["revision"],
                "critic_score": critic_report.get("overall_score"),
                "next_action": next_action or "revise_and_repreview",
                "error_summary": (
                    f"Vision Critic gate blocked final render on '{current['revision']}' "
                    f"(score={critic_report.get('overall_score')}, next_action={next_action or 'revise_and_repreview'}). "
                    "Fix structural issues via patch_job_script and re-run evaluate_preview_with_critic first."
                ),
            }

    note = revision_note or f"Final MP4 render of {current['revision']}"
    with telemetry_otel.trace_span(
        "code2video.blender.render_final",
        {
            "code2video.job_id": job_id,
            "code2video.revision": current["revision"],
            "code2video.require_critic": bool(require_critic),
        },
    ):
        result = await run_blender_script(
            script=current["script"],
            mode="final",
            job_id=job_id,
            revision_note=note,
            tool_context=tool_context,
        )
    if result.get("status") == "success" and result.get("revision"):
        verified = critic_report is not None
        try:
            job_store.update_revision_meta(
                job_id=job_id,
                revision=result["revision"],
                extra={
                    "critic_gate_verified": verified,
                    "critic_verified_revision": current["revision"] if verified else None,
                },
            )
        except (ValueError, FileNotFoundError):
            pass
        result["critic_gate_verified"] = verified
        result["critic_verified_revision"] = current["revision"] if verified else None
    return result


async def patch_job_script(
    job_id: str,
    edits: list[dict[str, str]],
    mode: str = "preview",
    revision_note: str = "",
    auto_rollback: bool = True,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Apply targeted find-and-replace edits to the active scene.py of a job and execute it.

    Enforces M15 regression re-check: if any previously passing L1/L2/Spec gate regresses and
    auto_rollback is True, marks the new revision as rolled_back_regression and restores the
    active baseline revision pointer.

    Args:
        job_id: Existing job ID to patch.
        edits: Ordered list of {"target": "<exact snippet>", "replacement": "<new snippet>"} dicts.
        mode: Execution mode, usually "preview" first, then "final" once verified.
        revision_note: Short summary of the requested change.
        auto_rollback: Automatically roll back active baseline if previously passing gates regress.
        tool_context: ADK ToolContext injected automatically.
    """
    if not edits:
        return {
            "status": "error",
            "error_summary": "edits must be a non-empty list of {target, replacement} objects.",
        }

    try:
        current = job_store.read_active_revision(job_id=job_id)
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}

    patched = current["script"]
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict) or "target" not in edit or "replacement" not in edit:
            return {
                "status": "error",
                "error_summary": f"Edit #{idx} must contain 'target' and 'replacement' keys.",
            }
        target = edit["target"]
        replacement = edit["replacement"]
        if not target:
            return {
                "status": "error",
                "error_summary": f"Edit #{idx} has an empty 'target' string.",
            }
        occurrences = patched.count(target)
        if occurrences == 0:
            return {
                "status": "error",
                "error_summary": (
                    f"Edit #{idx} target was not found in {current['revision']}/scene.py. "
                    "Call read_job_script to inspect exact lines before patching."
                ),
            }
        if occurrences > 1:
            return {
                "status": "error",
                "error_summary": (
                    f"Edit #{idx} target matched {occurrences} times in {current['revision']}/scene.py. "
                    "Include more surrounding context so the target is unique."
                ),
            }
        patched = patched.replace(target, replacement, 1)

    with telemetry_otel.trace_span(
        "code2video.blender.patch",
        {
            "code2video.job_id": job_id,
            "code2video.parent_revision": current["revision"],
            "code2video.patch.edit_count": len(edits),
            "code2video.render.mode": mode,
        },
    ) as patch_span:
        result = await run_blender_script(
            script=patched,
            mode=mode,
            job_id=job_id,
            revision_note=revision_note,
            tool_context=tool_context,
        )

        new_rev = result.get("revision")
        regression = code_governance.compare_regression_gates(current, result)
        gov = dict(result.get("code_governance") or {})
        gov["M15_regression"] = regression
        result["code_governance"] = gov
        result["regression_report"] = regression

        if new_rev:
            try:
                job_store.update_revision_meta(
                    job_id=job_id,
                    revision=new_rev,
                    extra={"code_governance": gov, "regression_report": regression},
                )
            except (ValueError, FileNotFoundError):
                pass

        if auto_rollback and regression["regression_detected"] and new_rev:
            job_store.mark_revision_rolled_back(
                job_id=job_id,
                revision=new_rev,
                rollback_to=current["revision"],
                regression_report=regression,
            )
            telemetry_otel.set_span_attributes(
                patch_span,
                {
                    "code2video.revision": new_rev,
                    "code2video.l4.rollback_triggered": True,
                    "code2video.l4.regressed_checks": regression["regressed_checks"],
                },
            )
            telemetry_otel.record_l4_rollback(reason="m15_regression")
            return {
                "status": "rolled_back_regression",
                "job_id": job_id,
                "revision": new_rev,
                "rolled_back_to": current["revision"],
                "regressed_checks": regression["regressed_checks"],
                "regression_report": regression,
                "code_governance": gov,
                "telemetry": result.get("telemetry"),
                "downstream_readiness": result.get("downstream_readiness"),
                "error_summary": (
                    f"Patch {new_rev} regressed previously passing gate(s) "
                    f"{regression['regressed_checks']} and was automatically rolled back to "
                    f"{current['revision']}. Re-apply a cleaner edit from {current['revision']}."
                ),
            }

        telemetry_otel.set_span_attributes(
            patch_span,
            {
                "code2video.revision": new_rev,
                "code2video.l4.rollback_triggered": False,
            },
        )
        return result


def read_job_script(job_id: str, revision: Optional[str] = None) -> dict[str, Any]:
    """Read the scene.py script, telemetry, and artifact paths for a job revision.

    Args:
        job_id: Target job identifier.
        revision: Optional revision name (e.g. "rev_001"); defaults to the latest revision.
    """
    try:
        data = job_store.read_revision(job_id=job_id, revision=revision)
        return {"status": "success", **data}
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "error", "error_summary": str(exc)}


def list_jobs(limit: int = 10) -> dict[str, Any]:
    """List recent Code2Video jobs with their latest revision, status, and output paths.

    Args:
        limit: Maximum number of recent jobs to return (default 10).
    """
    jobs = job_store.list_recent_jobs(limit=limit)
    return {"status": "success", "count": len(jobs), "jobs": jobs}
