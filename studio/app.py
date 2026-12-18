"""FastAPI backend for the Commercial 3D Code2Video Studio UI.

Run locally via:
  .venv/bin/python -m studio.app
  # or:
  .venv/bin/uvicorn studio.app:app --host 127.0.0.1 --port 8765 --reload
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ads_video_agent import (
    blender_tools,
    colab_cli_runner,
    commercial_spec,
    critic_tools,
    job_store,
    metrics_config,
    spec_extractor,
    telemetry_otel,
    video_benchmark,
)
from benchmarks.evaluator import summarize_benchmark_run
from benchmarks.runner import _extract_job_id_from_events, _run_single_case_live, load_benchmark_cases

load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CASES_DIR = PROJECT_ROOT / "benchmarks" / "cases"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
DEFAULT_CYCLES_ENTRY = PROJECT_ROOT / "scripts" / "cycles_render_entry.py"

_ALLOWED_MEDIA_EXTS = {".mp4", ".blend"}
_ALLOWED_PREVIEW_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class ApprovalRequest(BaseModel):
    approval_status: str = Field(..., pattern="^(draft|approved|auto_approved)$")


class ReviseJobRequest(BaseModel):
    edit_prompt: str = Field(..., min_length=3)
    mode: str = Field(default="preview", pattern="^(preview|final|colab_cycles)$")
    generator_model: str | None = None
    critic_provider: str | None = None
    critic_model: str | None = None
    critic_base_url: str | None = None
    critic_api_mode: str | None = None


class RenderVideoRequest(BaseModel):
    render_engine: str = Field(default="BLENDER_EEVEE", pattern="^(BLENDER_EEVEE|CYCLES)$")
    render_profile: str = Field(default="balanced", pattern="^(fast|balanced|quality)$")
    samples: int | None = Field(default=None, ge=16, le=128)
    require_critic: bool = True


class ColabCliRenderRequest(BaseModel):
    width: int | None = Field(default=None, ge=320, le=1920)
    height: int | None = Field(default=None, ge=320, le=1920)
    fps: int | None = Field(default=None, ge=12, le=60)
    samples: str = Field(default="auto")
    upgrade_glass: bool = True
    gpu: str = Field(default="T4", pattern="^(T4|L4|G4|A100|H100)$")
    require_critic: bool = True


class RunCriticRequest(BaseModel):
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_mode: str | None = None
    focus_notes: str = ""


class VideoBenchmarkRequest(BaseModel):
    video_filename: str | None = None
    backend: str = Field(
        default="auto",
        pattern="^(auto|vbench_official|vbench_local_m1|vbench_colab_t4|builtin_vbench_lite)$",
    )
    dimensions: list[str] | None = None


class ColabAuthSubmitRequest(BaseModel):
    auth_session_id: str = Field(..., min_length=3)
    code: str = Field(..., min_length=4)


class RunBenchmarkRequest(BaseModel):
    case_id: str | None = None
    mode: str = Field(default="preview", pattern="^(preview|final)$")
    generator_model: str | None = None
    critic_provider: str | None = None
    critic_model: str | None = None
    critic_base_url: str | None = None
    critic_api_mode: str | None = None


class CriticProbeRequest(BaseModel):
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_mode: str | None = None


class CompileSpecRequest(BaseModel):
    prompt: str = ""
    spec: dict[str, Any] = Field(default_factory=dict)


class ExtractSpecRequest(BaseModel):
    prompt: str = Field(..., min_length=3)
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / rel_path).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise HTTPException(status_code=400, detail="Invalid path traversal attempt.")
    return candidate


def _build_colab_notebook_bytes(
    job_id: str,
    rev: str,
    blend_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    frame_start: int = 1,
    frame_end: int = 240,
    samples: str = "auto",
    upgrade_glass: bool = True,
    save_to_drive: bool = False,
) -> bytes:
    """Build a self-contained Colab Free Tier (T4 GPU) Cycles .ipynb for a revision's final.blend."""
    entry_src = (
        DEFAULT_CYCLES_ENTRY.read_text(encoding="utf-8")
        if DEFAULT_CYCLES_ENTRY.is_file()
        else "raise RuntimeError('cycles_render_entry.py not found')\n"
    )
    blend_b64 = base64.b64encode(blend_path.read_bytes()).decode("ascii")
    out_mp4 = f"/content/{job_id}_{rev}_cycles_{width}x{height}.mp4"
    glass_flag = ', "--upgrade-cycles-glass"' if upgrade_glass else ""
    only_frames_arg = f"{int(frame_start)},{int(frame_end)}"
    preview_fn_start = f"frame_{int(frame_start):04d}.png"
    preview_fn_end = f"frame_{int(frame_end):04d}.png"

    if samples == "auto":
        samples_logic = [
            "samples = 64 if sec_per_frame <= 4.0 else (48 if sec_per_frame <= 7.0 else 32)",
            "thresh = 0.015 if samples == 64 else 0.02",
        ]
        preview_samples = "64"
    else:
        try:
            s_int = max(16, min(int(samples), 256))
        except ValueError:
            s_int = 64
        samples_logic = [
            f"samples = {s_int}",
            "thresh = 0.015 if samples >= 64 else 0.02",
        ]
        preview_samples = str(s_int)

    def _md(text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}

    def _code(code: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.splitlines()],
        }

    cell1 = (
        f"# Code2Video Cycles T4 GPU Render — `{job_id}` / `{rev}`\n\n"
        f"- **Target**: `{width}x{height}` @ `{fps} fps` (frames `{frame_start}..{frame_end}`), Cycles samples=`{samples}`, glass_upgrade=`{upgrade_glass}`, save_to_drive=`{save_to_drive}`\n"
        "- Select **`Runtime -> Change runtime type -> T4 GPU`** (Colab Free Tier) and click **`Runtime -> Run all`**.\n"
        "- After completion, upload the downloaded MP4 back into Studio UI (**Push to Colab -> Step 2: Import Rendered Colab MP4**)."
    )
    cell2 = "\n".join(
        [
            "import re, subprocess, urllib.request",
            "from pathlib import Path",
            'gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()',
            'print("Attached GPU:", gpu)',
            'assert gpu, "No GPU attached! Switch Runtime -> Change runtime type -> T4 GPU."',
            'BLENDER_DIR = Path("/content/blender")',
            'BLENDER_BIN = BLENDER_DIR / "blender"',
            "if not BLENDER_BIN.is_file():",
            '    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libxkbcommon0 libsm6 >/dev/null"], check=True)',
            '    urls = ["https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"]',
            "    try:",
            '        html = urllib.request.urlopen("https://download.blender.org/release/Blender5.3/", timeout=20).read().decode("utf-8", "ignore")',
            r"        found = sorted(set(re.findall(r'blender-5\.3\.\d+-linux-x64\.tar\.xz', html)))",
            "        if found:",
            '            urls = [f"https://download.blender.org/release/Blender5.3/{n}" for n in found]',
            "    except Exception:",
            "        pass",
            '    tar_path = Path("/content/blender.tar.xz")',
            "    for u in urls:",
            '        if subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(tar_path), u]).returncode == 0 and tar_path.stat().st_size > 50_000_000:',
            "            break",
            "    BLENDER_DIR.mkdir(parents=True, exist_ok=True)",
            '    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(BLENDER_DIR), "--strip-components=1"], check=True)',
            "    tar_path.unlink(missing_ok=True)",
            'print(subprocess.check_output([str(BLENDER_BIN), "--version"], text=True).strip())',
        ]
    )
    cell3 = "\n".join(
        [
            "import base64",
            "from pathlib import Path",
            'BLEND_FILE = "/content/final.blend"',
            f"OUTPUT_MP4 = {out_mp4!r}",
            'FRAMES_DIR = "/content/frames"',
            f"Path(BLEND_FILE).write_bytes(base64.b64decode({blend_b64!r}))",
            f'Path("/content/cycles_render_entry.py").write_text({entry_src!r}, encoding="utf-8")',
            'print("Ready:", BLEND_FILE, Path(BLEND_FILE).stat().st_size, "bytes")',
        ]
    )
    cell4 = "\n".join(
        [
            "import subprocess, time",
            "from pathlib import Path",
            "from IPython.display import display, Image",
            'preview_dir = Path("/content/preview_cycles")',
            "preview_dir.mkdir(parents=True, exist_ok=True)",
            "t0 = time.monotonic()",
            f'subprocess.run(["/content/blender/blender", "-b", BLEND_FILE, "--python", "/content/cycles_render_entry.py", "--", "--output-dir", str(preview_dir), "--width", "{width}", "--height", "{height}", "--samples", "{preview_samples}", "--adaptive-threshold", "0.015", "--only-frames", "{only_frames_arg}"{glass_flag}], check=True)',
            "sec_per_frame = (time.monotonic() - t0) / 2.0",
            'print(f"Preview done: ~{sec_per_frame:.2f}s/frame")',
            f'for fn in ({preview_fn_start!r}, {preview_fn_end!r}):',
            "    if (preview_dir / fn).is_file(): display(Image(filename=str(preview_dir / fn), width=720))",
        ]
    )
    cell5_lines = [
        "import shutil, subprocess",
        "from pathlib import Path",
        *samples_logic,
        "Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)",
        f'subprocess.run(["/content/blender/blender", "-b", BLEND_FILE, "--python", "/content/cycles_render_entry.py", "--", "--output-dir", FRAMES_DIR, "--width", "{width}", "--height", "{height}", "--samples", str(samples), "--adaptive-threshold", str(thresh), "--skip-existing"{glass_flag}], check=True)',
        f'subprocess.run(["ffmpeg", "-y", "-v", "warning", "-framerate", "{fps}", "-start_number", "{frame_start}", "-i", f"{{FRAMES_DIR}}/frame_%04d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUTPUT_MP4], check=True)',
    ]
    if save_to_drive:
        cell5_lines.extend(
            [
                "from google.colab import drive",
                'drive.mount("/content/drive")',
                'drive_dir = Path("/content/drive/MyDrive/Code2Video_Renders")',
                "drive_dir.mkdir(parents=True, exist_ok=True)",
                'drive_out = drive_dir / Path(OUTPUT_MP4).name',
                "shutil.copy2(OUTPUT_MP4, drive_out)",
                'print("Saved to Google Drive:", drive_out)',
            ]
        )
    cell5_lines.extend(
        [
            "from google.colab import files",
            "files.download(OUTPUT_MP4)",
        ]
    )
    cell5 = "\n".join(cell5_lines)

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [_md(cell1), _code(cell2), _code(cell3), _code(cell4), _code(cell5)],
    }
    return (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def create_app(
    *,
    jobs_root: Path | None = None,
    cases_dir: Path | None = None,
    results_dir: Path | None = None,
) -> FastAPI:
    """Create the Commercial 3D Code2Video Studio FastAPI application."""
    resolved_jobs = (jobs_root or job_store.DEFAULT_JOBS_DIR).resolve()
    resolved_cases = (cases_dir or DEFAULT_CASES_DIR).resolve()
    resolved_results = (results_dir or DEFAULT_RESULTS_DIR).resolve()
    telemetry_otel.init_otel_telemetry(jobs_root=resolved_jobs)

    app = FastAPI(
        title="Commercial 3D Code2Video Studio",
        version="1.0.0",
        description="Lookdev Inspector, Reference-Conditioned Job Runner & 3-Track Commercial Benchmark Studio",
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _otel_and_cache_middleware(request, call_next):
        path = request.url.path
        skip_poll = os.getenv("OTEL_TRACE_POLLING", "0").strip().lower() not in ("1", "true", "yes")
        should_trace = path.startswith("/api/") and not (
            skip_poll
            and (
                path == "/api/health"
                or path == "/api/tasks"
                or path.startswith("/api/tasks/")
                or path.startswith("/api/otel/")
            )
        )

        if should_trace:
            from opentelemetry import context as otel_context
            from opentelemetry.trace import SpanKind, Status, StatusCode
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

            parent_ctx = TraceContextTextMapPropagator().extract(carrier=dict(request.headers))
            token = otel_context.attach(parent_ctx)
            try:
                with telemetry_otel.trace_span(
                    f"HTTP {request.method} {path}",
                    {
                        "http.request.method": request.method,
                        "url.path": path,
                    },
                    kind=SpanKind.SERVER,
                ) as span:
                    trace_id = telemetry_otel.current_trace_id()
                    response = await call_next(request)
                    telemetry_otel.set_span_attributes(
                        span, {"http.response.status_code": response.status_code}
                    )
                    if response.status_code >= 500:
                        span.set_status(Status(StatusCode.ERROR, f"HTTP {response.status_code}"))
                    if trace_id:
                        response.headers["X-Trace-Id"] = trace_id
            finally:
                otel_context.detach(token)
        else:
            response = await call_next(request)

        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    tasks_state: dict[str, dict[str, Any]] = {}

    def _list_runs_raw() -> list[dict[str, Any]]:
        if not resolved_results.is_dir():
            return []
        runs: list[dict[str, Any]] = []
        for run_dir in sorted(resolved_results.iterdir(), key=lambda p: p.name, reverse=True):
            if not run_dir.is_dir():
                continue
            summary_path = run_dir / "summary.json"
            if not summary_path.is_file():
                continue
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                data["has_report_md"] = (run_dir / "report.md").is_file()
                runs.append(data)
            except (OSError, json.JSONDecodeError):
                continue
        return runs

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Studio UI frontend not found.")
        html = index_path.read_text(encoding="utf-8")
        app_js = STATIC_DIR / "app.js"
        styles_css = STATIC_DIR / "styles.css"
        js_v = int(app_js.stat().st_mtime) if app_js.is_file() else 1
        css_v = int(styles_css.stat().st_mtime) if styles_css.is_file() else 1
        html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_v}"')
        html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={js_v}"')
        return HTMLResponse(html, headers={"Cache-Control": "no-store, must-revalidate"})

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        blender_ok = False
        blender_bin: str | None = None
        try:
            blender_bin = blender_tools.resolve_blender_bin()
            blender_ok = Path(blender_bin).is_file()
        except FileNotFoundError:
            blender_ok = False

        api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        api_key_configured = bool(api_key and api_key != "your_gemini_api_key_here")

        jobs = job_store.list_recent_jobs(limit=200, jobs_root=resolved_jobs)
        try:
            cases = load_benchmark_cases(resolved_cases) if resolved_cases.is_dir() else []
        except Exception:
            cases = []
        runs = _list_runs_raw()

        critic_cfg = critic_tools.resolve_critic_config()
        ext_cfg = spec_extractor.resolve_extractor_config()
        colab_cli_available = colab_cli_runner.resolve_colab_bin() is not None
        otel_status = telemetry_otel.get_otel_status()
        return {
            "status": "ok",
            "blender_available": blender_ok,
            "blender_bin": blender_bin,
            "colab_cli_available": colab_cli_available,
            "api_key_configured": api_key_configured,
            "default_generator_model": os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
            "default_critic_provider": critic_cfg.provider,
            "default_critic_model": critic_cfg.model,
            "default_critic_base_url": critic_cfg.base_url or "",
            "default_critic_api_mode": critic_cfg.api_mode,
            "default_extractor_provider": ext_cfg.provider,
            "default_extractor_model": ext_cfg.model,
            "job_count": len(jobs),
            "benchmark_case_count": len(cases),
            "benchmark_run_count": len(runs),
            "active_tasks": sum(1 for t in tasks_state.values() if t["status"] == "running"),
            "otel_enabled": otel_status["enabled"],
            "otel_otlp_configured": otel_status["otlp_configured"],
            "otel_trace_count": otel_status["trace_count"],
            "vbench_official_available": video_benchmark.resolve_vbench_python() is not None,
        }

    @app.get("/api/metrics/config")
    async def get_metrics_config() -> dict[str, Any]:
        return metrics_config.get_metrics_overview()

    @app.get("/api/video-benchmark/status")
    async def get_video_benchmark_status() -> dict[str, Any]:
        return await asyncio.to_thread(video_benchmark.check_video_benchmark_status)

    @app.get("/api/otel/status")
    async def get_otel_status_endpoint() -> dict[str, Any]:
        status = telemetry_otel.get_otel_status()
        status["metrics_snapshot"] = telemetry_otel.get_metrics_snapshot()
        return status

    @app.get("/api/otel/traces")
    async def list_otel_traces(
        job_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        cleaned_job_id = job_id.strip() if job_id and job_id.strip() else None
        return {"traces": telemetry_otel.list_traces(job_id=cleaned_job_id, limit=limit)}

    @app.get("/api/otel/traces/{trace_id}")
    async def get_otel_trace_detail(
        trace_id: str,
        format: str = Query(default="ui", pattern="^(ui|otlp)$"),  # noqa: A002
    ) -> Any:
        detail = telemetry_otel.get_trace_detail(trace_id.strip())
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        if format == "otlp":
            otlp_payload = telemetry_otel.spans_to_otlp_payload(detail["spans"])
            return Response(
                content=json.dumps(otlp_payload, indent=2, ensure_ascii=False) + "\n",
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="trace_{trace_id[:16]}.otlp.json"',
                },
            )
        return detail

    @app.get("/api/otel/metrics")
    async def get_otel_metrics() -> dict[str, Any]:
        return telemetry_otel.get_metrics_snapshot()

    @app.get("/api/colab/status")
    async def get_colab_cli_status() -> dict[str, Any]:
        return await asyncio.to_thread(colab_cli_runner.check_colab_cli_status)

    @app.post("/api/colab/auth/start")
    async def start_colab_auth() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(colab_cli_runner.start_colab_auth_flow)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/colab/auth/submit")
    async def submit_colab_auth(body: ColabAuthSubmitRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                colab_cli_runner.submit_colab_auth_code,
                body.auth_session_id,
                body.code,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/colab/auth/logout")
    async def logout_colab_auth() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(colab_cli_runner.sign_out_colab_cli)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/critic/test-connection")
    async def test_critic_connection(body: CriticProbeRequest) -> dict[str, Any]:
        try:
            cfg = critic_tools.resolve_critic_config(
                provider=body.provider or None,
                model=body.model or None,
                base_url=body.base_url if body.base_url is not None else None,
                api_key=body.api_key or None,
                api_mode=body.api_mode or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await asyncio.to_thread(critic_tools.probe_critic_endpoint, cfg)

    @app.get("/api/specs/presets")
    async def list_spec_presets() -> dict[str, Any]:
        return {
            "presets": commercial_spec.get_brand_presets(),
            "aspect_presets": commercial_spec.ASPECT_PRESET_DIMENSIONS,
            "smoothness_presets": commercial_spec.SMOOTHNESS_PRESET_ROUGHNESS,
            "mood_exposure_bounds": commercial_spec.MOOD_EXPOSURE_BOUNDS,
        }

    @app.post("/api/specs/import")
    async def import_brand_spec(
        file: UploadFile | None = File(default=None),
        raw_text: str = Form(default=""),
        prompt: str = Form(default=""),
    ) -> dict[str, Any]:
        content = raw_text
        filename = ""
        if file is not None and file.filename:
            filename = file.filename
            content = (await file.read()).decode("utf-8", errors="replace")
        try:
            spec, warnings = commercial_spec.parse_brand_spec_document(content, filename=filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        compiled = commercial_spec.compile_commercial_prompt(
            prompt or f"Create a commercial 3D product reveal for {spec.product_name}.",
            spec,
        )
        return {
            "spec": spec.model_dump(),
            "compiled_preview": compiled,
            "warnings": warnings,
        }

    @app.post("/api/specs/compile")
    async def compile_spec_endpoint(body: CompileSpecRequest) -> dict[str, Any]:
        try:
            spec = commercial_spec.CommercialAdSpec.model_validate(body.spec)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid commercial spec: {exc}") from exc
        compiled = commercial_spec.compile_commercial_prompt(body.prompt, spec)
        return {
            "spec": spec.model_dump(),
            "total_frames": spec.deliverable.total_frames,
            "compiled_prompt": compiled,
        }

    @app.post("/api/specs/extract")
    async def extract_spec_endpoint(body: ExtractSpecRequest) -> dict[str, Any]:
        try:
            extraction, extractor_used = await asyncio.to_thread(
                spec_extractor.extract_commercial_spec,
                body.prompt,
                provider=body.provider or None,
                model=body.model or None,
                base_url=body.base_url or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        compiled = commercial_spec.compile_commercial_prompt(
            extraction.normalized_scene_prompt,
            extraction.spec,
        )
        return {
            "extraction": extraction.model_dump(),
            "extractor_used": extractor_used,
            "compiled_prompt": compiled,
            "total_frames": extraction.spec.deliverable.total_frames,
        }

    @app.get("/api/jobs")
    async def list_jobs(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        jobs = job_store.list_recent_jobs(limit=limit, jobs_root=resolved_jobs)
        enriched: list[dict[str, Any]] = []
        for item in jobs:
            jid = item["job_id"]
            job_dir = resolved_jobs / jid
            meta = job_store._read_json(job_dir / "job_meta.json") or {}
            plan = job_store._read_json(job_dir / "plan.json") or {}
            revs_dir = job_dir / "revisions"
            has_cycles = False
            latest_video_url: str | None = None
            latest_cycles_url: str | None = None

            if revs_dir.is_dir():
                for rev_dir in reversed(job_store._list_revision_dirs(revs_dir)):
                    if latest_cycles_url is None and (rev_dir / "final_cycles_1080p.mp4").is_file():
                        has_cycles = True
                        latest_cycles_url = f"/api/jobs/{jid}/revisions/{rev_dir.name}/media/final_cycles_1080p.mp4"
                    if latest_video_url is None and (rev_dir / "final.mp4").is_file():
                        latest_video_url = f"/api/jobs/{jid}/revisions/{rev_dir.name}/media/final.mp4"
                    if latest_video_url and latest_cycles_url:
                        break

            enriched.append(
                {
                    **item,
                    "product_name": plan.get("product_name"),
                    "product_category": plan.get("product_category"),
                    "latest_critic_score": meta.get("latest_critic_score"),
                    "critic_rounds_used": meta.get("critic_rounds_used", 0),
                    "has_cycles_video": has_cycles,
                    "latest_video_url": latest_video_url,
                    "latest_cycles_url": latest_cycles_url,
                }
            )
        return {"jobs": enriched, "count": len(enriched)}

    @app.get("/api/jobs/{job_id}")
    async def get_job_detail(job_id: str) -> dict[str, Any]:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            revisions = job_store.list_revisions(job_id=valid_id, jobs_root=resolved_jobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        job_dir = resolved_jobs / valid_id
        job_meta = job_store._read_json(job_dir / "job_meta.json") or {"job_id": valid_id}
        request_data = job_store._read_json(job_dir / "request.json")
        plan_data = job_store._read_json(job_dir / "plan.json")
        refs_raw = job_store.list_reference_images(job_id=valid_id, jobs_root=resolved_jobs)
        references = [
            {
                **r,
                "url": f"/api/jobs/{valid_id}/references/{r['filename']}",
            }
            for r in refs_raw
        ]

        enriched_revs: list[dict[str, Any]] = []
        for rev in revisions:
            rev_name = rev["revision"]
            rev_dir = job_dir / "revisions" / rev_name
            preview_urls = [
                {
                    "filename": fn,
                    "url": f"/api/jobs/{valid_id}/revisions/{rev_name}/preview/{fn}",
                }
                for fn in rev.get("preview_frames") or []
            ]
            videos: list[dict[str, Any]] = []
            for v_name, v_label in (
                ("final_cycles_1080p.mp4", "Colab Cycles 1080p"),
                ("final.mp4", "Local Eevee"),
            ):
                vp = rev_dir / v_name
                if vp.is_file():
                    videos.append(
                        {
                            "filename": v_name,
                            "label": v_label,
                            "size_bytes": vp.stat().st_size,
                            "url": f"/api/jobs/{valid_id}/revisions/{rev_name}/media/{v_name}",
                        }
                    )
            blend_url = (
                f"/api/jobs/{valid_id}/revisions/{rev_name}/media/final.blend"
                if rev.get("has_blend")
                else None
            )
            colab_url = (
                f"/api/jobs/{valid_id}/revisions/{rev_name}/colab-notebook"
                if rev.get("has_blend")
                else None
            )
            enriched_revs.append(
                {
                    **rev,
                    "preview_frame_urls": preview_urls,
                    "videos": videos,
                    "video_benchmarks": video_benchmark.load_video_benchmark_reports(rev_dir),
                    "blend_url": blend_url,
                    "colab_notebook_url": colab_url,
                }
            )

        critic_history = [
            {
                "revision": r["revision"],
                "critic_round": (r.get("critic") or {}).get("critic_round"),
                "overall_score": (r.get("critic") or {}).get("overall_score"),
                "min_score_observed": (r.get("critic") or {}).get("min_score_observed"),
                "passed": (r.get("critic") or {}).get("passed"),
                "scores": (r.get("critic") or {}).get("scores"),
            }
            for r in enriched_revs
            if r.get("critic")
        ]

        spec_dict = job_store.read_commercial_spec(job_id=valid_id, jobs_root=resolved_jobs)
        spec_gate: dict[str, Any] | None = None
        if spec_dict:
            try:
                spec_obj = commercial_spec.CommercialAdSpec.model_validate(spec_dict)
                latest_tel = (enriched_revs[-1].get("telemetry") if enriched_revs else None)
                latest_crit = next(
                    (r.get("critic") for r in reversed(enriched_revs) if r.get("critic")), None
                )
                spec_gate = commercial_spec.evaluate_spec_gates(spec_obj, latest_tel, latest_crit)
            except Exception:
                spec_gate = None

        return {
            "job_id": valid_id,
            "meta": job_meta,
            "request": request_data,
            "plan": plan_data,
            "commercial_spec": spec_dict,
            "spec_gate": spec_gate,
            "references": references,
            "revisions": enriched_revs,
            "critic_history": critic_history,
        }

    @app.get("/api/jobs/{job_id}/revisions/{rev}/script")
    async def get_revision_script(job_id: str, rev: str) -> dict[str, Any]:
        try:
            data = job_store.read_revision(job_id=job_id, revision=rev, jobs_root=resolved_jobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        rev_dir = resolved_jobs / data["job_id"] / "revisions" / data["revision"]
        log_path = rev_dir / "blender.log"
        log_tail = ""
        if log_path.is_file():
            raw_log = log_path.read_text(encoding="utf-8", errors="replace")
            log_tail = raw_log[-12000:]

        return {
            "job_id": data["job_id"],
            "revision": data["revision"],
            "script": data["script"],
            "diff": data.get("diff"),
            "blender_log": log_tail,
        }

    @app.get("/api/jobs/{job_id}/diff")
    async def get_revision_diff(
        job_id: str,
        from_rev: str = Query(...),
        to_rev: str = Query(...),
    ) -> dict[str, Any]:
        try:
            return job_store.compute_revision_diff(
                job_id=job_id,
                from_rev=from_rev,
                to_rev=to_rev,
                jobs_root=resolved_jobs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/plan/approval")
    async def approve_plan(job_id: str, body: ApprovalRequest) -> dict[str, Any]:
        try:
            return job_store.update_plan_approval(
                job_id=job_id,
                approval_status=body.approval_status,
                jobs_root=resolved_jobs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/references/{filename}")
    async def serve_reference(job_id: str, filename: str) -> FileResponse:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = _safe_resolve_under(resolved_jobs / valid_id / "references", filename)
        if not target.is_file() or target.suffix.lower() not in _ALLOWED_PREVIEW_EXTS:
            raise HTTPException(status_code=404, detail="Reference image not found.")
        return FileResponse(target)

    @app.get("/api/jobs/{job_id}/revisions/{rev}/preview/{filename}")
    async def serve_preview_frame(job_id: str, rev: str, filename: str) -> FileResponse:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = _safe_resolve_under(
            resolved_jobs / valid_id / "revisions" / valid_rev / "preview", filename
        )
        if not target.is_file() or target.suffix.lower() not in _ALLOWED_PREVIEW_EXTS:
            raise HTTPException(status_code=404, detail="Preview frame not found.")
        return FileResponse(target)

    @app.get("/api/jobs/{job_id}/revisions/{rev}/media/{filename}")
    async def serve_revision_media(job_id: str, rev: str, filename: str) -> FileResponse:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = _safe_resolve_under(
            resolved_jobs / valid_id / "revisions" / valid_rev, filename
        )
        if not target.is_file() or target.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
            raise HTTPException(status_code=404, detail="Media file not found.")
        return FileResponse(target, filename=target.name)

    @app.get("/api/jobs/{job_id}/revisions/{rev}/colab-notebook")
    async def export_colab_notebook(
        job_id: str,
        rev: str,
        width: int | None = Query(default=None, ge=320, le=1920),
        height: int | None = Query(default=None, ge=320, le=1920),
        fps: int | None = Query(default=None, ge=12, le=60),
        samples: str = Query(default="auto"),
        upgrade_glass: bool = Query(default=True),
        save_to_drive: bool = Query(default=False),
    ) -> Response:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        blend_path = rev_dir / "final.blend"
        if not blend_path.is_file():
            raise HTTPException(status_code=404, detail="final.blend not found for this revision.")

        telemetry = job_store._read_json(rev_dir / "telemetry.json") or {}
        plan = job_store._read_json(resolved_jobs / valid_id / "plan.json") or {}
        fr = telemetry.get("frame_range")
        if isinstance(fr, list) and len(fr) == 2:
            f_start, f_end = int(fr[0]), int(fr[1])
        else:
            f_start, f_end = 1, int(plan.get("total_frames") or 240)

        resolved_fps = int(fps or telemetry.get("fps") or plan.get("fps") or 24)
        tel_res = telemetry.get("resolution") or plan.get("resolution") or [1920, 1080]
        if width is not None and height is not None:
            resolved_w, resolved_h = int(width), int(height)
        elif isinstance(tel_res, list) and len(tel_res) == 2:
            tw, th = int(tel_res[0]), int(tel_res[1])
            # Default Colab target: upgrade 1280x720 -> 1920x1080 while preserving vertical/square aspect
            if (tw, th) == (1280, 720):
                resolved_w, resolved_h = 1920, 1080
            else:
                resolved_w, resolved_h = tw, th
        else:
            resolved_w, resolved_h = 1920, 1080

        nb_bytes = _build_colab_notebook_bytes(
            valid_id,
            valid_rev,
            blend_path,
            width=resolved_w,
            height=resolved_h,
            fps=resolved_fps,
            frame_start=f_start,
            frame_end=f_end,
            samples=samples,
            upgrade_glass=upgrade_glass,
            save_to_drive=save_to_drive,
        )
        filename = f"colab_cycles_{valid_id}_{valid_rev}.ipynb"
        return Response(
            content=nb_bytes,
            media_type="application/x-ipynb+json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    def _check_revision_critic_gate(valid_id: str, valid_rev: str) -> None:
        rev_critic = job_store._read_json(
            resolved_jobs / valid_id / "revisions" / valid_rev / "critic.json"
        )
        if rev_critic is None:
            all_reps = job_store.list_critic_reports(job_id=valid_id, jobs_root=resolved_jobs)
            rev_critic = all_reps[-1] if all_reps else None
        if rev_critic is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Mandatory Vision Critic stage required before final video / Colab GPU render on "
                    f"{valid_id}/{valid_rev}. Click 'Run Vision Critic' first."
                ),
            )
        passed = bool(rev_critic.get("passed", False))
        next_act = str(rev_critic.get("next_action") or "")
        if not passed and next_act not in {
            "render_final",
            "handoff_downstream_early_stop",
            "max_rounds_reached",
        }:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Vision Critic gate blocked final render on {valid_id}/{valid_rev} "
                    f"(score={rev_critic.get('overall_score')}, next_action={next_act or 'revise_and_repreview'}). "
                    "Fix structural issues and re-run Vision Critic first."
                ),
            )

    @app.post("/api/jobs/{job_id}/revisions/{rev}/run-critic")
    async def run_revision_critic(
        job_id: str,
        rev: str,
        body: RunCriticRequest | None = None,
    ) -> dict[str, Any]:
        """Run the mandatory Vision Critic evaluation on a revision's preview keyframes."""
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        preview_dir = rev_dir / "preview"
        pngs = sorted(preview_dir.glob("frame_*.png")) if preview_dir.is_dir() else []
        if not pngs:
            raise HTTPException(
                status_code=400,
                detail=f"Revision '{valid_rev}' has no preview PNG frames to critique.",
            )

        req = body or RunCriticRequest()
        task_id = f"crit_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "run_critic",
            "status": "running",
            "job_id": valid_id,
            "revision": valid_rev,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [
                f"Running mandatory Vision Critic on {valid_id}/{valid_rev} ({len(pngs)} preview frame(s))."
            ],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        async def _run_critic() -> None:
            try:
                res = await critic_tools._evaluate_preview_with_critic_impl(
                    job_id=valid_id,
                    revision=valid_rev,
                    focus_notes=req.focus_notes,
                    jobs_root=resolved_jobs,
                    provider=(req.provider or "").strip() or None,
                    model=(req.model or "").strip() or None,
                    base_url=(req.base_url or "").strip() or None,
                    api_mode=(req.api_mode or "").strip() or None,
                )
                if res.get("status") != "success":
                    raise RuntimeError(res.get("error_summary") or "Vision Critic failed.")
                rep = res.get("report") or {}
                task_rec["events"].append(
                    f"Critic completed: overall={rep.get('overall_score')}/5.0, "
                    f"passed={rep.get('passed')}, next_action={rep.get('next_action')}."
                )
                task_rec["critic_report"] = rep
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_critic())
        return {
            "task_id": task_id,
            "job_id": valid_id,
            "revision": valid_rev,
            "status": "running",
        }

    @app.post("/api/jobs/{job_id}/revisions/{rev}/render-video")
    async def render_revision_video(
        job_id: str,
        rev: str,
        body: RenderVideoRequest | None = None,
    ) -> dict[str, Any]:
        """Synthesize full final.mp4 directly from an existing revision's scene.py in the background."""
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        script_path = rev_dir / "scene.py"
        if not script_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Revision '{valid_rev}' scene.py not found for job '{valid_id}'.",
            )

        req = body or RenderVideoRequest()
        if req.require_critic:
            _check_revision_critic_gate(valid_id, valid_rev)
        task_id = f"vid_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "render_video",
            "status": "running",
            "job_id": valid_id,
            "revision": valid_rev,
            "mode": "final",
            "render_engine": req.render_engine,
            "render_profile": req.render_profile,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [
                f"Starting local {req.render_engine} ({req.render_profile}) MP4 render for {valid_id}/{valid_rev}."
            ],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        async def _run_video_render() -> None:
            try:
                blender_bin = blender_tools.resolve_blender_bin()
                prior_tel = job_store._read_json(rev_dir / "telemetry.json") or {}
                cmd = [
                    blender_bin,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(blender_tools.RUNNER_PATH),
                    "--",
                    "--script",
                    str(script_path),
                    "--mode",
                    "final",
                ]
                env = blender_tools.build_sandboxed_env(rev_dir, mode="final")
                env["CODE2VIDEO_RENDER_ENGINE"] = req.render_engine
                env["CODE2VIDEO_LOCAL_RENDER_PROFILE"] = req.render_profile
                if req.samples is not None:
                    env["CODE2VIDEO_FINAL_MAX_SAMPLES"] = str(req.samples)

                lock = blender_tools._get_render_lock()
                async with lock:
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=blender_tools.FINAL_TIMEOUT_SEC,
                        env=env,
                    )

                (rev_dir / "blender_final.log").write_text(
                    f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
                    encoding="utf-8",
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        blender_tools.extract_error_summary(proc.stdout, proc.stderr)
                    )

                # Preserve prior preview stats in telemetry.json so preview UI stays intact
                new_tel = job_store._read_json(rev_dir / "telemetry.json") or {}
                for prev_key in (
                    "preview_frame_stats",
                    "preview_frames_rendered",
                    "preview_frames_non_blank",
                    "preview_frame_source",
                ):
                    if new_tel.get(prev_key) is None and prior_tel.get(prev_key) is not None:
                        new_tel[prev_key] = prior_tel[prev_key]
                if prior_tel.get("downstream_readiness") and new_tel.get("downstream_readiness"):
                    if new_tel["downstream_readiness"].get("i2v_ready") is None:
                        new_tel["downstream_readiness"]["i2v_ready"] = prior_tel[
                            "downstream_readiness"
                        ].get("i2v_ready")
                job_store._write_json(rev_dir / "telemetry.json", new_tel)

                mp4_path = rev_dir / "final.mp4"
                if not mp4_path.is_file() or mp4_path.stat().st_size < blender_tools.MIN_MP4_BYTES:
                    raise RuntimeError("Blender completed but final.mp4 was missing or empty.")

                video_meta = blender_tools.probe_mp4_metadata(mp4_path)
                job_store.update_revision_meta(
                    job_id=valid_id,
                    revision=valid_rev,
                    extra={
                        "mode": "final",
                        **({"video_metadata": video_meta} if video_meta is not None else {}),
                    },
                    jobs_root=resolved_jobs,
                )
                task_rec["events"].append(
                    f"Rendered final.mp4 ({mp4_path.stat().st_size:,} bytes)."
                )
                if os.getenv("CODE2VIDEO_AUTO_VIDEO_BENCHMARK", "1").strip().lower() not in ("0", "false", "off"):
                    try:
                        ref_paths = [
                            Path(r["stored_path"])
                            for r in job_store.list_reference_images(job_id=valid_id, jobs_root=resolved_jobs)
                            if r.get("stored_path")
                        ]
                        vb_rep = await asyncio.to_thread(
                            video_benchmark.evaluate_video_vbench,
                            mp4_path,
                            reference_image_paths=ref_paths,
                            backend="auto",
                            job_id=valid_id,
                            revision=valid_rev,
                        )
                        video_benchmark.save_video_benchmark_report(rev_dir, vb_rep)
                        task_rec["events"].append(
                            f"VBench ({vb_rep['backend_used']}): overall={vb_rep['overall_score']:.3f} ({'PASS' if vb_rep['passed'] else 'NEEDS WORK'})."
                        )
                    except Exception as vb_exc:
                        task_rec["events"].append(f"Auto VBench skipped: {vb_exc}")
                task_rec["video_url"] = f"/api/jobs/{valid_id}/revisions/{valid_rev}/media/final.mp4"
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_video_render())
        return {
            "task_id": task_id,
            "job_id": valid_id,
            "revision": valid_rev,
            "status": "running",
        }

    @app.post("/api/jobs/{job_id}/revisions/{rev}/upload-cycles-video")
    async def upload_cycles_video(
        job_id: str,
        rev: str,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Import a Colab Free Tier Cycles MP4 back into a job revision for side-by-side playback."""
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        if not rev_dir.is_dir():
            raise HTTPException(
                status_code=404,
                detail=f"Revision '{valid_rev}' not found for job '{valid_id}'.",
            )

        data = await file.read()
        if not data or len(data) < 32:
            raise HTTPException(status_code=400, detail="Uploaded file is empty or too small.")
        if len(data) > 250_000_000:
            raise HTTPException(status_code=400, detail="Uploaded MP4 exceeds 250 MB limit.")
        if data[4:8] != b"ftyp":
            raise HTTPException(
                status_code=400,
                detail="Invalid MP4 file: missing ISO BMFF 'ftyp' header.",
            )

        out_path = rev_dir / "final_cycles_1080p.mp4"
        out_path.write_bytes(data)
        video_meta = blender_tools.probe_mp4_metadata(out_path)
        job_store.update_revision_meta(
            job_id=valid_id,
            revision=valid_rev,
            extra={
                "has_cycles_video": True,
                **({"cycles_video_metadata": video_meta} if video_meta is not None else {}),
            },
            jobs_root=resolved_jobs,
        )
        return {
            "status": "ok",
            "job_id": valid_id,
            "revision": valid_rev,
            "filename": out_path.name,
            "size_bytes": len(data),
            "url": f"/api/jobs/{valid_id}/revisions/{valid_rev}/media/{out_path.name}",
            "video_metadata": video_meta,
        }

    @app.post("/api/jobs/{job_id}/revisions/{rev}/render-colab-cli")
    async def render_revision_via_colab_cli(
        job_id: str,
        rev: str,
        body: ColabCliRenderRequest | None = None,
    ) -> dict[str, Any]:
        """Directly push final.blend to Google Colab Free Tier (T4 GPU) via `google-colab-cli`."""
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        blend_path = rev_dir / "final.blend"
        if not blend_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"final.blend not found for {valid_id}/{valid_rev}.",
            )

        cli_status = await asyncio.to_thread(colab_cli_runner.check_colab_cli_status)
        if not cli_status.get("installed"):
            raise HTTPException(status_code=400, detail=cli_status.get("message") or "google-colab-cli not installed.")
        if not cli_status.get("authenticated"):
            raise HTTPException(
                status_code=400,
                detail=cli_status.get("message")
                or f"Colab CLI not signed in. Run `{cli_status.get('auth_command', 'colab sessions')}` once in your terminal.",
            )

        req = body or ColabCliRenderRequest()
        if req.require_critic:
            _check_revision_critic_gate(valid_id, valid_rev)
        telemetry = job_store._read_json(rev_dir / "telemetry.json") or {}
        plan = job_store._read_json(resolved_jobs / valid_id / "plan.json") or {}
        fr = telemetry.get("frame_range")
        if isinstance(fr, list) and len(fr) == 2:
            f_start, f_end = int(fr[0]), int(fr[1])
        else:
            f_start, f_end = 1, int(plan.get("total_frames") or 240)

        resolved_fps = int(req.fps or telemetry.get("fps") or plan.get("fps") or 24)
        tel_res = telemetry.get("resolution") or plan.get("resolution") or [1920, 1080]
        if req.width is not None and req.height is not None:
            resolved_w, resolved_h = int(req.width), int(req.height)
        elif isinstance(tel_res, list) and len(tel_res) == 2:
            tw, th = int(tel_res[0]), int(tel_res[1])
            resolved_w, resolved_h = (1920, 1080) if (tw, th) == (1280, 720) else (tw, th)
        else:
            resolved_w, resolved_h = 1920, 1080

        task_id = f"colab_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "render_colab_cli",
            "status": "running",
            "job_id": valid_id,
            "revision": valid_rev,
            "mode": "colab_cycles",
            "gpu": req.gpu,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [
                f"Queued Colab CLI {req.gpu} GPU Cycles render for {valid_id}/{valid_rev} "
                f"({resolved_w}x{resolved_h} @ {resolved_fps}fps, frames {f_start}..{f_end})."
            ],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        def _on_progress(msg: str) -> None:
            task_rec["events"].append(msg)
            task_rec["updated_at"] = _utc_now()

        async def _run_colab_cli() -> None:
            try:
                res = await asyncio.to_thread(
                    colab_cli_runner.render_revision_on_colab_t4,
                    rev_dir,
                    width=resolved_w,
                    height=resolved_h,
                    fps=resolved_fps,
                    frame_start=f_start,
                    frame_end=f_end,
                    samples=req.samples,
                    upgrade_glass=req.upgrade_glass,
                    gpu=req.gpu,
                    on_progress=_on_progress,
                )
                video_meta = res.get("video_metadata")
                job_store.update_revision_meta(
                    job_id=valid_id,
                    revision=valid_rev,
                    extra={
                        "has_cycles_video": True,
                        **({"cycles_video_metadata": video_meta} if video_meta is not None else {}),
                    },
                    jobs_root=resolved_jobs,
                )
                task_rec["video_url"] = (
                    f"/api/jobs/{valid_id}/revisions/{valid_rev}/media/final_cycles_1080p.mp4"
                )
                task_rec["events"].append(
                    f"Completed Colab {req.gpu} Cycles render ({res['size_bytes']:,} bytes)."
                )
                if os.getenv("CODE2VIDEO_AUTO_VIDEO_BENCHMARK", "1").strip().lower() not in ("0", "false", "off"):
                    try:
                        ref_paths = [
                            Path(r["stored_path"])
                            for r in job_store.list_reference_images(job_id=valid_id, jobs_root=resolved_jobs)
                            if r.get("stored_path")
                        ]
                        vb_rep = await asyncio.to_thread(
                            video_benchmark.evaluate_video_vbench,
                            Path(res["mp4_path"]),
                            reference_image_paths=ref_paths,
                            backend="auto",
                            job_id=valid_id,
                            revision=valid_rev,
                        )
                        video_benchmark.save_video_benchmark_report(rev_dir, vb_rep)
                        task_rec["events"].append(
                            f"VBench ({vb_rep['backend_used']}): overall={vb_rep['overall_score']:.3f} ({'PASS' if vb_rep['passed'] else 'NEEDS WORK'})."
                        )
                    except Exception as vb_exc:
                        task_rec["events"].append(f"Auto VBench skipped: {vb_exc}")
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_colab_cli())
        return {
            "task_id": task_id,
            "job_id": valid_id,
            "revision": valid_rev,
            "gpu": req.gpu,
            "status": "running",
        }

    @app.get("/api/jobs/{job_id}/revisions/{rev}/video-benchmark")
    async def get_revision_video_benchmarks(job_id: str, rev: str) -> dict[str, Any]:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        if not rev_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Revision '{valid_rev}' not found for job '{valid_id}'.")
        return {
            "job_id": valid_id,
            "revision": valid_rev,
            "reports": video_benchmark.load_video_benchmark_reports(rev_dir),
        }

    @app.post("/api/jobs/{job_id}/revisions/{rev}/video-benchmark")
    async def run_revision_video_benchmark(
        job_id: str,
        rev: str,
        body: VideoBenchmarkRequest | None = None,
    ) -> dict[str, Any]:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        if not rev_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Revision '{valid_rev}' not found for job '{valid_id}'.")

        req = body or VideoBenchmarkRequest()
        if req.video_filename:
            candidate_name = Path(req.video_filename).name
            if not candidate_name.lower().endswith(".mp4"):
                raise HTTPException(status_code=400, detail="video_filename must be an .mp4 file.")
            video_path = rev_dir / candidate_name
        else:
            video_path = (
                rev_dir / "final_cycles_1080p.mp4"
                if (rev_dir / "final_cycles_1080p.mp4").is_file()
                else rev_dir / "final.mp4"
            )
        if not video_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Target MP4 '{video_path.name}' not found in {valid_id}/{valid_rev}. Render a video first.",
            )

        if req.backend == "vbench_colab_t4":
            cli_status = await asyncio.to_thread(colab_cli_runner.check_colab_cli_status)
            if not cli_status.get("installed"):
                raise HTTPException(status_code=400, detail=cli_status.get("message") or "google-colab-cli not installed.")
            if not cli_status.get("authenticated"):
                raise HTTPException(
                    status_code=400,
                    detail="Google Colab CLI is not signed in yet. Click 'Sign In Colab' in Studio UI to authenticate for Free Tier T4 GPU VBench.",
                )

        task_id = f"vb_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "video_benchmark",
            "status": "running",
            "job_id": valid_id,
            "revision": valid_rev,
            "video_filename": video_path.name,
            "backend": req.backend,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [f"Starting VBench ({req.backend}) evaluation on {video_path.name}..."],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        def _on_vb_progress(msg: str) -> None:
            task_rec["events"].append(msg)
            task_rec["updated_at"] = _utc_now()

        async def _run_vb() -> None:
            try:
                ref_paths = [
                    Path(r["stored_path"])
                    for r in job_store.list_reference_images(job_id=valid_id, jobs_root=resolved_jobs)
                    if r.get("stored_path")
                ]
                report = await asyncio.to_thread(
                    video_benchmark.evaluate_video_vbench,
                    video_path,
                    reference_image_paths=ref_paths,
                    dimensions=req.dimensions,
                    backend=req.backend,
                    job_id=valid_id,
                    revision=valid_rev,
                    rev_dir=rev_dir,
                    progress_cb=_on_vb_progress,
                )
                video_benchmark.save_video_benchmark_report(rev_dir, report)
                task_rec["result"] = report
                task_rec["events"].append(
                    f"Completed VBench ({report['backend_used']} / {report.get('device', 'cpu')}): overall={report['overall_score']:.3f} in {report['elapsed_seconds']}s."
                )
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_vb())
        return {
            "task_id": task_id,
            "job_id": valid_id,
            "revision": valid_rev,
            "video_filename": video_path.name,
            "backend": req.backend,
            "status": "running",
        }

    @app.get("/api/jobs/{job_id}/revisions/{rev}/vbench-colab-notebook")
    async def download_vbench_colab_notebook(
        job_id: str,
        rev: str,
        video_filename: str | None = Query(default=None),
        dimensions: str | None = Query(default=None),
    ) -> Response:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rev_dir = resolved_jobs / valid_id / "revisions" / valid_rev
        if not rev_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Revision '{valid_rev}' not found for job '{valid_id}'.")

        if video_filename:
            vpath = rev_dir / Path(video_filename).name
        else:
            vpath = (
                rev_dir / "final_cycles_1080p.mp4"
                if (rev_dir / "final_cycles_1080p.mp4").is_file()
                else rev_dir / "final.mp4"
            )
        if not vpath.is_file():
            raise HTTPException(status_code=404, detail=f"Target MP4 '{vpath.name}' not found.")

        dim_list = (
            [d.strip() for d in dimensions.split(",") if d.strip()]
            if dimensions and dimensions.strip()
            else video_benchmark.ALL_DIMENSION_KEYS
        )
        refs = job_store.list_reference_images(job_id=valid_id, jobs_root=resolved_jobs)
        first_ref = Path(refs[0]["stored_path"]) if refs and refs[0].get("stored_path") else None

        nb_bytes = colab_cli_runner.build_colab_vbench_notebook_bytes(
            job_id=valid_id,
            rev=valid_rev,
            video_path=vpath,
            dimensions=dim_list,
            reference_image_path=first_ref,
        )
        filename = f"colab_vbench_{valid_id}_{valid_rev}.ipynb"
        return Response(
            content=nb_bytes,
            media_type="application/x-ipynb+json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/benchmarks/cases")
    async def list_benchmark_cases(track: str | None = Query(default=None)) -> dict[str, Any]:
        if not resolved_cases.is_dir():
            return {"cases": [], "count": 0, "tracks": {}}
        loaded = load_benchmark_cases(resolved_cases)
        items: list[dict[str, Any]] = []
        track_counts: dict[str, int] = {}
        for _, case in loaded:
            track_counts[case.track] = track_counts.get(case.track, 0) + 1
            if track and case.track != track:
                continue
            refs = [
                {
                    "path": r.path,
                    "role": r.role,
                    "notes": r.notes,
                    "url": f"/api/benchmarks/cases/{case.case_id}/file/{r.path}",
                }
                for r in case.reference_images
            ]
            items.append(
                {
                    **case.model_dump(),
                    "reference_images": refs,
                }
            )
        return {"cases": items, "count": len(items), "tracks": track_counts}

    @app.get("/api/benchmarks/cases/{case_id}/file/{file_path:path}")
    async def serve_benchmark_case_file(case_id: str, file_path: str) -> FileResponse:
        try:
            valid_case = job_store.validate_identifier(case_id, "case_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = _safe_resolve_under(resolved_cases / valid_case, file_path)
        if not target.is_file() or target.suffix.lower() not in _ALLOWED_PREVIEW_EXTS:
            raise HTTPException(status_code=404, detail="Case reference image not found.")
        return FileResponse(target)

    @app.get("/api/benchmarks/runs")
    async def list_benchmark_runs() -> dict[str, Any]:
        runs = _list_runs_raw()
        return {"runs": runs, "count": len(runs)}

    @app.get("/api/benchmarks/runs/{run_id}")
    async def get_benchmark_run(run_id: str) -> dict[str, Any]:
        try:
            valid_run = job_store.validate_identifier(run_id, "run_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        run_dir = resolved_results / valid_run
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail=f"Benchmark run '{valid_run}' not found.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        report_path = run_dir / "report.md"
        report_md = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        return {"summary": summary, "report_md": report_md}

    @app.get("/api/tasks")
    async def list_tasks() -> dict[str, Any]:
        ordered = sorted(tasks_state.values(), key=lambda t: t["created_at"], reverse=True)
        return {"tasks": ordered[:50], "count": len(ordered)}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        task = tasks_state.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return task

    @app.post("/api/jobs/create")
    async def create_commercial_job(
        prompt: str = Form(...),
        mode: str = Form("preview"),
        generator_model: str = Form(""),
        critic_provider: str = Form(""),
        critic_model: str = Form(""),
        critic_base_url: str = Form(""),
        critic_api_mode: str = Form(""),
        commercial_spec_json: str = Form(""),
        creation_mode: str = Form("manual_form"),
        intent_confirmed: str = Form("true"),
        roles: list[str] = Form(default=[]),
        notes: list[str] = Form(default=[]),
        files: list[UploadFile] = File(default=[]),
    ) -> dict[str, Any]:
        if mode not in ("preview", "final", "colab_cycles"):
            raise HTTPException(
                status_code=400,
                detail="mode must be 'preview', 'final', or 'colab_cycles'.",
            )

        parsed_spec: commercial_spec.CommercialAdSpec | None = None
        if commercial_spec_json.strip():
            try:
                parsed_spec = commercial_spec.CommercialAdSpec.model_validate_json(commercial_spec_json)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid commercial_spec_json: {exc}") from exc

        job_id = job_store.create_empty_job(jobs_root=resolved_jobs)
        if parsed_spec is not None:
            job_store.save_commercial_spec(job_id, parsed_spec.model_dump(), jobs_root=resolved_jobs)
            meta_path = resolved_jobs / job_id / "job_meta.json"
            jm = job_store._read_json(meta_path) or {"job_id": job_id}
            jm["creation_mode"] = creation_mode
            jm["intent_confirmed"] = intent_confirmed.lower() == "true"
            job_store._write_json(meta_path, jm)
        registered_refs: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for idx, uf in enumerate(files):
                if not uf.filename:
                    continue
                content = await uf.read()
                if not content:
                    continue
                tmp_path = Path(tmp_dir) / Path(uf.filename).name
                tmp_path.write_bytes(content)
                role = roles[idx] if idx < len(roles) and roles[idx] in job_store.VALID_REFERENCE_ROLES else "product_hero"
                note = notes[idx] if idx < len(notes) else ""
                try:
                    added = job_store.add_reference_image(
                        job_id=job_id,
                        source_path=tmp_path,
                        role=role,
                        notes=note,
                        jobs_root=resolved_jobs,
                    )
                    registered_refs.append(added["reference"])
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

        gen_model = generator_model.strip() or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        critic_cfg = critic_tools.resolve_critic_config(
            provider=critic_provider.strip() or None,
            model=critic_model.strip() or None,
            base_url=critic_base_url.strip() or None,
            api_mode=critic_api_mode.strip() or None,
        )
        task_id = f"job_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "create_job",
            "status": "running",
            "job_id": job_id,
            "mode": mode,
            "generator_model": gen_model,
            "critic_provider": critic_cfg.provider,
            "critic_model": critic_cfg.model,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [f"Allocated job {job_id} with {len(registered_refs)} reference image(s)."],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        async def _run_job() -> None:
            from google.adk.artifacts import InMemoryArtifactService
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types

            from ads_video_agent.agent import create_agent

            os.environ["GEMINI_MODEL"] = gen_model
            os.environ["CRITIC_PROVIDER"] = critic_cfg.provider
            os.environ["CRITIC_MODEL"] = critic_cfg.model
            os.environ["CRITIC_API_MODE"] = critic_cfg.api_mode
            if critic_cfg.provider == "gemini":
                os.environ["GEMINI_CRITIC_MODEL"] = critic_cfg.model
            if critic_cfg.base_url:
                os.environ["CRITIC_BASE_URL"] = critic_cfg.base_url
            try:
                with telemetry_otel.trace_span(
                    "code2video.agent.session",
                    {
                        "code2video.job_id": job_id,
                        "code2video.task_id": task_id,
                        "code2video.render.mode": mode,
                        "gen_ai.request.model": gen_model,
                    },
                ) as session_span:
                    task_rec["trace_id"] = telemetry_otel.current_trace_id()
                    agent = create_agent(model_name=gen_model)
                    runner = Runner(
                        app_name="ads_3d_studio",
                        agent=agent,
                        session_service=InMemorySessionService(),
                        artifact_service=InMemoryArtifactService(),
                        auto_create_session=True,
                    )
                    effective_prompt = (
                        commercial_spec.compile_commercial_prompt(prompt.strip(), parsed_spec)
                        if parsed_spec is not None
                        else prompt.strip()
                    )
                    lines = [
                        f"Target pre-allocated job_id={job_id}.",
                        "User Commercial Brief:",
                        effective_prompt,
                    ]
                    if registered_refs:
                        lines.append("Registered reference images (call register_reference_image to inject visually if needed):")
                        for ref in registered_refs:
                            lines.append(
                                f"  - source_path={ref['stored_path']}, role={ref['role']!r}, notes={ref['notes']!r}"
                            )
                    if mode == "preview":
                        lines.append(
                            "Render Mode: Run preview + Vision Critic refinement, and STOP once Critic passes (do not run render_final_revision)."
                        )
                    elif mode == "colab_cycles":
                        lines.append(
                            "Render Mode: Run local preview + L2/Phase 1-2 gates + Vision Critic refinement to produce a Cycles-ready final.blend, then STOP (do not run heavy local render_final_revision; final GPU rendering will be pushed to Google Colab Free Tier T4 GPU)."
                        )
                    else:
                        lines.append(
                            "Render Mode: Complete storyboard, preview + Vision Critic refinement, and render_final_revision for final MP4."
                        )
                    msg = types.Content(role="user", parts=[types.Part.from_text(text="\n".join(lines))])
                    events: list[Any] = []
                    async for ev in runner.run_async(
                        user_id="studio_user",
                        session_id=f"studio_{task_id}",
                        new_message=msg,
                    ):
                        events.append(ev)
                        for fn_call in ev.get_function_calls():
                            task_rec["events"].append(f"Tool call: {fn_call.name}")
                            task_rec["updated_at"] = _utc_now()
                    detected = _extract_job_id_from_events(events)
                    if detected:
                        task_rec["job_id"] = detected
                        telemetry_otel.set_span_attributes(session_span, {"code2video.job_id": detected})
                    if mode == "colab_cycles":
                        try:
                            active_rev = job_store.read_active_revision(
                                job_id=task_rec["job_id"], jobs_root=resolved_jobs
                            )
                            rev_name = active_rev["revision"]
                            rev_dir = resolved_jobs / task_rec["job_id"] / "revisions" / rev_name
                            blend_path = rev_dir / "final.blend"
                            if blend_path.is_file():
                                tel = active_rev.get("telemetry") or {}
                                fr = tel.get("frame_range") or [1, 240]
                                nb_bytes = _build_colab_notebook_bytes(
                                    task_rec["job_id"],
                                    rev_name,
                                    blend_path,
                                    fps=int(tel.get("fps") or 24),
                                    frame_start=int(fr[0]),
                                    frame_end=int(fr[1]),
                                )
                                nb_file = rev_dir / f"colab_cycles_{task_rec['job_id']}_{rev_name}.ipynb"
                                nb_file.write_bytes(nb_bytes)
                                task_rec["colab_notebook_url"] = (
                                    f"/api/jobs/{task_rec['job_id']}/revisions/{rev_name}/colab-notebook"
                                )
                                task_rec["events"].append(
                                    f"Packaged Colab Free Tier T4 GPU notebook for {rev_name}; ready to push to Colab."
                                )
                        except Exception as nb_exc:
                            task_rec["events"].append(f"Colab notebook packaging note: {nb_exc}")
                    telemetry_otel.set_span_attributes(session_span, {"code2video.status": "completed"})
                    telemetry_otel.record_agent_run(status="completed", mode=mode)
                    task_rec["status"] = "completed"
                    task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                telemetry_otel.record_agent_run(status="failed", mode=mode)
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_job())
        return {"task_id": task_id, "job_id": job_id, "status": "running", "references": registered_refs}

    @app.post("/api/jobs/{job_id}/revise")
    async def revise_existing_job(job_id: str, body: ReviseJobRequest) -> dict[str, Any]:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            job_store.list_revisions(job_id=valid_id, jobs_root=resolved_jobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        gen_model = (body.generator_model or "").strip() or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        critic_cfg = critic_tools.resolve_critic_config(
            provider=(body.critic_provider or "").strip() or None,
            model=(body.critic_model or "").strip() or None,
            base_url=(body.critic_base_url or "").strip() or None,
            api_mode=(body.critic_api_mode or "").strip() or None,
        )
        task_id = f"rev_{uuid.uuid4().hex[:8]}"
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "revise_job",
            "status": "running",
            "job_id": valid_id,
            "mode": body.mode,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [f"Starting targeted edit on {valid_id}..."],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        async def _run_revise() -> None:
            from google.adk.artifacts import InMemoryArtifactService
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types

            from ads_video_agent.agent import create_agent

            os.environ["GEMINI_MODEL"] = gen_model
            os.environ["CRITIC_PROVIDER"] = critic_cfg.provider
            os.environ["CRITIC_MODEL"] = critic_cfg.model
            os.environ["CRITIC_API_MODE"] = critic_cfg.api_mode
            if critic_cfg.provider == "gemini":
                os.environ["GEMINI_CRITIC_MODEL"] = critic_cfg.model
            if critic_cfg.base_url:
                os.environ["CRITIC_BASE_URL"] = critic_cfg.base_url
            try:
                with telemetry_otel.trace_span(
                    "code2video.agent.session",
                    {
                        "code2video.job_id": valid_id,
                        "code2video.task_id": task_id,
                        "code2video.render.mode": body.mode,
                        "code2video.session.kind": "revise",
                        "gen_ai.request.model": gen_model,
                    },
                ) as revise_span:
                    task_rec["trace_id"] = telemetry_otel.current_trace_id()
                    agent = create_agent(model_name=gen_model)
                    runner = Runner(
                        app_name="ads_3d_studio",
                        agent=agent,
                        session_service=InMemorySessionService(),
                        artifact_service=InMemoryArtifactService(),
                        auto_create_session=True,
                    )
                    suffix = (
                        "Stop after preview + Vision Critic."
                        if body.mode == "preview"
                        else "Verify with Critic and run render_final_revision for final MP4."
                    )
                    prompt_text = (
                        f"Target job_id={valid_id}. Follow-up revision request:\n"
                        f"{body.edit_prompt.strip()}\n\n"
                        f"Use read_job_script and patch_job_script to preserve untouched geometry. {suffix}"
                    )
                    msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
                    async for ev in runner.run_async(
                        user_id="studio_user",
                        session_id=f"studio_{task_id}",
                        new_message=msg,
                    ):
                        for fn_call in ev.get_function_calls():
                            task_rec["events"].append(f"Tool call: {fn_call.name}")
                            task_rec["updated_at"] = _utc_now()
                    telemetry_otel.set_span_attributes(revise_span, {"code2video.status": "completed"})
                    telemetry_otel.record_agent_run(status="completed", mode=body.mode)
                    task_rec["status"] = "completed"
                    task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                telemetry_otel.record_agent_run(status="failed", mode=body.mode)
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_revise())
        return {"task_id": task_id, "job_id": valid_id, "status": "running"}

    @app.post("/api/benchmarks/run")
    async def run_benchmark_endpoint(body: RunBenchmarkRequest) -> dict[str, Any]:
        try:
            cases = load_benchmark_cases(resolved_cases, case_filter=body.case_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        gen_model = (body.generator_model or "").strip() or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        critic_cfg = critic_tools.resolve_critic_config(
            provider=(body.critic_provider or "").strip() or None,
            model=(body.critic_model or "").strip() or None,
            base_url=(body.critic_base_url or "").strip() or None,
            api_mode=(body.critic_api_mode or "").strip() or None,
        )
        task_id = f"bench_{uuid.uuid4().hex[:8]}"
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        task_rec: dict[str, Any] = {
            "task_id": task_id,
            "kind": "benchmark_run",
            "status": "running",
            "run_id": run_id,
            "case_id": body.case_id,
            "total_cases": len(cases),
            "mode": body.mode,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "events": [f"Queued {len(cases)} benchmark case(s) in {body.mode} mode."],
            "error": None,
        }
        tasks_state[task_id] = task_rec

        async def _run_bench() -> None:
            try:
                out_dir = resolved_results / run_id
                out_dir.mkdir(parents=True, exist_ok=True)
                results = []
                for idx, (case_dir, case) in enumerate(cases, start=1):
                    task_rec["events"].append(f"({idx}/{len(cases)}) Running {case.case_id}...")
                    task_rec["updated_at"] = _utc_now()
                    res = await _run_single_case_live(
                        case_dir,
                        case,
                        generator_model=gen_model,
                        critic_model=critic_cfg.model,
                        critic_provider=critic_cfg.provider,
                        critic_base_url=critic_cfg.base_url,
                        critic_api_mode=critic_cfg.api_mode,
                        mode=body.mode,
                    )
                    results.append(res)
                    task_rec["events"].append(
                        f"Finished {case.case_id}: status={res.status}, critic={res.critic_overall_score}"
                    )
                    task_rec["updated_at"] = _utc_now()

                critic_label = (
                    critic_cfg.model
                    if critic_cfg.provider == "gemini"
                    else f"{critic_cfg.provider}:{critic_cfg.model}"
                )
                summary = summarize_benchmark_run(
                    run_id=run_id,
                    suite_dir=str(resolved_cases),
                    generator_model=gen_model,
                    critic_model=critic_label,
                    mode=body.mode,
                    timestamp=_utc_now(),
                    results=results,
                )
                (out_dir / "summary.json").write_text(
                    json.dumps(summary.model_dump(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (out_dir / "report.md").write_text(summary.to_markdown(), encoding="utf-8")
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
                task_rec["status"] = "failed"
                task_rec["error"] = f"{type(exc).__name__}: {exc}"
                task_rec["updated_at"] = _utc_now()

        asyncio.create_task(_run_bench())
        return {"task_id": task_id, "run_id": run_id, "status": "running", "total_cases": len(cases)}

    return app


app = create_app()


def main() -> None:
    host = os.getenv("STUDIO_HOST", "127.0.0.1")
    port = int(os.getenv("STUDIO_PORT", "8765"))
    uvicorn.run("studio.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
