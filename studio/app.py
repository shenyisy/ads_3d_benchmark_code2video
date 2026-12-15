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

from ads_video_agent import blender_tools, commercial_spec, critic_tools, job_store, spec_extractor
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
    mode: str = Field(default="preview", pattern="^(preview|final)$")
    generator_model: str | None = None
    critic_provider: str | None = None
    critic_model: str | None = None
    critic_base_url: str | None = None
    critic_api_mode: str | None = None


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


def _build_colab_notebook_bytes(job_id: str, rev: str, blend_path: Path) -> bytes:
    """Build a self-contained Colab Free Tier (T4 GPU) Cycles .ipynb for a revision's final.blend."""
    entry_src = (
        DEFAULT_CYCLES_ENTRY.read_text(encoding="utf-8")
        if DEFAULT_CYCLES_ENTRY.is_file()
        else "raise RuntimeError('cycles_render_entry.py not found')\n"
    )
    blend_b64 = base64.b64encode(blend_path.read_bytes()).decode("ascii")
    out_mp4 = f"/content/{job_id}_{rev}_cycles_1080p.mp4"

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
        "Select **`Runtime -> Change runtime type -> T4 GPU`** (Colab Free Tier) and run all cells."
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
            'subprocess.run(["/content/blender/blender", "-b", BLEND_FILE, "--python", "/content/cycles_render_entry.py", "--", "--output-dir", str(preview_dir), "--width", "1920", "--height", "1080", "--samples", "64", "--adaptive-threshold", "0.015", "--only-frames", "1,240", "--upgrade-cycles-glass"], check=True)',
            "sec_per_frame = (time.monotonic() - t0) / 2.0",
            'print(f"Preview done: ~{sec_per_frame:.2f}s/frame")',
            'for fn in ("frame_0001.png", "frame_0240.png"):',
            "    if (preview_dir / fn).is_file(): display(Image(filename=str(preview_dir / fn), width=720))",
        ]
    )
    cell5 = "\n".join(
        [
            "import subprocess",
            "from pathlib import Path",
            "samples = 64 if sec_per_frame <= 4.0 else (48 if sec_per_frame <= 7.0 else 32)",
            "thresh = 0.015 if samples == 64 else 0.02",
            "Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)",
            'subprocess.run(["/content/blender/blender", "-b", BLEND_FILE, "--python", "/content/cycles_render_entry.py", "--", "--output-dir", FRAMES_DIR, "--width", "1920", "--height", "1080", "--samples", str(samples), "--adaptive-threshold", str(thresh), "--skip-existing", "--upgrade-cycles-glass"], check=True)',
            'subprocess.run(["ffmpeg", "-y", "-v", "warning", "-framerate", "24", "-i", f"{FRAMES_DIR}/frame_%04d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUTPUT_MP4], check=True)',
            "from google.colab import files",
            "files.download(OUTPUT_MP4)",
        ]
    )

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

    app = FastAPI(
        title="Commercial 3D Code2Video Studio",
        version="1.0.0",
        description="Lookdev Inspector, Reference-Conditioned Job Runner & 3-Track Commercial Benchmark Studio",
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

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
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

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
        return {
            "status": "ok",
            "blender_available": blender_ok,
            "blender_bin": blender_bin,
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
        }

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
    async def export_colab_notebook(job_id: str, rev: str) -> Response:
        try:
            valid_id = job_store.validate_identifier(job_id, "job_id")
            valid_rev = job_store.validate_identifier(rev, "revision")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        blend_path = resolved_jobs / valid_id / "revisions" / valid_rev / "final.blend"
        if not blend_path.is_file():
            raise HTTPException(status_code=404, detail="final.blend not found for this revision.")
        nb_bytes = _build_colab_notebook_bytes(valid_id, valid_rev, blend_path)
        filename = f"colab_cycles_{valid_id}_{valid_rev}.ipynb"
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
        if mode not in ("preview", "final"):
            raise HTTPException(status_code=400, detail="mode must be 'preview' or 'final'.")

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
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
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
                task_rec["status"] = "completed"
                task_rec["updated_at"] = _utc_now()
            except Exception as exc:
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
