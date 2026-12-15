"""Google ADK tools for importing, inspecting, and managing commercial 3D assets."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from google.adk.tools import ToolContext
from google.genai import types

from . import blender_tools, job_store
from .schemas import AssetInspectionReport

ASSETS_ROOT = Path(__file__).resolve().parent.parent / "assets"
DEFAULT_ASSETS_LIBRARY = ASSETS_ROOT / "library"
INSPECTOR_PATH = Path(__file__).resolve().parent / "asset_inspector.py"
SUPPORTED_EXTENSIONS = {".glb", ".gltf", ".fbx", ".obj", ".stl", ".blend"}
MAX_DOWNLOAD_BYTES = 100_000_000
INSPECT_TIMEOUT_SEC = 120

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("_-")
    return cleaned[:32] or "asset"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _build_import_snippet(stored_path: Path, ext: str) -> str:
    path_str = repr(str(stored_path))
    low = ext.lower()
    if low in (".glb", ".gltf"):
        return f"bpy.ops.import_scene.gltf(filepath={path_str})"
    if low == ".fbx":
        return f"bpy.ops.import_scene.fbx(filepath={path_str})"
    if low == ".obj":
        return f"bpy.ops.wm.obj_import(filepath={path_str})"
    if low == ".stl":
        return f"bpy.ops.wm.stl_import(filepath={path_str})"
    if low == ".blend":
        return (
            f"with bpy.data.libraries.load({path_str}, link=False) as (data_from, data_to):\n"
            f"    data_to.objects = list(data_from.objects)\n"
            f"for _obj in data_to.objects:\n"
            f"    if _obj is not None:\n"
            f"        bpy.context.collection.objects.link(_obj)"
        )
    raise ValueError(f"Unsupported extension: {ext}")


def _download_asset(url: str, dest_dir: Path) -> Path:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported asset URL {url!r}: only http/https URLs are allowed.")
    ext = Path(parsed.path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported asset extension {ext!r} in URL. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    dest_path = dest_dir / f"model{ext}"
    total = 0
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            content_len = resp.headers.get("content-length")
            if content_len and int(content_len) > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"Asset exceeds max download size ({content_len} > {MAX_DOWNLOAD_BYTES} bytes)."
                )
            with dest_path.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"Asset stream exceeded max download size ({MAX_DOWNLOAD_BYTES} bytes)."
                        )
                    fh.write(chunk)
    return dest_path


def _stage_local_asset(src_path: Path, dest_dir: Path) -> Path:
    resolved = src_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Local 3D asset not found: {resolved}")
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported 3D asset extension {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if ext == ".gltf":
        return resolved
    dest_path = dest_dir / f"model{ext}"
    shutil.copy2(resolved, dest_path)
    return dest_path


def _resolve_assets_library() -> Path:
    return DEFAULT_ASSETS_LIBRARY.resolve()


async def register_and_inspect_3d_asset(
    source: str,
    asset_name: str = "",
    license_info: str = "unverified",
    render_preview: bool = True,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Import and inspect a local or HTTP(S) 3D asset inside Blender 5.3.

    Stages the model under assets/library/<asset_id>/, checks object separation,
    bounding box dimensions, PBR materials, scale sanity, and animation readiness,
    renders an Eevee 3/4 inspection preview (unless render_preview=False), and
    returns a verified Blender 5.3 import snippet.

    Args:
        source: Local file path (relative to repo or absolute) or http/https URL to a 3D model (.glb/.gltf/.fbx/.obj/.stl/.blend).
        asset_name: Optional short label for naming the stored asset directory.
        license_info: License string or URL (defaults to "unverified").
        render_preview: Whether to render asset_preview.png for visual self-check (default True).
        tool_context: ADK ToolContext injected automatically for artifact storage.
    """
    if not isinstance(source, str) or not source.strip():
        return {"status": "error", "error_summary": "source must be a non-empty file path or URL."}
    raw_source = source.strip()

    try:
        blender_bin = blender_tools.resolve_blender_bin()
    except FileNotFoundError as exc:
        return {"status": "error", "error_summary": str(exc)}

    parsed = urlparse(raw_source)
    is_url = "://" in raw_source
    if is_url and parsed.scheme not in ("http", "https"):
        return {
            "status": "error",
            "error_summary": f"Unsupported URL scheme {parsed.scheme!r}; only http/https or local paths are allowed.",
        }

    label_seed = asset_name or (Path(parsed.path).stem if is_url else Path(raw_source).stem)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    asset_id = f"{stamp}_{_slugify(label_seed)}"

    library_root = _resolve_assets_library()
    library_root.mkdir(parents=True, exist_ok=True)
    asset_dir = library_root / asset_id
    asset_dir.mkdir(parents=True, exist_ok=False)

    try:
        if is_url:
            stored_path = await asyncio.to_thread(_download_asset, raw_source, asset_dir)
        else:
            candidate = Path(raw_source)
            if not candidate.is_absolute():
                repo_candidate = Path(__file__).resolve().parent.parent / candidate
                if repo_candidate.exists():
                    candidate = repo_candidate
            stored_path = _stage_local_asset(candidate, asset_dir)
    except Exception as exc:
        shutil.rmtree(asset_dir, ignore_errors=True)
        return {"status": "error", "error_summary": str(exc)}

    ext = stored_path.suffix.lower()
    manifest = {
        "asset_id": asset_id,
        "source": raw_source,
        "stored_path": str(stored_path),
        "file_format": ext.lstrip("."),
        "license": license_info or "unverified",
        "created_at": _utc_now_iso(),
    }
    (asset_dir / "asset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(INSPECTOR_PATH),
        "--",
        "--asset",
        str(stored_path),
        "--out",
        str(asset_dir),
    ]
    if not render_preview:
        cmd.append("--skip-render")

    env = blender_tools.build_sandboxed_env(asset_dir, mode="preview")
    lock = blender_tools._get_render_lock()
    async with lock:
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                cmd,
                capture_output=True,
                text=True,
                timeout=INSPECT_TIMEOUT_SEC,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "asset_id": asset_id,
                "error_summary": f"Blender asset inspection timed out after {INSPECT_TIMEOUT_SEC}s.",
            }

    log_path = asset_dir / "inspector.log"
    log_path.write_text(
        f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
        encoding="utf-8",
    )

    if proc.returncode != 0:
        return {
            "status": "error",
            "asset_id": asset_id,
            "exit_code": proc.returncode,
            "error_summary": blender_tools.extract_error_summary(proc.stdout, proc.stderr),
            "log_path": str(log_path),
        }

    inspection_path = asset_dir / "inspection.json"
    if not inspection_path.is_file():
        return {
            "status": "error",
            "asset_id": asset_id,
            "error_summary": "asset_inspector did not produce inspection.json.",
            "log_path": str(log_path),
        }

    raw_report = json.loads(inspection_path.read_text(encoding="utf-8"))
    report = AssetInspectionReport(
        asset_id=asset_id,
        source=raw_source,
        stored_path=str(stored_path),
        file_format=raw_report.get("file_format", ext.lstrip(".")),
        license=manifest["license"],
        import_ok=bool(raw_report.get("import_ok")),
        blender_version=raw_report.get("blender_version", ""),
        object_count=int(raw_report.get("object_count", 0)),
        mesh_object_count=int(raw_report.get("mesh_object_count", 0)),
        animatable_part_count=int(raw_report.get("animatable_part_count", 0)),
        material_count=int(raw_report.get("material_count", 0)),
        pbr_material_count=int(raw_report.get("pbr_material_count", 0)),
        is_single_mesh=bool(raw_report.get("is_single_mesh", False)),
        animation_readiness=raw_report.get("animation_readiness", "empty_or_invalid"),
        scale_warning=raw_report.get("scale_warning"),
        recommended_strategy=raw_report.get("recommended_strategy", ""),
        world_bbox_min=raw_report.get("world_bbox_min", []),
        world_bbox_max=raw_report.get("world_bbox_max", []),
        world_dimensions=raw_report.get("world_dimensions", []),
        objects_sample=raw_report.get("objects_sample", []),
        preview_image=raw_report.get("preview_image"),
    )
    inspection_path.write_text(
        json.dumps(report.model_dump(), indent=2) + "\n", encoding="utf-8"
    )

    preview_artifact: str | None = None
    preview_file = Path(report.preview_image) if report.preview_image else None
    if preview_file and preview_file.is_file() and tool_context is not None:
        preview_artifact = f"{asset_id}_asset_preview.png"
        await tool_context.save_artifact(
            filename=preview_artifact,
            artifact=types.Part.from_bytes(
                data=preview_file.read_bytes(),
                mime_type="image/png",
            ),
        )
        pending = list(tool_context.state.get("pending_preview_artifacts") or [])
        pending.append(preview_artifact)
        tool_context.state["pending_preview_artifacts"] = pending

    return {
        "status": "success",
        "asset_id": asset_id,
        "stored_path": str(stored_path),
        "license": report.license,
        "import_snippet": _build_import_snippet(stored_path, ext),
        "preview_artifact": preview_artifact,
        "inspection": report.model_dump(),
        "log_path": str(log_path),
    }


def list_3d_assets(limit: int = 20) -> dict[str, Any]:
    """List registered 3D assets and discover unregistered models in assets/.

    Args:
        limit: Maximum number of registered assets to return (default 20).
    """
    library_root = _resolve_assets_library()
    registered: list[dict[str, Any]] = []
    if library_root.is_dir():
        for asset_dir in sorted(library_root.iterdir(), key=lambda p: p.name, reverse=True):
            if not asset_dir.is_dir():
                continue
            manifest_path = asset_dir / "asset_manifest.json"
            inspection_path = asset_dir / "inspection.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            inspection = (
                json.loads(inspection_path.read_text(encoding="utf-8"))
                if inspection_path.is_file()
                else {}
            )
            registered.append(
                {
                    "asset_id": manifest.get("asset_id", asset_dir.name),
                    "stored_path": manifest.get("stored_path"),
                    "file_format": manifest.get("file_format"),
                    "license": manifest.get("license", "unverified"),
                    "animation_readiness": inspection.get("animation_readiness"),
                    "mesh_object_count": inspection.get("mesh_object_count"),
                    "animatable_part_count": inspection.get("animatable_part_count"),
                    "world_dimensions": inspection.get("world_dimensions"),
                }
            )
            if len(registered) >= max(1, limit):
                break

    assets_root = library_root.parent
    unregistered_files: list[str] = []
    if assets_root.is_dir():
        for item in sorted(assets_root.iterdir()):
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
                unregistered_files.append(str(item))

    return {
        "status": "success",
        "registered_count": len(registered),
        "registered_assets": registered,
        "unregistered_files": unregistered_files,
    }


def read_3d_asset_report(asset_id: str) -> dict[str, Any]:
    """Read the manifest, inspection report, and import snippet for a registered 3D asset.

    Args:
        asset_id: Identifier of a previously registered 3D asset.
    """
    try:
        clean_id = job_store.validate_identifier(asset_id, "asset_id")
    except ValueError as exc:
        return {"status": "error", "error_summary": str(exc)}

    asset_dir = _resolve_assets_library() / clean_id
    manifest_path = asset_dir / "asset_manifest.json"
    inspection_path = asset_dir / "inspection.json"
    if not manifest_path.is_file():
        return {"status": "error", "error_summary": f"Asset '{clean_id}' not found."}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inspection = (
        json.loads(inspection_path.read_text(encoding="utf-8"))
        if inspection_path.is_file()
        else None
    )
    stored_path = Path(manifest["stored_path"])
    return {
        "status": "success",
        "asset_id": clean_id,
        "manifest": manifest,
        "import_snippet": _build_import_snippet(stored_path, stored_path.suffix),
        "inspection": inspection,
    }
