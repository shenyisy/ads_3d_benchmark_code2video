"""Blender 5.3 internal dual-mode runner (preview / final) and Downstream Readiness telemetry collector.

Executed inside Blender via:
  blender -b --factory-startup --python-exit-code 1 --python blender_runner.py -- \
      --script /path/to/scene.py --mode preview [--telemetry-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

MAX_RES_X = 1920
MAX_RES_Y = 1920
MAX_PIXEL_AREA = 1920 * 1080
MAX_FRAMES = 360
PREVIEW_RES_X = 1280
PREVIEW_RES_Y = 720
PREVIEW_SAMPLES = 32
DEFAULT_FINAL_MAX_SAMPLES = 48
DEFAULT_VIDEO_CRF = "PERC_LOSSLESS"
NON_BLANK_THRESHOLD = 0.005
MIN_SCALE_M = 0.02
MAX_SCALE_M = 15.0
MIN_PBR_RATIO = 0.8
MIN_CAMERA_VIEW_RATIO = 0.7

_BACKDROP_TOKENS = ("backdrop", "floor", "ground", "studio", "cyclorama", "plane", "stage")
_DEFAULT_PRIMITIVE_RE = re.compile(
    r"^(Cube|Sphere|Cylinder|Cone|Torus|Icosphere|Monkey|Plane|Circle)(\.\d{3})?$"
)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Code2Video Blender 5.3 Runner")
    parser.add_argument("--script", required=True, help="Path to generated scene.py")
    parser.add_argument("--mode", choices=("preview", "final"), default="preview")
    parser.add_argument(
        "--telemetry-only",
        action="store_true",
        help="Build scene, save .blend, and collect telemetry without GPU rendering.",
    )
    return parser.parse_args(argv)


def _load_and_build_scene(script_path: Path) -> None:
    """Load generated scene.py as a module and invoke build_scene() if defined."""
    script_dir = str(script_path.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    spec = importlib.util.spec_from_file_location("code2video_scene", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load scene module from {script_path}")

    module = importlib.util.module_from_spec(spec)
    original_render = bpy.ops.render.render
    has_build_scene = False

    class _SkipRenderGuard:
        def __call__(self, *args, **kwargs):
            print("[blender_runner] Deferred top-level bpy.ops.render.render() to runner.")
            return {"FINISHED"}

    bpy.ops.render.render = _SkipRenderGuard()
    try:
        spec.loader.exec_module(module)
        build_fn = getattr(module, "build_scene", None)
        if callable(build_fn):
            has_build_scene = True
            build_fn()
    finally:
        bpy.ops.render.render = original_render

    print(f"[blender_runner] Loaded {script_path.name} (build_scene={has_build_scene}).")


def _clamp_scene_settings(scene: bpy.types.Scene) -> None:
    """Enforce safe render bounds and Blender 5.3 Eevee defaults."""
    valid_engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
    if scene.render.engine not in valid_engines:
        scene.render.engine = "BLENDER_EEVEE"

    rx = max(64, min(int(scene.render.resolution_x), MAX_RES_X))
    ry = max(64, min(int(scene.render.resolution_y), MAX_RES_Y))
    if rx * ry > MAX_PIXEL_AREA:
        scale = math.sqrt(MAX_PIXEL_AREA / float(rx * ry))
        rx = max(64, int(rx * scale) // 2 * 2)
        ry = max(64, int(ry * scale) // 2 * 2)
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.resolution_percentage = 100

    if scene.frame_end < scene.frame_start:
        scene.frame_end = scene.frame_start
    if (scene.frame_end - scene.frame_start + 1) > MAX_FRAMES:
        scene.frame_end = scene.frame_start + MAX_FRAMES - 1

    if scene.render.fps <= 0:
        scene.render.fps = 24


def _foreground_meshes(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    fg = [
        obj
        for obj in scene.objects
        if obj.type == "MESH"
        and not obj.hide_render
        and not any(tok in obj.name.lower() for tok in _BACKDROP_TOKENS)
    ]
    if not fg:
        fg = [obj for obj in scene.objects if obj.type == "MESH" and not obj.hide_render]
    return fg


def _compute_world_bounds(
    mesh_objects: list[bpy.types.Object],
) -> tuple[list[float], list[float], list[float], float]:
    if not mesh_objects:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for obj in mesh_objects:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            xs.append(wc.x)
            ys.append(wc.y)
            zs.append(wc.z)

    bmin = [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)]
    bmax = [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]
    dims = [
        round(bmax[0] - bmin[0], 4),
        round(bmax[1] - bmin[1], 4),
        round(bmax[2] - bmin[2], 4),
    ]
    return bmin, bmax, dims, round(max(dims), 4)


def _compute_camera_view_ratio_current(
    scene: bpy.types.Scene, fg_meshes: list[bpy.types.Object]
) -> float:
    cam = scene.camera
    if cam is None or not fg_meshes:
        return 0.0

    visible = 0
    for obj in fg_meshes:
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        center = sum(corners, Vector((0.0, 0.0, 0.0))) / len(corners)
        ndc = world_to_camera_view(scene, cam, center)
        if 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0 and ndc.z > 0.0:
            visible += 1
    return round(visible / len(fg_meshes), 3)


def _collect_material_stats(fg_meshes: list[bpy.types.Object]) -> dict:
    unique_mats: dict[str, bpy.types.Material] = {}
    for obj in fg_meshes:
        for slot in obj.material_slots:
            if slot.material is not None:
                unique_mats[slot.material.name] = slot.material

    pbr_count = 0
    for mat in unique_mats.values():
        nt = getattr(mat, "node_tree", None)
        if nt is not None and any(node.type == "BSDF_PRINCIPLED" for node in nt.nodes):
            pbr_count += 1

    total = len(unique_mats)
    ratio = round(pbr_count / total, 3) if total > 0 else 0.0
    return {
        "material_count": total,
        "pbr_material_count": pbr_count,
        "pbr_material_ratio": ratio,
    }


def _collect_motion_and_framing(
    scene: bpy.types.Scene,
    fg_meshes: list[bpy.types.Object],
    sample_frames: list[int],
) -> dict:
    frames = sample_frames or [scene.frame_start]
    cam = scene.camera
    cam_positions: list[Vector] = []
    cam_forwards: list[Vector] = []
    obj_corners_by_name: dict[str, list[list[Vector]]] = {o.name: [] for o in fg_meshes}
    view_ratios: list[float] = []

    original_frame = scene.frame_current
    try:
        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            view_ratios.append(_compute_camera_view_ratio_current(scene, fg_meshes))

            if cam is not None:
                cam_positions.append(cam.matrix_world.translation.copy())
                fwd = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
                if fwd.length > 1e-6:
                    fwd.normalize()
                cam_forwards.append(fwd)

            for obj in fg_meshes:
                obj_corners_by_name[obj.name].append(
                    [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                )
    finally:
        scene.frame_set(original_frame)
        bpy.context.view_layer.update()

    cam_disp = 0.0
    if len(cam_positions) >= 2:
        p0 = cam_positions[0]
        cam_disp = max((p - p0).length for p in cam_positions[1:])

    cam_rot_deg = 0.0
    if len(cam_forwards) >= 2:
        f0 = cam_forwards[0]
        for f in cam_forwards[1:]:
            if f0.length > 1e-6 and f.length > 1e-6:
                dot = max(-1.0, min(1.0, float(f0.dot(f))))
                cam_rot_deg = max(cam_rot_deg, math.degrees(math.acos(dot)))

    max_obj_disp = 0.0
    for snapshots in obj_corners_by_name.values():
        if len(snapshots) < 2:
            continue
        base = snapshots[0]
        for snap in snapshots[1:]:
            for c0, c1 in zip(base, snap):
                dist = (c1 - c0).length
                if dist > max_obj_disp:
                    max_obj_disp = dist

    motion_detected = bool(
        cam_disp > 1e-3 or cam_rot_deg > 1.0 or max_obj_disp > 1e-3
    )
    return {
        "objects_in_camera_view_ratio": view_ratios[0] if view_ratios else 0.0,
        "min_camera_view_ratio": min(view_ratios) if view_ratios else 0.0,
        "camera_displacement_m": round(cam_disp, 4),
        "camera_rotation_delta_deg": round(cam_rot_deg, 2),
        "max_object_displacement_m": round(max_obj_disp, 4),
        "motion_detected": motion_detected,
    }


def _select_preview_frames(frame_start: int, frame_end: int, count: int = 4) -> list[int]:
    if frame_end <= frame_start:
        return [frame_start]
    span = frame_end - frame_start
    if span < count - 1:
        return list(range(frame_start, frame_end + 1))
    frames = [round(frame_start + i * span / (count - 1)) for i in range(count)]
    return list(dict.fromkeys(frames))


def _select_plan_preview_frames(
    output_dir: Path,
    frame_start: int,
    frame_end: int,
    max_frames: int = 6,
) -> tuple[list[int], str]:
    """Select preview keyframes from parent job plan.json when available."""
    plan_path = output_dir.parent.parent / "plan.json"
    if plan_path.is_file():
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
            scenes = plan_data.get("scenes") or []
            if scenes:
                candidates: list[int] = [int(scenes[0].get("start_frame", frame_start))]
                for shot in scenes:
                    if "end_frame" in shot:
                        candidates.append(int(shot["end_frame"]))
                if len(set(candidates)) < 4:
                    for shot in scenes:
                        sf = int(shot.get("start_frame", frame_start))
                        ef = int(shot.get("end_frame", frame_end))
                        candidates.append((sf + ef) // 2)
                clamped = sorted({max(frame_start, min(f, frame_end)) for f in candidates})
                if len(clamped) >= 2:
                    if len(clamped) > max_frames:
                        indices = [
                            round(i * (len(clamped) - 1) / (max_frames - 1))
                            for i in range(max_frames)
                        ]
                        clamped = [clamped[idx] for idx in dict.fromkeys(indices)]
                    return clamped, "plan.json"
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[blender_runner] Ignoring invalid plan.json ({exc}); using uniform frames.")

    return _select_preview_frames(frame_start, frame_end, count=4), "uniform"


def _collect_telemetry(
    scene: bpy.types.Scene, mode: str, sample_frames: list[int]
) -> dict:
    objects = list(scene.objects)
    mesh_objects = [o for o in objects if o.type == "MESH"]
    fg_meshes = _foreground_meshes(scene)

    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()

    bmin, bmax, dims, max_dim = _compute_world_bounds(fg_meshes)
    total_verts = sum(len(o.data.vertices) for o in fg_meshes if o.data is not None)
    default_named = [
        o.name for o in fg_meshes if _DEFAULT_PRIMITIVE_RE.fullmatch(o.name)
    ]

    animated_objects = [
        o for o in objects if o.animation_data is not None and o.animation_data.action is not None
    ]
    lights = [o for o in objects if o.type == "LIGHT"]

    mat_stats = _collect_material_stats(fg_meshes)
    motion_stats = _collect_motion_and_framing(scene, fg_meshes, sample_frames)

    scale_sanity = bool(MIN_SCALE_M <= max_dim <= MAX_SCALE_M)
    material_pbr_sanity = bool(
        mat_stats["material_count"] >= 1 and mat_stats["pbr_material_ratio"] >= MIN_PBR_RATIO
    )
    scene_hygiene = bool(
        len(default_named) == 0 and scene.camera is not None and len(fg_meshes) >= 1
    )

    return {
        "blender_version": bpy.app.version_string,
        "render_engine": scene.render.engine,
        "mode": mode,
        "frame_range": [int(scene.frame_start), int(scene.frame_end)],
        "fps": int(scene.render.fps),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "object_count": len(objects),
        "mesh_object_count": len(mesh_objects),
        "foreground_part_count": len(fg_meshes),
        "total_vertex_count": int(total_verts),
        "default_named_objects": default_named,
        "animated_object_count": len(animated_objects),
        "has_active_camera": scene.camera is not None,
        "light_count": len(lights),
        "world_bbox_min_m": bmin,
        "world_bbox_max_m": bmax,
        "world_dimensions_m": dims,
        "max_dimension_m": max_dim,
        "scale_sanity": scale_sanity,
        "scene_hygiene": scene_hygiene,
        "material_pbr_sanity": material_pbr_sanity,
        **mat_stats,
        **motion_stats,
    }


def _compute_downstream_readiness(telemetry: dict, frame_stats: list[dict] | None) -> dict:
    """Compute objective Cycles GPU and Generative I2V readiness gates from telemetry."""
    scale_ok = bool(telemetry.get("scale_sanity"))
    pbr_ok = bool(telemetry.get("material_pbr_sanity"))
    hygiene_ok = bool(telemetry.get("scene_hygiene"))
    motion_ok = bool(telemetry.get("motion_detected"))
    framing_ok = float(telemetry.get("min_camera_view_ratio", 0.0)) >= MIN_CAMERA_VIEW_RATIO

    cycles_ready = scale_ok and pbr_ok and hygiene_ok

    exposure_ok: bool | None = None
    i2v_ready: bool | None = None
    if frame_stats is not None and len(frame_stats) > 0:
        non_blank_all = bool(telemetry.get("preview_frames_non_blank"))
        exposure_ok = all(bool(item.get("exposure_ok")) for item in frame_stats)
        i2v_ready = exposure_ok and framing_ok and motion_ok and non_blank_all

    checks: dict[str, bool | None] = {
        "scale_sanity": scale_ok,
        "material_pbr_sanity": pbr_ok,
        "scene_hygiene": hygiene_ok,
        "framing_sanity": framing_ok,
        "motion_sanity": motion_ok,
        "exposure_sanity": exposure_ok,
    }
    evaluated = [v for v in checks.values() if v is not None]
    readiness_score = round(sum(1 for v in evaluated if v) / len(evaluated), 3) if evaluated else 0.0
    overall_ready = cycles_ready if i2v_ready is None else (cycles_ready and i2v_ready)

    failures: list[str] = []
    warnings: list[str] = []
    if not scale_ok:
        failures.append(
            f"Physical bounding box max_dimension_m={telemetry.get('max_dimension_m')} is outside [{MIN_SCALE_M}, {MAX_SCALE_M}] meters."
        )
    if not pbr_ok:
        failures.append(
            f"PBR material ratio is {telemetry.get('pbr_material_ratio')} (materials={telemetry.get('material_count')}); need Principled BSDF >= {MIN_PBR_RATIO}."
        )
    if not hygiene_ok:
        failures.append(
            f"Scene hygiene failed (default_named_objects={telemetry.get('default_named_objects')}, has_active_camera={telemetry.get('has_active_camera')})."
        )
    if not framing_ok:
        warnings.append(
            f"min_camera_view_ratio={telemetry.get('min_camera_view_ratio')} < {MIN_CAMERA_VIEW_RATIO} across sampled keyframes."
        )
    if not motion_ok:
        failures.append("No measurable camera or foreground object motion detected across sampled frames.")
    if exposure_ok is False:
        failures.append(
            "One or more preview frames failed exposure/clipping/crushed-black thresholds."
        )

    return {
        "cycles_ready": cycles_ready,
        "i2v_ready": i2v_ready,
        "overall_ready": overall_ready,
        "readiness_score": readiness_score,
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
    }


def _measure_png_stats(png_path: Path) -> dict:
    img = bpy.data.images.load(str(png_path))
    try:
        pixels = np.array(img.pixels[:], dtype=np.float32)
        if pixels.size == 0:
            return {
                "mean": 0.0,
                "std": 0.0,
                "highlight_clip_ratio": 0.0,
                "crushed_black_ratio": 1.0,
                "non_blank": False,
                "exposure_ok": False,
            }
        rgb = pixels.reshape(-1, 4)[:, :3]
        mean = float(rgb.mean())
        std = float(rgb.std())
        luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
        highlight_clip_ratio = float((luma > 0.98).mean())
        crushed_black_ratio = float((luma < 0.02).mean())
        non_blank = bool(mean > NON_BLANK_THRESHOLD and std > NON_BLANK_THRESHOLD)
        exposure_ok = bool(
            non_blank
            and (0.03 <= mean <= 0.90)
            and (std >= 0.03)
            and (highlight_clip_ratio <= 0.15)
            and (crushed_black_ratio <= 0.75)
        )
        return {
            "mean": round(mean, 5),
            "std": round(std, 5),
            "highlight_clip_ratio": round(highlight_clip_ratio, 5),
            "crushed_black_ratio": round(crushed_black_ratio, 5),
            "non_blank": non_blank,
            "exposure_ok": exposure_ok,
        }
    finally:
        bpy.data.images.remove(img)


def _get_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(val, max_val))


def _configure_eevee_quality(scene: bpy.types.Scene, *, is_final: bool) -> None:
    """Enable Eevee 5.3 raytracing, denoised screen tracing, and crisp shadows."""
    scene.render.engine = "BLENDER_EEVEE"
    eevee = scene.eevee
    if hasattr(eevee, "use_raytracing"):
        eevee.use_raytracing = True
    if hasattr(eevee, "ray_tracing_options"):
        rto = eevee.ray_tracing_options
        if hasattr(rto, "resolution_scale"):
            rto.resolution_scale = "1"
        if hasattr(rto, "use_denoise"):
            rto.use_denoise = True
        if hasattr(rto, "denoise_spatial"):
            rto.denoise_spatial = True
        if hasattr(rto, "denoise_temporal"):
            rto.denoise_temporal = True
        if hasattr(rto, "denoise_bilateral"):
            rto.denoise_bilateral = True
        if hasattr(rto, "screen_trace_quality"):
            rto.screen_trace_quality = max(float(rto.screen_trace_quality), 0.5)
    if hasattr(eevee, "shadow_ray_count"):
        eevee.shadow_ray_count = max(int(eevee.shadow_ray_count), 3 if is_final else 2)
    if hasattr(eevee, "shadow_step_count"):
        eevee.shadow_step_count = max(int(eevee.shadow_step_count), 8)
    if hasattr(eevee, "shadow_resolution_scale"):
        eevee.shadow_resolution_scale = 1.0

    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        has_transmission = False
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                tw_input = node.inputs.get("Transmission Weight")
                if tw_input is not None and float(tw_input.default_value) > 0.1:
                    has_transmission = True
                    break
        if has_transmission and hasattr(mat, "use_raytrace_refraction"):
            mat.use_raytrace_refraction = True


def _configure_cycles_quality(scene: bpy.types.Scene, *, is_final: bool) -> int:
    """Configure Cycles with OpenImageDenoise when requested via CODE2VIDEO_RENDER_ENGINE=CYCLES."""
    scene.render.engine = "CYCLES"
    cycles = scene.cycles
    if hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True
    if hasattr(cycles, "denoiser"):
        denoiser_items = {
            e.identifier for e in cycles.bl_rna.properties["denoiser"].enum_items
        }
        if "OPENIMAGEDENOISE" in denoiser_items:
            cycles.denoiser = "OPENIMAGEDENOISE"

    device_set = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.refresh_devices()
        gpu_devices = [d for d in prefs.devices if d.type != "CPU"]
        if gpu_devices:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            cycles.device = "GPU"
            device_set = True
    except Exception:
        device_set = False
    if not device_set:
        cycles.device = "CPU"

    max_samples = _get_final_max_samples()
    samples = min(64, max_samples) if is_final else 32
    cycles.samples = samples
    return samples


def _render_preview(
    scene: bpy.types.Scene, output_dir: Path, frames: list[int]
) -> tuple[bool, list[dict]]:
    preview_dir = output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    preview_w = _get_int_env("CODE2VIDEO_PREVIEW_WIDTH", PREVIEW_RES_X, 320, MAX_RES_X)
    preview_h = _get_int_env("CODE2VIDEO_PREVIEW_HEIGHT", PREVIEW_RES_Y, 180, MAX_RES_Y)
    preview_samples = _get_int_env("CODE2VIDEO_PREVIEW_SAMPLES", PREVIEW_SAMPLES, 8, 64)
    engine_pref = os.environ.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE").strip().upper()

    if engine_pref == "CYCLES":
        _configure_cycles_quality(scene, is_final=False)
    else:
        _configure_eevee_quality(scene, is_final=False)
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = preview_samples

    scene.render.resolution_x = preview_w
    scene.render.resolution_y = preview_h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"

    stats: list[dict] = []
    all_non_blank = True

    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        out_path = preview_dir / f"frame_{frame:04d}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        frame_stat = _measure_png_stats(out_path)
        frame_stat["frame"] = frame
        frame_stat["path"] = str(out_path)
        stats.append(frame_stat)
        if not frame_stat["non_blank"]:
            all_non_blank = False

    return all_non_blank, stats


def _get_final_max_samples() -> int:
    return _get_int_env("CODE2VIDEO_FINAL_MAX_SAMPLES", DEFAULT_FINAL_MAX_SAMPLES, 16, 128)


def _render_final(scene: bpy.types.Scene, output_dir: Path) -> tuple[Path, int | None, str]:
    engine_pref = os.environ.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE").strip().upper()
    final_samples: int | None = None
    if engine_pref == "CYCLES":
        final_samples = _configure_cycles_quality(scene, is_final=True)
    else:
        _configure_eevee_quality(scene, is_final=True)
        if hasattr(scene.eevee, "taa_render_samples"):
            max_samples = _get_final_max_samples()
            final_samples = max(32, min(max(int(scene.eevee.taa_render_samples), 32), max_samples))
            scene.eevee.taa_render_samples = final_samples

    scene.render.image_settings.media_type = "VIDEO"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"

    crf_items = {
        e.identifier
        for e in scene.render.ffmpeg.bl_rna.properties["constant_rate_factor"].enum_items
    }
    requested_crf = os.environ.get("CODE2VIDEO_VIDEO_CRF", DEFAULT_VIDEO_CRF).strip().upper()
    crf = requested_crf if requested_crf in crf_items else DEFAULT_VIDEO_CRF
    scene.render.ffmpeg.constant_rate_factor = crf
    if hasattr(scene.render.ffmpeg, "ffmpeg_preset"):
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    if hasattr(scene.render.ffmpeg, "gopsize"):
        scene.render.ffmpeg.gopsize = 12

    mp4_path = output_dir / "final.mp4"
    scene.render.filepath = str(mp4_path)
    bpy.ops.render.render(animation=True)
    return mp4_path, final_samples, crf


def main() -> int:
    start = time.monotonic()
    args = _parse_args()
    script_path = Path(args.script).resolve()
    output_dir = Path(os.environ.get("CODE2VIDEO_OUTPUT_DIR", str(script_path.parent))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    _load_and_build_scene(script_path)
    scene = bpy.context.scene
    _clamp_scene_settings(scene)

    frames, source = _select_plan_preview_frames(
        output_dir, scene.frame_start, scene.frame_end
    )
    telemetry = _collect_telemetry(scene, mode=args.mode, sample_frames=frames)

    blend_path = output_dir / "final.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    frame_stats_for_readiness: list[dict] | None = None
    if args.telemetry_only:
        telemetry["preview_frames_non_blank"] = None
        telemetry["telemetry_only"] = True
        telemetry["preview_frame_source"] = source
        telemetry["preview_frames_planned"] = frames
    elif args.mode == "preview":
        non_blank, frame_stats = _render_preview(scene, output_dir, frames)
        telemetry["render_engine"] = scene.render.engine
        telemetry["eevee_raytracing"] = bool(getattr(scene.eevee, "use_raytracing", False))
        telemetry["preview_frames_non_blank"] = non_blank
        telemetry["preview_frame_stats"] = frame_stats
        telemetry["preview_frames_rendered"] = frames
        telemetry["preview_frame_source"] = source
        frame_stats_for_readiness = frame_stats
    else:
        mp4_path, final_samples, video_crf = _render_final(scene, output_dir)
        telemetry["render_engine"] = scene.render.engine
        telemetry["eevee_raytracing"] = bool(getattr(scene.eevee, "use_raytracing", False))
        telemetry["video_path"] = str(mp4_path)
        telemetry["final_samples"] = final_samples
        telemetry["video_crf"] = video_crf
        telemetry["preview_frames_non_blank"] = None

    telemetry["downstream_readiness"] = _compute_downstream_readiness(
        telemetry, frame_stats_for_readiness
    )
    spec_path = output_dir.parent.parent / "commercial_spec.json"
    if spec_path.is_file():
        try:
            spec_raw = json.loads(spec_path.read_text(encoding="utf-8"))
            deliv = spec_raw.get("deliverable") or {}
            gates = spec_raw.get("gates") or {}
            lighting = spec_raw.get("lighting") or {}
            exp_w = int(deliv.get("width", telemetry["resolution"][0]))
            exp_h = int(deliv.get("height", telemetry["resolution"][1]))
            exp_fps = int(deliv.get("fps", telemetry["fps"]))
            exp_frames = max(
                24,
                min(MAX_FRAMES, int(round(float(deliv.get("duration_seconds", 10.0)) * exp_fps))),
            )
            actual_frames = int(telemetry["frame_range"][1]) - int(telemetry["frame_range"][0]) + 1
            checks = {
                "resolution_exact": telemetry["resolution"] == [exp_w, exp_h],
                "fps_exact": int(telemetry["fps"]) == exp_fps,
                "frame_count_exact": actual_frames == exp_frames,
                "framing_safe_margin": float(telemetry.get("min_camera_view_ratio", 0.0))
                >= float(deliv.get("safe_margin_ratio", 0.7)),
                "pbr_material_gate": float(telemetry.get("pbr_material_ratio", 0.0))
                >= float(gates.get("min_pbr_ratio", 0.8)),
                "geometry_craft_gate": int(telemetry.get("total_vertex_count", 0))
                >= int(gates.get("min_vertex_count", 100)),
                "lighting_rig_gate": int(telemetry.get("light_count", 0))
                >= int(lighting.get("min_light_count", 1)),
            }
            telemetry["spec_gate"] = {
                "passed": all(checks.values()),
                "score": round(sum(1 for v in checks.values() if v) / len(checks), 3),
                "checks": checks,
            }
        except Exception as exc:
            print(f"[blender_runner] Skipped commercial_spec gate check: {exc}")
    telemetry["elapsed_seconds"] = round(time.monotonic() - start, 2)
    (output_dir / "telemetry.json").write_text(
        json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[blender_runner] Completed mode={args.mode} in {telemetry['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
