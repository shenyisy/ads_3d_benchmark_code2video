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
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MAX_RES_X = 1920
MAX_RES_Y = 1920
MAX_PIXEL_AREA = 1920 * 1080
MAX_FRAMES = 360
PREVIEW_RES_X = 1280
PREVIEW_RES_Y = 720
PREVIEW_SAMPLES = 32
DEFAULT_FINAL_MAX_SAMPLES = 48
DEFAULT_VIDEO_CRF = "PERC_LOSSLESS"
DEFAULT_LOCAL_RENDER_PROFILE = "balanced"
DEFAULT_LOCAL_FFMPEG = "/Users/hike/.local/bin/ffmpeg"
NON_BLANK_THRESHOLD = 0.005
MIN_SCALE_M = 0.02
MAX_SCALE_M = 15.0
MIN_PBR_RATIO = 0.85
MIN_CAMERA_VIEW_RATIO = 0.7

_BACKDROP_TOKENS = ("backdrop", "floor", "ground", "studio", "cyclorama", "plane", "stage")
_FLUID_TOKENS = ("liquid", "serum", "fluid", "water", "coffee", "juice", "oil", "beverage", "meniscus")
_DEFAULT_PRIMITIVE_RE = re.compile(
    r"^(Cube|Sphere|Cylinder|Cone|Torus|Icosphere|Monkey|Plane|Circle)(\.\d{3})?$"
)

_DEFAULT_METRICS_GATES = {
    "M01_camera_trajectory_error_pct_max": 2.0,
    "M01_camera_heading_error_deg_max": 1.5,
    "M03_pbr_material_ratio_min": 0.85,
    "M03_default_primitive_names_max": 0,
    "M06_event_timing_error_frames_max": 2,
    "M06_cut_timing_error_frames_max": 0,
    "M10_contact_tangential_slip_mm_max": 0.1,
    "M10_contact_vertical_gap_mm_max": 0.5,
    "M11_bvh_mesh_penetrations_max": 0,
    "M11_min_part_clearance_mm_min": 1.0,
}

_DEFAULT_PHASE1_TOLERANCES = {
    "M11_penetration_depth_tolerance_mm": 1.0,
    "M10_grounded_band_mm": 5.0,
    "M01_dense_sample_max_frames": 61,
}


def _load_metrics_config() -> tuple[str, dict, dict]:
    """Load core_metrics_gates and phase1 tolerances using pure stdlib JSON."""
    gates = dict(_DEFAULT_METRICS_GATES)
    tolerances = dict(_DEFAULT_PHASE1_TOLERANCES)
    schema_version = "llm-code2video-metrics-v1.0"

    env_path = (os.environ.get("CODE2VIDEO_METRICS_CONFIG") or "").strip()
    cfg_path = (
        Path(env_path).expanduser().resolve()
        if env_path
        else (Path(__file__).resolve().parent.parent / "benchmarks" / "code2video_optimization_metrics.json")
    )
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                schema_version = str(raw.get("schema_version") or schema_version)
                if isinstance(raw.get("core_metrics_gates"), dict):
                    gates.update(raw["core_metrics_gates"])
                if isinstance(raw.get("phase1_runtime_tolerances"), dict):
                    tolerances.update(raw["phase1_runtime_tolerances"])
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[blender_runner] Using default metrics gates ({exc}).")
    return schema_version, gates, tolerances


def _load_plan_json(output_dir: Path) -> dict | None:
    """Load parent job plan.json (or local sibling plan.json) if present."""
    for candidate in (output_dir.parent.parent / "plan.json", output_dir / "plan.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
    return None


def _iter_action_fcurves(action) -> list:
    """Yield FCurves from Blender 5.3 layered actions (with legacy fallback)."""
    if action is None:
        return []
    fcurves: list = []
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for cb in getattr(strip, "channelbags", ()):
                    fcurves.extend(getattr(cb, "fcurves", ()))
    legacy = getattr(action, "fcurves", None)
    if legacy is not None and not fcurves:
        fcurves.extend(legacy)
    return fcurves


def _is_fluid_mesh(name: str) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in _FLUID_TOKENS)


def _aabb_distance_sq(min_a: Vector, max_a: Vector, min_b: Vector, max_b: Vector) -> float:
    dx = max(0.0, min_a.x - max_b.x, min_b.x - max_a.x)
    dy = max(0.0, min_a.y - max_b.y, min_b.y - max_a.y)
    dz = max(0.0, min_a.z - max_b.z, min_b.z - max_a.z)
    return dx * dx + dy * dy + dz * dz


def _build_world_bmesh_and_bvh(
    obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph
) -> tuple[bmesh.types.BMesh, BVHTree | None, Vector, Vector]:
    """Build a world-space triangulated BMesh, BVHTree, and world AABB for obj."""
    bm = bmesh.new()
    obj_eval = obj.evaluated_get(depsgraph)
    bm.from_object(obj, depsgraph)
    bm.transform(obj_eval.matrix_world)
    if bm.faces:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    if bm.verts:
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        vmin = Vector((min(xs), min(ys), min(zs)))
        vmax = Vector((max(xs), max(ys), max(zs)))
    else:
        vmin = Vector((0.0, 0.0, 0.0))
        vmax = Vector((0.0, 0.0, 0.0))

    bvh = BVHTree.FromBMesh(bm) if bm.faces else None
    return bm, bvh, vmin, vmax


def _collect_bvh_collision_metrics(
    scene: bpy.types.Scene,
    fg_meshes: list[bpy.types.Object],
    sample_frames: list[int],
    gates: dict,
    tolerances: dict,
) -> dict:
    """M11: World-space BVH pairwise interpenetration & moving-part clearance check."""
    if len(fg_meshes) < 2:
        return {
            "evaluated": False,
            "pair_count": 0,
            "bvh_penetration_count": 0,
            "penetrating_pair_count": 0,
            "max_penetration_depth_mm": 0.0,
            "min_part_clearance_mm": None,
            "min_moving_clearance_mm": None,
            "penetration_events": [],
            "fluid_immersion_pairs": [],
            "collision_safety_sanity": None,
        }

    frames = sample_frames or [scene.frame_start]
    penetration_tol_m = float(tolerances.get("M11_penetration_depth_tolerance_mm", 1.0)) / 1000.0
    max_allowed_penetrations = int(gates.get("M11_bvh_mesh_penetrations_max", 0))

    # Identify moving foreground objects across sampled frames
    moving_names: set[str] = set()
    first_corners: dict[str, list[Vector]] = {}
    original_frame = scene.frame_current
    try:
        for idx_f, frame in enumerate(frames):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            for obj in fg_meshes:
                corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                if idx_f == 0:
                    first_corners[obj.name] = corners
                elif obj.name not in moving_names:
                    base = first_corners.get(obj.name, corners)
                    if any((c1 - c0).length > 1e-4 for c0, c1 in zip(base, corners)):
                        moving_names.add(obj.name)

        penetration_count = 0
        penetrating_pairs: set[tuple[str, str]] = set()
        fluid_pairs: set[tuple[str, str]] = set()
        penetration_events: list[dict] = []
        max_pen_depth_mm = 0.0
        min_part_clearance_mm: float | None = None
        min_moving_clearance_mm: float | None = None
        pair_count = len(fg_meshes) * (len(fg_meshes) - 1) // 2

        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()

            built: list[tuple[bpy.types.Object, bmesh.types.BMesh, BVHTree | None, Vector, Vector]] = []
            try:
                for obj in fg_meshes:
                    bm, bvh, vmin, vmax = _build_world_bmesh_and_bvh(obj, dg)
                    built.append((obj, bm, bvh, vmin, vmax))

                for i in range(len(built)):
                    obj_a, bm_a, bvh_a, min_a, max_a = built[i]
                    if bvh_a is None:
                        continue
                    for j in range(i + 1, len(built)):
                        obj_b, bm_b, bvh_b, min_b, max_b = built[j]
                        if bvh_b is None:
                            continue

                        dist_sq = _aabb_distance_sq(min_a, max_a, min_b, max_b)
                        is_fluid = _is_fluid_mesh(obj_a.name) or _is_fluid_mesh(obj_b.name)

                        if dist_sq <= 1e-8:
                            overlap_pairs = bvh_a.overlap(bvh_b)
                            if overlap_pairs:
                                pair_depth_m = 0.0
                                for fa_idx, fb_idx in overlap_pairs[:250]:
                                    fa = bm_a.faces[fa_idx]
                                    fb = bm_b.faces[fb_idx]
                                    pa0 = fa.verts[0].co
                                    na = fa.normal
                                    pb0 = fb.verts[0].co
                                    nb = fb.normal

                                    da = [(v.co - pb0).dot(nb) for v in fa.verts]
                                    da_max, da_min = max(da), min(da)
                                    depth_a = min(da_max, -da_min) if (da_max > 0.0 and da_min < 0.0) else 0.0

                                    db = [(v.co - pa0).dot(na) for v in fb.verts]
                                    db_max, db_min = max(db), min(db)
                                    depth_b = min(db_max, -db_min) if (db_max > 0.0 and db_min < 0.0) else 0.0

                                    d_pair = min(depth_a, depth_b)
                                    if d_pair > pair_depth_m:
                                        pair_depth_m = d_pair

                                if pair_depth_m > penetration_tol_m:
                                    depth_mm = round(pair_depth_m * 1000.0, 3)
                                    key = tuple(sorted((obj_a.name, obj_b.name)))
                                    if is_fluid:
                                        fluid_pairs.add(key)
                                    else:
                                        penetration_count += 1
                                        penetrating_pairs.add(key)
                                        if depth_mm > max_pen_depth_mm:
                                            max_pen_depth_mm = depth_mm
                                        if len(penetration_events) < 10:
                                            penetration_events.append(
                                                {
                                                    "frame": int(frame),
                                                    "part_a": obj_a.name,
                                                    "part_b": obj_b.name,
                                                    "depth_mm": depth_mm,
                                                }
                                            )
                                continue

                        # Clearance for non-overlapping rigid-rigid pairs within 0.15m AABB distance
                        if not is_fluid and dist_sq <= 0.15 * 0.15:
                            best_dist_m: float | None = None
                            verts_a = bm_a.verts
                            stride_a = max(1, len(verts_a) // 64)
                            for k in range(0, len(verts_a), stride_a):
                                _, _, _, d = bvh_b.find_nearest(verts_a[k].co)
                                if d is not None and (best_dist_m is None or d < best_dist_m):
                                    best_dist_m = d
                            verts_b = bm_b.verts
                            stride_b = max(1, len(verts_b) // 64)
                            for k in range(0, len(verts_b), stride_b):
                                _, _, _, d = bvh_a.find_nearest(verts_b[k].co)
                                if d is not None and (best_dist_m is None or d < best_dist_m):
                                    best_dist_m = d

                            if best_dist_m is not None:
                                dist_mm = round(best_dist_m * 1000.0, 3)
                                if dist_mm >= 0.05:
                                    if min_part_clearance_mm is None or dist_mm < min_part_clearance_mm:
                                        min_part_clearance_mm = dist_mm
                                    if obj_a.name in moving_names or obj_b.name in moving_names:
                                        if min_moving_clearance_mm is None or dist_mm < min_moving_clearance_mm:
                                            min_moving_clearance_mm = dist_mm
            finally:
                for _, bm, _, _, _ in built:
                    bm.free()
    finally:
        scene.frame_set(original_frame)
        bpy.context.view_layer.update()

    collision_ok = bool(penetration_count <= max_allowed_penetrations)
    return {
        "evaluated": True,
        "pair_count": pair_count,
        "bvh_penetration_count": penetration_count,
        "penetrating_pair_count": len(penetrating_pairs),
        "max_penetration_depth_mm": round(max_pen_depth_mm, 3),
        "min_part_clearance_mm": min_part_clearance_mm,
        "min_moving_clearance_mm": min_moving_clearance_mm,
        "penetration_events": penetration_events,
        "fluid_immersion_pairs": [list(p) for p in sorted(fluid_pairs)],
        "collision_safety_sanity": collision_ok,
    }


def _collect_contact_metrics(
    scene: bpy.types.Scene,
    fg_meshes: list[bpy.types.Object],
    sample_frames: list[int],
    gates: dict,
    tolerances: dict,
) -> dict:
    """M10: Support-surface vertical contact gap & tangential sliding precision."""
    fg_set = set(fg_meshes)
    support_meshes = [
        o for o in scene.objects if o.type == "MESH" and not o.hide_render and o not in fg_set
    ]
    if not support_meshes or not fg_meshes:
        return {
            "support_surface_found": False,
            "contact_vertical_gap_mm": None,
            "signed_vertical_gap_mm": None,
            "contact_tangential_slip_mm": None,
            "grounded_parts": [],
            "support_surface_name": None,
            "contact_placement_sanity": None,
        }

    frames = sample_frames or [scene.frame_start]
    grounded_band_m = float(tolerances.get("M10_grounded_band_mm", 5.0)) / 1000.0
    max_gap_mm = float(gates.get("M10_contact_vertical_gap_mm_max", 0.5))
    max_slip_mm = float(gates.get("M10_contact_tangential_slip_mm_max", 0.1))

    original_frame = scene.frame_current
    support_built: list[tuple[bpy.types.Object, bmesh.types.BMesh, BVHTree | None]] = []
    try:
        scene.frame_set(scene.frame_start)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()

        for s_obj in support_meshes:
            bm, bvh, _, _ = _build_world_bmesh_and_bvh(s_obj, dg)
            support_built.append((s_obj, bm, bvh))

        obj_z_bounds: list[tuple[bpy.types.Object, float, float, float, float, float]] = []
        for obj in fg_meshes:
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            xs = [c.x for c in corners]
            ys = [c.y for c in corners]
            zs = [c.z for c in corners]
            obj_z_bounds.append((obj, min(xs), max(xs), min(ys), max(ys), min(zs)))

        fg_z_min = min(item[5] for item in obj_z_bounds)
        grounded_candidates = [
            item for item in obj_z_bounds if (item[5] - fg_z_min) <= grounded_band_m
        ]

        grounded_support_map: dict[str, tuple[bpy.types.Object, float, str, float]] = {}
        for obj, xmin, xmax, ymin, ymax, zmin in grounded_candidates:
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
            dx = max(0.0, xmax - xmin)
            dy = max(0.0, ymax - ymin)
            sample_xy = [
                (cx, cy),
                (xmin + 0.2 * dx, ymin + 0.2 * dy),
                (xmax - 0.2 * dx, ymin + 0.2 * dy),
                (xmin + 0.2 * dx, ymax - 0.2 * dy),
                (xmax - 0.2 * dx, ymax - 0.2 * dy),
            ]
            best_hit_z: float | None = None
            best_support_name: str | None = None
            ray_dir = Vector((0.0, 0.0, -1.0))
            for sx, sy in sample_xy:
                origin = Vector((sx, sy, zmin + 0.025))
                for s_obj, _, s_bvh in support_built:
                    if s_bvh is None:
                        continue
                    loc, _, _, _ = s_bvh.ray_cast(origin, ray_dir, 5.0)
                    if loc is not None:
                        if best_hit_z is None or loc.z > best_hit_z:
                            best_hit_z = float(loc.z)
                            best_support_name = s_obj.name

            if best_hit_z is not None and best_support_name is not None:
                signed_gap_mm = (zmin - best_hit_z) * 1000.0
                grounded_support_map[obj.name] = (obj, best_hit_z, best_support_name, signed_gap_mm)

        if not grounded_support_map:
            return {
                "support_surface_found": False,
                "contact_vertical_gap_mm": None,
                "signed_vertical_gap_mm": None,
                "contact_tangential_slip_mm": None,
                "grounded_parts": [],
                "support_surface_name": None,
                "contact_placement_sanity": None,
            }

        # Pick worst-case vertical gap among grounded resting parts
        worst_name = max(grounded_support_map, key=lambda k: abs(grounded_support_map[k][3]))
        _, _, support_surface_name, worst_signed_gap_mm = grounded_support_map[worst_name]
        contact_vertical_gap_mm = round(abs(worst_signed_gap_mm), 3)

        # Track tangential XY centroid slip across sampled frames while in contact
        prev_contact_xy: dict[str, tuple[float, float] | None] = {k: None for k in grounded_support_map}
        max_slip_mm_obs = 0.0
        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            for name, (obj, z_support, _, _) in grounded_support_map.items():
                corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                zmin_f = min(c.z for c in corners)
                cx_f = sum(c.x for c in corners) / len(corners)
                cy_f = sum(c.y for c in corners) / len(corners)
                in_contact = abs(zmin_f - z_support) <= 0.002
                if in_contact:
                    prev_xy = prev_contact_xy[name]
                    if prev_xy is not None:
                        slip_mm = math.hypot(cx_f - prev_xy[0], cy_f - prev_xy[1]) * 1000.0
                        if slip_mm > max_slip_mm_obs:
                            max_slip_mm_obs = slip_mm
                    prev_contact_xy[name] = (cx_f, cy_f)
                else:
                    prev_contact_xy[name] = None

        contact_tangential_slip_mm = round(max_slip_mm_obs, 3)
        contact_ok = bool(
            contact_vertical_gap_mm <= max_gap_mm and contact_tangential_slip_mm <= max_slip_mm
        )
        return {
            "support_surface_found": True,
            "contact_vertical_gap_mm": contact_vertical_gap_mm,
            "signed_vertical_gap_mm": round(worst_signed_gap_mm, 3),
            "contact_tangential_slip_mm": contact_tangential_slip_mm,
            "grounded_parts": sorted(grounded_support_map.keys()),
            "support_surface_name": support_surface_name,
            "contact_placement_sanity": contact_ok,
        }
    finally:
        for _, bm, _ in support_built:
            bm.free()
        scene.frame_set(original_frame)
        bpy.context.view_layer.update()


def _collect_camera_trajectory_metrics(
    scene: bpy.types.Scene,
    fg_meshes: list[bpy.types.Object],
    gates: dict,
    tolerances: dict,
    plan_data: dict | None,
    min_camera_view_ratio: float,
) -> dict:
    """M01: Camera trajectory smoothness/ATE and heading alignment error."""
    cam = scene.camera
    if cam is None:
        return {
            "camera_path_span_m": 0.0,
            "camera_trajectory_error_pct": None,
            "camera_heading_error_deg": None,
            "subject_aim_offset_deg": None,
            "camera_lens_mm": None,
            "has_track_constraint": False,
            "camera_trajectory_sanity": False,
        }

    max_traj_err_pct = float(gates.get("M01_camera_trajectory_error_pct_max", 2.0))
    max_heading_err_deg = float(gates.get("M01_camera_heading_error_deg_max", 1.5))
    dense_max = int(tolerances.get("M01_dense_sample_max_frames", 61))

    f_start = int(scene.frame_start)
    f_end = int(scene.frame_end)
    total = max(1, f_end - f_start + 1)
    n_samples = min(dense_max, max(2, total))
    if total == 1:
        dense_frames = [f_start]
    else:
        dense_frames = list(
            dict.fromkeys(
                round(f_start + i * (f_end - f_start) / (n_samples - 1))
                for i in range(n_samples)
            )
        )

    cut_frames = {
        int(m.frame) for m in getattr(scene, "timeline_markers", ()) if getattr(m, "camera", None) is not None
    }

    track_target: bpy.types.Object | None = None
    for con in getattr(cam, "constraints", ()):
        if con.type in ("TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK") and getattr(con, "target", None) is not None:
            track_target = con.target
            break

    positions: list[Vector] = []
    forwards: list[Vector] = []
    track_errors_deg: list[float] = []
    aim_offsets_deg: list[float] = []

    original_frame = scene.frame_current
    try:
        for frame in dense_frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            p_f = cam.matrix_world.translation.copy()
            fwd_f = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
            if fwd_f.length > 1e-6:
                fwd_f.normalize()
            positions.append(p_f)
            forwards.append(fwd_f)

            if track_target is not None:
                to_t = track_target.matrix_world.translation - p_f
                if to_t.length > 1e-6 and fwd_f.length > 1e-6:
                    to_t.normalize()
                    dot = max(-1.0, min(1.0, float(fwd_f.dot(to_t))))
                    track_errors_deg.append(math.degrees(math.acos(dot)))

            if fg_meshes:
                bmin, bmax, _, _ = _compute_world_bounds(fg_meshes)
                fg_center = Vector(
                    (0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
                )
                to_fg = fg_center - p_f
                if to_fg.length > 1e-6 and fwd_f.length > 1e-6:
                    to_fg.normalize()
                    dot_fg = max(-1.0, min(1.0, float(fwd_f.dot(to_fg))))
                    aim_offsets_deg.append(math.degrees(math.acos(dot_fg)))
    finally:
        scene.frame_set(original_frame)
        bpy.context.view_layer.update()

    # Polyline path span excluding deliberate cut jumps
    path_span_m = 0.0
    for idx in range(1, len(positions)):
        if any(dense_frames[idx - 1] < cf <= dense_frames[idx] for cf in cut_frames):
            continue
        path_span_m += (positions[idx] - positions[idx - 1]).length

    # Trajectory error (% of path span): explicit waypoints if provided, else 2nd-order smoothness residual
    waypoints = (plan_data or {}).get("camera_waypoints") if isinstance(plan_data, dict) else None
    if isinstance(waypoints, list) and waypoints:
        wp_errs: list[float] = []
        orig = scene.frame_current
        try:
            for wp in waypoints:
                if not isinstance(wp, dict) or "frame" not in wp or "location" not in wp:
                    continue
                wf = max(f_start, min(int(wp["frame"]), f_end))
                scene.frame_set(wf)
                bpy.context.view_layer.update()
                actual_p = cam.matrix_world.translation.copy()
                target_p = Vector(wp["location"])
                wp_errs.append((actual_p - target_p).length)
        finally:
            scene.frame_set(orig)
            bpy.context.view_layer.update()
        traj_err_pct = (
            (sum(wp_errs) / len(wp_errs)) / max(path_span_m, 1e-4) * 100.0 if wp_errs else 0.0
        )
    elif path_span_m >= 1e-4 and len(positions) >= 3:
        residuals: list[float] = []
        for idx in range(1, len(positions) - 1):
            if any(dense_frames[idx - 1] < cf <= dense_frames[idx + 1] for cf in cut_frames):
                continue
            mid = 0.5 * (positions[idx - 1] + positions[idx + 1])
            residuals.append((positions[idx] - mid).length)
        traj_err_pct = (
            (sum(residuals) / len(residuals)) / max(path_span_m, 1e-4) * 100.0
            if residuals
            else 0.0
        )
    else:
        traj_err_pct = 0.0

    # Heading error (deg)
    if track_target is not None and track_errors_deg:
        heading_err_deg = sum(track_errors_deg) / len(track_errors_deg)
    elif path_span_m < 1e-4:
        # Static un-tracked camera: verify it actually aims at the subject
        heading_err_deg = (
            sum(aim_offsets_deg) / len(aim_offsets_deg) if aim_offsets_deg else 0.0
        )
    else:
        heading_res: list[float] = []
        for idx in range(1, len(forwards) - 1):
            if any(dense_frames[idx - 1] < cf <= dense_frames[idx + 1] for cf in cut_frames):
                continue
            mid_f = forwards[idx - 1] + forwards[idx + 1]
            if mid_f.length > 1e-6 and forwards[idx].length > 1e-6:
                mid_f.normalize()
                dot = max(-1.0, min(1.0, float(forwards[idx].dot(mid_f))))
                heading_res.append(math.degrees(math.acos(dot)))
        heading_err_deg = sum(heading_res) / len(heading_res) if heading_res else 0.0
        if min_camera_view_ratio < 0.5 and aim_offsets_deg:
            heading_err_deg = max(heading_err_deg, sum(aim_offsets_deg) / len(aim_offsets_deg))

    subj_aim_deg = round(sum(aim_offsets_deg) / len(aim_offsets_deg), 2) if aim_offsets_deg else None
    traj_err_pct_r = round(traj_err_pct, 3)
    heading_err_deg_r = round(heading_err_deg, 3)
    camera_ok = bool(traj_err_pct_r <= max_traj_err_pct and heading_err_deg_r <= max_heading_err_deg)

    return {
        "camera_path_span_m": round(path_span_m, 4),
        "camera_trajectory_error_pct": traj_err_pct_r,
        "camera_heading_error_deg": heading_err_deg_r,
        "subject_aim_offset_deg": subj_aim_deg,
        "camera_lens_mm": round(float(cam.data.lens), 2) if cam.data is not None else None,
        "has_track_constraint": track_target is not None,
        "camera_trajectory_sanity": camera_ok,
    }


def _collect_object_keyframe_frames(objs: list[bpy.types.Object]) -> list[int]:
    frames: set[int] = set()
    visited: set[int] = set()
    for obj in objs:
        cur: bpy.types.Object | None = obj
        while cur is not None and id(cur) not in visited:
            visited.add(id(cur))
            ad = getattr(cur, "animation_data", None)
            action = getattr(ad, "action", None) if ad is not None else None
            for fc in _iter_action_fcurves(action):
                for kp in getattr(fc, "keyframe_points", ()):
                    frames.add(int(round(float(kp.co.x))))
            cur = getattr(cur, "parent", None)
    return sorted(frames)


def _collect_timing_alignment_metrics(
    scene: bpy.types.Scene,
    fg_meshes: list[bpy.types.Object],
    gates: dict,
    plan_data: dict | None,
) -> dict:
    """M06: Frame-level event & cut timing alignment against timeline and plan.json."""
    max_event_err = int(gates.get("M06_event_timing_error_frames_max", 2))
    max_cut_err = int(gates.get("M06_cut_timing_error_frames_max", 0))

    f_start = int(scene.frame_start)
    f_end = int(scene.frame_end)
    actual_frames = f_end - f_start + 1

    cam_objs = [scene.camera] if scene.camera is not None else []
    cam_kfs = _collect_object_keyframe_frames(cam_objs)
    obj_kfs = _collect_object_keyframe_frames(fg_meshes)
    all_kfs = sorted(set(cam_kfs) | set(obj_kfs))

    cut_markers = sorted(
        int(m.frame)
        for m in getattr(scene, "timeline_markers", ())
        if getattr(m, "camera", None) is not None
    )
    keyframes_within_range = all(f_start <= f <= f_end for f in all_kfs)

    scenes_plan = (plan_data or {}).get("scenes") if isinstance(plan_data, dict) else None
    planned_boundaries: list[int] = []
    if isinstance(scenes_plan, list) and scenes_plan:
        plan_total = int(plan_data.get("total_frames", actual_frames))
        boundary_set: set[int] = set()
        for shot in scenes_plan:
            if not isinstance(shot, dict):
                continue
            if "start_frame" in shot:
                boundary_set.add(int(shot["start_frame"]))
            if "end_frame" in shot:
                boundary_set.add(int(shot["end_frame"]))
        planned_boundaries = sorted(boundary_set)

        if all_kfs and planned_boundaries:
            event_err = max(min(abs(kf - pf) for kf in all_kfs) for pf in planned_boundaries)
        else:
            event_err = None

        if cut_markers and len(scenes_plan) >= 2:
            planned_cuts = [int(s["start_frame"]) for s in scenes_plan[1:] if "start_frame" in s]
            cut_err = (
                max(min(abs(cm - pc) for cm in cut_markers) for pc in planned_cuts)
                if planned_cuts
                else abs(actual_frames - plan_total)
            )
        else:
            cut_err = abs(actual_frames - plan_total)
    else:
        if all_kfs:
            if not keyframes_within_range:
                event_err = max(abs(all_kfs[0] - f_start), abs(all_kfs[-1] - f_end))
            else:
                event_err = max(0, all_kfs[0] - f_start, f_end - all_kfs[-1])
            cut_err = 0
        else:
            event_err = None
            cut_err = None

    timing_ok = bool(
        keyframes_within_range
        and event_err is not None
        and event_err <= max_event_err
        and cut_err is not None
        and cut_err <= max_cut_err
    )
    return {
        "keyframe_count": len(all_kfs),
        "camera_keyframes": cam_kfs[:32],
        "object_keyframes": obj_kfs[:32],
        "cut_marker_frames": cut_markers,
        "planned_boundaries": planned_boundaries,
        "keyframes_within_range": keyframes_within_range,
        "event_timing_error_frames": event_err,
        "cut_timing_error_frames": cut_err,
        "timing_alignment_sanity": timing_ok,
    }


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
    scene: bpy.types.Scene,
    mode: str,
    sample_frames: list[int],
    *,
    plan_data: dict | None = None,
    metrics_schema_version: str = "llm-code2video-metrics-v1.0",
    metrics_gates: dict | None = None,
    phase1_tolerances: dict | None = None,
) -> dict:
    gates = metrics_gates or _DEFAULT_METRICS_GATES
    tolerances = phase1_tolerances or _DEFAULT_PHASE1_TOLERANCES
    min_pbr_ratio = float(gates.get("M03_pbr_material_ratio_min", MIN_PBR_RATIO))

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

    # Phase 1 Deterministic L2 Metrics (M11, M10, M01, M06)
    m11_stats = _collect_bvh_collision_metrics(scene, fg_meshes, sample_frames, gates, tolerances)
    m10_stats = _collect_contact_metrics(scene, fg_meshes, sample_frames, gates, tolerances)
    m01_stats = _collect_camera_trajectory_metrics(
        scene,
        fg_meshes,
        gates,
        tolerances,
        plan_data,
        float(motion_stats.get("min_camera_view_ratio", 0.0)),
    )
    m06_stats = _collect_timing_alignment_metrics(scene, fg_meshes, gates, plan_data)

    scale_sanity = bool(MIN_SCALE_M <= max_dim <= MAX_SCALE_M)
    material_pbr_sanity = bool(
        mat_stats["material_count"] >= 1 and mat_stats["pbr_material_ratio"] >= min_pbr_ratio
    )
    scene_hygiene = bool(
        len(default_named) == 0 and scene.camera is not None and len(fg_meshes) >= 1
    )

    return {
        "blender_version": bpy.app.version_string,
        "metrics_config_version": metrics_schema_version,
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
        "bvh_penetration_count": m11_stats["bvh_penetration_count"],
        "max_penetration_depth_mm": m11_stats["max_penetration_depth_mm"],
        "min_part_clearance_mm": m11_stats["min_part_clearance_mm"],
        "min_moving_clearance_mm": m11_stats["min_moving_clearance_mm"],
        "collision_safety_sanity": m11_stats["collision_safety_sanity"],
        "contact_vertical_gap_mm": m10_stats["contact_vertical_gap_mm"],
        "contact_tangential_slip_mm": m10_stats["contact_tangential_slip_mm"],
        "contact_placement_sanity": m10_stats["contact_placement_sanity"],
        "camera_trajectory_error_pct": m01_stats["camera_trajectory_error_pct"],
        "camera_heading_error_deg": m01_stats["camera_heading_error_deg"],
        "camera_trajectory_sanity": m01_stats["camera_trajectory_sanity"],
        "event_timing_error_frames": m06_stats["event_timing_error_frames"],
        "cut_timing_error_frames": m06_stats["cut_timing_error_frames"],
        "timing_alignment_sanity": m06_stats["timing_alignment_sanity"],
        "phase1_metrics": {
            "M01_camera": m01_stats,
            "M06_timing": m06_stats,
            "M10_contact": m10_stats,
            "M11_collision": m11_stats,
        },
    }


def _compute_downstream_readiness(
    telemetry: dict,
    frame_stats: list[dict] | None,
    *,
    metrics_gates: dict | None = None,
) -> dict:
    """Compute objective Cycles GPU and Generative I2V readiness gates from telemetry."""
    gates = metrics_gates or _DEFAULT_METRICS_GATES
    min_pbr_ratio = float(gates.get("M03_pbr_material_ratio_min", MIN_PBR_RATIO))
    min_clearance_mm = float(gates.get("M11_min_part_clearance_mm_min", 1.0))

    scale_ok = bool(telemetry.get("scale_sanity"))
    pbr_ok = bool(telemetry.get("material_pbr_sanity"))
    hygiene_ok = bool(telemetry.get("scene_hygiene"))
    motion_ok = bool(telemetry.get("motion_detected"))
    framing_ok = float(telemetry.get("min_camera_view_ratio", 0.0)) >= MIN_CAMERA_VIEW_RATIO

    collision_ok = telemetry.get("collision_safety_sanity")
    contact_ok = telemetry.get("contact_placement_sanity")
    camera_ok = bool(telemetry.get("camera_trajectory_sanity"))
    timing_ok = bool(telemetry.get("timing_alignment_sanity"))

    cycles_ready = (
        scale_ok
        and pbr_ok
        and hygiene_ok
        and (collision_ok is not False)
        and (contact_ok is not False)
    )

    exposure_ok: bool | None = None
    i2v_ready: bool | None = None
    if frame_stats is not None and len(frame_stats) > 0:
        non_blank_all = bool(telemetry.get("preview_frames_non_blank"))
        exposure_ok = all(bool(item.get("exposure_ok")) for item in frame_stats)
        i2v_ready = (
            exposure_ok
            and framing_ok
            and motion_ok
            and non_blank_all
            and camera_ok
            and timing_ok
        )

    checks: dict[str, bool | None] = {
        "scale_sanity": scale_ok,
        "material_pbr_sanity": pbr_ok,
        "scene_hygiene": hygiene_ok,
        "framing_sanity": framing_ok,
        "motion_sanity": motion_ok,
        "exposure_sanity": exposure_ok,
        "collision_safety_sanity": collision_ok,
        "contact_placement_sanity": contact_ok,
        "camera_trajectory_sanity": camera_ok,
        "timing_alignment_sanity": timing_ok,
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
            f"PBR material ratio is {telemetry.get('pbr_material_ratio')} (materials={telemetry.get('material_count')}); need Principled BSDF >= {min_pbr_ratio}."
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
    if collision_ok is False:
        p1_col = (telemetry.get("phase1_metrics") or {}).get("M11_collision") or {}
        ev_sample = (p1_col.get("penetration_events") or [])[:3]
        ev_desc = ", ".join(
            f"{e['part_a']}<->{e['part_b']} ({e['depth_mm']}mm @F{e['frame']})" for e in ev_sample
        )
        failures.append(
            f"M11 BVH interpenetration detected: count={telemetry.get('bvh_penetration_count')}, "
            f"max_depth={telemetry.get('max_penetration_depth_mm')}mm ({ev_desc})."
        )
    min_mov_clr = telemetry.get("min_moving_clearance_mm")
    if min_mov_clr is not None and float(min_mov_clr) < min_clearance_mm:
        warnings.append(
            f"M11 moving part clearance {min_mov_clr}mm < target {min_clearance_mm}mm."
        )
    if contact_ok is False:
        p1_con = (telemetry.get("phase1_metrics") or {}).get("M10_contact") or {}
        failures.append(
            f"M10 support contact failed on '{p1_con.get('support_surface_name')}': "
            f"vertical_gap={telemetry.get('contact_vertical_gap_mm')}mm (signed={p1_con.get('signed_vertical_gap_mm')}mm), "
            f"tangential_slip={telemetry.get('contact_tangential_slip_mm')}mm."
        )
    if not camera_ok:
        failures.append(
            f"M01 camera trajectory/heading gate failed: trajectory_err={telemetry.get('camera_trajectory_error_pct')}%, "
            f"heading_err={telemetry.get('camera_heading_error_deg')} deg."
        )
    if not timing_ok:
        failures.append(
            f"M06 timing alignment gate failed: event_err={telemetry.get('event_timing_error_frames')} frames, "
            f"cut_err={telemetry.get('cut_timing_error_frames')} frames."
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


def _get_render_profile() -> str:
    raw = os.environ.get("CODE2VIDEO_LOCAL_RENDER_PROFILE", DEFAULT_LOCAL_RENDER_PROFILE).strip().lower()
    if raw in ("fast", "balanced", "quality"):
        return raw
    return DEFAULT_LOCAL_RENDER_PROFILE


def _resolve_ffmpeg_bin() -> str | None:
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    local_bin = Path(DEFAULT_LOCAL_FFMPEG)
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def _supports_videotoolbox(ffmpeg_bin: str) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode == 0 and "h264_videotoolbox" in (proc.stdout or "")
    except (subprocess.SubprocessError, OSError):
        return False


def _upgrade_materials_and_lights_for_cycles() -> None:
    """Restore physical glass IOR, translucent liquid absorption, and studio light shadows for Cycles."""
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        mat_name_l = mat.name.lower()
        tw_in = bsdf.inputs.get("Transmission Weight")
        ior_in = bsdf.inputs.get("IOR")
        rough_in = bsdf.inputs.get("Roughness")
        emit_in = bsdf.inputs.get("Emission Strength")

        if tw_in is not None and float(tw_in.default_value) > 0.3:
            if ior_in is not None and float(ior_in.default_value) < 1.3:
                ior_in.default_value = 1.50
            if rough_in is not None and float(rough_in.default_value) > 0.015:
                rough_in.default_value = 0.01
            if "glass" in mat_name_l and "tube" not in mat_name_l:
                base_in = bsdf.inputs.get("Base Color")
                if base_in is not None and not base_in.is_linked:
                    base_in.default_value = (0.985, 0.86, 0.62, 1.0)

        if "liquid" in mat_name_l:
            if tw_in is not None and float(tw_in.default_value) < 0.2:
                tw_in.default_value = 0.82
            if ior_in is not None:
                ior_in.default_value = 1.36
            if rough_in is not None and not rough_in.is_linked:
                rough_in.default_value = 0.03
            if emit_in is not None:
                emit_in.default_value = 0.0

            base_in = bsdf.inputs.get("Base Color")
            if base_in is not None:
                for link in list(base_in.links):
                    nt.links.remove(link)
                base_in.default_value = (0.95, 0.45, 0.04, 1.0)

            out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_node is not None and not out_node.inputs["Volume"].is_linked:
                vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
                vol_abs.inputs["Color"].default_value = (0.86, 0.28, 0.015, 1.0)
                vol_abs.inputs["Density"].default_value = 34.0
                nt.links.new(vol_abs.outputs["Volume"], out_node.inputs["Volume"])

    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.data is None:
            continue
        name_l = obj.name.lower()
        if "backdrop" in name_l or "softfill" in name_l:
            continue
        if hasattr(obj.data, "use_shadow"):
            obj.data.use_shadow = True


def _configure_eevee_quality(scene: bpy.types.Scene, *, is_final: bool) -> dict:
    """Configure Eevee 5.3 raytracing, denoised screen tracing, and Apple Silicon tuned shadows."""
    profile = _get_render_profile()
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "use_lock_interface"):
        scene.render.use_lock_interface = True

    if profile == "fast":
        res_scale = "2"
        trace_quality = 0.25
        shadow_rays = 1
        shadow_steps = 4
        default_samples = 24 if is_final else 16
    elif profile == "quality":
        res_scale = "1"
        trace_quality = 0.5
        shadow_rays = 3 if is_final else 2
        shadow_steps = 8
        default_samples = _get_final_max_samples() if is_final else 32
    else:
        # balanced (default): ~1.87x faster than full-res raytracing on M1 with denoised GI/reflections
        res_scale = "2"
        trace_quality = 0.35 if is_final else 0.25
        shadow_rays = 2
        shadow_steps = 6
        default_samples = 32 if is_final else 24

    eevee = scene.eevee
    if hasattr(eevee, "use_raytracing"):
        eevee.use_raytracing = True
    if hasattr(eevee, "ray_tracing_options"):
        rto = eevee.ray_tracing_options
        if hasattr(rto, "resolution_scale"):
            rto.resolution_scale = res_scale
        if hasattr(rto, "use_denoise"):
            rto.use_denoise = True
        if hasattr(rto, "denoise_spatial"):
            rto.denoise_spatial = True
        if hasattr(rto, "denoise_temporal"):
            rto.denoise_temporal = True
        if hasattr(rto, "denoise_bilateral"):
            rto.denoise_bilateral = True
        if hasattr(rto, "screen_trace_quality"):
            rto.screen_trace_quality = trace_quality
    if hasattr(eevee, "shadow_ray_count"):
        eevee.shadow_ray_count = shadow_rays
    if hasattr(eevee, "shadow_step_count"):
        eevee.shadow_step_count = shadow_steps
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

    return {
        "render_backend": "METAL" if sys.platform == "darwin" else "GPU",
        "render_device": "GPU",
        "render_profile": profile,
        "render_scale_pct": 100,
        "persistent_data": bool(getattr(scene.render, "use_persistent_data", False)),
        "default_samples": default_samples,
    }


def _configure_cycles_quality(scene: bpy.types.Scene, *, is_final: bool) -> tuple[int, dict]:
    """Configure Cycles with GPU acceleration (OptiX/CUDA/MetalRT), GPU OIDN, adaptive sampling & persistent data."""
    profile = _get_render_profile()
    scene.render.engine = "CYCLES"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "use_lock_interface"):
        scene.render.use_lock_interface = True

    cycles = scene.cycles
    backend_used = "CPU"
    enabled_devices: list[str] = []
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = backend
                if backend == "METAL" and hasattr(prefs, "metalrt"):
                    metalrt_pref = os.environ.get("CODE2VIDEO_METALRT", "ON").strip().upper() or "ON"
                    if metalrt_pref in ("ON", "OFF", "AUTO"):
                        prefs.metalrt = metalrt_pref
                prefs.refresh_devices()
            except Exception:
                continue
            gpu_devices = [d for d in prefs.devices if d.type != "CPU"]
            if gpu_devices:
                for d in prefs.devices:
                    d.use = d.type != "CPU"
                    if d.use:
                        enabled_devices.append(f"{d.name} ({d.type})")
                backend_used = backend
                break
        cycles.device = "GPU" if enabled_devices else "CPU"
    except Exception:
        cycles.device = "CPU"

    if hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True
    if hasattr(cycles, "denoiser"):
        denoiser_items = {
            e.identifier for e in cycles.bl_rna.properties["denoiser"].enum_items
        }
        if backend_used == "OPTIX" and "OPTIX" in denoiser_items:
            cycles.denoiser = "OPTIX"
        elif "OPENIMAGEDENOISE" in denoiser_items:
            cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = cycles.device == "GPU"
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cycles, "denoising_prefilter"):
        cycles.denoising_prefilter = "ACCURATE" if profile == "quality" else "FAST"

    max_samples = _get_final_max_samples()
    if profile == "fast":
        scale_pct = 75 if is_final else 100
        adaptive_threshold = 0.035
        adaptive_min_samples = 8
        samples = min(32, max_samples) if is_final else 24
        bounces = {
            "max_bounces": 6,
            "diffuse_bounces": 2,
            "glossy_bounces": 3,
            "transmission_bounces": 6,
            "transparent_max_bounces": 4,
            "volume_bounces": 1,
        }
    elif profile == "quality":
        scale_pct = 100
        adaptive_threshold = 0.015 if is_final else 0.025
        adaptive_min_samples = 12
        samples = min(64, max_samples) if is_final else 32
        bounces = {
            "max_bounces": 12,
            "diffuse_bounces": 4,
            "glossy_bounces": 6,
            "transmission_bounces": 12,
            "transparent_max_bounces": 8,
            "volume_bounces": 2,
        }
    else:
        scale_pct = 100
        adaptive_threshold = 0.025 if is_final else 0.035
        adaptive_min_samples = 8
        samples = min(48, max_samples) if is_final else 32
        bounces = {
            "max_bounces": 8,
            "diffuse_bounces": 3,
            "glossy_bounces": 4,
            "transmission_bounces": 8,
            "transparent_max_bounces": 6,
            "volume_bounces": 1,
        }

    cycles.samples = samples
    if hasattr(cycles, "use_adaptive_sampling"):
        cycles.use_adaptive_sampling = True
    if hasattr(cycles, "adaptive_threshold"):
        cycles.adaptive_threshold = adaptive_threshold
    if hasattr(cycles, "adaptive_min_samples"):
        cycles.adaptive_min_samples = adaptive_min_samples

    common_cycles = {
        **bounces,
        "caustics_reflective": False,
        "caustics_refractive": False,
        "sample_clamp_indirect": 8.0,
        "use_light_tree": True,
    }
    for attr, val in common_cycles.items():
        if hasattr(cycles, attr):
            setattr(cycles, attr, val)

    upgrade_glass = os.environ.get("CODE2VIDEO_CYCLES_UPGRADE_GLASS", "1").strip().lower()
    if upgrade_glass not in ("0", "false", "off"):
        _upgrade_materials_and_lights_for_cycles()

    return samples, {
        "render_backend": backend_used,
        "render_device": cycles.device,
        "render_devices": enabled_devices,
        "render_profile": profile,
        "render_scale_pct": scale_pct,
        "persistent_data": bool(getattr(scene.render, "use_persistent_data", False)),
        "adaptive_threshold": adaptive_threshold,
        "denoising_use_gpu": bool(getattr(cycles, "denoising_use_gpu", False)),
    }


def _render_preview(
    scene: bpy.types.Scene, output_dir: Path, frames: list[int]
) -> tuple[bool, list[dict], dict]:
    preview_dir = output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    preview_w = _get_int_env("CODE2VIDEO_PREVIEW_WIDTH", PREVIEW_RES_X, 320, MAX_RES_X)
    preview_h = _get_int_env("CODE2VIDEO_PREVIEW_HEIGHT", PREVIEW_RES_Y, 180, MAX_RES_Y)
    engine_pref = os.environ.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE").strip().upper()

    if engine_pref == "CYCLES":
        _, render_meta = _configure_cycles_quality(scene, is_final=False)
    else:
        render_meta = _configure_eevee_quality(scene, is_final=False)
        default_prev_samples = int(render_meta.get("default_samples", PREVIEW_SAMPLES))
        preview_samples = _get_int_env("CODE2VIDEO_PREVIEW_SAMPLES", default_prev_samples, 8, 64)
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = preview_samples

    scene.render.resolution_x = preview_w
    scene.render.resolution_y = preview_h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.render.image_settings, "color_mode"):
        scene.render.image_settings.color_mode = "RGB"
    if hasattr(scene.render.image_settings, "compression"):
        scene.render.image_settings.compression = 15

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

    return all_non_blank, stats, render_meta


def _get_final_max_samples() -> int:
    return _get_int_env("CODE2VIDEO_FINAL_MAX_SAMPLES", DEFAULT_FINAL_MAX_SAMPLES, 16, 128)


def _encode_frames_to_mp4(
    *,
    ffmpeg_bin: str,
    frames_dir: Path,
    frame_start: int,
    fps: int,
    target_w: int,
    target_h: int,
    scale_pct: int,
    mp4_path: Path,
    prefer_hw: bool,
) -> str:
    """Encode rendered PNG frame sequence to H.264 MP4 (preferring Apple VideoToolbox on macOS)."""
    input_pattern = str(frames_dir / "frame_%04d.png")
    vf_args: list[str] = []
    if scale_pct < 100:
        vf_args = ["-vf", f"scale={target_w}:{target_h}:flags=lanczos"]

    bitrate = "12M" if (target_w * target_h) >= (1920 * 1080) else "8M"

    if prefer_hw and _supports_videotoolbox(ffmpeg_bin):
        hw_cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            str(fps),
            "-start_number",
            str(frame_start),
            "-i",
            input_pattern,
            *vf_args,
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            bitrate,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.run(hw_cmd, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
        if proc.returncode == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 1024:
            return "h264_videotoolbox"
        print(f"[blender_runner] h264_videotoolbox failed (rc={proc.returncode}); falling back to libx264.")

    sw_cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        str(frame_start),
        "-i",
        input_pattern,
        *vf_args,
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.run(sw_cmd, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
    if proc.returncode != 0 or not mp4_path.is_file() or mp4_path.stat().st_size <= 1024:
        raise RuntimeError(
            f"ffmpeg MP4 encoding failed (rc={proc.returncode}): {(proc.stderr or proc.stdout or '')[-400:]}"
        )
    return "libx264"


def _render_final(scene: bpy.types.Scene, output_dir: Path) -> tuple[Path, int | None, str, dict]:
    engine_pref = os.environ.get("CODE2VIDEO_RENDER_ENGINE", "BLENDER_EEVEE").strip().upper()
    final_samples: int | None = None
    if engine_pref == "CYCLES":
        final_samples, render_meta = _configure_cycles_quality(scene, is_final=True)
    else:
        render_meta = _configure_eevee_quality(scene, is_final=True)
        if hasattr(scene.eevee, "taa_render_samples"):
            max_samples = _get_final_max_samples()
            default_ee_samples = int(render_meta.get("default_samples", 32))
            final_samples = max(16, min(default_ee_samples, max_samples))
            scene.eevee.taa_render_samples = final_samples

    target_w = int(scene.render.resolution_x)
    target_h = int(scene.render.resolution_y)
    fps = int(scene.render.fps)
    f_start = int(scene.frame_start)
    scale_pct = int(render_meta.get("render_scale_pct", 100))
    profile = str(render_meta.get("render_profile", DEFAULT_LOCAL_RENDER_PROFILE))
    hw_encode_enabled = os.environ.get("CODE2VIDEO_HW_ENCODE", "1").strip().lower() not in (
        "0",
        "false",
        "off",
    )
    ffmpeg_bin = _resolve_ffmpeg_bin()
    mp4_path = output_dir / "final.mp4"

    use_external_ffmpeg = bool(
        ffmpeg_bin
        and (scale_pct < 100 or (hw_encode_enabled and _supports_videotoolbox(ffmpeg_bin)))
    )

    if use_external_ffmpeg and ffmpeg_bin is not None:
        scene.render.resolution_percentage = scale_pct
        scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"
        if hasattr(scene.render.image_settings, "color_mode"):
            scene.render.image_settings.color_mode = "RGB"
        if hasattr(scene.render.image_settings, "compression"):
            scene.render.image_settings.compression = 0

        with tempfile.TemporaryDirectory(prefix="c2v_frames_") as frames_tmp:
            frames_dir = Path(frames_tmp)
            scene.render.filepath = str(frames_dir / "frame_")
            bpy.ops.render.render(animation=True)
            encoder_used = _encode_frames_to_mp4(
                ffmpeg_bin=ffmpeg_bin,
                frames_dir=frames_dir,
                frame_start=f_start,
                fps=fps,
                target_w=target_w,
                target_h=target_h,
                scale_pct=scale_pct,
                mp4_path=mp4_path,
                prefer_hw=hw_encode_enabled,
            )
        render_meta["hardware_video_encoder"] = encoder_used
        crf = "VIDEOTOOLBOX" if encoder_used == "h264_videotoolbox" else "CRF17"
        return mp4_path, final_samples, crf, render_meta

    scene.render.resolution_percentage = 100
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
        scene.render.ffmpeg.ffmpeg_preset = "REALTIME" if profile == "fast" else "GOOD"
    if hasattr(scene.render.ffmpeg, "gopsize"):
        scene.render.ffmpeg.gopsize = 12

    scene.render.filepath = str(mp4_path)
    bpy.ops.render.render(animation=True)
    render_meta["hardware_video_encoder"] = "blender_ffmpeg"
    return mp4_path, final_samples, crf, render_meta


def main() -> int:
    start = time.monotonic()
    args = _parse_args()
    script_path = Path(args.script).resolve()
    output_dir = Path(os.environ.get("CODE2VIDEO_OUTPUT_DIR", str(script_path.parent))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_schema_version, metrics_gates, phase1_tolerances = _load_metrics_config()
    plan_data = _load_plan_json(output_dir)

    _load_and_build_scene(script_path)
    scene = bpy.context.scene
    _clamp_scene_settings(scene)

    frames, source = _select_plan_preview_frames(
        output_dir, scene.frame_start, scene.frame_end
    )
    telemetry = _collect_telemetry(
        scene,
        mode=args.mode,
        sample_frames=frames,
        plan_data=plan_data,
        metrics_schema_version=metrics_schema_version,
        metrics_gates=metrics_gates,
        phase1_tolerances=phase1_tolerances,
    )

    blend_path = output_dir / "final.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    frame_stats_for_readiness: list[dict] | None = None
    if args.telemetry_only:
        telemetry["preview_frames_non_blank"] = None
        telemetry["telemetry_only"] = True
        telemetry["preview_frame_source"] = source
        telemetry["preview_frames_planned"] = frames
    elif args.mode == "preview":
        non_blank, frame_stats, render_meta = _render_preview(scene, output_dir, frames)
        telemetry["render_engine"] = scene.render.engine
        telemetry["eevee_raytracing"] = bool(getattr(scene.eevee, "use_raytracing", False))
        for k in ("render_backend", "render_device", "render_profile", "render_scale_pct", "persistent_data"):
            if k in render_meta:
                telemetry[k] = render_meta[k]
        telemetry["preview_frames_non_blank"] = non_blank
        telemetry["preview_frame_stats"] = frame_stats
        telemetry["preview_frames_rendered"] = frames
        telemetry["preview_frame_source"] = source
        frame_stats_for_readiness = frame_stats
    else:
        mp4_path, final_samples, video_crf, render_meta = _render_final(scene, output_dir)
        telemetry["render_engine"] = scene.render.engine
        telemetry["eevee_raytracing"] = bool(getattr(scene.eevee, "use_raytracing", False))
        for k in (
            "render_backend",
            "render_device",
            "render_profile",
            "render_scale_pct",
            "persistent_data",
            "hardware_video_encoder",
        ):
            if k in render_meta:
                telemetry[k] = render_meta[k]
        telemetry["video_path"] = str(mp4_path)
        telemetry["final_samples"] = final_samples
        telemetry["video_crf"] = video_crf
        telemetry["preview_frames_non_blank"] = None

    telemetry["downstream_readiness"] = _compute_downstream_readiness(
        telemetry, frame_stats_for_readiness, metrics_gates=metrics_gates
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
                >= float(gates.get("min_pbr_ratio", metrics_gates.get("M03_pbr_material_ratio_min", 0.85))),
                "geometry_craft_gate": int(telemetry.get("total_vertex_count", 0))
                >= int(gates.get("min_vertex_count", 100)),
                "lighting_rig_gate": int(telemetry.get("light_count", 0))
                >= int(lighting.get("min_light_count", 1)),
            }
            if telemetry.get("collision_safety_sanity") is not None:
                checks["collision_safety_gate"] = bool(telemetry["collision_safety_sanity"])
            if telemetry.get("contact_placement_sanity") is not None:
                checks["contact_placement_gate"] = bool(telemetry["contact_placement_sanity"])
            checks["camera_trajectory_gate"] = bool(telemetry.get("camera_trajectory_sanity"))
            checks["timing_alignment_gate"] = bool(telemetry.get("timing_alignment_sanity"))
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
