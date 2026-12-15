"""Blender 5.3 headless 3D commercial product asset importer, inspector, and preview renderer.

Executed inside Blender via:
  blender -b --factory-startup --python-exit-code 1 --python asset_inspector.py -- \
      --asset /path/to/model.glb --out /path/to/asset_dir [--skip-render]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PREVIEW_RES_X = 640
PREVIEW_RES_Y = 360
PREVIEW_SAMPLES = 16
MAX_OBJECTS_SAMPLE = 50
MIN_SCALE_M = 0.02
MAX_SCALE_M = 15.0


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Code2Video Blender 5.3 Product Asset Inspector")
    parser.add_argument("--asset", required=True, help="Path to 3D model file")
    parser.add_argument("--out", required=True, help="Output directory for inspection.json")
    parser.add_argument("--skip-render", action="store_true", help="Skip Eevee preview render")
    return parser.parse_args(argv)


def _import_asset(asset_path: Path) -> None:
    ext = asset_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(asset_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(asset_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(asset_path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(asset_path))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(asset_path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported 3D asset format: {ext}")


def _compute_world_bounds(
    mesh_objects: list[bpy.types.Object],
) -> tuple[list[float], list[float], list[float]]:
    if not mesh_objects:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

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
    return bmin, bmax, dims


def _render_asset_preview(
    out_dir: Path,
    bmin: list[float],
    bmax: list[float],
    dims: list[float],
) -> Path:
    scene = bpy.context.scene
    center = Vector(
        (
            (bmin[0] + bmax[0]) * 0.5,
            (bmin[1] + bmax[1]) * 0.5,
            (bmin[2] + bmax[2]) * 0.5,
        )
    )
    span = max(max(dims), 0.25)

    target = bpy.data.objects.new("Inspect_Target", None)
    bpy.context.collection.objects.link(target)
    target.location = center

    cam_data = bpy.data.cameras.new("Inspect_Camera")
    cam_obj = bpy.data.objects.new("Inspect_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = center + Vector((span * 1.15, -span * 1.45, span * 0.95))
    cam_data.lens = 50.0
    cam_data.clip_start = max(0.001, span * 0.001)
    cam_data.clip_end = max(100.0, span * 50.0)
    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam_obj

    light_specs = [
        ("Key_Light", (span * 1.4, -span * 1.4, span * 1.8), 180.0 * (span**2), span * 1.2),
        ("Fill_Light", (-span * 1.6, -span * 1.0, span * 1.0), 80.0 * (span**2), span * 1.6),
        ("Rim_Light", (0.0, span * 1.6, span * 1.4), 120.0 * (span**2), span * 1.2),
    ]
    for lname, loc, energy, size in light_specs:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.energy = energy
        ldata.size = size
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + Vector(loc)
        ltrack = lobj.constraints.new(type="TRACK_TO")
        ltrack.target = target
        ltrack.track_axis = "TRACK_NEGATIVE_Z"
        ltrack.up_axis = "UP_Y"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("Inspect_World")
    if scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.06, 0.06, 0.07, 1.0)
            bg.inputs["Strength"].default_value = 0.8

    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = PREVIEW_SAMPLES
    scene.render.resolution_x = PREVIEW_RES_X
    scene.render.resolution_y = PREVIEW_RES_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"

    preview_path = out_dir / "asset_preview.png"
    scene.render.filepath = str(preview_path)
    bpy.ops.render.render(write_still=True)
    return preview_path


def main() -> int:
    args = _parse_args()
    asset_path = Path(args.asset).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _import_asset(asset_path)
    bpy.context.view_layer.update()

    all_objects = list(bpy.context.scene.objects)
    mesh_objects = [o for o in all_objects if o.type == "MESH"]
    other_objects = [o for o in all_objects if o.type != "MESH"]

    unique_materials: dict[str, bpy.types.Material] = {}
    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material is not None:
                unique_materials[slot.material.name] = slot.material

    pbr_count = sum(
        1
        for mat in unique_materials.values()
        if getattr(mat, "node_tree", None) is not None
        and any(node.type == "BSDF_PRINCIPLED" for node in mat.node_tree.nodes)
    )

    animatable_parts = [
        o for o in mesh_objects if o.data is not None and len(o.data.vertices) > 0
    ]
    mesh_count = len(mesh_objects)
    is_single_mesh = mesh_count <= 1

    bmin, bmax, dims = _compute_world_bounds(mesh_objects)
    max_dim = max(dims) if dims else 0.0
    scale_warning: str | None = None
    if mesh_count > 0 and (max_dim < MIN_SCALE_M or max_dim > MAX_SCALE_M):
        scale_warning = (
            f"Imported world max dimension is {max_dim}m (outside [{MIN_SCALE_M}, {MAX_SCALE_M}]m); "
            "normalize object scale in build_product() to real-world meters."
        )

    if mesh_count == 0:
        readiness = "empty_or_invalid"
        strategy = (
            "Imported file contains zero mesh objects. Do not use it directly; "
            "report the issue or fall back to procedural modeling."
        )
    elif is_single_mesh:
        readiness = "single_mesh_needs_supplement"
        strategy = (
            "Asset imported as a single combined mesh. Use it as the hero exterior body "
            "(normalized using world_dimensions into real-world meters), assign or upgrade Principled BSDF materials "
            "if needed, and procedurally supplement explanatory internal or stage geometry if requested."
        )
    else:
        readiness = "ready_multi_part"
        strategy = (
            f"Asset contains {mesh_count} separate mesh objects ({len(animatable_parts)} animatable parts). "
            "Normalize parent/group scale using world_dimensions into real-world meters and animate "
            "individual sub-assemblies by exact object name."
        )

    prioritized = mesh_objects + other_objects
    objects_sample = []
    for obj in prioritized[:MAX_OBJECTS_SAMPLE]:
        mat_names = [
            slot.material.name for slot in obj.material_slots if slot.material is not None
        ]
        vcount = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
        objects_sample.append(
            {
                "name": obj.name,
                "type": obj.type,
                "parent": obj.parent.name if obj.parent else None,
                "vertex_count": vcount,
                "dimensions": [round(float(d), 4) for d in obj.dimensions],
                "material_names": mat_names,
            }
        )

    preview_path_str: str | None = None
    if not args.skip_render and mesh_count > 0:
        preview_path = _render_asset_preview(out_dir, bmin, bmax, dims)
        preview_path_str = str(preview_path)

    report = {
        "import_ok": mesh_count > 0,
        "blender_version": bpy.app.version_string,
        "file_format": asset_path.suffix.lower().lstrip("."),
        "object_count": len(all_objects),
        "mesh_object_count": mesh_count,
        "animatable_part_count": len(animatable_parts),
        "material_count": len(unique_materials),
        "pbr_material_count": pbr_count,
        "is_single_mesh": is_single_mesh,
        "animation_readiness": readiness,
        "scale_warning": scale_warning,
        "recommended_strategy": strategy,
        "world_bbox_min": bmin,
        "world_bbox_max": bmax,
        "world_dimensions": dims,
        "objects_sample": objects_sample,
        "preview_image": preview_path_str,
    }
    (out_dir / "inspection.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[asset_inspector] Inspected {asset_path.name}: meshes={mesh_count}, readiness={readiness}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
