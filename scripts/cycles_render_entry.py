"""Standalone Blender 5.3 Cycles GPU rendering entry script for Colab / offline GPU render.

Usage:
  blender -b /path/to/final.blend --python scripts/cycles_render_entry.py -- \
      --output-dir /content/frames --width 1920 --height 1080 --samples 64 \
      --skip-existing --upgrade-cycles-glass
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Blender 5.3 Cycles GPU Render Entry")
    parser.add_argument("--output-dir", required=True, help="Directory for output PNG frames")
    parser.add_argument("--width", type=int, default=1920, help="Render width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Render height (default: 1080)")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples (default: 64)")
    parser.add_argument(
        "--adaptive-threshold",
        type=float,
        default=0.015,
        help="Cycles adaptive sampling noise threshold (default: 0.015)",
    )
    parser.add_argument("--frame-start", type=int, default=None, help="Override frame_start")
    parser.add_argument("--frame-end", type=int, default=None, help="Override frame_end")
    parser.add_argument(
        "--only-frames",
        default="",
        help="Optional comma-separated frame numbers (e.g. '1,240') for fast keyframe preview",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip frames whose PNG already exists and is non-empty",
    )
    parser.add_argument(
        "--upgrade-cycles-glass",
        action="store_true",
        help="Upgrade Eevee-tuned glass/liquid/light settings for physically realistic Cycles lookdev",
    )
    return parser.parse_args(argv)


def _configure_cycles_gpu(
    scene: bpy.types.Scene,
    *,
    samples: int,
    adaptive_threshold: float,
) -> tuple[str, list[str]]:
    scene.render.engine = "CYCLES"
    cycles = scene.cycles

    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend_used = "CPU"
    enabled_devices: list[str] = []

    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "use_lock_interface"):
        scene.render.use_lock_interface = True

    for backend in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = backend
            if backend == "METAL" and hasattr(prefs, "metalrt"):
                prefs.metalrt = "ON"
            prefs.refresh_devices()
        except Exception as exc:
            print(f"[cycles_entry] Backend {backend} probe failed: {exc}")
            continue

        gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
        if gpu_devs:
            for d in prefs.devices:
                d.use = d.type != "CPU"
                if d.use:
                    enabled_devices.append(f"{d.name} ({d.type})")
            backend_used = backend
            break

    if enabled_devices:
        cycles.device = "GPU"
    else:
        raise RuntimeError(
            "No OptiX/CUDA GPU device available for Cycles rendering! "
            "Ensure Colab runtime is set to T4 GPU (not CPU)."
        )

    cycles.samples = max(8, int(samples))
    if hasattr(cycles, "use_adaptive_sampling"):
        cycles.use_adaptive_sampling = True
    if hasattr(cycles, "adaptive_threshold"):
        cycles.adaptive_threshold = float(adaptive_threshold)

    if hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = True
    if hasattr(cycles, "denoising_prefilter"):
        cycles.denoising_prefilter = "FAST"
    if hasattr(cycles, "denoiser"):
        denoiser_items = {
            e.identifier for e in cycles.bl_rna.properties["denoiser"].enum_items
        }
        if backend_used == "OPTIX" and "OPTIX" in denoiser_items:
            cycles.denoiser = "OPTIX"
        elif "OPENIMAGEDENOISE" in denoiser_items:
            cycles.denoiser = "OPENIMAGEDENOISE"
        elif denoiser_items:
            cycles.denoiser = next(iter(denoiser_items))

    # Clean glass path-tracing bounces
    bounce_settings = {
        "max_bounces": 12,
        "diffuse_bounces": 4,
        "glossy_bounces": 6,
        "transmission_bounces": 12,
        "transparent_max_bounces": 8,
        "volume_bounces": 2,
        "caustics_reflective": False,
        "caustics_refractive": False,
        "sample_clamp_indirect": 8.0,
    }
    for attr, val in bounce_settings.items():
        if hasattr(cycles, attr):
            setattr(cycles, attr, val)

    return backend_used, enabled_devices


def _upgrade_materials_and_lights_for_cycles() -> None:
    """Restore physical glass IOR, translucent liquid absorption, and studio light shadows."""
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

        # Restore realistic crystal glass IOR (Eevee scenes sometimes lower IOR to ~1.03)
        if tw_in is not None and float(tw_in.default_value) > 0.3:
            if ior_in is not None and float(ior_in.default_value) < 1.3:
                ior_in.default_value = 1.50
            if rough_in is not None and float(rough_in.default_value) > 0.015:
                rough_in.default_value = 0.01
            if "glass" in mat_name_l and "tube" not in mat_name_l:
                base_in = bsdf.inputs.get("Base Color")
                if base_in is not None and not base_in.is_linked:
                    base_in.default_value = (0.985, 0.86, 0.62, 1.0)

        # Upgrade opaque/emissive Eevee liquid core to true translucent cognac-amber liquid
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


def main() -> int:
    args = _parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    if args.upgrade_cycles_glass:
        _upgrade_materials_and_lights_for_cycles()
        print("[cycles_entry] Upgraded glass/liquid materials and light shadows for Cycles.")

    backend, devices = _configure_cycles_gpu(
        scene,
        samples=args.samples,
        adaptive_threshold=args.adaptive_threshold,
    )
    print(
        f"[cycles_entry] Cycles configured: backend={backend}, devices={devices}, "
        f"samples={scene.cycles.samples}, adaptive_threshold={args.adaptive_threshold}"
    )

    scene.render.resolution_x = max(64, int(args.width))
    scene.render.resolution_y = max(64, int(args.height))
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.render.image_settings, "color_mode"):
        scene.render.image_settings.color_mode = "RGB"

    f_start = args.frame_start if args.frame_start is not None else int(scene.frame_start)
    f_end = args.frame_end if args.frame_end is not None else int(scene.frame_end)

    if args.only_frames.strip():
        frames = [int(tok.strip()) for tok in args.only_frames.split(",") if tok.strip()]
    else:
        frames = list(range(f_start, f_end + 1))

    total = len(frames)
    t_all = time.monotonic()
    rendered = 0
    skipped = 0

    for idx, frame in enumerate(frames, start=1):
        out_path = out_dir / f"frame_{frame:04d}.png"
        if args.skip_existing and out_path.is_file() and out_path.stat().st_size > 1024:
            skipped += 1
            continue

        t0 = time.monotonic()
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        dt = time.monotonic() - t0
        rendered += 1
        if idx == 1 or idx % 10 == 0 or idx == total:
            elapsed = time.monotonic() - t_all
            avg = elapsed / max(1, rendered)
            eta = avg * max(0, total - idx)
            print(
                f"[cycles_entry] [{idx}/{total}] frame={frame:04d} ({dt:.2f}s) | "
                f"rendered={rendered}, skipped={skipped}, elapsed={elapsed:.1f}s, eta={eta:.1f}s",
                flush=True,
            )

    total_elapsed = time.monotonic() - t_all
    print(
        f"[cycles_entry] DONE: total={total}, rendered={rendered}, skipped={skipped}, "
        f"elapsed={total_elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
