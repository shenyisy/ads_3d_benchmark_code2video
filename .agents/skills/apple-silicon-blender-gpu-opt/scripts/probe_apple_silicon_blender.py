#!/usr/bin/env python3
"""Probe Apple Silicon hardware, Blender Metal/MetalRT capabilities, and Apple VideoToolbox encoders.

Zero external dependencies (pure Python 3 stdlib). Works on M1 / M2 / M3 / M4 MacBooks & Mac Studio.

Usage:
  python3 probe_apple_silicon_blender.py
  python3 probe_apple_silicon_blender.py --blend path/to/scene.blend
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_MACOS_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
DEFAULT_LOCAL_FFMPEG = "/Users/hike/.local/bin/ffmpeg"


def _run_text(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (subprocess.SubprocessError, OSError) as exc:
        return -1, "", str(exc)


def _sysctl(key: str) -> str:
    rc, out, _ = _run_text(["sysctl", "-n", key], timeout=5)
    return out.strip() if rc == 0 else ""


def probe_hardware() -> dict[str, Any]:
    brand = _sysctl("machdep.cpu.brand_string") or platform.processor() or "Unknown"
    ncpu_raw = _sysctl("hw.ncpu")
    mem_raw = _sysctl("hw.memsize")
    cpu_cores = int(ncpu_raw) if ncpu_raw.isdigit() else (os.cpu_count() or 0)
    ram_gb = round(int(mem_raw) / (1024**3), 1) if mem_raw.isdigit() else 0.0

    m = re.search(r"\bM(\d+)\b", brand, flags=re.IGNORECASE)
    gen = int(m.group(1)) if m else None
    variant = "Base"
    for v in ("Ultra", "Max", "Pro"):
        if v.lower() in brand.lower():
            variant = v
            break

    has_hw_rt = bool(gen is not None and gen >= 3)
    if variant == "Ultra" or (variant == "Max" and (gen or 0) >= 3) or ram_gb >= 48:
        tier = "tier3_workstation"
        rec_profile = "quality"
    elif variant in ("Pro", "Max") or has_hw_rt or ram_gb >= 24:
        tier = "tier2_pro_or_hw_rt"
        rec_profile = "balanced"
    else:
        tier = "tier1_entry"
        rec_profile = "fast"

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip_brand": brand,
        "apple_silicon_gen": f"M{gen}" if gen else None,
        "chip_variant": variant if gen else None,
        "hardware_ray_tracing": has_hw_rt,
        "cpu_cores": cpu_cores,
        "unified_memory_gb": ram_gb,
        "hardware_tier": tier,
        "recommended_profile": rec_profile,
    }


def probe_ffmpeg() -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin and Path(DEFAULT_LOCAL_FFMPEG).is_file():
        ffmpeg_bin = DEFAULT_LOCAL_FFMPEG
    if not ffmpeg_bin:
        return {"available": False, "ffmpeg_bin": None, "videotoolbox_encoders": []}

    rc, out, _ = _run_text([ffmpeg_bin, "-hide_banner", "-encoders"], timeout=10)
    encoders: list[str] = []
    if rc == 0:
        for enc in ("h264_videotoolbox", "hevc_videotoolbox", "prores_videotoolbox"):
            if enc in out:
                encoders.append(enc)
    return {
        "available": True,
        "ffmpeg_bin": ffmpeg_bin,
        "videotoolbox_encoders": encoders,
    }


def resolve_blender(explicit: str | None) -> str | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return str(p) if p.is_file() else None
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    if Path(DEFAULT_MACOS_BLENDER).is_file():
        return DEFAULT_MACOS_BLENDER
    return None


def probe_blender(blender_bin: str, blend_path: str | None = None) -> dict[str, Any]:
    expr = r"""
import bpy, json, tempfile, time
from pathlib import Path

prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'
if hasattr(prefs, 'metalrt'):
    prefs.metalrt = 'ON'
prefs.refresh_devices()
devs = [{'name': d.name, 'type': d.type, 'use': d.use} for d in prefs.devices]
gpu_devs = [d for d in devs if d['type'] != 'CPU']
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
res = {
    'blender_version': bpy.app.version_string,
    'cycles_devices': devs,
    'metal_gpu_visible': len(gpu_devs) > 0,
    'metalrt_supported': hasattr(prefs, 'metalrt'),
    'gpu_oidn_supported': hasattr(scene.cycles, 'denoising_use_gpu'),
    'persistent_data_supported': hasattr(scene.render, 'use_persistent_data'),
}
print('PROBE_JSON:' + json.dumps(res))
"""
    cmd = [blender_bin, "--background", "--factory-startup", "--python-expr", expr]
    rc, out, err = _run_text(cmd, timeout=30)
    info: dict[str, Any] = {"blender_bin": blender_bin, "ok": rc == 0}
    for line in reversed(out.splitlines()):
        if line.startswith("PROBE_JSON:"):
            info.update(json.loads(line[len("PROBE_JSON:") :]))
            break
    if rc != 0:
        info["error"] = (err or out)[-300:]
        return info

    if blend_path and Path(blend_path).is_file():
        bench_expr = r"""
import bpy, json, tempfile, time
from pathlib import Path

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.use_persistent_data = True
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'
if hasattr(prefs, 'metalrt'):
    prefs.metalrt = 'ON'
prefs.refresh_devices()
gpu_devs = [d for d in prefs.devices if d.type != 'CPU']
for d in prefs.devices:
    d.use = (d.type != 'CPU')
scene.cycles.device = 'GPU' if gpu_devs else 'CPU'
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.03
scene.cycles.adaptive_min_samples = 8
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPENIMAGEDENOISE'
if hasattr(scene.cycles, 'denoising_use_gpu'):
    scene.cycles.denoising_use_gpu = (scene.cycles.device == 'GPU')
if hasattr(scene.cycles, 'denoising_input_passes'):
    scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
if hasattr(scene.cycles, 'denoising_prefilter'):
    scene.cycles.denoising_prefilter = 'FAST'
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 8
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.cycles.sample_clamp_indirect = 8.0
scene.render.image_settings.media_type = 'IMAGE'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.image_settings.compression = 0

times = []
with tempfile.TemporaryDirectory() as tmp:
    scene.render.filepath = str(Path(tmp) / 'bench.png')
    f0 = int(scene.frame_start)
    for f in (f0, min(int(scene.frame_end), f0 + 1)):
        scene.frame_set(f)
        t0 = time.monotonic()
        bpy.ops.render.render(write_still=True)
        times.append(round(time.monotonic() - t0, 2))
print('BENCH_JSON:' + json.dumps({'device': scene.cycles.device, 'frame_times_sec': times}))
"""
        brc, bout, berr = _run_text(
            [blender_bin, "-b", str(Path(blend_path).resolve()), "--python-expr", bench_expr],
            timeout=300,
        )
        for line in reversed(bout.splitlines()):
            if line.startswith("BENCH_JSON:"):
                info["benchmark"] = json.loads(line[len("BENCH_JSON:") :])
                break
        if brc != 0:
            info["benchmark_error"] = (berr or bout)[-300:]

    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Apple Silicon Blender Metal & VideoToolbox capabilities")
    parser.add_argument("--blender-bin", default=None, help="Optional path to Blender executable")
    parser.add_argument("--blend", default=None, help="Optional .blend file for 2-frame warm-cache benchmark")
    args = parser.parse_args()

    hw = probe_hardware()
    ff = probe_ffmpeg()
    blender_bin = resolve_blender(args.blender_bin)
    bl = probe_blender(blender_bin, args.blend) if blender_bin else {"ok": False, "error": "Blender not found"}

    print(json.dumps({"hardware": hw, "ffmpeg": ff, "blender": bl}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
