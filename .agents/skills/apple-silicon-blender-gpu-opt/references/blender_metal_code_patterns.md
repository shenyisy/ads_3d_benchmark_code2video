# Production Blender Metal & Apple VideoToolbox Code Patterns

Drop-in Python patterns tested on Blender 5.3.0 / macOS Apple Silicon (portable to Blender 4.2+ and cross-platform CUDA/OptiX/CPU fallbacks).

---

## 1. Cycles Metal GPU + MetalRT + GPU OIDN + Adaptive Sampling

```python
import os
import bpy

def configure_cycles_apple_silicon(
    scene: bpy.types.Scene,
    *,
    profile: str = "balanced",  # "fast" | "balanced" | "quality"
    is_final: bool = True,
    metalrt: str = "ON",
) -> dict:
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
                if backend == "METAL" and hasattr(prefs, "metalrt") and metalrt in ("ON", "OFF", "AUTO"):
                    prefs.metalrt = metalrt
                prefs.refresh_devices()
            except Exception:
                continue
            gpu_devices = [d for d in prefs.devices if d.type != "CPU"]
            if gpu_devices:
                # GPU-only: never mix Apple Silicon CPU with Metal GPU (prevents tail tile stalls)
                for d in prefs.devices:
                    d.use = d.type != "CPU"
                    if d.use:
                        enabled_devices.append(f"{d.name} ({d.type})")
                backend_used = backend
                break
        cycles.device = "GPU" if enabled_devices else "CPU"
    except Exception:
        cycles.device = "CPU"

    # Metal GPU OpenImageDenoise
    cycles.use_denoising = True
    cycles.denoiser = "OPTIX" if backend_used == "OPTIX" else "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = (cycles.device == "GPU")
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cycles, "denoising_prefilter"):
        cycles.denoising_prefilter = "ACCURATE" if profile == "quality" else "FAST"

    # Adaptive sampling + pruned light paths
    profiles = {
        "fast":     (75 if is_final else 100, 32 if is_final else 24, 0.035, 8,  (6,  2, 3, 6,  4, 1)),
        "balanced": (100,                     48 if is_final else 32, 0.025 if is_final else 0.035, 8,  (8,  3, 4, 8,  6, 1)),
        "quality":  (100,                     64 if is_final else 32, 0.015 if is_final else 0.025, 12, (12, 4, 6, 12, 8, 2)),
    }
    scale_pct, samples, threshold, min_spp, (mb, db, gb, tb, trb, vb) = profiles.get(profile, profiles["balanced"])

    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = threshold
    cycles.adaptive_min_samples = min_spp
    cycles.max_bounces = mb
    cycles.diffuse_bounces = db
    cycles.glossy_bounces = gb
    cycles.transmission_bounces = tb
    cycles.transparent_max_bounces = trb
    cycles.volume_bounces = vb
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 8.0
    if hasattr(cycles, "use_light_tree"):
        cycles.use_light_tree = True

    return {
        "render_backend": backend_used,
        "render_device": cycles.device,
        "render_devices": enabled_devices,
        "render_profile": profile,
        "render_scale_pct": scale_pct,
        "persistent_data": bool(getattr(scene.render, "use_persistent_data", False)),
    }
```

---

## 2. Eevee 5.x Metal Tuning (Half-Res Denoised Raytracing)

```python
def configure_eevee_apple_silicon(scene: bpy.types.Scene, *, profile: str = "balanced", is_final: bool = True) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "use_lock_interface"):
        scene.render.use_lock_interface = True

    eevee = scene.eevee
    eevee.use_raytracing = True
    rto = eevee.ray_tracing_options
    rto.resolution_scale = "1" if profile == "quality" else "2"  # "2" = ~1.87x faster on M1
    rto.use_denoise = True
    rto.denoise_spatial = True
    rto.denoise_temporal = True
    rto.denoise_bilateral = True
    rto.screen_trace_quality = 0.5 if profile == "quality" else (0.35 if is_final else 0.25)

    eevee.shadow_ray_count = 3 if (profile == "quality" and is_final) else (1 if profile == "fast" else 2)
    eevee.shadow_step_count = 8 if profile == "quality" else (4 if profile == "fast" else 6)
    eevee.shadow_resolution_scale = 1.0
    eevee.taa_render_samples = {"fast": 24, "balanced": 32, "quality": 48}.get(profile, 32)
```

---

## 3. Zero-Compression RGB PNG Staging + Apple VideoToolbox Hardware MP4

```python
import subprocess
import sys
import tempfile
from pathlib import Path

def supports_videotoolbox(ffmpeg_bin: str) -> bool:
    if sys.platform != "darwin":
        return False
    proc = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
    return proc.returncode == 0 and "h264_videotoolbox" in (proc.stdout or "")

def render_and_encode_videotoolbox(
    scene: bpy.types.Scene,
    mp4_path: Path,
    ffmpeg_bin: str,
    *,
    scale_pct: int = 100,
    codec: str = "h264_videotoolbox",  # or "hevc_videotoolbox" for 4K
) -> str:
    target_w, target_h = int(scene.render.resolution_x), int(scene.render.resolution_y)
    fps, f_start = int(scene.render.fps), int(scene.frame_start)

    scene.render.resolution_percentage = scale_pct
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 0  # Zero CPU deflate overhead on NVMe SSD

    vf_args = ["-vf", f"scale={target_w}:{target_h}:flags=lanczos"] if scale_pct < 100 else []
    bitrate = "30M" if (target_w * target_h) >= (3840 * 2160) else ("12M" if (target_w * target_h) >= (1920 * 1080) else "8M")

    with tempfile.TemporaryDirectory(prefix="blender_frames_") as tmp:
        frames_dir = Path(tmp)
        scene.render.filepath = str(frames_dir / "frame_")
        bpy.ops.render.render(animation=True)

        cmd = [
            ffmpeg_bin, "-y",
            "-framerate", str(fps),
            "-start_number", str(f_start),
            "-i", str(frames_dir / "frame_%04d.png"),
            *vf_args,
            "-c:v", codec,
            "-b:v", bitrate,
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode == 0 and mp4_path.is_file() and mp4_path.stat().st_size > 1024:
            return codec

        # Clean fallback to software libx264
        sw_cmd = [
            ffmpeg_bin, "-y", "-framerate", str(fps), "-start_number", str(f_start),
            "-i", str(frames_dir / "frame_%04d.png"), *vf_args,
            "-c:v", "libx264", "-crf", "17", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path),
        ]
        subprocess.run(sw_cmd, check=True, capture_output=True, text=True, timeout=180)
        return "libx264"
```

---

## 4. Subprocess Environment Allowlist Rule

When spawning Blender in a sandboxed/clean subprocess environment, **ALWAYS include `HOME`** so Blender reuses `~/Library/Caches/Blender/` Metal shader binaries instead of recompiling for ~3 minutes:

```python
ALLOWED_ENV_KEYS = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")
```
