---
name: apple-silicon-blender-gpu-opt
description: >-
  Optimizes headless Blender 4.x/5.x GPU rendering and MP4 encoding on Apple Silicon Macs
  (M1, M2, M3, M4 Base/Pro/Max/Ultra, including MacBook Pro and Mac Studio). Use this skill
  when configuring Cycles MetalRT, Eevee raytracing, GPU OpenImageDenoise, unified-memory
  persistent data, Apple VideoToolbox hardware encoding, chip-tier render profiles, or
  debugging slow Metal shader compilation and frame times on macOS.
---

# Apple Silicon Blender GPU & VideoToolbox Optimization

This skill packages a battle-tested, 6-lever optimization workflow for Blender 4.x/5.x on Apple Silicon (`M1` / `M2` / `M3` / `M4`, including **Mac Studio Max/Ultra**). On an 8-core M1, it accelerates Cycles Metal from `6.37s/frame` to `3.68s/frame` (100% native) and `2.19s/frame` (`fast` 75%→HD), and Eevee 5.x from `5.28s/frame` to `2.83s/frame`. On **M3/M4** (which add dedicated hardware Ray Tracing cores and Dynamic Caching), the same `MetalRT=ON` pipeline unlocks native hardware RT acceleration.

## Workflow

### Step 1 — Probe Hardware & Blender Metal Capabilities
Run the bundled zero-dependency probe script to detect chip generation, hardware RT availability (`M3+`), GPU core count, unified memory, Blender Cycles `METAL` devices, `MetalRT`, and Apple VideoToolbox encoders:

```bash
python3 .agents/skills/apple-silicon-blender-gpu-opt/scripts/probe_apple_silicon_blender.py
```

Optional 2-frame warm-cache speed check against an existing `.blend`:
```bash
python3 .agents/skills/apple-silicon-blender-gpu-opt/scripts/probe_apple_silicon_blender.py \
  --blend path/to/scene.blend
```

### Step 2 — Select Chip-Tier Render Profile
Choose `fast`, `balanced`, or `quality` based on the probed Apple Silicon tier (see [Chip Tiers & Profiles](./references/chip_tiers_and_profiles.md)):
- **Tier 1 (`M1` / `M2` Base, 7–10 GPU cores, 8–16 GB)**: Use `fast` (75% internal Cycles → Lanczos upscale to target HD/FHD) for rapid lookdev/drafts, and `balanced` (100% native, 48 adaptive spp) for delivery.
- **Tier 2 (`M1/M2 Pro/Max`, `M3/M4 Base/Pro`, 10–32 GPU cores; `M3+` HW RT)**: Use `balanced` at full 100% 1080p (`MetalRT=ON`, 48–64 adaptive spp, threshold `0.020`).
- **Tier 3 (`Mac Studio M2/M3 Ultra`, `M3/M4 Max`, 32–80 GPU cores, 48–192 GB)**: Use `quality` at full 100% 1080p/4K (`MetalRT=ON` HW RT cores, 64–96 adaptive spp, threshold `0.015`, `denoising_prefilter="ACCURATE"`, dual Media Engine VideoToolbox).

### Step 3 — Apply the 6 Core Optimizations
Use the drop-in Python patterns in [Blender Metal Code Patterns](./references/blender_metal_code_patterns.md):

1. **Cycles Metal GPU-Only + Pinned `MetalRT=ON`**:
   - Select `METAL` backend, set `prefs.metalrt = "ON"` (unlocks hardware RT cores on M3/M4 and keeps kernel cache consistent on M1/M2), and enable **GPU devices only** (`d.use = (d.type != "CPU")`) so CPU tiles never stall frame completion or starve unified memory bandwidth.
   - Always fall back cleanly to `CPU` if no GPU device is exposed (e.g., inside restricted CI/sandboxes).
2. **Unified Memory Persistent Data**:
   - Set `scene.render.use_persistent_data = True` and `scene.render.use_lock_interface = True` so BVHs, meshes, shaders, and textures stay resident in unified RAM across animation frames.
3. **GPU OpenImageDenoise + Adaptive Sampling + Light-Path Pruning**:
   - Enable `cycles.use_denoising = True`, `cycles.denoiser = "OPENIMAGEDENOISE"`, `cycles.denoising_use_gpu = True`, `cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"`, `cycles.denoising_prefilter = "FAST"` (or `"ACCURATE"` on Tier 3 Ultra/Max).
   - Enable `cycles.use_adaptive_sampling = True` (`adaptive_threshold` `0.015–0.035`, `adaptive_min_samples = 8–12`) to early-stop clean backdrops (2×–4× speedup on studio/product shots).
   - Disable firefly caustics (`caustics_reflective = False`, `caustics_refractive = False`), set `sample_clamp_indirect = 8.0`, `use_light_tree = True`, and prune bounces by profile (`6/2/3/6`, `8/3/4/8`, or `12/4/6/12`).
4. **Eevee 5.x Metal Tuning**:
   - Set `eevee.ray_tracing_options.resolution_scale = "2"` (half-res denoised raytracing — ~1.87× faster than `"1"` with spatial+temporal+bilateral denoising enabled), `shadow_ray_count = 2`, `shadow_step_count = 6`, and `use_persistent_data = True`.
5. **Zero-Compression SSD Staging + Apple VideoToolbox Hardware Encoding**:
   - Render animation frames to a temp directory as `PNG` (`color_mode = "RGB"`, `compression = 0` — avoids CPU zlib deflate overhead on Apple NVMe SSDs), then encode once with `ffmpeg` using `h264_videotoolbox` (or `hevc_videotoolbox` for 4K), `-vf scale=W:H:flags=lanczos` when `scale_pct < 100`, `-pix_fmt yuv420p -movflags +faststart`, and automatic fallback to `libx264`.
6. **Observability & Telemetry**:
   - Persist `render_engine`, `render_backend`, `render_device`, `render_profile`, `render_scale_pct`, `persistent_data`, and `hardware_video_encoder` in job telemetry so regressions or silent CPU fallbacks are caught immediately.

### Step 4 — Critical Apple Silicon Pitfalls
- **185-Second Metal Shader Recompile Trap**: Toggling `prefs.metalrt` between `"AUTO"` and `"ON"` forces Blender to recompile Metal raytracing kernels (~3 minutes). Pin ONE value (`"ON"`) and **always preserve `HOME`** in child process environments so `~/Library/Caches/Blender/` kernel caches hit in `<0.5s`.
- **macOS Sandbox Hides Metal GPU**: Sandboxed subprocesses often block IOKit Metal enumeration, causing `prefs.devices` to report CPU only. Verify real GPU performance outside the sandbox, while keeping a clean CPU fallback for sandboxed unit tests.
- **CPU + GPU Hybrid Slowdown**: Never enable M1/M2/M3/M4 CPU alongside Metal GPU in Cycles; CPU tiles bottleneck the end of every frame and reduce unified memory bandwidth.
- **RGBA Bandwidth Waste**: Switch `image_settings.color_mode` from `"RGBA"` to `"RGB"` whenever alpha transparency is not needed (saves 25% pixel bandwidth & disk I/O).

### Step 5 — Verify Performance & Output Integrity
1. Confirm warm-cache frame time across at least 2 consecutive frames (frame 2+ verifies `use_persistent_data` and cached Metal kernels).
2. Validate output MP4 with `ffprobe` (`codec_name == "h264"` or `"hevc"`, exact target `width × height`, expected `nb_frames` and `r_frame_rate`).
3. Confirm telemetry reports `render_backend == "METAL"`, `render_device == "GPU"`, `persistent_data == True`, and `hardware_video_encoder == "h264_videotoolbox"`.
