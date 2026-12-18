# Apple Silicon Chip Tiers, Render Profiles & Benchmarks

## 1. Apple Silicon Hardware Tiers (M1 → M4, MacBook & Mac Studio)

| Tier | Representative Macs | GPU Architecture Highlights | Default Profile | Target Resolution & Samples |
| --- | --- | --- | --- | --- |
| **Tier 1 (Entry)** | MacBook Air/Pro **M1 / M2** (7–10 GPU cores, 8–16 GB RAM) | Unified memory, software BVH raytracing via Metal compute shaders, 1 Media Engine | `fast` (drafts) / `balanced` (delivery) | `720p` (75%→720p Lanczos in `fast`, 100% 48 adaptive spp in `balanced`) |
| **Tier 2 (Mid / HW RT)** | **M1/M2 Pro/Max** (14–32 cores), **M3/M4 Base/Pro** (10–20 cores, 16–36 GB RAM) | **M3/M4 add Hardware Ray Tracing cores + Dynamic Caching** (`MetalRT=ON` gives 2×–4× RT speedup per core) | `balanced` | `1080p` 100% native, 48–64 adaptive spp, threshold `0.020–0.025` |
| **Tier 3 (Workstation)** | **Mac Studio M2/M3 Ultra**, **M3/M4 Max** (32–80 GPU cores, 48–192 GB RAM) | Massive GPU core count + **Hardware RT (M3/M4)** + 400–800 GB/s unified bandwidth + dual VideoToolbox Media Engines | `quality` | `1080p` / `4K` 100% native, 64–96 adaptive spp, threshold `0.015`, `ACCURATE` OIDN prefilter |

> **Why M3 / M4 (especially Mac Studio M3 Max / M3 Ultra / M4 Max) shine:**
> - **Hardware Ray Tracing**: Setting `prefs.metalrt = "ON"` routes Cycles BVH traversal directly to M3/M4 hardware RT units.
> - **Dynamic Caching**: Improves GPU occupancy during complex glass/transmission/shader-heavy commercial product frames.
> - **Unified Memory Capacity (48–192 GB)**: `use_persistent_data = True` keeps multi-gigabyte 4K textures, CAD assemblies, and dense BVHs resident across hundreds of frames without VRAM OOM (unlike 16 GB cloud T4 GPUs).

---

## 2. Profile Parameter Matrix

| Parameter | `fast` | `balanced` (default) | `quality` |
| --- | --- | --- | --- |
| **Cycles `resolution_percentage`** | `75` (final → Lanczos upscale) / `100` (preview) | `100` | `100` |
| **Cycles `samples` (final / preview)** | `32` / `24` | `48` / `32` | `64` / `32` |
| **Cycles `adaptive_threshold`** | `0.035` | `0.025` (final) / `0.035` (preview) | `0.015` (final) / `0.025` (preview) |
| **Cycles `adaptive_min_samples`** | `8` | `8` | `12` |
| **Cycles `denoising_prefilter`** | `"FAST"` | `"FAST"` | `"ACCURATE"` |
| **Cycles Bounces (`max/diff/gloss/trans/transp/vol`)** | `6 / 2 / 3 / 6 / 4 / 1` | `8 / 3 / 4 / 8 / 6 / 1` | `12 / 4 / 6 / 12 / 8 / 2` |
| **Cycles Caustics / Indirect Clamp** | Off / `8.0` | Off / `8.0` | Off / `8.0` |
| **Eevee `resolution_scale`** | `"2"` | `"2"` | `"1"` |
| **Eevee `screen_trace_quality`** | `0.25` | `0.35` (final) / `0.25` (preview) | `0.50` |
| **Eevee `shadow_ray_count` / `step_count`** | `1` / `4` | `2` / `6` | `3` / `8` |
| **Eevee `taa_render_samples` (final / preview)** | `24` / `16` | `32` / `24` | `48` / `32` |
| **VideoToolbox Target Bitrate (720p / 1080p / 4K)** | `8M` / `12M` / `25M` | `8M` / `12M` / `30M` | `10M` / `16M` / `40M` |

---

## 3. Verified Empirical Benchmarks (Apple M1 8-Core GPU, 16 GB RAM, Blender 5.3.0, 1280×720 Commercial Glass Scene)

| Configuration | Frame Time (Warm Cache) | 72-Frame (3s) Total | Notes |
| --- | --- | --- | --- |
| Baseline Eevee (`res_scale="1"`, `48` spp) | `5.28s / frame` | ~6.3 min | Full-res screen tracing; visible glass refraction noise |
| Baseline Cycles Metal (no adaptive, CPU OIDN, `48` spp) | `6.37s / frame` | ~7.7 min | +187s one-time Metal kernel compile |
| **Optimized Eevee (`balanced`)** | **`2.83s / frame`** | **~3.4 min** | **1.87× faster** than baseline Eevee |
| **Optimized Cycles Metal (`balanced`, 100%)** | **`3.74s / frame`** | **~4.5 min** | **1.70× faster** than baseline Cycles; faster than baseline Eevee |
| **Optimized Cycles Metal (`fast`, 75% → 720p Lanczos + VideoToolbox)** | **`2.19s / frame`** (`2.57s/f` end-to-end incl. startup + MP4) | **~2.6 min** | **2.91× faster** than baseline Cycles; matches Colab Free Tier T4 end-to-end turnaround (0s cloud boot/upload) |
