"""Open-Source VBench / VBench++ Standard Video Evaluation Engine (L2.5).

Evaluates generated commercial MP4 videos across 7 core VBench custom_input dimensions
plus VBench++ reference-image subject consistency (`i2v_subject`):
  1. subject_consistency    (DINO / foreground temporal identity)
  2. background_consistency (CLIP / studio backdrop temporal stability)
  3. temporal_flickering    (L1 inter-frame anti-flicker stability)
  4. motion_smoothness      (AMT / 2nd-order temporal smoothness)
  5. dynamic_degree         (RAFT / pixel motion amplitude)
  6. aesthetic_quality      (LAION-Aesthetic / framing contrast & color harmony)
  7. imaging_quality        (MUSIQ / sharpness, grain-noise & exposure range)
  8. i2v_subject            (VBench++ DINO / multi-scale HSV+edge reference similarity)

Supports two backends:
  - `vbench_official`: Official Vchitect/VBench & VBenchI2V via isolated Python 3.11 venv
    (`VBENCH_PYTHON_BIN` or `.venv-vbench/bin/python`, Apple MPS / CUDA / CPU).
  - `builtin_vbench_lite`: Fast, zero-extra-dependency deterministic VBench-protocol evaluator
    powered by `ffmpeg` RGB24 frame decoding (runs in ~1–3s on Apple M1).
"""

from __future__ import annotations

import colorsys
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import blender_tools, colab_cli_runner, telemetry_otel

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_FFMPEG = "/Users/hike/.local/bin/ffmpeg"
DEFAULT_VBENCH_VENV_PY = PROJECT_ROOT / ".venv-vbench" / "bin" / "python"
VBENCH_PASS_THRESHOLD = 0.70

VBENCH_INSTALL_CMD = (
    "uv venv --python 3.11 .venv-vbench && "
    "uv pip install --python .venv-vbench/bin/python eva-decord vbench"
)

VBENCH_DIMENSIONS: list[dict[str, Any]] = [
    {
        "key": "subject_consistency",
        "label": "Subject Consistency",
        "group": "temporal",
        "weight": 0.15,
        "threshold": 0.75,
        "official_model": "DINOv1 ViT-B/16",
        "lite_method": "Center-weighted RGB+edge histogram cosine similarity across frames",
        "description": "Measures whether the foreground commercial product maintains consistent identity and shading across frames.",
    },
    {
        "key": "background_consistency",
        "label": "Background Consistency",
        "group": "temporal",
        "weight": 0.10,
        "threshold": 0.75,
        "official_model": "CLIP ViT-B/32",
        "lite_method": "Outer-perimeter studio backdrop luminance & chroma cosine stability",
        "description": "Measures whether the studio backdrop and floor remain stable without sudden tonal shifts.",
    },
    {
        "key": "temporal_flickering",
        "label": "Temporal Flickering",
        "group": "temporal",
        "weight": 0.12,
        "threshold": 0.85,
        "official_model": "VBench L1 Static-Frame Stability",
        "lite_method": "L1 inter-frame anti-flicker stability on low-motion pixels",
        "description": "Detects temporal luminance/color flicker (e.g. Eevee/Cycles denoiser shimmer).",
    },
    {
        "key": "motion_smoothness",
        "label": "Motion Smoothness",
        "group": "motion",
        "weight": 0.13,
        "threshold": 0.75,
        "official_model": "AMT Frame Interpolation Prior",
        "lite_method": "2nd-order temporal interpolation residual normalized by 1st-order motion",
        "description": "Evaluates camera orbit, push-in, and mechanical reveal trajectory smoothness.",
    },
    {
        "key": "dynamic_degree",
        "label": "Dynamic Degree",
        "group": "motion",
        "weight": 0.10,
        "threshold": 0.25,
        "official_model": "RAFT Optical Flow Magnitude",
        "lite_method": "Inter-frame pixel displacement & active-motion region energy",
        "description": "Verifies genuine camera/product motion and guards against static or near-frozen renders.",
    },
    {
        "key": "aesthetic_quality",
        "label": "Aesthetic Quality",
        "group": "quality",
        "weight": 0.12,
        "threshold": 0.55,
        "official_model": "LAION Aesthetic Predictor v2",
        "lite_method": "Center-vs-backdrop separation, tonal contrast & HSV color harmony",
        "description": "Assesses commercial framing balance, subject-ground contrast, and studio color harmony.",
    },
    {
        "key": "imaging_quality",
        "label": "Imaging Quality",
        "group": "quality",
        "weight": 0.13,
        "threshold": 0.60,
        "official_model": "MUSIQ (SPAQ)",
        "lite_method": "Edge sharpness, speckle/grain noise penalty & highlight/shadow dynamic range",
        "description": "Measures clarity, glass/refraction grain noise, and absence of blown highlights or crushed shadows.",
    },
    {
        "key": "i2v_subject",
        "label": "Reference Subject Fidelity (VBench++)",
        "group": "reference",
        "weight": 0.15,
        "threshold": 0.55,
        "official_model": "VBench++ I2V DINOv1",
        "lite_method": "Multi-scale HSV palette & edge-profile cosine similarity vs reference image(s)",
        "description": "Compares rendered video frames directly against attached commercial product reference image(s).",
    },
]

_DIM_MAP: dict[str, dict[str, Any]] = {d["key"]: d for d in VBENCH_DIMENSIONS}
ALL_DIMENSION_KEYS: list[str] = [d["key"] for d in VBENCH_DIMENSIONS]


def resolve_ffmpeg_bin() -> str | None:
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    local = Path(DEFAULT_LOCAL_FFMPEG)
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return None


def _probe_python_has_vbench(python_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [python_bin, "-c", "import vbench; print('OK')"],
            capture_output=True,
            text=True,
            timeout=8,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode == 0 and "OK" in (proc.stdout or "")
    except (subprocess.SubprocessError, OSError):
        return False


def resolve_vbench_python() -> str | None:
    """Locate a Python interpreter with official `vbench` installed."""
    candidates: list[str] = []
    env_py = (os.getenv("VBENCH_PYTHON_BIN") or "").strip()
    if env_py:
        candidates.append(str(Path(env_py).expanduser().resolve()))
    if DEFAULT_VBENCH_VENV_PY.is_file():
        candidates.append(str(DEFAULT_VBENCH_VENV_PY))
    candidates.append(sys.executable)

    seen: set[str] = set()
    for py in candidates:
        if py in seen or not Path(py).is_file():
            continue
        seen.add(py)
        if _probe_python_has_vbench(py):
            return py
    return None


def check_video_benchmark_status() -> dict[str, Any]:
    """Return installed backend availability (Local M1 GPU, Colab Free Tier T4 GPU, Fast Lite), dimensions & setup."""
    ffmpeg_bin = resolve_ffmpeg_bin()
    vbench_py = resolve_vbench_python()
    official_ok = vbench_py is not None
    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    colab_status = colab_cli_runner.check_colab_cli_status()
    colab_t4_ok = bool(colab_status.get("installed") and colab_status.get("authenticated"))

    return {
        "official_vbench_available": official_ok,
        "vbench_python_bin": vbench_py,
        "local_m1_gpu_available": is_apple_silicon,
        "local_vbench_device": "mps" if is_apple_silicon else "cuda_or_cpu",
        "colab_cli_installed": bool(colab_status.get("installed")),
        "colab_cli_authenticated": bool(colab_status.get("authenticated")),
        "colab_t4_available": colab_t4_ok,
        "builtin_available": ffmpeg_bin is not None,
        "ffmpeg_bin": ffmpeg_bin,
        "recommended_backend": (
            "vbench_local_m1"
            if official_ok
            else ("vbench_colab_t4" if colab_t4_ok else "builtin_vbench_lite")
        ),
        "pass_threshold": VBENCH_PASS_THRESHOLD,
        "dimensions": VBENCH_DIMENSIONS,
        "install_command": VBENCH_INSTALL_CMD,
        "backends": [
            {
                "key": "vbench_local_m1",
                "label": "Local M1 GPU · Official VBench (PyTorch MPS)",
                "available": official_ok,
                "gpu_mode": "local_m1_mps" if is_apple_silicon else "local_gpu_or_cpu",
            },
            {
                "key": "vbench_colab_t4",
                "label": "Colab Free Tier · T4 GPU Official VBench (Auto Push)",
                "available": colab_t4_ok,
                "gpu_mode": "colab_free_tier_t4_cuda",
            },
            {
                "key": "builtin_vbench_lite",
                "label": "Fast Local VBench-Lite (~0.4s, No GPU)",
                "available": ffmpeg_bin is not None,
                "gpu_mode": "cpu_ffmpeg",
            },
        ],
    }


def _extract_rgb_frames_ffmpeg(
    media_path: Path,
    *,
    width: int,
    height: int,
    max_frames: int = 20,
    is_image: bool = False,
) -> list[bytes]:
    """Decode evenly spaced RGB24 frames via ffmpeg without Pillow/OpenCV."""
    ffmpeg_bin = resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found; cannot decode video frames for VBench evaluation.")

    frame_size = width * height * 3
    if is_image:
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vf",
            f"scale={width}:{height}:flags=bilinear",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    else:
        meta = blender_tools.probe_mp4_metadata(media_path) or {}
        duration = float(meta.get("duration") or 0.0)
        if duration > 0.2:
            target_fps = max(0.5, min(8.0, float(max_frames) / duration))
            vf = f"fps={target_fps:.3f},scale={width}:{height}:flags=bilinear"
        else:
            vf = f"scale={width}:{height}:flags=bilinear"
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vf",
            vf,
            "-frames:v",
            str(max_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]

    proc = subprocess.run(cmd, capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg frame decode failed for {media_path.name}: {err[:300]}")

    raw = proc.stdout or b""
    n_frames = len(raw) // frame_size
    if n_frames <= 0:
        raise RuntimeError(f"ffmpeg decoded 0 frames from {media_path.name}.")
    return [raw[i * frame_size : (i + 1) * frame_size] for i in range(n_frames)]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, float(v))), 4)


def _region_feature_hist(
    frame: bytes,
    w: int,
    h: int,
    *,
    center: bool,
    step: int = 2,
) -> list[float]:
    """Compute a compact 36-bin RGB + luminance-gradient feature histogram for center or border region."""
    bins = [0.0] * 36  # 8 R + 8 G + 8 B + 8 Luma + 4 gradient bins
    x0, x1 = int(w * 0.2), int(w * 0.8)
    y0, y1 = int(h * 0.2), int(h * 0.8)
    row_stride = w * 3

    for y in range(1, h - 1, step):
        in_y = y0 <= y < y1
        row_off = y * row_stride
        for x in range(1, w - 1, step):
            in_center = in_y and (x0 <= x < x1)
            if in_center != center:
                continue
            idx = row_off + x * 3
            r = frame[idx]
            g = frame[idx + 1]
            b = frame[idx + 2]
            luma = (54 * r + 183 * g + 19 * b) >> 8
            bins[r >> 5] += 1.0
            bins[8 + (g >> 5)] += 1.0
            bins[16 + (b >> 5)] += 1.0
            bins[24 + (luma >> 5)] += 1.0

            # Horizontal gradient magnitude
            idx_r = idx + 3
            luma_r = (54 * frame[idx_r] + 183 * frame[idx_r + 1] + 19 * frame[idx_r + 2]) >> 8
            grad = abs(luma_r - luma)
            bins[32 + min(3, grad >> 5)] += 1.0

    return bins


def _hsv_edge_signature(frame: bytes, w: int, h: int, *, step: int = 2) -> list[float]:
    """Compute HSV hue/saturation/value + spatial edge signature for reference-image matching."""
    sig = [0.0] * 32  # 12 hue + 6 sat + 6 val + 8 spatial edge energy
    x0, x1 = int(w * 0.12), int(w * 0.88)
    y0, y1 = int(h * 0.12), int(h * 0.88)
    row_stride = w * 3
    for y in range(max(1, y0), min(h - 1, y1), step):
        row_off = y * row_stride
        band = min(7, int(((y - y0) / max(1, y1 - y0)) * 8))
        for x in range(max(1, x0), min(w - 1, x1), step):
            idx = row_off + x * 3
            r = frame[idx] / 255.0
            g = frame[idx + 1] / 255.0
            b = frame[idx + 2] / 255.0
            hv, sv, vv = colorsys.rgb_to_hsv(r, g, b)
            if sv > 0.08 and vv > 0.05:
                sig[min(11, int(hv * 12))] += 1.0
            sig[12 + min(5, int(sv * 6))] += 1.0
            sig[18 + min(5, int(vv * 6))] += 1.0
            dr = abs(frame[idx + 3] - frame[idx]) + abs(frame[idx + row_stride] - frame[idx])
            sig[24 + band] += dr / 255.0
    return sig


def _run_builtin_vbench_lite(
    video_path: Path,
    reference_image_paths: list[Path],
    dimensions: list[str],
) -> dict[str, dict[str, Any]]:
    """Fast, deterministic VBench-protocol evaluator using ffmpeg RGB24 decoding."""
    w_s, h_s = 160, 90
    frames_small = _extract_rgb_frames_ffmpeg(video_path, width=w_s, height=h_s, max_frames=20)
    n = len(frames_small)

    results: dict[str, dict[str, Any]] = {}

    if "subject_consistency" in dimensions:
        if n < 2:
            sc = 1.0
        else:
            hists = [_region_feature_hist(f, w_s, h_s, center=True, step=2) for f in frames_small]
            adj = [_cosine_sim(hists[i], hists[i + 1]) for i in range(n - 1)]
            anc = [_cosine_sim(hists[0], hists[i]) for i in range(1, n)]
            sc = 0.65 * (sum(adj) / len(adj)) + 0.35 * (sum(anc) / len(anc))
        results["subject_consistency"] = {
            "score": _clamp01(sc),
            "note": f"Evaluated across {n} sampled frames (center subject stability).",
        }

    if "background_consistency" in dimensions:
        if n < 2:
            bc = 1.0
        else:
            hists = [_region_feature_hist(f, w_s, h_s, center=False, step=2) for f in frames_small]
            adj = [_cosine_sim(hists[i], hists[i + 1]) for i in range(n - 1)]
            anc = [_cosine_sim(hists[0], hists[i]) for i in range(1, n)]
            bc = 0.6 * (sum(adj) / len(adj)) + 0.4 * (sum(anc) / len(anc))
        results["background_consistency"] = {
            "score": _clamp01(bc),
            "note": f"Evaluated outer studio backdrop across {n} frames.",
        }

    # Pre-sample subsampled luma arrays for temporal_flickering, motion_smoothness, dynamic_degree
    need_motion_metrics = any(
        d in dimensions for d in ("temporal_flickering", "motion_smoothness", "dynamic_degree")
    )
    if need_motion_metrics:
        stride_bytes = 6  # sample every 2nd pixel (3 bytes * 2)
        luma_frames: list[list[int]] = []
        for f in frames_small:
            lf = [
                (54 * f[i] + 183 * f[i + 1] + 19 * f[i + 2]) >> 8
                for i in range(0, len(f) - 2, stride_bytes)
            ]
            luma_frames.append(lf)

        pair_diffs: list[float] = []
        active_ratios: list[float] = []
        quiet_diffs: list[float] = []
        for t in range(n - 1):
            a = luma_frames[t]
            b = luma_frames[t + 1]
            total_d = 0
            active = 0
            quiet_sum = 0
            quiet_cnt = 0
            for x, y in zip(a, b):
                d = abs(x - y)
                total_d += d
                if d >= 10:
                    active += 1
                elif d <= 18:
                    quiet_sum += d
                    quiet_cnt += 1
            denom = max(1, len(a))
            pair_diffs.append(total_d / (denom * 255.0))
            active_ratios.append(active / denom)
            if quiet_cnt > 0:
                quiet_diffs.append(quiet_sum / (quiet_cnt * 255.0))

        if "temporal_flickering" in dimensions:
            if not quiet_diffs:
                tf = 1.0 if n < 2 else max(0.0, 1.0 - (sum(pair_diffs) / max(1, len(pair_diffs))) * 3.0)
            else:
                mean_quiet = sum(quiet_diffs) / len(quiet_diffs)
                tf = 1.0 - min(1.0, mean_quiet * 5.0)
            results["temporal_flickering"] = {
                "score": _clamp01(tf),
                "note": f"Low-motion inter-frame stability across {max(0, n - 1)} frame pairs.",
            }

        if "motion_smoothness" in dimensions:
            if n < 3:
                ms = 0.85
            else:
                ratios: list[float] = []
                for t in range(1, n - 1):
                    f_prev = luma_frames[t - 1]
                    f_cur = luma_frames[t]
                    f_next = luma_frames[t + 1]
                    sec_sum = 0.0
                    first_sum = 0.0
                    for p0, p1, p2 in zip(f_prev, f_cur, f_next):
                        sec_sum += abs(p1 - 0.5 * (p0 + p2))
                        first_sum += 0.5 * (abs(p1 - p0) + abs(p2 - p1))
                    if first_sum > 1e-3:
                        ratios.append(sec_sum / first_sum)
                if not ratios:
                    ms = 1.0
                else:
                    avg_ratio = sum(ratios) / len(ratios)
                    ms = 1.0 - min(1.0, avg_ratio * 0.85)
            results["motion_smoothness"] = {
                "score": _clamp01(ms),
                "note": f"2nd-order temporal smoothness across {max(0, n - 2)} frame triplets.",
            }

        if "dynamic_degree" in dimensions:
            if not pair_diffs:
                dd = 0.0
            else:
                mean_diff = sum(pair_diffs) / len(pair_diffs)
                mean_active = sum(active_ratios) / len(active_ratios)
                # Map realistic 3D studio orbit/push-in motion (mean_diff ~0.015–0.08, active ~5–45%) to [0, 1]
                amp_score = min(1.0, mean_diff / 0.045)
                act_score = min(1.0, mean_active / 0.25)
                dd = 0.55 * amp_score + 0.45 * act_score
            results["dynamic_degree"] = {
                "score": _clamp01(dd),
                "note": f"Mean pixel motion delta={round(sum(pair_diffs)/max(1,len(pair_diffs)), 4)}, active area={round(100.0*sum(active_ratios)/max(1,len(active_ratios)), 1)}%.",
            }

    if "aesthetic_quality" in dimensions or "imaging_quality" in dimensions:
        w_q, h_q = 320, 180
        frames_q = _extract_rgb_frames_ffmpeg(video_path, width=w_q, height=h_q, max_frames=8)
        aes_scores: list[float] = []
        img_scores: list[float] = []
        row_stride = w_q * 3

        for fq in frames_q:
            # Sample grid for exposure, contrast, sharpness, speckle grain, and center separation
            lumas: list[float] = []
            center_lumas: list[float] = []
            border_lumas: list[float] = []
            sats: list[float] = []
            edge_sum = 0.0
            grain_sum = 0.0
            clip_cnt = 0
            crush_cnt = 0
            px_cnt = 0
            x0, x1 = int(w_q * 0.22), int(w_q * 0.78)
            y0, y1 = int(h_q * 0.22), int(h_q * 0.78)

            for y in range(2, h_q - 2, 3):
                row_off = y * row_stride
                for x in range(2, w_q - 2, 3):
                    idx = row_off + x * 3
                    r, g, b = fq[idx], fq[idx + 1], fq[idx + 2]
                    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
                    lumas.append(luma)
                    if x0 <= x < x1 and y0 <= y < y1:
                        center_lumas.append(luma)
                    else:
                        border_lumas.append(luma)
                    mx = max(r, g, b)
                    mn = min(r, g, b)
                    sats.append((mx - mn) / mx if mx > 0 else 0.0)
                    if luma > 0.98:
                        clip_cnt += 1
                    elif luma < 0.02:
                        crush_cnt += 1

                    # Laplacian sharpness & local speckle residual
                    l_left = (54 * fq[idx - 3] + 183 * fq[idx - 2] + 19 * fq[idx - 1]) / 65280.0
                    l_right = (54 * fq[idx + 3] + 183 * fq[idx + 4] + 19 * fq[idx + 5]) / 65280.0
                    l_up = (54 * fq[idx - row_stride] + 183 * fq[idx - row_stride + 1] + 19 * fq[idx - row_stride + 2]) / 65280.0
                    l_dn = (54 * fq[idx + row_stride] + 183 * fq[idx + row_stride + 1] + 19 * fq[idx + row_stride + 2]) / 65280.0
                    lap = abs(4.0 * luma - (l_left + l_right + l_up + l_dn))
                    grad_mag = abs(l_right - l_left) + abs(l_dn - l_up)
                    edge_sum += grad_mag
                    # High Laplacian with low directional gradient indicates speckled noise/grain
                    if lap > 0.04 and grad_mag < 0.06:
                        grain_sum += lap
                    px_cnt += 1

            denom = max(1, px_cnt)
            mean_l = sum(lumas) / denom
            std_l = math.sqrt(sum((v - mean_l) ** 2 for v in lumas) / denom)
            clip_r = clip_cnt / denom
            crush_r = crush_cnt / denom
            mean_sat = sum(sats) / denom
            mean_edge = edge_sum / denom
            mean_grain = grain_sum / denom

            c_mean = sum(center_lumas) / max(1, len(center_lumas))
            b_mean = sum(border_lumas) / max(1, len(border_lumas))
            separation = min(1.0, abs(c_mean - b_mean) / 0.25)

            # Aesthetic: tonal contrast (ideal std 0.14–0.32), subject-ground separation, saturation harmony
            contrast_score = max(0.0, 1.0 - abs(std_l - 0.22) / 0.22)
            sat_score = max(0.0, 1.0 - abs(mean_sat - 0.28) / 0.40)
            exp_balance = max(0.0, 1.0 - max(0.0, clip_r - 0.03) * 4.0 - max(0.0, crush_r - 0.55) * 2.0)
            aes_scores.append(0.35 * contrast_score + 0.30 * separation + 0.20 * sat_score + 0.15 * exp_balance)

            # Imaging quality: sharpness + anti-grain + clean dynamic range
            sharp_score = min(1.0, mean_edge / 0.07)
            grain_score = max(0.0, 1.0 - mean_grain * 18.0)
            img_scores.append(0.40 * sharp_score + 0.35 * grain_score + 0.25 * exp_balance)

        if "aesthetic_quality" in dimensions:
            results["aesthetic_quality"] = {
                "score": _clamp01(sum(aes_scores) / max(1, len(aes_scores))),
                "note": f"Evaluated framing separation, contrast & color harmony on {len(frames_q)} frames.",
            }
        if "imaging_quality" in dimensions:
            results["imaging_quality"] = {
                "score": _clamp01(sum(img_scores) / max(1, len(img_scores))),
                "note": f"Evaluated sharpness, refraction grain & clipping on {len(frames_q)} frames.",
            }

    if "i2v_subject" in dimensions:
        valid_refs = [p for p in reference_image_paths if p.is_file()]
        if valid_refs:
            ref_sigs: list[list[float]] = []
            for rp in valid_refs[:3]:
                try:
                    rf = _extract_rgb_frames_ffmpeg(rp, width=w_s, height=h_s, max_frames=1, is_image=True)
                    if rf:
                        ref_sigs.append(_hsv_edge_signature(rf[0], w_s, h_s, step=2))
                except Exception:
                    continue
            if ref_sigs:
                sample_idxs = sorted({0, n // 2, n - 1}) if n >= 3 else list(range(n))
                frame_sigs = [_hsv_edge_signature(frames_small[i], w_s, h_s, step=2) for i in sample_idxs]
                sims = [max(_cosine_sim(fs, rs) for rs in ref_sigs) for fs in frame_sigs]
                results["i2v_subject"] = {
                    "score": _clamp01(sum(sims) / max(1, len(sims))),
                    "note": f"Compared {len(sample_idxs)} video keyframes against {len(ref_sigs)} reference image(s).",
                }
            else:
                results["i2v_subject"] = {
                    "score": None,
                    "skipped": True,
                    "note": "Reference image(s) could not be decoded.",
                }
        else:
            results["i2v_subject"] = {
                "score": None,
                "skipped": True,
                "note": "No reference images attached to this job (skipped).",
            }

    return results


def _run_official_vbench(
    vbench_python: str,
    video_path: Path,
    reference_image_paths: list[Path],
    dimensions: list[str],
    prefer_device: str = "auto",
) -> tuple[dict[str, dict[str, Any]], str]:
    """Run official Vchitect/VBench (`custom_input`) and VBenchI2V locally (M1 MPS / CUDA / CPU)."""
    std_dims = [d for d in dimensions if d != "i2v_subject"]
    want_i2v = "i2v_subject" in dimensions and any(p.is_file() for p in reference_image_paths)

    driver = r"""
import json, sys
from pathlib import Path
import torch

video_dir = sys.argv[1]
out_dir = sys.argv[2]
std_dims = json.loads(sys.argv[3])
ref_dir = sys.argv[4]
want_i2v = sys.argv[5] == "1"
prefer_device = sys.argv[6]

if prefer_device == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
scores = {}

if std_dims:
    from vbench import VBench
    vb = VBench(device, None, out_dir)
    vb.evaluate(videos_path=video_dir, name="eval_std", dimension_list=std_dims, mode="custom_input")
    res_file = Path(out_dir) / "eval_std_eval_results.json"
    if res_file.is_file():
        raw = json.loads(res_file.read_text(encoding="utf-8"))
        for dim, val in raw.items():
            score = float(val[0]) if isinstance(val, list) and val else float(val)
            scores[dim] = {"score": max(0.0, min(1.0, score)), "note": f"Official VBench (local {device})"}

if want_i2v and ref_dir:
    try:
        from vbench2_beta_i2v import VBenchI2V
        vbi = VBenchI2V(device, None, out_dir)
        vbi.evaluate(videos_path=video_dir, name="eval_i2v", dimension_list=["i2v_subject"], mode="custom_input", custom_image_folder=ref_dir)
        res_i2v = Path(out_dir) / "eval_i2v_eval_results.json"
        if res_i2v.is_file():
            raw_i2v = json.loads(res_i2v.read_text(encoding="utf-8"))
            val = raw_i2v.get("i2v_subject")
            if val is not None:
                score = float(val[0]) if isinstance(val, list) and val else float(val)
                scores["i2v_subject"] = {"score": max(0.0, min(1.0, score)), "note": f"Official VBench++ I2V (local {device})"}
    except Exception as exc:
        scores["i2v_subject"] = {"score": None, "skipped": True, "note": f"VBenchI2V unavailable: {exc}"}

print("VBENCH_JSON:" + json.dumps({"device": device, "scores": scores}))
"""
    with tempfile.TemporaryDirectory(prefix="c2v_vbench_") as tmp:
        tmp_path = Path(tmp)
        vid_dir = tmp_path / "videos"
        out_dir = tmp_path / "out"
        ref_dir = tmp_path / "refs"
        vid_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video_path, vid_dir / video_path.name)

        ref_arg = ""
        if want_i2v:
            ref_dir.mkdir(parents=True, exist_ok=True)
            first_ref = next(p for p in reference_image_paths if p.is_file())
            shutil.copy2(first_ref, ref_dir / f"{video_path.stem}{first_ref.suffix}")
            ref_arg = str(ref_dir)

        driver_path = tmp_path / "run_vbench.py"
        driver_path.write_text(driver, encoding="utf-8")
        run_env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        proc = subprocess.run(
            [
                vbench_python,
                str(driver_path),
                str(vid_dir),
                str(out_dir),
                json.dumps(std_dims),
                ref_arg,
                "1" if want_i2v else "0",
                prefer_device,
            ],
            capture_output=True,
            text=True,
            timeout=600,
            env=run_env,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Official VBench exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("VBENCH_JSON:"):
                parsed = json.loads(line[len("VBENCH_JSON:") :])
                if isinstance(parsed, dict):
                    if "scores" in parsed and isinstance(parsed["scores"], dict):
                        return parsed["scores"], str(parsed.get("device") or "mps")
                    return parsed, "mps"
        raise RuntimeError("Official VBench completed without emitting VBENCH_JSON output.")


def evaluate_video_vbench(
    video_path: Path,
    *,
    reference_image_paths: list[Path] | None = None,
    dimensions: list[str] | None = None,
    backend: str = "auto",
    job_id: str | None = None,
    revision: str | None = None,
    rev_dir: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a rendered MP4 across VBench / VBench++ dimensions (Local M1 GPU, Colab T4 GPU, or Fast Lite)."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file() or vpath.stat().st_size < blender_tools.MIN_MP4_BYTES:
        raise FileNotFoundError(f"Valid MP4 video not found: {vpath}")

    req_dims = [d for d in (dimensions or ALL_DIMENSION_KEYS) if d in _DIM_MAP]
    if not req_dims:
        raise ValueError(f"No valid VBench dimensions requested. Supported: {ALL_DIMENSION_KEYS}")

    refs = [Path(p).expanduser().resolve() for p in (reference_image_paths or []) if Path(p).is_file()]
    vbench_py = resolve_vbench_python()

    if backend == "vbench_colab_t4":
        chosen_backend = "vbench_colab_t4"
    elif backend in ("vbench_local_m1", "vbench_official"):
        if not vbench_py:
            raise RuntimeError(
                "Local Official VBench is not installed. Install it into an isolated Python 3.11 env via:\n"
                f"  {VBENCH_INSTALL_CMD}\n"
                "Or select backend='vbench_colab_t4' to auto-push to Google Colab Free Tier T4 GPU."
            )
        chosen_backend = "vbench_local_m1"
    elif backend == "builtin_vbench_lite":
        chosen_backend = "builtin_vbench_lite"
    else:
        chosen_backend = "vbench_local_m1" if vbench_py else "builtin_vbench_lite"

    t0 = time.monotonic()
    with telemetry_otel.trace_span(
        "code2video.video_benchmark.eval",
        {
            "code2video.job_id": job_id,
            "code2video.revision": revision,
            "code2video.vbench.backend": chosen_backend,
            "code2video.vbench.video_file": vpath.name,
            "code2video.vbench.dimension_count": len(req_dims),
            "code2video.vbench.reference_count": len(refs),
        },
    ) as span:
        device_used = "cpu"
        colab_session_name: str | None = None
        if chosen_backend == "vbench_colab_t4":
            colab_res = colab_cli_runner.run_colab_cli_vbench_eval(
                video_path=vpath,
                reference_image_paths=refs,
                dimensions=req_dims,
                rev_dir=rev_dir,
                gpu="T4",
                progress_cb=progress_cb,
            )
            raw_scores = colab_res.get("scores") or {}
            device_used = str(colab_res.get("device") or "cuda:T4")
            colab_session_name = colab_res.get("session_name")
        elif chosen_backend == "vbench_local_m1":
            assert vbench_py is not None
            prefer_dev = "mps" if sys.platform == "darwin" else "auto"
            raw_scores, device_used = _run_official_vbench(
                vbench_py, vpath, refs, req_dims, prefer_device=prefer_dev
            )
        else:
            raw_scores = _run_builtin_vbench_lite(vpath, refs, req_dims)
            device_used = "cpu"

        per_dimension: dict[str, dict[str, Any]] = {}
        weighted_sum = 0.0
        weight_total = 0.0
        failed_dims: list[str] = []
        otel_dim_attrs: dict[str, Any] = {}
        is_official_model = chosen_backend in ("vbench_local_m1", "vbench_colab_t4")

        for key in req_dims:
            meta = _DIM_MAP[key]
            item = raw_scores.get(key) or {"score": None, "skipped": True, "note": "Not returned."}
            score_val = item.get("score")
            skipped = bool(item.get("skipped")) or score_val is None
            threshold = float(meta["threshold"])
            if skipped:
                per_dimension[key] = {
                    "label": meta["label"],
                    "group": meta["group"],
                    "score": None,
                    "threshold": threshold,
                    "passed": None,
                    "skipped": True,
                    "method": meta["official_model"] if is_official_model else meta["lite_method"],
                    "note": item.get("note", ""),
                }
                continue

            fscore = _clamp01(float(score_val))
            dim_passed = fscore >= threshold
            if not dim_passed:
                failed_dims.append(key)
            w = float(meta["weight"])
            weighted_sum += fscore * w
            weight_total += w
            otel_dim_attrs[f"code2video.vbench.{key}"] = fscore
            per_dimension[key] = {
                "label": meta["label"],
                "group": meta["group"],
                "score": fscore,
                "threshold": threshold,
                "passed": dim_passed,
                "skipped": False,
                "method": meta["official_model"] if is_official_model else meta["lite_method"],
                "note": item.get("note", ""),
            }

        overall_score = round(weighted_sum / weight_total, 4) if weight_total > 0 else 0.0
        passed = bool(overall_score >= VBENCH_PASS_THRESHOLD and len(failed_dims) == 0)
        elapsed_sec = round(time.monotonic() - t0, 2)

        telemetry_otel.set_span_attributes(
            span,
            {
                **otel_dim_attrs,
                "code2video.vbench.device": device_used,
                "code2video.vbench.overall_score": overall_score,
                "code2video.vbench.passed": passed,
                "code2video.vbench.failed_count": len(failed_dims),
            },
        )
        telemetry_otel.record_vbench_metrics(
            elapsed_sec * 1000.0,
            backend=chosen_backend,
            overall_score=overall_score,
            passed=passed,
        )

    return {
        "benchmark_suite": "VBench / VBench++",
        "backend_used": chosen_backend,
        "device": device_used,
        **({"colab_session_name": colab_session_name} if colab_session_name else {}),
        "job_id": job_id,
        "revision": revision,
        "video_filename": vpath.name,
        "video_size_bytes": vpath.stat().st_size,
        "video_metadata": blender_tools.probe_mp4_metadata(vpath),
        "reference_images_used": [p.name for p in refs],
        "evaluated_dimensions": req_dims,
        "overall_score": overall_score,
        "pass_threshold": VBENCH_PASS_THRESHOLD,
        "passed": passed,
        "failed_dimensions": failed_dims,
        "per_dimension": per_dimension,
        "elapsed_seconds": elapsed_sec,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_video_benchmark_report(rev_dir: Path, report: dict[str, Any]) -> Path:
    """Persist VBench evaluation report per video filename and as latest revision summary."""
    rev_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(str(report.get("video_filename") or "final.mp4")).stem
    per_video_path = rev_dir / f"video_benchmark_{stem}.json"
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    per_video_path.write_text(payload, encoding="utf-8")
    (rev_dir / "video_benchmark.json").write_text(payload, encoding="utf-8")
    return per_video_path


def load_video_benchmark_reports(rev_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all persisted VBench evaluation reports in a revision directory keyed by video filename."""
    reports: dict[str, dict[str, Any]] = {}
    if not rev_dir.is_dir():
        return reports

    for fp in sorted(rev_dir.glob("video_benchmark_*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            vname = data.get("video_filename")
            if isinstance(vname, str) and vname:
                reports[vname] = data
        except (OSError, json.JSONDecodeError):
            continue

    if not reports:
        latest = rev_dir / "video_benchmark.json"
        if latest.is_file():
            try:
                data = json.loads(latest.read_text(encoding="utf-8"))
                vname = data.get("video_filename") or "final.mp4"
                reports[str(vname)] = data
            except (OSError, json.JSONDecodeError):
                pass
    return reports
