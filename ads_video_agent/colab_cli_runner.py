"""Direct Google Colab Free Tier (T4 GPU) Cycles rendering via official `google-colab-cli`.

Verified against `google-colab-cli==0.8.1` (`uv tool install google-colab-cli`):
  - Provision T4 session: `colab new --session <name> --gpu T4`
  - Upload files:         `colab upload --session <name> <local_path> <remote_path>`
  - Execute script:       `colab exec --session <name> --file <script_path> --timeout 0`
  - Download artifact:    `colab download --session <name> <remote_path> <local_path>`
  - Release VM quota:     `colab stop --session <name>`
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import blender_tools, telemetry_otel

DEFAULT_LOCAL_COLAB_BIN = "/Users/hike/.local/bin/colab"
DEFAULT_CYCLES_ENTRY = Path(__file__).resolve().parent.parent / "scripts" / "cycles_render_entry.py"
KEYRING_SERVICE_NAME = "google-colab-cli"
KEYRING_USERNAME = "oauth_token"
LEGACY_TOKEN_PATH = Path("~/.config/colab-cli/token.json").expanduser()

_OAUTH_URL_RE = re.compile(r"https://accounts\.google\.com/\S+")
_AUTH_SESSIONS_LOCK = threading.Lock()
_AUTH_SESSIONS: dict[str, dict[str, Any]] = {}
_AUTH_SESSION_TTL_SEC = 600.0


def resolve_colab_bin() -> str | None:
    """Locate the installed `colab` CLI executable."""
    env_bin = (os.environ.get("COLAB_CLI_BIN") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    on_path = shutil.which("colab")
    if on_path:
        return str(Path(on_path).resolve())
    local = Path(DEFAULT_LOCAL_COLAB_BIN)
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return None


def _has_stored_oauth_token() -> bool:
    """Non-interactively check if google-colab-cli has a cached OAuth2 token (never reads secret value)."""
    if LEGACY_TOKEN_PATH.is_file() and LEGACY_TOKEN_PATH.stat().st_size > 10:
        return True
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                [
                    "security",
                    "find-generic-password",
                    "-s",
                    KEYRING_SERVICE_NAME,
                    "-a",
                    KEYRING_USERNAME,
                ],
                capture_output=True,
                text=True,
                timeout=5,
                stdin=subprocess.DEVNULL,
            )
            return proc.returncode == 0
        except (subprocess.SubprocessError, OSError):
            return False
    return False


def check_colab_cli_status() -> dict[str, Any]:
    """Return installation, version, and non-interactive authentication status of `google-colab-cli`."""
    colab_bin = resolve_colab_bin()
    auth_cmd = f"{colab_bin or 'colab'} sessions"
    if colab_bin is None:
        return {
            "installed": False,
            "colab_bin": None,
            "version": None,
            "authenticated": False,
            "auth_command": "uv tool install google-colab-cli && colab sessions",
            "message": "google-colab-cli is not installed. Run `uv tool install google-colab-cli`.",
        }

    version: str | None = None
    try:
        proc = subprocess.run(
            [colab_bin, "version"],
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0:
            for line in (proc.stdout or "").splitlines():
                if "version" in line.lower():
                    version = line.split(":", 1)[-1].strip()
                    break
            if not version:
                version = (proc.stdout or "").strip() or None
    except (subprocess.SubprocessError, OSError):
        version = None

    authenticated = _has_stored_oauth_token()
    if authenticated:
        msg = f"google-colab-cli {version or ''} is installed and authenticated for Free Tier T4 GPU."
    else:
        msg = (
            f"google-colab-cli {version or ''} is installed, but not signed in yet. "
            f"Run `{auth_cmd}` once in your local terminal to complete Google OAuth login."
        )
    return {
        "installed": True,
        "colab_bin": colab_bin,
        "version": version,
        "authenticated": authenticated,
        "auth_command": auth_cmd,
        "message": msg.strip(),
    }


def _cleanup_auth_sessions(*, clear_all: bool = False) -> None:
    now = time.monotonic()
    with _AUTH_SESSIONS_LOCK:
        stale_keys = [
            sid
            for sid, rec in _AUTH_SESSIONS.items()
            if clear_all
            or (now - float(rec.get("created_at", 0.0))) > _AUTH_SESSION_TTL_SEC
            or rec["proc"].poll() is not None
        ]
        for sid in stale_keys:
            rec = _AUTH_SESSIONS.pop(sid, None)
            if rec is not None:
                proc = rec["proc"]
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass


def start_colab_auth_flow() -> dict[str, Any]:
    """Start google-colab-cli's native remote OAuth2 flow and return the Google sign-in URL."""
    status = check_colab_cli_status()
    if not status["installed"] or not status["colab_bin"]:
        raise RuntimeError(status["message"])
    if status["authenticated"]:
        return {
            "already_authenticated": True,
            "auth_session_id": None,
            "auth_url": None,
            "status": status,
            "message": "Already signed in to Google Colab CLI.",
        }

    _cleanup_auth_sessions(clear_all=True)
    colab_bin = status["colab_bin"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [colab_bin, "sessions"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    captured_lines: list[str] = []
    found_url: list[str] = []
    done_ev = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                captured_lines.append(line)
                m = _OAUTH_URL_RE.search(line)
                if m:
                    found_url.append(m.group(0).rstrip(".,);'\""))
                    done_ev.set()
                    return
        finally:
            done_ev.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    done_ev.wait(timeout=20.0)

    if found_url:
        sid = f"cauth_{uuid.uuid4().hex[:8]}"
        with _AUTH_SESSIONS_LOCK:
            _AUTH_SESSIONS[sid] = {
                "proc": proc,
                "auth_url": found_url[0],
                "created_at": time.monotonic(),
            }
        return {
            "already_authenticated": False,
            "auth_session_id": sid,
            "auth_url": found_url[0],
            "message": "Open the Google authorization page, approve access, and paste the authorization code below.",
        }

    # Process finished or timed out without printing an OAuth URL
    rc = proc.poll()
    if rc == 0:
        fresh = check_colab_cli_status()
        if fresh["authenticated"]:
            return {
                "already_authenticated": True,
                "auth_session_id": None,
                "auth_url": None,
                "status": fresh,
                "message": "Already signed in to Google Colab CLI.",
            }

    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass

    tail = "".join(captured_lines).strip()[-600:]
    raise RuntimeError(
        f"Could not obtain Google OAuth URL from colab CLI (exit={rc}): {tail or 'timed out waiting for prompt.'}"
    )


def submit_colab_auth_code(auth_session_id: str, code: str) -> dict[str, Any]:
    """Complete the waiting colab-cli OAuth2 flow with the user's pasted authorization code."""
    cleaned_code = (code or "").strip()
    if not cleaned_code:
        raise RuntimeError("Authorization code cannot be empty.")

    _cleanup_auth_sessions(clear_all=False)
    with _AUTH_SESSIONS_LOCK:
        rec = _AUTH_SESSIONS.pop(auth_session_id, None)

    if rec is None:
        raise RuntimeError(
            "Sign-in session expired or not found. Click 'Sign In to Google Colab' to start a fresh login."
        )

    proc: subprocess.Popen[str] = rec["proc"]
    if proc.poll() is not None:
        raise RuntimeError(
            "Sign-in process already exited. Click 'Sign In to Google Colab' to try again."
        )

    try:
        out, _ = proc.communicate(input=cleaned_code + "\n", timeout=30)
    except subprocess.TimeoutExpired as exc:
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError("Timed out exchanging authorization code with Google.") from exc

    fresh_status = check_colab_cli_status()
    if proc.returncode != 0 or not fresh_status["authenticated"]:
        detail = (out or "").strip()[-500:]
        raise RuntimeError(
            f"Colab OAuth sign-in failed (exit={proc.returncode}): {detail or 'invalid or expired code.'}"
        )

    return {
        "ok": True,
        "status": fresh_status,
        "message": "Google Colab CLI authenticated and ready for Free Tier T4 GPU rendering!",
    }


def sign_out_colab_cli() -> dict[str, Any]:
    """Clear stored google-colab-cli OAuth2 token."""
    _cleanup_auth_sessions(clear_all=True)
    colab_bin = resolve_colab_bin()
    if not colab_bin:
        raise RuntimeError("google-colab-cli is not installed.")
    proc = subprocess.run(
        [colab_bin, "logout"],
        capture_output=True,
        text=True,
        timeout=15,
        stdin=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise RuntimeError(f"colab logout failed: {err[-400:]}")
    return {
        "ok": True,
        "status": check_colab_cli_status(),
        "message": "Signed out of Google Colab CLI.",
    }


def build_remote_cycles_driver_script(
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    frame_start: int = 1,
    frame_end: int = 240,
    samples: str = "auto",
    upgrade_glass: bool = True,
    out_mp4_remote: str = "/content/final_cycles_1080p.mp4",
) -> str:
    """Build the Python driver script executed inside the Colab T4 GPU runtime via `colab exec`."""
    glass_flag = ', "--upgrade-cycles-glass"' if upgrade_glass else ""
    only_frames = f"{int(frame_start)},{int(frame_end)}"
    if samples == "auto":
        preview_samples = "64"
        sample_block = (
            "samples = 64 if sec_per_frame <= 4.0 else (48 if sec_per_frame <= 7.0 else 32)\n"
            "thresh = 0.015 if samples == 64 else 0.02\n"
        )
    else:
        try:
            s_val = max(16, min(int(samples), 256))
        except ValueError:
            s_val = 64
        preview_samples = str(s_val)
        sample_block = (
            f"samples = {s_val}\n"
            "thresh = 0.015 if samples >= 64 else 0.02\n"
        )

    return f"""import re, subprocess, time, urllib.request
from pathlib import Path

gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print("[colab_cycles] Attached GPU:", gpu, flush=True)
assert gpu, "No GPU attached on Colab runtime!"

BLENDER_DIR = Path("/content/blender")
BLENDER_BIN = BLENDER_DIR / "blender"
if not BLENDER_BIN.is_file():
    print("[colab_cycles] Installing Blender 5.3.0 Linux x64...", flush=True)
    subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && apt-get install -y -qq libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libxkbcommon0 libsm6 >/dev/null",
        ],
        check=True,
    )
    urls = ["https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"]
    try:
        html = urllib.request.urlopen("https://download.blender.org/release/Blender5.3/", timeout=20).read().decode("utf-8", "ignore")
        found = sorted(set(re.findall(r"blender-5\\.3\\.\\d+-linux-x64\\.tar\\.xz", html)))
        if found:
            urls = [f"https://download.blender.org/release/Blender5.3/{{n}}" for n in found]
    except Exception:
        pass
    tar_path = Path("/content/blender.tar.xz")
    for u in urls:
        rc = subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(tar_path), u]).returncode
        if rc == 0 and tar_path.is_file() and tar_path.stat().st_size > 50_000_000:
            break
    BLENDER_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(BLENDER_DIR), "--strip-components=1"], check=True)
    tar_path.unlink(missing_ok=True)

print("[colab_cycles]", subprocess.check_output([str(BLENDER_BIN), "--version"], text=True).splitlines()[0], flush=True)

preview_dir = Path("/content/preview_cycles")
preview_dir.mkdir(parents=True, exist_ok=True)
t0 = time.monotonic()
subprocess.run(
    [
        str(BLENDER_BIN), "-b", "/content/final.blend",
        "--python", "/content/cycles_render_entry.py", "--",
        "--output-dir", str(preview_dir),
        "--width", "{int(width)}", "--height", "{int(height)}",
        "--samples", "{preview_samples}", "--adaptive-threshold", "0.015",
        "--only-frames", "{only_frames}"{glass_flag},
    ],
    check=True,
)
sec_per_frame = (time.monotonic() - t0) / 2.0
print(f"[colab_cycles] 2-frame benchmark: ~{{sec_per_frame:.2f}}s/frame", flush=True)

{sample_block}
frames_dir = Path("/content/frames")
frames_dir.mkdir(parents=True, exist_ok=True)
print(f"[colab_cycles] Rendering full animation ({int(frame_start)}..{int(frame_end)}) at {int(width)}x{int(height)}, samples={{samples}}...", flush=True)
subprocess.run(
    [
        str(BLENDER_BIN), "-b", "/content/final.blend",
        "--python", "/content/cycles_render_entry.py", "--",
        "--output-dir", str(frames_dir),
        "--width", "{int(width)}", "--height", "{int(height)}",
        "--samples", str(samples), "--adaptive-threshold", str(thresh),
        "--skip-existing"{glass_flag},
    ],
    check=True,
)

out_mp4 = Path({out_mp4_remote!r})
subprocess.run(
    [
        "ffmpeg", "-y", "-v", "warning",
        "-framerate", "{int(fps)}",
        "-start_number", "{int(frame_start)}",
        "-i", f"{{frames_dir}}/frame_%04d.png",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ],
    check=True,
)
print(f"[colab_cycles] Encoded {{out_mp4}} ({{out_mp4.stat().st_size:,}} bytes)", flush=True)
"""


def _run_colab_cmd(args: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(f"Command `{' '.join(args[:4])}` failed: {err[-1200:]}")
    return proc


def render_revision_on_colab_t4(
    rev_dir: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    frame_start: int = 1,
    frame_end: int = 240,
    samples: str = "auto",
    upgrade_glass: bool = True,
    gpu: str = "T4",
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Provision a Colab Free Tier T4 session, render Cycles MP4, download it, and release the VM."""
    def _emit(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    status = check_colab_cli_status()
    if not status["installed"] or not status["colab_bin"]:
        raise RuntimeError(status["message"])
    if not status["authenticated"]:
        raise RuntimeError(status["message"])

    colab_bin = status["colab_bin"]
    blend_path = rev_dir / "final.blend"
    if not blend_path.is_file():
        raise FileNotFoundError(f"final.blend not found in {rev_dir}")
    if not DEFAULT_CYCLES_ENTRY.is_file():
        raise FileNotFoundError(f"cycles_render_entry.py not found at {DEFAULT_CYCLES_ENTRY}")

    session_name = f"c2v_{uuid.uuid4().hex[:8]}"
    remote_mp4 = "/content/final_cycles_1080p.mp4"
    local_mp4 = rev_dir / "final_cycles_1080p.mp4"

    session_created = False
    with telemetry_otel.trace_span(
        "code2video.colab.render",
        {
            "code2video.colab.gpu": gpu,
            "code2video.colab.samples": str(samples),
            "code2video.colab.width": int(width),
            "code2video.colab.height": int(height),
            "code2video.colab.fps": int(fps),
            "code2video.colab.session_name": session_name,
        },
    ):
        try:
            _emit(f"Provisioning Google Colab Free Tier GPU ({gpu}) session '{session_name}'...")
            _run_colab_cmd(
                [colab_bin, "new", "--session", session_name, "--gpu", gpu],
                timeout=180,
            )
            session_created = True

            _emit("Uploading final.blend and cycles_render_entry.py to Colab runtime...")
            _run_colab_cmd(
                [colab_bin, "upload", "--session", session_name, str(blend_path), "/content/final.blend"],
                timeout=180,
            )
            _run_colab_cmd(
                [
                    colab_bin,
                    "upload",
                    "--session",
                    session_name,
                    str(DEFAULT_CYCLES_ENTRY),
                    "/content/cycles_render_entry.py",
                ],
                timeout=60,
            )

            driver_src = build_remote_cycles_driver_script(
                width=width,
                height=height,
                fps=fps,
                frame_start=frame_start,
                frame_end=frame_end,
                samples=samples,
                upgrade_glass=upgrade_glass,
                out_mp4_remote=remote_mp4,
            )
            _emit(
                f"Running Blender 5.3 Cycles GPU render on Colab {gpu} "
                f"({width}x{height} @ {fps}fps, frames {frame_start}..{frame_end})..."
            )
            with tempfile.TemporaryDirectory() as tmp_dir:
                driver_path = Path(tmp_dir) / "colab_cycles_driver.py"
                driver_path.write_text(driver_src, encoding="utf-8")
                exec_proc = _run_colab_cmd(
                    [
                        colab_bin,
                        "exec",
                        "--session",
                        session_name,
                        "--file",
                        str(driver_path),
                        "--timeout",
                        "0",
                    ],
                    timeout=3600,
                )
                (rev_dir / "colab_cycles.log").write_text(
                    f"=== STDOUT ===\n{exec_proc.stdout}\n=== STDERR ===\n{exec_proc.stderr}\n",
                    encoding="utf-8",
                )

            _emit("Downloading rendered Colab Cycles MP4 back into job revision...")
            _run_colab_cmd(
                [colab_bin, "download", "--session", session_name, remote_mp4, str(local_mp4)],
                timeout=300,
            )
        finally:
            if session_created:
                _emit(f"Stopping Colab session '{session_name}' to release Free Tier GPU quota...")
                try:
                    subprocess.run(
                        [colab_bin, "stop", "--session", session_name],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        stdin=subprocess.DEVNULL,
                    )
                except (subprocess.SubprocessError, OSError):
                    pass

    if not local_mp4.is_file() or local_mp4.stat().st_size < blender_tools.MIN_MP4_BYTES:
        raise RuntimeError("Colab render finished but downloaded final_cycles_1080p.mp4 is missing or empty.")

    header = local_mp4.read_bytes()[:12]
    if len(header) < 8 or header[4:8] != b"ftyp":
        raise RuntimeError("Downloaded Colab file is not a valid MP4 (missing ftyp header).")

    video_meta = blender_tools.probe_mp4_metadata(local_mp4)
    return {
        "mp4_path": str(local_mp4),
        "filename": local_mp4.name,
        "size_bytes": local_mp4.stat().st_size,
        "video_metadata": video_meta,
        "session_name": session_name,
    }


def build_remote_vbench_driver_script(
    *,
    video_filename: str,
    dimensions: list[str],
    ref_filename: str | None = None,
    out_json_remote: str = "/content/vbench_out/vbench_raw_scores.json",
) -> str:
    """Build self-contained Python script executed on Google Colab Free Tier T4 GPU for VBench."""
    std_dims = [d for d in dimensions if d != "i2v_subject"]
    want_i2v = "i2v_subject" in dimensions and bool(ref_filename)
    return f"""import json, os, subprocess, sys
from pathlib import Path

os.makedirs("/content/vbench_out", exist_ok=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Colab runtime has no CUDA GPU. Provision with --gpu T4.")
gpu_name = torch.cuda.get_device_name(0)
print(f"[colab_vbench] Using CUDA GPU: {{gpu_name}}", flush=True)

try:
    import vbench  # noqa: F401
except ImportError:
    print("[colab_vbench] Installing official vbench on Colab T4 Linux CUDA...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vbench"], check=True)

std_dims = {json.dumps(std_dims)}
want_i2v = {repr(want_i2v)}
scores = {{}}

if std_dims:
    from vbench import VBench
    print(f"[colab_vbench] Evaluating standard VBench dimensions: {{std_dims}}", flush=True)
    vb = VBench("cuda", None, "/content/vbench_out")
    vb.evaluate(
        videos_path="/content/vbench_in",
        name="eval_std",
        dimension_list=std_dims,
        mode="custom_input",
    )
    res_file = Path("/content/vbench_out/eval_std_eval_results.json")
    if res_file.is_file():
        raw = json.loads(res_file.read_text(encoding="utf-8"))
        for dim, val in raw.items():
            score = float(val[0]) if isinstance(val, list) and val else float(val)
            scores[dim] = {{
                "score": max(0.0, min(1.0, score)),
                "note": f"Official VBench on Colab CUDA ({{gpu_name}})",
            }}

if want_i2v and Path("/content/vbench_refs").is_dir():
    try:
        from vbench2_beta_i2v import VBenchI2V
        print("[colab_vbench] Evaluating VBench++ i2v_subject against reference image...", flush=True)
        vbi = VBenchI2V("cuda", None, "/content/vbench_out")
        vbi.evaluate(
            videos_path="/content/vbench_in",
            name="eval_i2v",
            dimension_list=["i2v_subject"],
            mode="custom_input",
            custom_image_folder="/content/vbench_refs",
        )
        res_i2v = Path("/content/vbench_out/eval_i2v_eval_results.json")
        if res_i2v.is_file():
            raw_i2v = json.loads(res_i2v.read_text(encoding="utf-8"))
            val = raw_i2v.get("i2v_subject")
            if val is not None:
                score = float(val[0]) if isinstance(val, list) and val else float(val)
                scores["i2v_subject"] = {{
                    "score": max(0.0, min(1.0, score)),
                    "note": f"Official VBench++ I2V on Colab CUDA ({{gpu_name}})",
                }}
    except Exception as exc:
        scores["i2v_subject"] = {{
            "score": None,
            "skipped": True,
            "note": f"VBenchI2V unavailable on Colab wheel: {{exc}}",
        }}

out_path = Path({repr(out_json_remote)})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(
    json.dumps({{"device": "cuda:T4", "gpu_name": gpu_name, "video": {repr(video_filename)}, "scores": scores}}, indent=2),
    encoding="utf-8",
)
print(f"[colab_vbench] Saved {{len(scores)}} dimension scores to {{out_path}}", flush=True)
"""


def run_colab_cli_vbench_eval(
    *,
    video_path: Path,
    reference_image_paths: list[Path],
    dimensions: list[str],
    rev_dir: Path | None = None,
    gpu: str = "T4",
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Automatically push an MP4 (+ reference image) to Google Colab Free Tier T4 GPU for official VBench."""
    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    status = check_colab_cli_status()
    if not status["installed"] or not status["colab_bin"]:
        raise RuntimeError(status["message"])
    if not status["authenticated"]:
        raise RuntimeError(
            "Google Colab CLI is not signed in yet. Click 'Sign In to Google Colab' in Studio UI "
            f"(or run `{status['auth_command']}` once in your terminal) to enable Free Tier T4 GPU VBench."
        )

    colab_bin = status["colab_bin"]
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    valid_refs = [Path(p).expanduser().resolve() for p in reference_image_paths if Path(p).is_file()]
    first_ref = valid_refs[0] if ("i2v_subject" in dimensions and valid_refs) else None

    session_name = f"c2v_vb_{uuid.uuid4().hex[:8]}"
    remote_json = "/content/vbench_out/vbench_raw_scores.json"
    session_created = False

    with telemetry_otel.trace_span(
        "code2video.colab.vbench",
        {
            "code2video.colab.gpu": gpu,
            "code2video.colab.session_name": session_name,
            "code2video.vbench.video_file": vpath.name,
            "code2video.vbench.dimension_count": len(dimensions),
        },
    ):
        with tempfile.TemporaryDirectory(prefix="c2v_colab_vb_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            local_json = tmp_path / "vbench_raw_scores.json"
            try:
                _emit(f"Provisioning Google Colab Free Tier GPU ({gpu}) session '{session_name}' for VBench...")
                _run_colab_cmd([colab_bin, "new", "--session", session_name, "--gpu", gpu], timeout=180)
                session_created = True

                _emit(f"Uploading {vpath.name} to Colab T4 runtime...")
                _run_colab_cmd(
                    [colab_bin, "upload", "--session", session_name, str(vpath), f"/content/vbench_in/{vpath.name}"],
                    timeout=180,
                )
                ref_remote_name: str | None = None
                if first_ref is not None:
                    ref_remote_name = f"{vpath.stem}{first_ref.suffix}"
                    _emit(f"Uploading reference image {first_ref.name} for VBench++ i2v_subject...")
                    _run_colab_cmd(
                        [
                            colab_bin,
                            "upload",
                            "--session",
                            session_name,
                            str(first_ref),
                            f"/content/vbench_refs/{ref_remote_name}",
                        ],
                        timeout=60,
                    )

                driver_src = build_remote_vbench_driver_script(
                    video_filename=vpath.name,
                    dimensions=dimensions,
                    ref_filename=ref_remote_name,
                    out_json_remote=remote_json,
                )
                driver_path = tmp_path / "colab_vbench_driver.py"
                driver_path.write_text(driver_src, encoding="utf-8")

                _emit(f"Running official VBench CUDA evaluation on Colab {gpu} ({len(dimensions)} dimensions)...")
                exec_proc = _run_colab_cmd(
                    [
                        colab_bin,
                        "exec",
                        "--session",
                        session_name,
                        "--file",
                        str(driver_path),
                        "--timeout",
                        "0",
                    ],
                    timeout=1200,
                )
                if rev_dir is not None and rev_dir.is_dir():
                    (rev_dir / "colab_vbench.log").write_text(
                        f"=== STDOUT ===\n{exec_proc.stdout}\n=== STDERR ===\n{exec_proc.stderr}\n",
                        encoding="utf-8",
                    )

                _emit("Downloading VBench evaluation scores from Colab T4...")
                _run_colab_cmd(
                    [colab_bin, "download", "--session", session_name, remote_json, str(local_json)],
                    timeout=120,
                )
            finally:
                if session_created:
                    _emit(f"Stopping Colab session '{session_name}' to release Free Tier GPU quota...")
                    try:
                        subprocess.run(
                            [colab_bin, "stop", "--session", session_name],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            stdin=subprocess.DEVNULL,
                        )
                    except (subprocess.SubprocessError, OSError):
                        pass

            if not local_json.is_file() or local_json.stat().st_size == 0:
                raise RuntimeError("Colab VBench finished but vbench_raw_scores.json was missing or empty.")

            payload = json.loads(local_json.read_text(encoding="utf-8"))
            return {
                "scores": payload.get("scores") or {},
                "device": payload.get("device") or f"cuda:{gpu}",
                "gpu_name": payload.get("gpu_name") or gpu,
                "session_name": session_name,
            }


def build_colab_vbench_notebook_bytes(
    *,
    job_id: str,
    rev: str,
    video_path: Path,
    dimensions: list[str],
    reference_image_path: Path | None = None,
) -> bytes:
    """Build a downloadable Colab Free Tier T4 GPU `.ipynb` notebook for Official VBench evaluation."""
    vpath = Path(video_path).expanduser().resolve()
    embed_video = vpath.is_file() and vpath.stat().st_size <= 20 * 1024 * 1024
    ref_filename = (
        f"{vpath.stem}{reference_image_path.suffix}"
        if reference_image_path and reference_image_path.is_file()
        else None
    )

    if embed_video:
        vid_b64 = base64.b64encode(vpath.read_bytes()).decode("ascii")
        unpack_lines = [
            "import base64, os\n",
            "from pathlib import Path\n",
            "os.makedirs('/content/vbench_in', exist_ok=True)\n",
            f"Path('/content/vbench_in/{vpath.name}').write_bytes(base64.b64decode({vid_b64!r}))\n",
            f"print('Unpacked {vpath.name} ({vpath.stat().st_size:,} bytes)')\n",
        ]
    else:
        unpack_lines = [
            "import os\n",
            "from google.colab import files\n",
            "os.makedirs('/content/vbench_in', exist_ok=True)\n",
            "uploaded = files.upload()\n",
            "for fn, data in uploaded.items():\n",
            "    open(f'/content/vbench_in/{fn}', 'wb').write(data)\n",
        ]

    if ref_filename and reference_image_path and reference_image_path.is_file() and reference_image_path.stat().st_size <= 8 * 1024 * 1024:
        ref_b64 = base64.b64encode(reference_image_path.read_bytes()).decode("ascii")
        unpack_lines.extend(
            [
                "os.makedirs('/content/vbench_refs', exist_ok=True)\n",
                f"Path('/content/vbench_refs/{ref_filename}').write_bytes(base64.b64decode({ref_b64!r}))\n",
                f"print('Unpacked reference {ref_filename}')\n",
            ]
        )

    driver_src = build_remote_vbench_driver_script(
        video_filename=vpath.name,
        dimensions=dimensions,
        ref_filename=ref_filename,
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Code2Video · Official VBench / VBench++ Evaluation (Colab Free Tier T4 GPU)\n",
                    f"- **Job / Revision**: `{job_id}` / `{rev}`\n",
                    f"- **Video**: `{vpath.name}`\n",
                    f"- **Dimensions**: `{', '.join(dimensions)}`\n",
                    "- Select **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": unpack_lines,
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [line + "\n" for line in driver_src.splitlines()],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "import json\n",
                    "from pathlib import Path\n",
                    "from google.colab import files\n",
                    "p = Path('/content/vbench_out/vbench_raw_scores.json')\n",
                    "print(json.dumps(json.loads(p.read_text()), indent=2))\n",
                    "files.download(str(p))\n",
                ],
            },
        ],
    }
    return (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
