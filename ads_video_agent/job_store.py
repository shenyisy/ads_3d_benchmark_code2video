"""Filesystem store for Code2Video commercial jobs, reference images, sequential revisions, and diffs."""

from __future__ import annotations

import difflib
import json
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_JOBS_DIR = Path(__file__).resolve().parent.parent / "jobs" / "generated"
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_REV_NAME_RE = re.compile(r"^rev_(\d{3,})$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
MAX_REFERENCE_BYTES = 15_000_000

VALID_REFERENCE_ROLES = {
    "product_hero",
    "orthographic_sheet",
    "material_finish",
    "lighting_mood",
    "composition",
    "other",
}


@dataclass(frozen=True)
class RevisionContext:
    """Paths and identifiers for a single job revision."""

    job_id: str
    revision: str
    job_dir: Path
    rev_dir: Path
    script_path: Path
    parent_revision: str | None
    diff_path: Path | None


def validate_identifier(value: str, label: str = "identifier") -> str:
    """Validate an identifier to prevent path traversal or invalid paths."""
    if not isinstance(value, str) or not _VALID_ID_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {label} {value!r}: only alphanumeric characters, '_' and '-' are allowed."
        )
    return value


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_job_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    return f"{stamp}_{suffix}"


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("_-")
    return cleaned[:40] or "ref"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any] | list[Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _list_revision_dirs(revisions_dir: Path) -> list[Path]:
    if not revisions_dir.exists():
        return []
    matched: list[tuple[int, Path]] = []
    for child in revisions_dir.iterdir():
        if child.is_dir():
            m = _REV_NAME_RE.fullmatch(child.name)
            if m:
                matched.append((int(m.group(1)), child))
    matched.sort(key=lambda item: item[0])
    return [item[1] for item in matched]


def _detect_image_mime_and_ext(image_path: Path) -> tuple[str, str]:
    header = image_path.read_bytes()[:16]
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise ValueError(
        f"Unsupported or invalid image file {image_path.name!r}: expected valid PNG, JPEG, or WEBP."
    )


def create_empty_job(jobs_root: Path | None = None) -> str:
    """Allocate a new empty job directory with revisions/ and references/."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = _utc_now_iso()
    resolved_job_id = _new_job_id()
    job_dir = root / resolved_job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    (job_dir / "revisions").mkdir(parents=True, exist_ok=True)
    (job_dir / "references").mkdir(parents=True, exist_ok=True)
    job_meta: dict[str, Any] = {
        "job_id": resolved_job_id,
        "created_at": now,
        "updated_at": now,
        "latest_revision": None,
        "status": "initialized",
        "reference_count": 0,
    }
    _write_json(job_dir / "job_meta.json", job_meta)
    return resolved_job_id


def add_reference_image(
    job_id: str | None,
    source_path: str | Path,
    role: str = "product_hero",
    notes: str = "",
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and copy a reference image into job_dir/references/ and update manifest.json."""
    if role not in VALID_REFERENCE_ROLES:
        raise ValueError(
            f"Invalid reference role {role!r}. Allowed: {sorted(VALID_REFERENCE_ROLES)}"
        )

    src = Path(source_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference image not found: {src}")
    size_bytes = src.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Reference image is empty: {src}")
    if size_bytes > MAX_REFERENCE_BYTES:
        raise ValueError(
            f"Reference image exceeds max size ({size_bytes} > {MAX_REFERENCE_BYTES} bytes)."
        )

    mime_type, normalized_ext = _detect_image_mime_and_ext(src)
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = create_empty_job(jobs_root=root) if job_id is None else validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' does not exist under {root}.")

    refs_dir = job_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = refs_dir / "manifest.json"
    existing: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []

    ref_num = len(existing) + 1
    ref_id = f"ref_{ref_num:02d}"
    dest_name = f"{ref_id}_{_slugify(src.stem)}{normalized_ext}"
    dest_path = refs_dir / dest_name
    shutil.copy2(src, dest_path)

    record = {
        "ref_id": ref_id,
        "filename": dest_name,
        "stored_path": str(dest_path),
        "mime_type": mime_type,
        "role": role,
        "notes": notes,
        "added_at": _utc_now_iso(),
    }
    existing.append(record)
    _write_json(manifest_path, existing)

    job_meta_path = job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": resolved_job_id, "created_at": _utc_now_iso()}
    job_meta["reference_count"] = len(existing)
    job_meta["updated_at"] = _utc_now_iso()
    _write_json(job_meta_path, job_meta)

    return {"job_id": resolved_job_id, "reference": record, "manifest_path": str(manifest_path)}


def list_reference_images(
    job_id: str,
    jobs_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Return ordered list of registered reference image records for a job."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    manifest_path = job_dir / "references" / "manifest.json"
    if not manifest_path.is_file():
        return []
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [r for r in records if Path(r.get("stored_path", "")).is_file()]


def create_or_next_revision(
    script: str,
    mode: str,
    job_id: str | None = None,
    revision_note: str = "",
    jobs_root: Path | None = None,
) -> RevisionContext:
    """Create a new job or allocate the next sequential revision under an existing job."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = _utc_now_iso()

    if job_id is None:
        resolved_job_id = _new_job_id()
        job_dir = root / resolved_job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        revisions_dir = job_dir / "revisions"
        revisions_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "references").mkdir(parents=True, exist_ok=True)
        job_meta: dict[str, Any] = {
            "job_id": resolved_job_id,
            "created_at": now,
            "updated_at": now,
            "latest_revision": None,
            "status": "pending",
        }
    else:
        resolved_job_id = validate_identifier(job_id, "job_id")
        job_dir = root / resolved_job_id
        if not job_dir.is_dir():
            raise FileNotFoundError(f"Job '{resolved_job_id}' does not exist under {root}.")
        revisions_dir = job_dir / "revisions"
        revisions_dir.mkdir(parents=True, exist_ok=True)
        job_meta = _read_json(job_dir / "job_meta.json") or {
            "job_id": resolved_job_id,
            "created_at": now,
        }

    existing_revs = _list_revision_dirs(revisions_dir)
    if existing_revs:
        last_dir = existing_revs[-1]
        last_num = int(_REV_NAME_RE.fullmatch(last_dir.name).group(1))
        next_num = last_num + 1
        parent_revision: str | None = last_dir.name
        parent_script_path = last_dir / "scene.py"
    else:
        next_num = 1
        parent_revision = None
        parent_script_path = None

    revision = f"rev_{next_num:03d}"
    rev_dir = revisions_dir / revision
    rev_dir.mkdir(parents=True, exist_ok=False)

    script_path = rev_dir / "scene.py"
    script_path.write_text(script, encoding="utf-8")

    diff_path: Path | None = None
    if parent_script_path is not None and parent_script_path.is_file():
        old_lines = parent_script_path.read_text(encoding="utf-8").splitlines(keepends=True)
        new_lines = script.splitlines(keepends=True)
        diff_text = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"{parent_revision}/scene.py",
                tofile=f"{revision}/scene.py",
            )
        )
        diff_path = rev_dir / "diff.patch"
        diff_path.write_text(diff_text, encoding="utf-8")

    rev_meta: dict[str, Any] = {
        "job_id": resolved_job_id,
        "revision": revision,
        "parent_revision": parent_revision,
        "mode": mode,
        "revision_note": revision_note,
        "status": "running",
        "created_at": now,
        "updated_at": now,
    }
    _write_json(rev_dir / "revision_meta.json", rev_meta)

    job_meta["updated_at"] = now
    job_meta["latest_revision"] = revision
    job_meta["status"] = "running"
    _write_json(job_dir / "job_meta.json", job_meta)

    return RevisionContext(
        job_id=resolved_job_id,
        revision=revision,
        job_dir=job_dir,
        rev_dir=rev_dir,
        script_path=script_path,
        parent_revision=parent_revision,
        diff_path=diff_path,
    )


def update_revision_status(
    rev_ctx: RevisionContext,
    status: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Update status fields in revision_meta.json and job_meta.json."""
    now = _utc_now_iso()
    rev_meta_path = rev_ctx.rev_dir / "revision_meta.json"
    rev_meta = _read_json(rev_meta_path) or {
        "job_id": rev_ctx.job_id,
        "revision": rev_ctx.revision,
    }
    rev_meta["status"] = status
    rev_meta["updated_at"] = now
    if extra:
        rev_meta.update(extra)
    _write_json(rev_meta_path, rev_meta)

    job_meta_path = rev_ctx.job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": rev_ctx.job_id}
    job_meta["status"] = status
    job_meta["latest_revision"] = rev_ctx.revision
    if status == "success":
        job_meta["active_revision"] = rev_ctx.revision
    job_meta["updated_at"] = now
    _write_json(job_meta_path, job_meta)


def update_revision_meta(
    job_id: str,
    revision: str,
    extra: dict[str, Any],
    jobs_root: Path | None = None,
) -> None:
    """Merge additional metadata fields into revisions/<revision>/revision_meta.json."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    resolved_rev = validate_identifier(revision, "revision")
    rev_dir = root / resolved_job_id / "revisions" / resolved_rev
    if not rev_dir.is_dir():
        raise FileNotFoundError(
            f"Revision '{resolved_rev}' not found for job '{resolved_job_id}'."
        )
    rev_meta_path = rev_dir / "revision_meta.json"
    rev_meta = _read_json(rev_meta_path) or {
        "job_id": resolved_job_id,
        "revision": resolved_rev,
    }
    rev_meta.update(extra)
    rev_meta["updated_at"] = _utc_now_iso()
    _write_json(rev_meta_path, rev_meta)


def mark_revision_rolled_back(
    job_id: str,
    revision: str,
    rollback_to: str,
    regression_report: dict[str, Any],
    jobs_root: Path | None = None,
) -> None:
    """Mark a regressed revision as rolled back and restore active_revision pointer."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    resolved_rev = validate_identifier(revision, "revision")
    resolved_target = validate_identifier(rollback_to, "rollback_to")
    job_dir = root / resolved_job_id
    rev_dir = job_dir / "revisions" / resolved_rev
    if not rev_dir.is_dir():
        raise FileNotFoundError(
            f"Revision '{resolved_rev}' not found for job '{resolved_job_id}'."
        )

    now = _utc_now_iso()
    rev_meta_path = rev_dir / "revision_meta.json"
    rev_meta = _read_json(rev_meta_path) or {
        "job_id": resolved_job_id,
        "revision": resolved_rev,
    }
    rev_meta["status"] = "rolled_back_regression"
    rev_meta["rolled_back_to"] = resolved_target
    rev_meta["regression_report"] = regression_report
    rev_meta["updated_at"] = now
    _write_json(rev_meta_path, rev_meta)

    job_meta_path = job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": resolved_job_id}
    job_meta["status"] = "rolled_back"
    job_meta["active_revision"] = resolved_target
    job_meta["latest_revision"] = resolved_rev
    job_meta["updated_at"] = now
    _write_json(job_meta_path, job_meta)


def read_active_revision(
    job_id: str,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Read the current active (non-rolled-back) baseline revision for patching/finalizing."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    job_meta = _read_json(job_dir / "job_meta.json") or {}
    active_rev = job_meta.get("active_revision")
    if isinstance(active_rev, str) and active_rev:
        active_dir = job_dir / "revisions" / active_rev
        if active_dir.is_dir():
            return read_revision(job_id=resolved_job_id, revision=active_rev, jobs_root=root)

    rev_dirs = _list_revision_dirs(job_dir / "revisions")
    for rev_dir in reversed(rev_dirs):
        meta = _read_json(rev_dir / "revision_meta.json") or {}
        if meta.get("status") != "rolled_back_regression":
            return read_revision(job_id=resolved_job_id, revision=rev_dir.name, jobs_root=root)

    return read_revision(job_id=resolved_job_id, revision=None, jobs_root=root)


def read_revision(
    job_id: str,
    revision: str | None = None,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Read script, telemetry, diff, and metadata for a job revision (latest if omitted)."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    revisions_dir = job_dir / "revisions"
    if revision is None:
        rev_dirs = _list_revision_dirs(revisions_dir)
        if not rev_dirs:
            raise FileNotFoundError(f"Job '{resolved_job_id}' has no revisions.")
        rev_dir = rev_dirs[-1]
        resolved_rev = rev_dir.name
    else:
        resolved_rev = validate_identifier(revision, "revision")
        rev_dir = revisions_dir / resolved_rev
        if not rev_dir.is_dir():
            raise FileNotFoundError(
                f"Revision '{resolved_rev}' not found for job '{resolved_job_id}'."
            )

    script_path = rev_dir / "scene.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing scene.py in {rev_dir}.")

    preview_dir = rev_dir / "preview"
    preview_frames = (
        [str(p) for p in sorted(preview_dir.glob("frame_*.png"))]
        if preview_dir.is_dir()
        else []
    )
    blend_path = rev_dir / "final.blend"
    video_path = rev_dir / "final.mp4"
    diff_path = rev_dir / "diff.patch"

    return {
        "job_id": resolved_job_id,
        "revision": resolved_rev,
        "script": script_path.read_text(encoding="utf-8"),
        "script_path": str(script_path),
        "telemetry": _read_json(rev_dir / "telemetry.json"),
        "critic": _read_json(rev_dir / "critic.json"),
        "diff": diff_path.read_text(encoding="utf-8") if diff_path.is_file() else None,
        "meta": _read_json(rev_dir / "revision_meta.json"),
        "blend_path": str(blend_path) if blend_path.is_file() else None,
        "video_path": str(video_path) if video_path.is_file() else None,
        "preview_frames": preview_frames,
    }


def save_critic_report(
    job_id: str,
    revision: str,
    report_data: dict[str, Any],
    jobs_root: Path | None = None,
) -> Path:
    """Persist critic.json under revisions/<revision>/ and update job/revision metadata."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    resolved_rev = validate_identifier(revision, "revision")
    job_dir = root / resolved_job_id
    rev_dir = job_dir / "revisions" / resolved_rev
    if not rev_dir.is_dir():
        raise FileNotFoundError(
            f"Revision '{resolved_rev}' not found for job '{resolved_job_id}'."
        )

    critic_path = rev_dir / "critic.json"
    _write_json(critic_path, report_data)

    now = _utc_now_iso()
    rev_meta_path = rev_dir / "revision_meta.json"
    rev_meta = _read_json(rev_meta_path) or {
        "job_id": resolved_job_id,
        "revision": resolved_rev,
    }
    rev_meta["critic_score"] = report_data.get("overall_score")
    rev_meta["critic_passed"] = report_data.get("passed")
    rev_meta["critic_round"] = report_data.get("critic_round")
    rev_meta["critic_next_action"] = report_data.get("next_action")
    rev_meta["updated_at"] = now
    _write_json(rev_meta_path, rev_meta)

    job_meta_path = job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": resolved_job_id}
    job_meta["latest_critic_score"] = report_data.get("overall_score")
    job_meta["critic_rounds_used"] = len(list_critic_reports(resolved_job_id, jobs_root=root))
    job_meta["updated_at"] = now
    _write_json(job_meta_path, job_meta)
    return critic_path


def list_critic_reports(
    job_id: str,
    jobs_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Return all critic.json reports for a job ordered by revision number."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    reports: list[dict[str, Any]] = []
    for rev_dir in _list_revision_dirs(job_dir / "revisions"):
        report = _read_json(rev_dir / "critic.json")
        if report is not None:
            reports.append(report)
    return reports


def save_job_plan(
    request_data: dict[str, Any],
    plan_data: dict[str, Any],
    job_id: str | None = None,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Persist request.json and plan.json under a new or existing job directory."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = _utc_now_iso()

    if job_id is None:
        resolved_job_id = _new_job_id()
        job_dir = root / resolved_job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        (job_dir / "revisions").mkdir(parents=True, exist_ok=True)
        (job_dir / "references").mkdir(parents=True, exist_ok=True)
        job_meta: dict[str, Any] = {
            "job_id": resolved_job_id,
            "created_at": now,
            "updated_at": now,
            "latest_revision": None,
            "status": "planned",
        }
    else:
        resolved_job_id = validate_identifier(job_id, "job_id")
        job_dir = root / resolved_job_id
        if not job_dir.is_dir():
            raise FileNotFoundError(f"Job '{resolved_job_id}' does not exist under {root}.")
        (job_dir / "revisions").mkdir(parents=True, exist_ok=True)
        (job_dir / "references").mkdir(parents=True, exist_ok=True)
        job_meta = _read_json(job_dir / "job_meta.json") or {
            "job_id": resolved_job_id,
            "created_at": now,
            "latest_revision": None,
        }

    request_path = job_dir / "request.json"
    plan_path = job_dir / "plan.json"
    _write_json(request_path, request_data)
    _write_json(plan_path, plan_data)

    approval_status = plan_data.get("approval_status", "auto_approved")
    job_meta["updated_at"] = now
    job_meta["has_plan"] = True
    job_meta["approval_status"] = approval_status
    job_meta["scene_count"] = len(plan_data.get("scenes", []))
    if job_meta.get("latest_revision") is None:
        job_meta["status"] = "planned"
    _write_json(job_dir / "job_meta.json", job_meta)

    return {
        "job_id": resolved_job_id,
        "job_dir": str(job_dir),
        "request_path": str(request_path),
        "plan_path": str(plan_path),
        "approval_status": approval_status,
    }


def read_job_plan(
    job_id: str,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Read request.json and plan.json for a job."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    plan_path = job_dir / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Job '{resolved_job_id}' does not have a plan.json yet.")

    request_path = job_dir / "request.json"
    return {
        "job_id": resolved_job_id,
        "request": _read_json(request_path),
        "plan": _read_json(plan_path),
        "request_path": str(request_path) if request_path.is_file() else None,
        "plan_path": str(plan_path),
    }


def update_plan_approval(
    job_id: str,
    approval_status: str,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Update approval_status in plan.json and job_meta.json."""
    if approval_status not in ("draft", "approved", "auto_approved"):
        raise ValueError(
            f"Invalid approval_status {approval_status!r}; expected draft, approved, or auto_approved."
        )
    data = read_job_plan(job_id=job_id, jobs_root=jobs_root)
    plan_path = Path(data["plan_path"])
    plan_data = data["plan"] or {}
    plan_data["approval_status"] = approval_status
    _write_json(plan_path, plan_data)

    job_dir = plan_path.parent
    job_meta_path = job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": data["job_id"]}
    job_meta["approval_status"] = approval_status
    job_meta["updated_at"] = _utc_now_iso()
    _write_json(job_meta_path, job_meta)

    return {
        "job_id": data["job_id"],
        "approval_status": approval_status,
        "plan_path": str(plan_path),
        "plan": plan_data,
    }


def save_commercial_spec(
    job_id: str,
    spec_data: dict[str, Any],
    jobs_root: Path | None = None,
) -> Path:
    """Persist commercial_spec.json under a job directory and mark job_meta."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    spec_path = job_dir / "commercial_spec.json"
    _write_json(spec_path, spec_data)

    job_meta_path = job_dir / "job_meta.json"
    job_meta = _read_json(job_meta_path) or {"job_id": resolved_job_id, "created_at": _utc_now_iso()}
    job_meta["has_commercial_spec"] = True
    job_meta["brand_name"] = spec_data.get("brand_name")
    job_meta["updated_at"] = _utc_now_iso()
    _write_json(job_meta_path, job_meta)
    return spec_path


def read_commercial_spec(
    job_id: str,
    jobs_root: Path | None = None,
) -> dict[str, Any] | None:
    """Read commercial_spec.json for a job, or return None if absent."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")
    return _read_json(job_dir / "commercial_spec.json")


def list_revisions(
    job_id: str,
    jobs_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Return ordered per-revision summaries for a job."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    revisions_dir = job_dir / "revisions"
    summaries: list[dict[str, Any]] = []
    for rev_dir in _list_revision_dirs(revisions_dir):
        script_path = rev_dir / "scene.py"
        has_script = script_path.is_file()
        script_line_count = (
            len(script_path.read_text(encoding="utf-8").splitlines())
            if has_script
            else 0
        )
        preview_dir = rev_dir / "preview"
        preview_frames = (
            [p.name for p in sorted(preview_dir.glob("frame_*.png"))]
            if preview_dir.is_dir()
            else []
        )
        video_path = rev_dir / "final.mp4"
        blend_path = rev_dir / "final.blend"
        diff_path = rev_dir / "diff.patch"
        log_path = rev_dir / "blender.log"
        has_video = video_path.is_file()
        has_blend = blend_path.is_file()
        summaries.append(
            {
                "revision": rev_dir.name,
                "meta": _read_json(rev_dir / "revision_meta.json"),
                "telemetry": _read_json(rev_dir / "telemetry.json"),
                "critic": _read_json(rev_dir / "critic.json"),
                "has_script": has_script,
                "script_line_count": script_line_count,
                "has_diff": diff_path.is_file(),
                "has_blend": has_blend,
                "has_video": has_video,
                "has_log": log_path.is_file(),
                "video_size_bytes": video_path.stat().st_size if has_video else None,
                "blend_size_bytes": blend_path.stat().st_size if has_blend else None,
                "preview_frames": preview_frames,
                "script_path": str(script_path),
            }
        )
    return summaries


def compute_revision_diff(
    job_id: str,
    from_rev: str,
    to_rev: str,
    jobs_root: Path | None = None,
) -> dict[str, Any]:
    """Compute a unified diff between two revisions' scene.py files."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    resolved_job_id = validate_identifier(job_id, "job_id")
    resolved_from = validate_identifier(from_rev, "from_rev")
    resolved_to = validate_identifier(to_rev, "to_rev")

    job_dir = root / resolved_job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Job '{resolved_job_id}' not found.")

    revisions_dir = job_dir / "revisions"
    from_script = revisions_dir / resolved_from / "scene.py"
    to_script = revisions_dir / resolved_to / "scene.py"
    if not from_script.is_file():
        raise FileNotFoundError(
            f"Revision '{resolved_from}' scene.py not found for job '{resolved_job_id}'."
        )
    if not to_script.is_file():
        raise FileNotFoundError(
            f"Revision '{resolved_to}' scene.py not found for job '{resolved_job_id}'."
        )

    old_lines = from_script.read_text(encoding="utf-8").splitlines(keepends=True)
    new_lines = to_script.read_text(encoding="utf-8").splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"{resolved_from}/scene.py",
            tofile=f"{resolved_to}/scene.py",
        )
    )
    added_lines = sum(
        1 for line in diff_lines if line.startswith("+") and not line.startswith("+++")
    )
    removed_lines = sum(
        1 for line in diff_lines if line.startswith("-") and not line.startswith("---")
    )
    diff_text = "".join(diff_lines)
    return {
        "job_id": resolved_job_id,
        "from_rev": resolved_from,
        "to_rev": resolved_to,
        "diff": diff_text,
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "identical": len(diff_lines) == 0,
    }


def list_recent_jobs(limit: int = 10, jobs_root: Path | None = None) -> list[dict[str, Any]]:
    """Return newest-first summaries for recent Code2Video jobs."""
    root = (jobs_root or DEFAULT_JOBS_DIR).resolve()
    if not root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for job_dir in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        if not job_dir.is_dir() or not _VALID_ID_RE.fullmatch(job_dir.name):
            continue
        job_meta = _read_json(job_dir / "job_meta.json") or {}
        rev_dirs = _list_revision_dirs(job_dir / "revisions")
        latest_rev_dir = rev_dirs[-1] if rev_dirs else None
        latest_rev = latest_rev_dir.name if latest_rev_dir else job_meta.get("latest_revision")
        video_path = latest_rev_dir / "final.mp4" if latest_rev_dir else None
        blend_path = latest_rev_dir / "final.blend" if latest_rev_dir else None
        items.append(
            {
                "job_id": job_dir.name,
                "latest_revision": latest_rev,
                "revision_count": len(rev_dirs),
                "status": job_meta.get("status", "unknown"),
                "has_plan": (job_dir / "plan.json").is_file(),
                "approval_status": job_meta.get("approval_status"),
                "reference_count": job_meta.get("reference_count", 0),
                "created_at": job_meta.get("created_at"),
                "updated_at": job_meta.get("updated_at"),
                "video_path": str(video_path) if video_path and video_path.is_file() else None,
                "blend_path": str(blend_path) if blend_path and blend_path.is_file() else None,
            }
        )
        if len(items) >= max(1, limit):
            break
    return items
