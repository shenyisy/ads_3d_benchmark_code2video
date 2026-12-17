"""Pure L1-L4 evaluation utilities for benchmark case outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ads_video_agent import blender_tools, job_store

from .schemas import BenchmarkCase, BenchmarkCaseResult, BenchmarkRunSummary


def compute_diff_locality(diff_text: str | None, script_line_count: int) -> tuple[int | None, float | None]:
    """Count changed (+ / -) lines in unified diff.patch relative to script length."""
    if diff_text is None:
        return None, None
    changed = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed += 1
    denom = max(1, script_line_count)
    return changed, round(changed / denom, 4)


def evaluate_case_artifacts(
    case: BenchmarkCase,
    job_id: str | None,
    *,
    elapsed_seconds: float,
    jobs_root: Path | None = None,
    error: str | None = None,
) -> BenchmarkCaseResult:
    """Evaluate a benchmark case strictly from persisted job revisions & telemetry."""
    if error is not None or not job_id:
        return BenchmarkCaseResult(
            case_id=case.case_id,
            title=case.title,
            track=case.track,
            job_id=job_id,
            status="failed",
            error=error or "No job_id produced during execution.",
            elapsed_seconds=round(elapsed_seconds, 2),
        )

    revisions = job_store.list_revisions(job_id=job_id, jobs_root=jobs_root)
    if not revisions:
        return BenchmarkCaseResult(
            case_id=case.case_id,
            title=case.title,
            track=case.track,
            job_id=job_id,
            status="failed",
            error=f"Job '{job_id}' contains zero revisions.",
            elapsed_seconds=round(elapsed_seconds, 2),
        )

    exec_attempts = len(revisions)
    successful_revs = [
        r for r in revisions if (r.get("meta") or {}).get("status") == "success"
    ]
    latest_rev = revisions[-1]
    target_rev = successful_revs[-1] if successful_revs else latest_rev
    rev_name = target_rev["revision"]

    rev_data = job_store.read_revision(job_id=job_id, revision=rev_name, jobs_root=jobs_root)
    script_text = rev_data["script"]
    syntax_ok = True
    try:
        blender_tools.validate_script(script_text)
    except ValueError:
        syntax_ok = False

    exec_success = bool(successful_revs)
    blend_valid = bool(target_rev.get("has_blend") and (target_rev.get("blend_size_bytes") or 0) > 0)

    meta = target_rev.get("meta") or {}
    video_metadata = meta.get("video_metadata")
    mp4_valid: bool | None = None
    if target_rev.get("has_video"):
        if isinstance(video_metadata, dict) and "valid" in video_metadata:
            mp4_valid = bool(video_metadata["valid"])
        else:
            mp4_valid = (target_rev.get("video_size_bytes") or 0) > blender_tools.MIN_MP4_BYTES

    telemetry = target_rev.get("telemetry") or {}
    readiness = telemetry.get("downstream_readiness") or {}
    cycles_ready = bool(readiness.get("cycles_ready", False))
    i2v_ready = readiness.get("i2v_ready")
    overall_ready = bool(readiness.get("overall_ready", False))
    readiness_score = float(readiness.get("readiness_score", 0.0))

    phase1_gates_passed: bool | None = None
    if isinstance(telemetry.get("phase1_metrics"), dict):
        p1_flags = [
            telemetry.get("collision_safety_sanity"),
            telemetry.get("contact_placement_sanity"),
            telemetry.get("camera_trajectory_sanity"),
            telemetry.get("timing_alignment_sanity"),
        ]
        p1_eval = [v for v in p1_flags if v is not None]
        if p1_eval:
            phase1_gates_passed = all(bool(v) for v in p1_eval)

    # For Critic metrics, look across all critic reports in the job (especially if final rev was render_final of best preview rev).
    critic_reports = job_store.list_critic_reports(job_id=job_id, jobs_root=jobs_root)
    critic_rounds = len(critic_reports)
    score_delta: float | None = None
    if len(critic_reports) >= 2:
        score_delta = round(
            float(critic_reports[-1].get("overall_score", 0.0))
            - float(critic_reports[0].get("overall_score", 0.0)),
            2,
        )

    latest_critic = rev_data.get("critic") or (critic_reports[-1] if critic_reports else None)
    critic_passed = bool(latest_critic.get("passed", False)) if latest_critic else False
    critic_overall_score = (
        float(latest_critic["overall_score"])
        if latest_critic and latest_critic.get("overall_score") is not None
        else None
    )
    critic_min_score = (
        int(latest_critic["min_score_observed"])
        if latest_critic and latest_critic.get("min_score_observed") is not None
        else None
    )
    critic_scores = latest_critic.get("scores") if latest_critic else None
    critic_model = latest_critic.get("model_used") if latest_critic else None

    diff_changed_lines: int | None = None
    diff_ratio: float | None = None
    if rev_data.get("diff") is not None:
        diff_changed_lines, diff_ratio = compute_diff_locality(
            rev_data["diff"],
            len(script_text.splitlines()),
        )

    # Phase 2 L4 Governance aggregation (M14/M15/M16/M17)
    target_gov = (meta.get("code_governance") or {}) if isinstance(meta, dict) else {}
    m14_gov = target_gov.get("M14_parameterization") or {}
    m16_gov = target_gov.get("M16_refinement_step") or {}
    named_numeric_param_ratio = m14_gov.get("named_numeric_param_ratio")
    median_tuning_step_pct = m16_gov.get("median_step_size_pct")

    patched_revs = [
        r for r in revisions if isinstance((r.get("meta") or {}).get("code_governance"), dict)
        and "M15_regression" in (r.get("meta") or {}).get("code_governance", {})
    ]
    rollback_count = sum(
        1 for r in revisions if (r.get("meta") or {}).get("status") == "rolled_back_regression"
    )
    patch_recheck_rate: float | None = None
    regression_failure_rate: float | None = None
    if patched_revs:
        rechecked = sum(
            1
            for r in patched_revs
            if ((r.get("meta") or {}).get("code_governance") or {})
            .get("M15_regression", {})
            .get("recheck_executed")
        )
        patch_recheck_rate = round(rechecked / len(patched_revs), 3)
        reg_rates = [
            float(
                ((r.get("meta") or {}).get("code_governance") or {})
                .get("M15_regression", {})
                .get("regression_failure_rate", 0.0)
            )
            for r in patched_revs
        ]
        regression_failure_rate = round(sum(reg_rates) / len(reg_rates), 4)

    early_stop_triggered = bool(latest_critic.get("early_stop_triggered", False)) if latest_critic else False
    early_stop_reason = latest_critic.get("early_stop_reason") if latest_critic else None

    critic_evaluated = bool(critic_reports)
    critic_stage_ok = bool(
        critic_evaluated and (critic_passed or (early_stop_triggered and overall_ready))
    )
    if exec_success and overall_ready and critic_stage_ok:
        status = "passed"
    elif exec_success:
        status = "completed_below_gate"
    else:
        status = "failed"

    return BenchmarkCaseResult(
        case_id=case.case_id,
        title=case.title,
        track=case.track,
        job_id=job_id,
        final_revision=rev_name,
        status=status,
        error=None if exec_success else f"Latest revision {latest_rev['revision']} status={(latest_rev.get('meta') or {}).get('status')}",
        syntax_ok=syntax_ok,
        exec_success=exec_success,
        exec_attempts=exec_attempts,
        blend_valid=blend_valid,
        mp4_valid=mp4_valid,
        video_metadata=video_metadata,
        cycles_ready=cycles_ready,
        i2v_ready=i2v_ready,
        overall_ready=overall_ready,
        readiness_score=readiness_score,
        objects_in_camera_view_ratio=float(telemetry.get("objects_in_camera_view_ratio", 0.0)),
        min_camera_view_ratio=float(telemetry.get("min_camera_view_ratio", 0.0)),
        motion_detected=bool(telemetry.get("motion_detected", False)),
        pbr_material_ratio=float(telemetry.get("pbr_material_ratio", 0.0)),
        downstream_readiness=readiness or None,
        bvh_penetration_count=telemetry.get("bvh_penetration_count"),
        contact_vertical_gap_mm=telemetry.get("contact_vertical_gap_mm"),
        contact_tangential_slip_mm=telemetry.get("contact_tangential_slip_mm"),
        camera_trajectory_error_pct=telemetry.get("camera_trajectory_error_pct"),
        camera_heading_error_deg=telemetry.get("camera_heading_error_deg"),
        event_timing_error_frames=telemetry.get("event_timing_error_frames"),
        phase1_gates_passed=phase1_gates_passed,
        diff_changed_lines=diff_changed_lines,
        diff_ratio=diff_ratio,
        critic_evaluated=critic_evaluated,
        critic_passed=critic_passed,
        critic_overall_score=critic_overall_score,
        critic_min_score=critic_min_score,
        critic_scores=critic_scores,
        critic_model=critic_model,
        critic_rounds=critic_rounds,
        score_delta=score_delta,
        elapsed_seconds=round(elapsed_seconds, 2),
        named_numeric_param_ratio=named_numeric_param_ratio,
        patch_recheck_rate=patch_recheck_rate,
        regression_failure_rate=regression_failure_rate,
        rollback_count=rollback_count,
        median_tuning_step_pct=median_tuning_step_pct,
        early_stop_triggered=early_stop_triggered,
        early_stop_reason=early_stop_reason,
    )


def summarize_benchmark_run(
    *,
    run_id: str,
    suite_dir: str,
    generator_model: str,
    critic_model: str,
    mode: str,
    timestamp: str,
    results: list[BenchmarkCaseResult],
) -> BenchmarkRunSummary:
    """Aggregate per-case results into a BenchmarkRunSummary."""
    total = len(results)
    if total == 0:
        return BenchmarkRunSummary(
            run_id=run_id,
            suite_dir=suite_dir,
            generator_model=generator_model,
            critic_model=critic_model,
            mode=mode,  # type: ignore[arg-type]
            timestamp=timestamp,
            total_cases=0,
        )

    exec_pass = sum(1 for r in results if r.exec_success) / total
    readiness_pass = sum(1 for r in results if r.overall_ready) / total
    critic_pass = sum(1 for r in results if r.critic_passed) / total
    avg_readiness = round(sum(r.readiness_score for r in results) / total, 3)

    scored = [r.critic_overall_score for r in results if r.critic_overall_score is not None]
    avg_critic = round(sum(scored) / len(scored), 2) if scored else None

    return BenchmarkRunSummary(
        run_id=run_id,
        suite_dir=suite_dir,
        generator_model=generator_model,
        critic_model=critic_model,
        mode=mode,  # type: ignore[arg-type]
        timestamp=timestamp,
        total_cases=total,
        exec_pass_rate=round(exec_pass, 3),
        readiness_pass_rate=round(readiness_pass, 3),
        critic_pass_rate=round(critic_pass, 3),
        avg_readiness_score=avg_readiness,
        avg_overall_score=avg_critic,
        results=results,
    )
