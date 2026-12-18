"""CLI benchmark runner for Product Commercial 3D Code2Video Benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.adk.artifacts import InMemoryArtifactService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from ads_video_agent import telemetry_otel
from ads_video_agent.agent import create_agent

from .evaluator import evaluate_case_artifacts, summarize_benchmark_run
from .schemas import BenchmarkCase, BenchmarkCaseResult

load_dotenv(override=False)

_JOB_ID_RE = re.compile(r"\b\d{8}_\d{6}_[0-9a-f]{4}\b")


def load_benchmark_cases(
    suite_dir: Path,
    case_filter: str | None = None,
) -> list[tuple[Path, BenchmarkCase]]:
    """Discover and validate all case.json files under suite_dir."""
    resolved_suite = suite_dir.expanduser().resolve()
    if not resolved_suite.is_dir():
        raise FileNotFoundError(f"Benchmark suite directory not found: {resolved_suite}")

    loaded: list[tuple[Path, BenchmarkCase]] = []
    for case_file in sorted(resolved_suite.glob("*/case.json")):
        raw = json.loads(case_file.read_text(encoding="utf-8"))
        case = BenchmarkCase.model_validate(raw)
        if case_filter and case.case_id != case_filter:
            continue
        case_dir = case_file.parent
        for ref in case.reference_images:
            ref_path = (case_dir / ref.path).resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(
                    f"Case '{case.case_id}' missing reference image: {ref_path}"
                )
        if case.asset_source:
            asset_path = (case_dir / case.asset_source).resolve()
            if not asset_path.is_file():
                raise FileNotFoundError(
                    f"Case '{case.case_id}' missing 3D asset: {asset_path}"
                )
        loaded.append((case_dir, case))

    if case_filter and not loaded:
        raise FileNotFoundError(f"No benchmark case matched --case={case_filter!r}.")
    return loaded


def _build_case_instruction_prompt(case_dir: Path, case: BenchmarkCase, mode: str) -> str:
    lines = [
        f"Benchmark Case: {case.case_id} ({case.track})",
        f"Product: {case.product_name} ({case.product_category})",
        "",
        "User Commercial Brief:",
        case.prompt,
        "",
        "Required Workflow Inputs:",
    ]
    if case.reference_images:
        lines.append("Reference images (call register_reference_image for each BEFORE save_storyboard_plan):")
        for ref in case.reference_images:
            abs_ref = (case_dir / ref.path).resolve()
            lines.append(
                f"  - source_path={abs_ref!s}, role={ref.role!r}, notes={ref.notes!r}"
            )
    if case.asset_source:
        abs_asset = (case_dir / case.asset_source).resolve()
        lines.append(
            f"External 3D Asset (call register_and_inspect_3d_asset BEFORE writing scene.py): source={abs_asset!s}"
        )

    if mode == "preview":
        lines.append(
            "\nRender Mode Constraint: Run `mode='preview'` and `evaluate_preview_with_critic`, "
            "refine if needed, and STOP once `evaluate_preview_with_critic` passes (or max rounds reached) — "
            "you do NOT need to run `render_final_revision` in preview benchmark mode."
        )
    else:
        lines.append(
            "\nRender Mode: Complete planning, preview + Vision Critic refinement, and `render_final_revision` for final MP4."
        )
    return "\n".join(lines)


def _extract_job_id_from_events(events: list[Any]) -> str | None:
    detected_job_id: str | None = None
    for event in events:
        for fn_resp in event.get_function_responses():
            resp = getattr(fn_resp, "response", None)
            if isinstance(resp, dict) and isinstance(resp.get("job_id"), str):
                detected_job_id = resp["job_id"]
        content = getattr(event, "content", None)
        if content and getattr(content, "parts", None):
            for part in content.parts:
                text = getattr(part, "text", None)
                if text:
                    m = _JOB_ID_RE.search(text)
                    if m:
                        detected_job_id = m.group(0)
    return detected_job_id


async def _run_single_case_live(
    case_dir: Path,
    case: BenchmarkCase,
    *,
    generator_model: str,
    critic_model: str,
    mode: str,
    critic_provider: str | None = None,
    critic_base_url: str | None = None,
    critic_api_key: str | None = None,
    critic_api_mode: str | None = None,
) -> BenchmarkCaseResult:
    os.environ["GEMINI_MODEL"] = generator_model
    if critic_provider:
        os.environ["CRITIC_PROVIDER"] = critic_provider
    if critic_model:
        os.environ["CRITIC_MODEL"] = critic_model
        if not critic_provider or critic_provider == "gemini":
            os.environ["GEMINI_CRITIC_MODEL"] = critic_model
    if critic_base_url is not None and critic_base_url.strip():
        os.environ["CRITIC_BASE_URL"] = critic_base_url.strip()
    if critic_api_key is not None and critic_api_key.strip():
        os.environ["CRITIC_API_KEY"] = critic_api_key.strip()
    if critic_api_mode:
        os.environ["CRITIC_API_MODE"] = critic_api_mode

    telemetry_otel.init_otel_telemetry()
    agent = create_agent(model_name=generator_model)
    session_service = InMemorySessionService()
    artifact_service = InMemoryArtifactService()
    runner = Runner(
        app_name="ads_3d_benchmark",
        agent=agent,
        session_service=session_service,
        artifact_service=artifact_service,
        auto_create_session=True,
    )

    user_id = "benchmark_harness"
    session_id = f"bench_{case.case_id}_{int(time.time())}"
    start = time.monotonic()
    events: list[Any] = []
    job_id: str | None = None

    with telemetry_otel.trace_span(
        "code2video.benchmark.case",
        {
            "code2video.case_id": case.case_id,
            "code2video.track": case.track,
            "code2video.render.mode": mode,
            "gen_ai.request.model": generator_model,
        },
    ) as bench_span:
        try:
            turn1_msg = types.Content(
                role="user",
                parts=[types.Part.from_text(text=_build_case_instruction_prompt(case_dir, case, mode))],
            )
            async for ev in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=turn1_msg,
            ):
                events.append(ev)
            job_id = _extract_job_id_from_events(events)

            if case.track == "incremental_edit" and case.edit_prompt and job_id:
                turn2_msg = types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"Target job_id={job_id}. Follow-up revision request:\n"
                                f"{case.edit_prompt}"
                            )
                        )
                    ],
                )
                async for ev in runner.run_async(
                    user_id=user_id,
                    session_id=session_id,
                    new_message=turn2_msg,
                ):
                    events.append(ev)
                job_id = _extract_job_id_from_events(events) or job_id

            elapsed = time.monotonic() - start
            telemetry_otel.set_span_attributes(bench_span, {"code2video.job_id": job_id, "code2video.status": "success"})
            telemetry_otel.record_agent_run(status="success", mode=mode)
            return evaluate_case_artifacts(case, job_id, elapsed_seconds=elapsed)
        except Exception as exc:
            elapsed = time.monotonic() - start
            bench_span.record_exception(exc)
            telemetry_otel.set_span_attributes(bench_span, {"code2video.job_id": job_id, "code2video.status": "error"})
            telemetry_otel.record_agent_run(status="error", mode=mode)
            return evaluate_case_artifacts(
                case,
                job_id,
                elapsed_seconds=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            telemetry_otel.force_flush()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Product Commercial 3D Code2Video Benchmark Runner"
    )
    parser.add_argument(
        "--suite",
        default="benchmarks/cases",
        help="Path to benchmark cases directory (default: benchmarks/cases)",
    )
    parser.add_argument(
        "--case",
        default=None,
        help="Optional single case_id to run",
    )
    parser.add_argument(
        "--generator-model",
        default=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        help="Gemini model ID for code generation",
    )
    parser.add_argument(
        "--critic-provider",
        default=os.getenv("CRITIC_PROVIDER", "gemini"),
        help="Vision Critic provider: gemini, unsloth, openai, qwen_local, deepseek, or openai_compatible",
    )
    parser.add_argument(
        "--critic-api-mode",
        choices=("chat_completions", "responses"),
        default=os.getenv("CRITIC_API_MODE", "chat_completions"),
        help="OpenAI/Unsloth API dialect: chat_completions (/v1/chat/completions) or responses (/v1/responses)",
    )
    parser.add_argument(
        "--critic-model",
        default=os.getenv(
            "CRITIC_MODEL",
            os.getenv("GEMINI_CRITIC_MODEL", os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")),
        ),
        help="Independent model ID for Vision Critic (use 'default' for active Unsloth Studio model)",
    )
    parser.add_argument(
        "--critic-base-url",
        default=os.getenv("CRITIC_BASE_URL", ""),
        help="Optional OpenAI/Unsloth base URL (default for Unsloth Studio: http://127.0.0.1:8888/v1)",
    )
    parser.add_argument(
        "--critic-api-key",
        default=None,
        help="Optional API key override for Vision Critic provider",
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "final"),
        default="preview",
        help="Render mode target per case (default: preview)",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results",
        help="Directory to write summary.json and report.md",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate suite cases, reference images, and 3D assets without calling Gemini/Blender",
    )
    return parser.parse_args()


async def _run_suite_async(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite)
    cases = load_benchmark_cases(suite_dir, case_filter=args.case)

    if args.dry_run:
        print(f"[benchmark] Dry-run OK: {len(cases)} valid cases under {suite_dir.resolve()}")
        for _, case in cases:
            print(
                f"  - {case.case_id} | track={case.track} | product={case.product_name} "
                f"| refs={len(case.reference_images)} | asset={bool(case.asset_source)}"
            )
        return 0

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out_dir = Path(args.output_dir).expanduser().resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkCaseResult] = []
    for idx, (case_dir, case) in enumerate(cases, start=1):
        print(f"[benchmark] ({idx}/{len(cases)}) Running {case.case_id} [{case.track}] ...")
        res = await _run_single_case_live(
            case_dir,
            case,
            generator_model=args.generator_model,
            critic_model=args.critic_model,
            mode=args.mode,
            critic_provider=args.critic_provider,
            critic_base_url=args.critic_base_url,
            critic_api_key=args.critic_api_key,
            critic_api_mode=args.critic_api_mode,
        )
        results.append(res)
        print(
            f"  -> status={res.status}, job_id={res.job_id}, readiness={res.readiness_score:.2f}, "
            f"critic={res.critic_overall_score}"
        )

    critic_label = (
        args.critic_model
        if args.critic_provider == "gemini"
        else f"{args.critic_provider}:{args.critic_model}"
    )
    summary = summarize_benchmark_run(
        run_id=run_id,
        suite_dir=str(suite_dir.resolve()),
        generator_model=args.generator_model,
        critic_model=critic_label,
        mode=args.mode,
        timestamp=timestamp,
        results=results,
    )
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    summary_path.write_text(
        json.dumps(summary.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(summary.to_markdown(), encoding="utf-8")
    print(f"[benchmark] Saved report: {report_path}")
    print(f"[benchmark] Saved JSON:   {summary_path}")
    return 0


def main() -> int:
    args = _parse_args()
    return asyncio.run(_run_suite_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
