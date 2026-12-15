"""Pydantic schemas for the Product Commercial 3D Code2Video Benchmark Harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BenchmarkTrack = Literal[
    "procedural_from_ref",
    "asset_conditioned",
    "incremental_edit",
]


class BenchmarkRefSpec(BaseModel):
    """Reference image entry in a benchmark case."""

    path: str = Field(min_length=1, description="Relative path to reference image from case.json directory.")
    role: Literal[
        "product_hero",
        "orthographic_sheet",
        "material_finish",
        "lighting_mood",
        "composition",
        "other",
    ] = "product_hero"
    notes: str = ""


class BenchmarkCase(BaseModel):
    """Declarative benchmark case definition stored as case.json."""

    case_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    track: BenchmarkTrack
    product_name: str = Field(min_length=1)
    product_category: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    reference_images: list[BenchmarkRefSpec] = Field(default_factory=list)
    asset_source: str | None = None
    edit_prompt: str | None = None
    expected_checks: dict[str, Any] = Field(default_factory=dict)


class BenchmarkCaseResult(BaseModel):
    """Per-case L1-L4 evaluation record."""

    case_id: str
    title: str
    track: BenchmarkTrack
    job_id: str | None = None
    final_revision: str | None = None
    status: Literal["passed", "completed_below_gate", "failed"] = "failed"
    error: str | None = None

    # L1: Execution & Artifacts
    syntax_ok: bool = False
    exec_success: bool = False
    exec_attempts: int = 0
    blend_valid: bool = False
    mp4_valid: bool | None = None
    video_metadata: dict[str, Any] | None = None

    # L2: Downstream Readiness & Edit Locality
    cycles_ready: bool = False
    i2v_ready: bool | None = None
    overall_ready: bool = False
    readiness_score: float = 0.0
    objects_in_camera_view_ratio: float = 0.0
    min_camera_view_ratio: float = 0.0
    motion_detected: bool = False
    pbr_material_ratio: float = 0.0
    downstream_readiness: dict[str, Any] | None = None
    diff_changed_lines: int | None = None
    diff_ratio: float | None = None

    # L3: Reference-Conditioned Vision Critic
    critic_passed: bool = False
    critic_overall_score: float | None = None
    critic_min_score: int | None = None
    critic_scores: dict[str, int] | None = None
    critic_model: str | None = None

    # L4: Closed-Loop Refinement
    critic_rounds: int = 0
    score_delta: float | None = None
    elapsed_seconds: float = 0.0


class BenchmarkRunSummary(BaseModel):
    """Aggregate benchmark report persisted as summary.json and report.md."""

    run_id: str
    suite_dir: str
    generator_model: str
    critic_model: str
    mode: Literal["preview", "final"]
    timestamp: str
    total_cases: int
    exec_pass_rate: float = 0.0
    readiness_pass_rate: float = 0.0
    critic_pass_rate: float = 0.0
    avg_readiness_score: float = 0.0
    avg_overall_score: float | None = None
    results: list[BenchmarkCaseResult] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render a clean Markdown leaderboard & per-case report."""
        avg_score_str = (
            f"{self.avg_overall_score:.2f} / 5.00"
            if self.avg_overall_score is not None
            else "N/A"
        )
        lines = [
            f"# Commercial 3D Code2Video Benchmark Report — `{self.run_id}`",
            "",
            f"- **Generator Model**: `{self.generator_model}`",
            f"- **Independent Critic Model**: `{self.critic_model}`",
            f"- **Render Mode**: `{self.mode}` | **Timestamp**: `{self.timestamp}`",
            f"- **Cases Evaluated**: {self.total_cases}",
            "",
            "## Aggregate Summary (L1–L4)",
            "",
            f"- **L1 Execution Pass Rate**: {self.exec_pass_rate * 100:.1f}%",
            f"- **L2 Downstream Readiness Pass Rate**: {self.readiness_pass_rate * 100:.1f}% (avg score: **{self.avg_readiness_score:.3f}**)",
            f"- **L3 Vision Critic Pass Rate**: {self.critic_pass_rate * 100:.1f}% (avg overall: **{avg_score_str}**)",
            "",
            "## Per-Case Results",
            "",
            "| Case ID | Track | Status | Exec | Cycles Ready | I2V Ready | Readiness | Critic Score | Rounds | Delta | Diff Ratio |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for res in self.results:
            c_score = f"{res.critic_overall_score:.2f}" if res.critic_overall_score is not None else "—"
            delta = f"{res.score_delta:+.2f}" if res.score_delta is not None else "—"
            i2v = "—" if res.i2v_ready is None else ("PASS" if res.i2v_ready else "FAIL")
            diff_r = f"{res.diff_ratio:.3f}" if res.diff_ratio is not None else "—"
            lines.append(
                f"| `{res.case_id}` | `{res.track}` | `{res.status}` | "
                f"{'OK' if res.exec_success else 'FAIL'} | "
                f"{'PASS' if res.cycles_ready else 'FAIL'} | "
                f"{i2v} | {res.readiness_score:.2f} | {c_score} | {res.critic_rounds} | {delta} | {diff_r} |"
            )
        return "\n".join(lines) + "\n"
