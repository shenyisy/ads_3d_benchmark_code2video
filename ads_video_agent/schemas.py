"""Pydantic schemas for generalized commercial product 3D Code2Video requests, assets, readiness, and Critic reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _validate_resolution_pair(value: list[int]) -> list[int]:
    if len(value) != 2:
        raise ValueError("resolution must be a [width, height] pair.")
    width, height = int(value[0]), int(value[1])
    if not (64 <= width <= 1920) or not (64 <= height <= 1920):
        raise ValueError("resolution dimensions must be within 64 to 1920.")
    if width * height > 1920 * 1080:
        raise ValueError("resolution pixel area must be <= 1920x1080 (supports 16:9 FHD, 9:16 1080x1920, 1:1 1080x1080).")
    return [width, height]


class ShotPlan(BaseModel):
    """Single shot/beat in a commercial video storyboard."""

    id: str = Field(min_length=1, description="Unique shot slug, e.g. hero_orbit")
    start_frame: int = Field(ge=1)
    end_frame: int = Field(ge=1)
    visual_goal: str = Field(min_length=1)
    camera_action: str = Field(min_length=1)
    lighting_mood: str = "clean commercial studio"
    object_actions: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Shot id cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def _check_frame_order(self) -> ShotPlan:
        if self.end_frame < self.start_frame:
            raise ValueError(
                f"Shot '{self.id}' end_frame ({self.end_frame}) must be >= start_frame ({self.start_frame})."
            )
        return self


ReferenceRole = Literal[
    "product_hero",
    "orthographic_sheet",
    "material_finish",
    "lighting_mood",
    "composition",
    "other",
]

DownstreamTarget = Literal[
    "cycles_gpu",
    "generative_i2v",
    "standalone_eevee",
]


class ReferenceImageRecord(BaseModel):
    """Metadata for a stored job reference image."""

    ref_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    stored_path: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    role: ReferenceRole = "product_hero"
    notes: str = ""
    added_at: str = ""


class VideoRequest(BaseModel):
    """Normalized commercial product video request persisted as request.json."""

    raw_prompt: str = Field(min_length=1)
    product_name: str = Field(default="consumer_product", min_length=1)
    product_category: str = Field(default="consumer_product", min_length=1)
    goal: str = Field(min_length=1)
    duration_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    fps: int = Field(default=24, ge=12, le=60)
    resolution: list[int] = Field(default_factory=lambda: [1280, 720])
    style: str = "cinematic commercial product visualization"
    downstream_targets: list[DownstreamTarget] = Field(
        default_factory=lambda: ["cycles_gpu", "generative_i2v"]
    )
    reference_images: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)

    @field_validator("resolution")
    @classmethod
    def _check_resolution(cls, value: list[int]) -> list[int]:
        return _validate_resolution_pair(value)


class StoryboardPlan(BaseModel):
    """Structured scene and shot plan persisted as plan.json."""

    product_name: str = Field(default="consumer_product", min_length=1)
    product_category: str = Field(default="consumer_product", min_length=1)
    design_spec: str = Field(min_length=1)
    duration_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    fps: int = Field(default=24, ge=12, le=60)
    resolution: list[int] = Field(default_factory=lambda: [1280, 720])
    total_frames: int = Field(default=240, ge=1, le=360)
    key_objects: list[str] = Field(default_factory=list)
    materials_palette: list[str] = Field(default_factory=list)
    downstream_targets: list[DownstreamTarget] = Field(
        default_factory=lambda: ["cycles_gpu", "generative_i2v"]
    )
    scenes: list[ShotPlan] = Field(min_length=1)
    approval_status: Literal["draft", "approved", "auto_approved"] = "auto_approved"

    @field_validator("resolution")
    @classmethod
    def _check_resolution(cls, value: list[int]) -> list[int]:
        return _validate_resolution_pair(value)

    @model_validator(mode="after")
    def _check_scenes(self) -> StoryboardPlan:
        seen_ids: set[str] = set()
        prev_start = 0
        for shot in self.scenes:
            if shot.id in seen_ids:
                raise ValueError(f"Duplicate shot id '{shot.id}' in storyboard.")
            seen_ids.add(shot.id)
            if shot.start_frame < prev_start:
                raise ValueError(
                    f"Shots must be ordered by start_frame: '{shot.id}' starts at {shot.start_frame} < {prev_start}."
                )
            prev_start = shot.start_frame
            if shot.end_frame > self.total_frames:
                raise ValueError(
                    f"Shot '{shot.id}' end_frame ({shot.end_frame}) exceeds total_frames ({self.total_frames})."
                )
        return self

    def preview_frame_targets(self, max_frames: int = 6) -> list[int]:
        """Select representative preview frames covering every planned shot."""
        candidates: list[int] = [self.scenes[0].start_frame]
        for shot in self.scenes:
            candidates.append(shot.end_frame)
        if len(set(candidates)) < 4:
            for shot in self.scenes:
                mid = (shot.start_frame + shot.end_frame) // 2
                candidates.append(mid)
        if len(set(candidates)) < 4 and self.total_frames >= 4:
            for i in range(4):
                candidates.append(round(1 + i * (self.total_frames - 1) / 3))

        clamped = sorted({max(1, min(int(f), self.total_frames)) for f in candidates})
        if len(clamped) <= max_frames:
            return clamped
        indices = [round(i * (len(clamped) - 1) / (max_frames - 1)) for i in range(max_frames)]
        return [clamped[idx] for idx in dict.fromkeys(indices)]

    def to_markdown(self, job_id: str) -> str:
        """Render a concise Markdown storyboard summary for ADK Web Artifacts."""
        lines = [
            f"# Commercial Storyboard Plan — `{job_id}`",
            "",
            f"- **Product**: `{self.product_name}` (`{self.product_category}`)",
            f"- **Design Spec**: {self.design_spec}",
            f"- **Format**: {self.resolution[0]}x{self.resolution[1]} @ {self.fps} FPS ({self.total_frames} frames / {self.duration_seconds}s)",
            f"- **Downstream Targets**: {', '.join(self.downstream_targets)}",
            f"- **Approval Status**: `{self.approval_status}`",
        ]
        if self.key_objects:
            lines.append(f"- **Key Objects**: {', '.join(self.key_objects)}")
        if self.materials_palette:
            lines.append(f"- **Materials Palette**: {', '.join(self.materials_palette)}")
        lines.extend(
            [
                "",
                "## Shot Breakdown",
                "",
                "| Shot ID | Frames | Visual Goal | Camera Action | Object Actions |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for shot in self.scenes:
            actions = "; ".join(shot.object_actions) if shot.object_actions else "—"
            lines.append(
                f"| `{shot.id}` | {shot.start_frame}–{shot.end_frame} | {shot.visual_goal} | {shot.camera_action} | {actions} |"
            )
        return "\n".join(lines) + "\n"


class AssetObjectSummary(BaseModel):
    """Per-object metadata extracted from an imported 3D asset."""

    name: str
    type: str
    parent: str | None = None
    vertex_count: int = 0
    dimensions: list[float] = Field(default_factory=list)
    material_names: list[str] = Field(default_factory=list)


class AssetInspectionReport(BaseModel):
    """Blender 5.3 inspection report for an external 3D product asset."""

    asset_id: str
    source: str
    stored_path: str
    file_format: str
    license: str = "unverified"
    import_ok: bool
    blender_version: str = ""
    object_count: int = 0
    mesh_object_count: int = 0
    animatable_part_count: int = 0
    material_count: int = 0
    pbr_material_count: int = 0
    is_single_mesh: bool = False
    animation_readiness: Literal[
        "ready_multi_part",
        "single_mesh_needs_supplement",
        "empty_or_invalid",
    ]
    scale_warning: str | None = None
    recommended_strategy: str
    world_bbox_min: list[float] = Field(default_factory=list)
    world_bbox_max: list[float] = Field(default_factory=list)
    world_dimensions: list[float] = Field(default_factory=list)
    objects_sample: list[AssetObjectSummary] = Field(default_factory=list)
    preview_image: str | None = None


class DownstreamReadinessReport(BaseModel):
    """Objective telemetry checks verifying handoff readiness for Cycles GPU or generative I2V."""

    cycles_ready: bool
    i2v_ready: bool | None = None
    overall_ready: bool
    readiness_score: float = Field(ge=0.0, le=1.0)
    checks: dict[str, bool | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class CriterionEvidence(BaseModel):
    """Frame- & reference-cited visual and telemetry observations gathered BEFORE scoring."""

    reference_and_design_fidelity: str
    framing_and_composition: str
    lighting_and_materials: str
    motion_and_temporal_coherence: str
    geometry_and_downstream_readiness: str


class CriticScores(BaseModel):
    """Five-dimension commercial pre-vis quality rubric (1-5 per criterion)."""

    reference_and_design_fidelity: int = Field(ge=1, le=5)
    framing_and_composition: int = Field(ge=1, le=5)
    lighting_and_materials: int = Field(ge=1, le=5)
    motion_and_temporal_coherence: int = Field(ge=1, le=5)
    geometry_and_downstream_readiness: int = Field(ge=1, le=5)


class CriticIssue(BaseModel):
    """Actionable visual, temporal, reference, or readiness defect identified by the Vision Critic."""

    severity: Literal["critical", "major", "minor"]
    category: Literal[
        "reference_fidelity",
        "framing",
        "lighting",
        "materials",
        "motion",
        "geometry",
        "downstream_readiness",
    ]
    defect_class: Literal["structural_code", "visual_prior_only"] = "structural_code"
    frame_refs: list[str] = Field(default_factory=list)
    description: str
    actionable_fix: str


class CriticEvaluation(BaseModel):
    """Structured JSON output schema returned by the Vision Critic LLM.

    `evidence` is declared before `scores` to enforce Evidence-First evaluation.
    """

    evidence: CriterionEvidence
    scores: CriticScores
    overall_score: float = Field(ge=1.0, le=5.0)
    summary: str
    issues: list[CriticIssue] = Field(default_factory=list)


class CriticReport(BaseModel):
    """Persisted rubric evaluation written to revisions/<rev>/critic.json."""

    job_id: str
    revision: str
    model_used: str
    rubric_version: str = "v2.0-commercial-bars"
    critic_round: int = Field(ge=1)
    max_rounds: int = Field(ge=1)
    pass_threshold: float = Field(ge=1.0, le=5.0)
    min_criterion_floor: int = Field(default=3, ge=1, le=5)
    min_score_observed: int = Field(default=1, ge=1, le=5)
    passed: bool
    next_action: Literal[
        "render_final",
        "revise_and_repreview",
        "max_rounds_reached",
        "handoff_downstream_early_stop",
    ]
    early_stop_triggered: bool = False
    early_stop_reason: str | None = None
    recommended_downstream_handoff: Literal[
        "none", "cycles_gpu", "generative_i2v", "cycles_and_i2v"
    ] = "none"
    score_delta_from_prev: float | None = None
    structural_issue_count: int = 0
    visual_prior_issue_count: int = 0
    evidence: CriterionEvidence
    scores: CriticScores
    overall_score: float = Field(ge=1.0, le=5.0)
    summary: str
    issues: list[CriticIssue] = Field(default_factory=list)
    evaluated_frames: list[str] = Field(default_factory=list)
    evaluated_references: list[str] = Field(default_factory=list)
    downstream_readiness_snapshot: dict | None = None

    def to_markdown(self) -> str:
        """Render a concise GFM scorecard for ADK Web Artifacts."""
        verdict = "PASS" if self.passed else "NEEDS REVISION"
        refs_text = ", ".join(self.evaluated_references) if self.evaluated_references else "none"
        lines = [
            f"# Commercial Vision Critic Scorecard — `{self.job_id}` / `{self.revision}`",
            "",
            f"- **Verdict**: `{verdict}` (Round {self.critic_round}/{self.max_rounds}, Overall **{self.overall_score:.2f} / 5.00**, Threshold >= {self.pass_threshold:.2f}, Min Criterion >= {self.min_criterion_floor}, Zero Critical)",
            f"- **Next Action**: `{self.next_action}`"
            + (
                f" | **Early-Stop Handoff**: `{self.recommended_downstream_handoff}` ({self.early_stop_reason})"
                if self.early_stop_triggered
                else ""
            ),
            f"- **Rubric**: `{self.rubric_version}` | **Critic Model**: `{self.model_used}` | **Reference Images**: {refs_text}",
            "",
            "## Rubric Breakdown",
            "",
            "| Criterion | Score (1–5) | Observable Evidence |",
            "| --- | --- | --- |",
            f"| Reference & Design Fidelity | {self.scores.reference_and_design_fidelity} | {self.evidence.reference_and_design_fidelity} |",
            f"| Framing & Composition | {self.scores.framing_and_composition} | {self.evidence.framing_and_composition} |",
            f"| Lighting & Materials | {self.scores.lighting_and_materials} | {self.evidence.lighting_and_materials} |",
            f"| Motion & Temporal Coherence | {self.scores.motion_and_temporal_coherence} | {self.evidence.motion_and_temporal_coherence} |",
            f"| Geometry & Downstream Readiness | {self.scores.geometry_and_downstream_readiness} | {self.evidence.geometry_and_downstream_readiness} |",
            "",
            f"**Summary**: {self.summary}",
        ]
        if self.issues:
            lines.extend(
                [
                    "",
                    "## Prioritized Issues",
                    "",
                    "| Severity | Category | Defect Class | Frames | Description | Actionable Fix |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for issue in self.issues:
                frames = ", ".join(issue.frame_refs) if issue.frame_refs else "all"
                lines.append(
                    f"| `{issue.severity}` | `{issue.category}` | `{issue.defect_class}` | {frames} | {issue.description} | {issue.actionable_fix} |"
                )
        return "\n".join(lines) + "\n"
