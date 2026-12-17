"""Structured Commercial Ad Specification, Brand Spec Importer, Prompt Compiler & Hard Spec Gates."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from . import metrics_config

MAX_PIXEL_AREA = 1920 * 1080
MAX_FRAMES = 360

ASPECT_PRESET_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9_hd": (1280, 720),
    "16:9_fhd": (1920, 1080),
    "9:16_vertical": (1080, 1920),
    "1:1_square": (1080, 1080),
    "4:5_social": (1080, 1350),
}

SMOOTHNESS_PRESET_ROUGHNESS: dict[str, float] = {
    "mirror_gloss": 0.04,
    "satin_brushed": 0.22,
    "velvet_matte": 0.48,
    "architectural_rough": 0.72,
}

MOOD_EXPOSURE_BOUNDS: dict[str, dict[str, float]] = {
    "dark_luxury": {"min_mean": 0.03, "max_mean": 0.48, "max_highlight_clip": 0.10, "max_crushed_black": 0.78},
    "bright_minimal_studio": {"min_mean": 0.25, "max_mean": 0.90, "max_highlight_clip": 0.14, "max_crushed_black": 0.25},
    "warm_editorial": {"min_mean": 0.06, "max_mean": 0.65, "max_highlight_clip": 0.12, "max_crushed_black": 0.65},
    "cool_tech_cyber": {"min_mean": 0.04, "max_mean": 0.55, "max_highlight_clip": 0.12, "max_crushed_black": 0.75},
    "natural_organic": {"min_mean": 0.12, "max_mean": 0.78, "max_highlight_clip": 0.12, "max_crushed_black": 0.45},
}

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _normalize_hex(val: str) -> str:
    cleaned = (val or "").strip()
    if not cleaned.startswith("#"):
        cleaned = "#" + cleaned
    if not _HEX_COLOR_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid hex color {val!r}; expected #RRGGBB.")
    return cleaned.upper()


class DeliverableSpec(BaseModel):
    """Exact pixel, framerate, duration, and framing safety requirements."""

    aspect_preset: Literal["16:9_hd", "16:9_fhd", "9:16_vertical", "1:1_square", "4:5_social", "custom"] = "16:9_hd"
    width: int = Field(default=1280, ge=64, le=1920)
    height: int = Field(default=720, ge=64, le=1920)
    fps: Literal[24, 30, 60] = 24
    duration_seconds: float = Field(default=10.0, ge=3.0, le=15.0)
    safe_margin_ratio: float = Field(default=0.85, ge=0.70, le=0.95)

    @model_validator(mode="after")
    def _sync_preset_and_bounds(self) -> DeliverableSpec:
        if self.aspect_preset in ASPECT_PRESET_DIMENSIONS:
            pw, ph = ASPECT_PRESET_DIMENSIONS[self.aspect_preset]
            self.width = pw
            self.height = ph
        if self.width * self.height > MAX_PIXEL_AREA:
            raise ValueError(
                f"Resolution {self.width}x{self.height} exceeds max supported pixel area ({MAX_PIXEL_AREA})."
            )
        return self

    @property
    def total_frames(self) -> int:
        return max(24, min(MAX_FRAMES, int(round(self.duration_seconds * self.fps))))


class MotionSpec(BaseModel):
    """Camera trajectory, product articulation, lens, and pacing constraints."""

    camera_movement: Literal[
        "hero_orbit_34",
        "orbit_then_push_in",
        "macro_push_in",
        "turntable_360",
        "low_angle_sweep",
        "static_packshot",
    ] = "orbit_then_push_in"
    product_action: Literal[
        "cap_lift_reveal",
        "lid_open_rise",
        "exploded_assembly",
        "turntable_spin",
        "articulated_pivot",
        "none_hero_still",
    ] = "cap_lift_reveal"
    motion_pacing: Literal["luxury_slow", "balanced_commercial", "energetic_tech"] = "luxury_slow"
    lens_mm: int = Field(default=42, ge=24, le=105)
    require_motion: bool = True


class ColorSpec(BaseModel):
    """Brand color palette, studio mood, and AgX color management."""

    primary_hex: str = "#E08E26"
    accent_hex: str = "#E2C058"
    backdrop_hex: str = "#14171D"
    color_mood: Literal[
        "dark_luxury",
        "bright_minimal_studio",
        "warm_editorial",
        "cool_tech_cyber",
        "natural_organic",
    ] = "dark_luxury"
    view_look: Literal[
        "AgX - Medium High Contrast",
        "AgX - High Contrast",
        "AgX - Punchy",
        "AgX - Base Contrast",
    ] = "AgX - Medium High Contrast"

    @field_validator("primary_hex", "accent_hex", "backdrop_hex")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        return _normalize_hex(value)


class SurfaceSpec(BaseModel):
    """Hero product materiality, smoothness/roughness, metallic finish, and bevel craft."""

    hero_material_class: Literal[
        "crystal_glass_liquid",
        "brushed_metal",
        "matte_anodized",
        "glossy_ceramic",
        "soft_touch_polymer",
        "mixed_luxury",
    ] = "crystal_glass_liquid"
    smoothness_preset: Literal[
        "mirror_gloss",
        "satin_brushed",
        "velvet_matte",
        "architectural_rough",
        "custom",
    ] = "satin_brushed"
    roughness_target: float = Field(default=0.22, ge=0.0, le=1.0)
    metallic_finish: Literal["none", "accent_trim", "full_metal"] = "accent_trim"
    bevel_precision: Literal["crisp_micro", "sculpted_medium", "soft_organic"] = "crisp_micro"
    forbid_emissive_washout: bool = True

    @model_validator(mode="after")
    def _sync_smoothness(self) -> SurfaceSpec:
        if self.smoothness_preset in SMOOTHNESS_PRESET_ROUGHNESS:
            self.roughness_target = SMOOTHNESS_PRESET_ROUGHNESS[self.smoothness_preset]
        return self


class LightingSpec(BaseModel):
    """Studio lighting rig, environment reflections, and focus/DOF policy."""

    lighting_rig: Literal[
        "three_point_luxury",
        "dramatic_rim_silhouette",
        "softbox_high_key",
        "warm_tungsten_cafe",
        "dual_neon_tech",
    ] = "three_point_luxury"
    reflection_environment: Literal[
        "studio_softbox_strips",
        "architectural_gradient",
        "minimal_dark_void",
    ] = "studio_softbox_strips"
    dof_policy: Literal["tack_sharp_off", "subtle_deep_f11", "macro_shallow_f4"] = "tack_sharp_off"
    min_light_count: int = Field(default=3, ge=1, le=12)


class GateConstraints(BaseModel):
    """Strict automated pass gates enforced across Blender telemetry and Vision Critic."""

    require_cycles_ready: bool = True
    require_i2v_ready: bool = True
    require_critic_evaluation: bool = True
    min_pbr_ratio: float = Field(default=0.90, ge=0.50, le=1.0)
    min_vertex_count: int = Field(default=400, ge=100, le=50000)
    min_critic_overall_score: float = Field(default=4.0, ge=1.0, le=5.0)
    min_critic_criterion_score: int = Field(default=3, ge=1, le=5)
    forbid_critical_issues: bool = True
    forbid_major_issues: bool = False


class CommercialAdSpec(BaseModel):
    """Complete advertiser-importable 3D commercial production specification."""

    spec_version: str = "1.0"
    brand_name: str = "Studio Brand"
    product_name: str = "hero_product"
    product_category: str = "consumer_product"
    physical_height_m: float | None = Field(default=None, ge=0.02, le=15.0)
    deliverable: DeliverableSpec = Field(default_factory=DeliverableSpec)
    motion: MotionSpec = Field(default_factory=MotionSpec)
    color: ColorSpec = Field(default_factory=ColorSpec)
    surface: SurfaceSpec = Field(default_factory=SurfaceSpec)
    lighting: LightingSpec = Field(default_factory=LightingSpec)
    gates: GateConstraints = Field(default_factory=GateConstraints)
    mandatory_elements: list[str] = Field(default_factory=list)
    forbidden_elements: list[str] = Field(
        default_factory=lambda: [
            "default primitive names (Cube/Sphere/Cylinder)",
            "chalky emissive washout on non-luminous surfaces",
            "alpha-blended glass ghosting",
        ]
    )


def get_brand_presets() -> dict[str, dict[str, Any]]:
    """Return built-in advertiser Brand Spec presets for 1-click Studio UI selection."""
    presets = {
        "luxury_fragrance_dark": CommercialAdSpec(
            brand_name="Atelier Amber",
            product_name="amber_atelier_flacon",
            product_category="fragrance_bottle",
            physical_height_m=0.16,
            deliverable=DeliverableSpec(
                aspect_preset="16:9_hd", fps=24, duration_seconds=10.0, safe_margin_ratio=0.85
            ),
            motion=MotionSpec(
                camera_movement="orbit_then_push_in",
                product_action="cap_lift_reveal",
                motion_pacing="luxury_slow",
                lens_mm=42,
            ),
            color=ColorSpec(
                primary_hex="#E08E26",
                accent_hex="#E2C058",
                backdrop_hex="#14171D",
                color_mood="dark_luxury",
                view_look="AgX - Medium High Contrast",
            ),
            surface=SurfaceSpec(
                hero_material_class="crystal_glass_liquid",
                smoothness_preset="mirror_gloss",
                metallic_finish="accent_trim",
                bevel_precision="crisp_micro",
            ),
            lighting=LightingSpec(
                lighting_rig="three_point_luxury",
                reflection_environment="studio_softbox_strips",
                dof_policy="tack_sharp_off",
                min_light_count=4,
            ),
            gates=GateConstraints(
                min_pbr_ratio=1.0,
                min_vertex_count=800,
                min_critic_overall_score=4.0,
                min_critic_criterion_score=3,
            ),
            mandatory_elements=[
                "thick beveled crystal glass bottle walls",
                "saturated cognac-amber liquid core",
                "black-and-gold front label plaque",
                "brushed champagne gold magnetic cap & atomizer nozzle",
            ],
            forbidden_elements=[
                "washed-out grey studio floor",
                "chalky emissive liquid core",
                "alpha-blended glass ghosting",
            ],
        ),
        "consumer_tech_sleek": CommercialAdSpec(
            brand_name="Studio Pro Audio",
            product_name="studio_pro_device",
            product_category="consumer_electronics",
            physical_height_m=0.12,
            deliverable=DeliverableSpec(
                aspect_preset="16:9_fhd", fps=30, duration_seconds=8.0, safe_margin_ratio=0.85
            ),
            motion=MotionSpec(
                camera_movement="low_angle_sweep",
                product_action="exploded_assembly",
                motion_pacing="energetic_tech",
                lens_mm=50,
            ),
            color=ColorSpec(
                primary_hex="#2B303A",
                accent_hex="#38BDF8",
                backdrop_hex="#0D1117",
                color_mood="cool_tech_cyber",
                view_look="AgX - High Contrast",
            ),
            surface=SurfaceSpec(
                hero_material_class="matte_anodized",
                smoothness_preset="satin_brushed",
                metallic_finish="full_metal",
                bevel_precision="crisp_micro",
            ),
            lighting=LightingSpec(
                lighting_rig="dual_neon_tech",
                reflection_environment="studio_softbox_strips",
                dof_policy="tack_sharp_off",
                min_light_count=3,
            ),
            gates=GateConstraints(
                min_pbr_ratio=1.0,
                min_vertex_count=600,
                min_critic_overall_score=4.0,
                min_critic_criterion_score=3,
            ),
            mandatory_elements=[
                "precision chamfered CNC anodized housing",
                "subtle cyan rim light edge separation",
                "clean mechanical alignment during exploded reveal",
            ],
            forbidden_elements=[
                "flat unlit silhouettes",
                "clipped white highlights",
                "default primitive names",
            ],
        ),
        "clean_skincare_vertical": CommercialAdSpec(
            brand_name="Botanical Lab",
            product_name="emerald_serum_dropper",
            product_category="cosmetics_skincare",
            physical_height_m=0.13,
            deliverable=DeliverableSpec(
                aspect_preset="9:16_vertical", fps=30, duration_seconds=8.0, safe_margin_ratio=0.85
            ),
            motion=MotionSpec(
                camera_movement="orbit_then_push_in",
                product_action="cap_lift_reveal",
                motion_pacing="balanced_commercial",
                lens_mm=50,
            ),
            color=ColorSpec(
                primary_hex="#227056",
                accent_hex="#D6A838",
                backdrop_hex="#E9ECEB",
                color_mood="bright_minimal_studio",
                view_look="AgX - Base Contrast",
            ),
            surface=SurfaceSpec(
                hero_material_class="crystal_glass_liquid",
                smoothness_preset="satin_brushed",
                metallic_finish="accent_trim",
                bevel_precision="soft_organic",
            ),
            lighting=LightingSpec(
                lighting_rig="softbox_high_key",
                reflection_environment="architectural_gradient",
                dof_policy="tack_sharp_off",
                min_light_count=3,
            ),
            gates=GateConstraints(
                min_pbr_ratio=0.95,
                min_vertex_count=500,
                min_critic_overall_score=4.0,
                min_critic_criterion_score=3,
            ),
            mandatory_elements=[
                "9:16 vertical social framing with top/bottom UI safe margins",
                "clean minimalist stone plinth",
                "translucent emerald glass & golden serum",
            ],
            forbidden_elements=[
                "harsh muddy black shadows",
                "cropped cap during vertical lift",
                "over-saturated neon tints",
            ],
        ),
    }
    return {k: v.model_dump() for k, v in presets.items()}


def parse_brand_spec_document(
    content: str,
    filename: str = "",
) -> tuple[CommercialAdSpec, list[str]]:
    """Parse an advertiser's Brand Spec from JSON, YAML, or Markdown/plain-text guidelines."""
    text = (content or "").strip()
    if not text:
        raise ValueError("Brand specification document is empty.")

    warnings: list[str] = []
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    # 1. Structured JSON / YAML
    if ext in ("json", "yaml", "yml") or text.startswith("{"):
        try:
            raw = json.loads(text) if (ext == "json" or text.startswith("{")) else yaml.safe_load(text)
            if isinstance(raw, dict):
                spec = CommercialAdSpec.model_validate(raw)
                return spec, warnings
        except Exception as exc:
            if ext in ("json", "yaml", "yml"):
                raise ValueError(f"Failed parsing {ext.upper()} brand spec: {exc}") from exc
            warnings.append(f"Structured parse skipped ({exc}); falling back to Markdown brief extraction.")

    # 2. Deterministic Markdown / Plain-Text Brand Guidelines Extractor
    data: dict[str, Any] = {}
    low = text.lower()

    # Brand & product names
    m_brand = re.search(r"(?:brand|品牌)\s*[:：]\s*(.+)", text, re.IGNORECASE)
    if m_brand:
        data["brand_name"] = m_brand.group(1).strip().strip("*`")
    m_prod = re.search(r"(?:product|产品)\s*[:：]\s*(.+)", text, re.IGNORECASE)
    if m_prod:
        data["product_name"] = m_prod.group(1).strip().strip("*`")
    m_scale = re.search(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?|米)", low)
    if m_scale:
        h_val = float(m_scale.group(1))
        if 0.02 <= h_val <= 15.0:
            data["physical_height_m"] = h_val

    # Deliverable resolution / aspect / fps / duration
    deliv: dict[str, Any] = {}
    if "9:16" in low or "1080x1920" in low or "竖屏" in text or "vertical" in low:
        deliv["aspect_preset"] = "9:16_vertical"
    elif "1:1" in low or "1080x1080" in low or "方图" in text or "square" in low:
        deliv["aspect_preset"] = "1:1_square"
    elif "4:5" in low or "1080x1350" in low:
        deliv["aspect_preset"] = "4:5_social"
    elif "1920x1080" in low or "1080p" in low or "fhd" in low:
        deliv["aspect_preset"] = "16:9_fhd"
    elif "1280x720" in low or "720p" in low:
        deliv["aspect_preset"] = "16:9_hd"

    m_fps = re.search(r"\b(24|30|60)\s*fps\b", low)
    if m_fps:
        deliv["fps"] = int(m_fps.group(1))
    m_dur = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds|秒)", low)
    if m_dur:
        deliv["duration_seconds"] = max(3.0, min(15.0, float(m_dur.group(1))))
    if deliv:
        data["deliverable"] = deliv

    # Colors (#RRGGBB)
    hexes = list(dict.fromkeys(h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", text)))
    color: dict[str, Any] = {}
    if len(hexes) >= 1:
        color["primary_hex"] = hexes[0]
    if len(hexes) >= 2:
        color["accent_hex"] = hexes[1]
    if len(hexes) >= 3:
        color["backdrop_hex"] = hexes[2]
    if any(k in low for k in ("high-key", "bright", "white studio", "明亮", "极简白")):
        color["color_mood"] = "bright_minimal_studio"
    elif any(k in low for k in ("cyber", "neon", "tech", "科技", "赛博")):
        color["color_mood"] = "cool_tech_cyber"
    elif any(k in low for k in ("warm", "cafe", "editorial", "暖调")):
        color["color_mood"] = "warm_editorial"
    elif any(k in low for k in ("organic", "botanical", "natural", "自然")):
        color["color_mood"] = "natural_organic"
    elif any(k in low for k in ("dark", "luxury", "obsidian", "暗黑", "奢华")):
        color["color_mood"] = "dark_luxury"
    if color:
        data["color"] = color

    # Surface / Smoothness
    surface: dict[str, Any] = {}
    m_rough = re.search(r"roughness\s*[:=]\s*(0?\.\d+|1\.0|0|1)", low)
    if m_rough:
        surface["smoothness_preset"] = "custom"
        surface["roughness_target"] = max(0.0, min(1.0, float(m_rough.group(1))))
    elif any(k in low for k in ("mirror", "crystal", "high gloss", "镜面", "高光")):
        surface["smoothness_preset"] = "mirror_gloss"
    elif any(k in low for k in ("matte", "磨砂", "哑光")):
        surface["smoothness_preset"] = "velvet_matte"
    elif any(k in low for k in ("brushed", "satin", "拉丝", "缎面")):
        surface["smoothness_preset"] = "satin_brushed"
    if any(k in low for k in ("glass", "liquid", "bottle", "玻璃", "香水", "精华")):
        surface["hero_material_class"] = "crystal_glass_liquid"
    elif any(k in low for k in ("anodized", "aluminum", "阳极氧化")):
        surface["hero_material_class"] = "matte_anodized"
    elif any(k in low for k in ("titanium", "steel", "metal", "金属", "钛")):
        surface["hero_material_class"] = "brushed_metal"
    if surface:
        data["surface"] = surface

    # Motion
    motion: dict[str, Any] = {}
    if any(k in low for k in ("exploded", "爆炸")):
        motion["product_action"] = "exploded_assembly"
    elif any(k in low for k in ("lid open", "开盖", "翻盖")):
        motion["product_action"] = "lid_open_rise"
    elif any(k in low for k in ("cap lift", "提盖", "拔盖", "dropper")):
        motion["product_action"] = "cap_lift_reveal"
    elif any(k in low for k in ("turntable", "360", "旋转")):
        motion["camera_movement"] = "turntable_360"
        motion["product_action"] = "turntable_spin"
    if motion:
        data["motion"] = motion

    # Mandatory & Forbidden bullet extraction
    mandatory: list[str] = []
    forbidden: list[str] = []
    mode_section: str | None = None
    for line in text.splitlines():
        s = line.strip()
        sl = s.lower()
        if any(tok in sl for tok in ("mandatory", "must include", "required elements", "必须包含", "必选")):
            mode_section = "mandatory"
            continue
        if any(tok in sl for tok in ("forbidden", "do not", "avoid", "prohibited", "禁止", "禁忌")):
            mode_section = "forbidden"
            continue
        if s.startswith(("-", "*", "•")) and mode_section:
            item = s.lstrip("-*• ").strip()
            if item:
                if mode_section == "mandatory":
                    mandatory.append(item)
                else:
                    forbidden.append(item)
    if mandatory:
        data["mandatory_elements"] = mandatory
    if forbidden:
        data["forbidden_elements"] = forbidden

    warnings.append("Parsed Markdown/text brief into structured CommercialAdSpec; review extracted fields before launch.")
    return CommercialAdSpec.model_validate(data), warnings


def compile_commercial_prompt(user_prompt: str, spec: CommercialAdSpec) -> str:
    """Compile free-form user creative brief + structured CommercialAdSpec into an authoritative Agent directive."""
    d = spec.deliverable
    m = spec.motion
    c = spec.color
    s = spec.surface
    lt = spec.lighting
    g = spec.gates
    mood_bounds = MOOD_EXPOSURE_BOUNDS.get(c.color_mood, MOOD_EXPOSURE_BOUNDS["dark_luxury"])

    lines = [
        user_prompt.strip(),
        "",
        "=== COMMERCIAL AD SPECIFICATION & MANDATORY HARD GATES ===",
        f"Brand / Product: {spec.brand_name} — {spec.product_name} ({spec.product_category})",
        *(
            [f"Target Physical Height: ~{spec.physical_height_m:.3f}m (real-world meters)"]
            if spec.physical_height_m is not None
            else []
        ),
        "",
        "1. DELIVERABLE FORMAT (STRICT EXACT MATCH):",
        f"   - Resolution: {d.width}x{d.height} ({d.aspect_preset}) — set scene.render.resolution_x={d.width}, resolution_y={d.height}",
        f"   - Framerate & Timeline: {d.fps} fps, {d.duration_seconds}s ({d.total_frames} frames, frame_start=1, frame_end={d.total_frames})",
        f"   - Framing Safe Margin Gate: keep min_camera_view_ratio >= {d.safe_margin_ratio:.2f} across all sampled keyframes",
        "",
        "2. CAMERA & MOTION CHOREOGRAPHY:",
        f"   - Camera Movement: {m.camera_movement} | Lens: {m.lens_mm}mm | Pacing: {m.motion_pacing}",
        f"   - Product Mechanical Action: {m.product_action} | Motion Required: {m.require_motion}",
        "",
        "3. BRAND COLOR SYSTEM & EXPOSURE MOOD:",
        f"   - Primary Brand Hex: {c.primary_hex} | Accent Hex: {c.accent_hex} | Backdrop Hex: {c.backdrop_hex}",
        f"   - Color Mood: {c.color_mood} | View Transform: AgX, Look: '{c.view_look}'",
        f"   - Exposure Envelope Gate: mean luma in [{mood_bounds['min_mean']:.2f}, {mood_bounds['max_mean']:.2f}], highlight_clip_ratio <= {mood_bounds['max_highlight_clip']:.2f}",
        "",
        "4. SURFACE FINISH & MATERIALITY:",
        f"   - Hero Material Class: {s.hero_material_class} | Smoothness: {s.smoothness_preset} (target Roughness ~{s.roughness_target:.2f})",
        f"   - Metallic Finish: {s.metallic_finish} | Bevel Precision: {s.bevel_precision}",
        f"   - Emissive Washout Forbidden: {s.forbid_emissive_washout} (never apply Emission Strength > 0.05 on non-luminous surfaces)",
        "",
        "5. STUDIO LIGHTING & FOCUS:",
        f"   - Lighting Rig: {lt.lighting_rig} (minimum {lt.min_light_count} lights)",
        f"   - Reflection World: {lt.reflection_environment} | DOF Policy: {lt.dof_policy}",
        "",
        "6. HARD QUALITY GATES:",
        f"   - Cycles Ready: {g.require_cycles_ready} | I2V Ready: {g.require_i2v_ready}",
        f"   - Min PBR Ratio: >= {g.min_pbr_ratio:.2f} | Min Foreground Vertices: >= {g.min_vertex_count}",
        "   - Phase 1 L2 Deterministic Gates: zero rigid-rigid BVH mesh interpenetration (M11), flush plinth/floor contact <= 0.5mm gap & <= 0.1mm slip (M10), smooth TRACK_TO camera trajectory <= 2.0% / <= 1.5 deg heading (M01), and frame-accurate shot keyframes <= 2 frames (M06)",
        f"   - Vision Critic Pass Gate: overall >= {g.min_critic_overall_score:.1f}, min criterion >= {g.min_critic_criterion_score}, forbid_critical={g.forbid_critical_issues}, forbid_major={g.forbid_major_issues}",
    ]
    if spec.mandatory_elements:
        lines.append("   - Mandatory Brand Elements: " + "; ".join(spec.mandatory_elements))
    if spec.forbidden_elements:
        lines.append("   - Forbidden Elements / Taboos: " + "; ".join(spec.forbidden_elements))
    return "\n".join(lines)


def evaluate_spec_gates(
    spec: CommercialAdSpec,
    telemetry: dict[str, Any] | None,
    critic_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate strict objective CommercialAdSpec compliance against telemetry & optional critic report."""
    checks: dict[str, bool | None] = {}
    failures: list[str] = []
    warnings: list[str] = []

    if not telemetry:
        return {
            "passed": False,
            "score": 0.0,
            "checks": {},
            "failures": ["Missing Blender telemetry.json for spec gate verification."],
            "warnings": [],
        }

    d = spec.deliverable
    res = telemetry.get("resolution") or []
    if len(res) == 2:
        res_ok = int(res[0]) == d.width and int(res[1]) == d.height
        checks["resolution_exact"] = res_ok
        if not res_ok:
            failures.append(f"Resolution {res[0]}x{res[1]} does not match spec {d.width}x{d.height}.")
    else:
        checks["resolution_exact"] = False
        failures.append("Missing resolution in telemetry.")

    fps_val = int(telemetry.get("fps") or 0)
    fps_ok = fps_val == d.fps
    checks["fps_exact"] = fps_ok
    if not fps_ok:
        failures.append(f"FPS {fps_val} does not match spec {d.fps}.")

    fr = telemetry.get("frame_range") or []
    if len(fr) == 2:
        actual_frames = int(fr[1]) - int(fr[0]) + 1
        frames_ok = actual_frames == d.total_frames
        checks["frame_count_exact"] = frames_ok
        if not frames_ok:
            failures.append(f"Frame count {actual_frames} does not match spec {d.total_frames}.")
    else:
        checks["frame_count_exact"] = False
        failures.append("Missing frame_range in telemetry.")

    min_view = float(telemetry.get("min_camera_view_ratio", 0.0))
    framing_ok = min_view >= d.safe_margin_ratio
    checks["framing_safe_margin"] = framing_ok
    if not framing_ok:
        failures.append(
            f"min_camera_view_ratio={min_view:.3f} < required safe_margin_ratio={d.safe_margin_ratio:.2f}."
        )

    if spec.motion.require_motion:
        motion_ok = bool(telemetry.get("motion_detected", False))
        checks["motion_gate"] = motion_ok
        if not motion_ok:
            failures.append("Motion required by spec, but telemetry detected zero camera/object motion.")
    else:
        checks["motion_gate"] = True

    pbr_ratio = float(telemetry.get("pbr_material_ratio", 0.0))
    pbr_ok = pbr_ratio >= spec.gates.min_pbr_ratio
    checks["pbr_material_gate"] = pbr_ok
    if not pbr_ok:
        failures.append(f"pbr_material_ratio={pbr_ratio:.2f} < spec min_pbr_ratio={spec.gates.min_pbr_ratio:.2f}.")

    verts = int(telemetry.get("total_vertex_count", 0))
    verts_ok = verts >= spec.gates.min_vertex_count
    checks["geometry_craft_gate"] = verts_ok
    if not verts_ok:
        failures.append(
            f"total_vertex_count={verts} < spec min_vertex_count={spec.gates.min_vertex_count} (too low-poly)."
        )

    lights = int(telemetry.get("light_count", 0))
    lights_ok = lights >= spec.lighting.min_light_count
    checks["lighting_rig_gate"] = lights_ok
    if not lights_ok:
        failures.append(f"light_count={lights} < spec min_light_count={spec.lighting.min_light_count}.")

    max_dim = float(telemetry.get("max_dimension_m", 0.0))
    if spec.physical_height_m is not None:
        lo = spec.physical_height_m * 0.5
        hi = spec.physical_height_m * 1.8
        scale_ok = lo <= max_dim <= hi
        checks["scale_target_gate"] = scale_ok
        if not scale_ok:
            failures.append(
                f"max_dimension_m={max_dim:.3f}m outside target tolerance [{lo:.3f}m, {hi:.3f}m] for {spec.physical_height_m:.3f}m."
            )
    else:
        scale_ok = bool(telemetry.get("scale_sanity", False))
        checks["scale_target_gate"] = scale_ok
        if not scale_ok:
            failures.append(f"Physical scale sanity failed (max_dimension_m={max_dim:.3f}m).")

    # Exposure mood gate (only evaluated when preview frame stats exist)
    frame_stats = telemetry.get("preview_frame_stats")
    if isinstance(frame_stats, list) and frame_stats:
        bounds = MOOD_EXPOSURE_BOUNDS.get(spec.color.color_mood, MOOD_EXPOSURE_BOUNDS["dark_luxury"])
        exp_ok = True
        for st in frame_stats:
            mean_v = float(st.get("mean", 0.0))
            hi_clip = float(st.get("highlight_clip_ratio", 0.0))
            crushed = float(st.get("crushed_black_ratio", 0.0))
            if not (
                bounds["min_mean"] <= mean_v <= bounds["max_mean"]
                and hi_clip <= bounds["max_highlight_clip"]
                and crushed <= bounds["max_crushed_black"]
            ):
                exp_ok = False
                warnings.append(
                    f"Frame {st.get('frame')} exposure (mean={mean_v:.3f}, clip={hi_clip:.3f}, black={crushed:.3f}) "
                    f"outside {spec.color.color_mood} envelope."
                )
        checks["exposure_mood_gate"] = exp_ok
        if not exp_ok:
            failures.append(f"Preview frame exposure outside {spec.color.color_mood} brand mood envelope.")
    else:
        checks["exposure_mood_gate"] = None

    # Phase 1 Deterministic L2 Gates (only evaluated when telemetry includes phase1_metrics)
    phase1 = telemetry.get("phase1_metrics")
    if isinstance(phase1, dict) and phase1:
        core_gates = metrics_config.get_core_gates()
        m11 = phase1.get("M11_collision") or {}
        if m11.get("evaluated"):
            pen_count = int(m11.get("bvh_penetration_count", 0))
            max_pen = int(core_gates.get("M11_bvh_mesh_penetrations_max", 0))
            col_ok = pen_count <= max_pen
            checks["collision_safety_gate"] = col_ok
            if not col_ok:
                failures.append(
                    f"M11 BVH interpenetration gate failed (count={pen_count}, max_depth={m11.get('max_penetration_depth_mm')}mm)."
                )
        else:
            checks["collision_safety_gate"] = None

        m10 = phase1.get("M10_contact") or {}
        if m10.get("support_surface_found"):
            gap_mm = float(m10.get("contact_vertical_gap_mm", 0.0))
            slip_mm = float(m10.get("contact_tangential_slip_mm", 0.0))
            max_gap = float(core_gates.get("M10_contact_vertical_gap_mm_max", 0.5))
            max_slip = float(core_gates.get("M10_contact_tangential_slip_mm_max", 0.1))
            con_ok = gap_mm <= max_gap and slip_mm <= max_slip
            checks["contact_placement_gate"] = con_ok
            if not con_ok:
                failures.append(
                    f"M10 contact gate failed (gap={gap_mm:.3f}mm vs <= {max_gap}mm, slip={slip_mm:.3f}mm vs <= {max_slip}mm)."
                )
        else:
            checks["contact_placement_gate"] = None

        m01 = phase1.get("M01_camera") or {}
        traj_err = m01.get("camera_trajectory_error_pct")
        head_err = m01.get("camera_heading_error_deg")
        if traj_err is not None and head_err is not None:
            max_traj = float(core_gates.get("M01_camera_trajectory_error_pct_max", 2.0))
            max_head = float(core_gates.get("M01_camera_heading_error_deg_max", 1.5))
            cam_ok = float(traj_err) <= max_traj and float(head_err) <= max_head
            checks["camera_trajectory_gate"] = cam_ok
            if not cam_ok:
                failures.append(
                    f"M01 camera trajectory gate failed (traj_err={traj_err}% vs <= {max_traj}%, heading_err={head_err} deg vs <= {max_head} deg)."
                )
        else:
            checks["camera_trajectory_gate"] = False
            failures.append("M01 camera trajectory gate failed: missing active camera.")

        m06 = phase1.get("M06_timing") or {}
        ev_err = m06.get("event_timing_error_frames")
        cut_err = m06.get("cut_timing_error_frames")
        in_range = bool(m06.get("keyframes_within_range", False))
        max_ev = int(core_gates.get("M06_event_timing_error_frames_max", 2))
        max_cut = int(core_gates.get("M06_cut_timing_error_frames_max", 0))
        tim_ok = (
            in_range
            and ev_err is not None
            and int(ev_err) <= max_ev
            and cut_err is not None
            and int(cut_err) <= max_cut
        )
        checks["timing_alignment_gate"] = tim_ok
        if not tim_ok:
            failures.append(
                f"M06 timing gate failed (event_err={ev_err} vs <= {max_ev}f, cut_err={cut_err} vs <= {max_cut}f, in_range={in_range})."
            )

    # Critic gate (when critic report is provided)
    if critic_report:
        overall = float(critic_report.get("overall_score", 0.0))
        min_s = int(critic_report.get("min_score_observed", 0))
        issues = critic_report.get("issues") or []
        has_crit = any(i.get("severity") == "critical" for i in issues)
        has_major = any(i.get("severity") == "major" for i in issues)
        crit_ok = (
            overall >= spec.gates.min_critic_overall_score
            and min_s >= spec.gates.min_critic_criterion_score
            and (not spec.gates.forbid_critical_issues or not has_crit)
            and (not spec.gates.forbid_major_issues or not has_major)
        )
        checks["critic_score_gate"] = crit_ok
        if not crit_ok:
            failures.append(
                f"Critic gate failed (overall={overall:.2f} vs >= {spec.gates.min_critic_overall_score:.1f}, "
                f"min={min_s} vs >= {spec.gates.min_critic_criterion_score}, critical={has_crit}, major={has_major})."
            )
    else:
        has_rendered_output = bool(
            (isinstance(frame_stats, list) and frame_stats) or telemetry.get("video_path")
        )
        if spec.gates.require_critic_evaluation and has_rendered_output:
            checks["critic_score_gate"] = False
            failures.append("Mandatory Vision Critic stage has not been executed yet.")
        else:
            checks["critic_score_gate"] = None

    evaluated = [v for v in checks.values() if v is not None]
    score = round(sum(1 for v in evaluated if v) / len(evaluated), 3) if evaluated else 0.0
    passed = all(evaluated) if evaluated else False
    return {
        "passed": passed,
        "score": score,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
    }
