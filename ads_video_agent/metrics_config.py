"""Pure-stdlib loader for Code2Video optimization metrics & gate thresholds.

Designed with zero third-party dependencies so it can be used identically from
the main Python environment, Studio API, Benchmark evaluator, and Blender 5.3.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_METRICS_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "code2video_optimization_metrics.json"
)

DEFAULT_CORE_METRICS_GATES: dict[str, Any] = {
    "M01_camera_trajectory_error_pct_max": 2.0,
    "M01_camera_heading_error_deg_max": 1.5,
    "M02_geometry_scale_rel_error_pct_max": 5.0,
    "M02_relative_depth_absrel_pct_max": 6.0,
    "M03_pbr_material_ratio_min": 0.85,
    "M03_default_primitive_names_max": 0,
    "M04_representation_mode": "explicit_mesh_or_hybrid_asset",
    "M05_atomic_beat_recall_min": 1.0,
    "M05_unrequested_hallucinated_objects_max": 0,
    "M06_event_timing_error_frames_max": 2,
    "M06_cut_timing_error_frames_max": 0,
    "M07_velocity_curve_corr_min": 0.9,
    "M08_static_state_drift_max": 0.0,
    "M08_revisit_spatial_ssim_min": 0.85,
    "M09_multiview_world_matrix_delta_max": 0.0,
    "M10_contact_tangential_slip_mm_max": 0.1,
    "M10_contact_vertical_gap_mm_max": 0.5,
    "M11_bvh_mesh_penetrations_max": 0,
    "M11_min_part_clearance_mm_min": 1.0,
    "M12_camera_angular_vel_deg_s_max": 180.0,
    "M13_counterfactual_edit_diff_ratio_max": 0.15,
    "M14_named_numeric_param_ratio_min": 0.7,
    "M15_patch_regression_recheck_rate_min": 1.0,
    "M15_regression_failure_rate_max": 0.0,
    "M16_refinement_median_step_size_pct_range": [10.0, 25.0],
    "M16_patch_line_diff_ratio_max": 0.4,
    "M17_early_stop_min_score_delta": 0.25,
    "M17_early_stop_patience_rounds": 2,
    "M17_handoff_on_visual_prior_only_defects": True,
    "M18_skill_reuse_target_speedup_x": 5.0,
    "M18_external_asset_intact_required": True,
}

DEFAULT_PHASE1_TOLERANCES: dict[str, Any] = {
    "M11_penetration_depth_tolerance_mm": 1.0,
    "M10_grounded_band_mm": 5.0,
    "M01_dense_sample_max_frames": 61,
}


def resolve_metrics_config_path(path: Path | str | None = None) -> Path:
    """Resolve the active metrics configuration JSON path."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env_path = (os.environ.get("CODE2VIDEO_METRICS_CONFIG") or "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_METRICS_CONFIG_PATH


def load_metrics_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load metrics config JSON and merge with embedded defaults."""
    cfg_path = resolve_metrics_config_path(path)
    merged: dict[str, Any] = {
        "schema_version": "llm-code2video-metrics-v1.0",
        "source_reference": "https://nvlabs.github.io/Sana/Can-LLMs-Replace-Video-Diffusion/",
        "scope_policy": {},
        "core_metrics_gates": copy.deepcopy(DEFAULT_CORE_METRICS_GATES),
        "phase1_runtime_tolerances": copy.deepcopy(DEFAULT_PHASE1_TOLERANCES),
        "implementation_roadmap": {},
        "metrics_comparison": {},
    }
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in (
                    "schema_version",
                    "source_reference",
                    "scope_policy",
                    "implementation_roadmap",
                    "metrics_comparison",
                ):
                    if key in raw:
                        merged[key] = raw[key]
                if isinstance(raw.get("core_metrics_gates"), dict):
                    merged["core_metrics_gates"].update(raw["core_metrics_gates"])
                if isinstance(raw.get("phase1_runtime_tolerances"), dict):
                    merged["phase1_runtime_tolerances"].update(raw["phase1_runtime_tolerances"])
        except (OSError, json.JSONDecodeError):
            pass
    merged["config_path"] = str(cfg_path)
    return merged


def get_core_gates(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the resolved `core_metrics_gates` dictionary."""
    cfg = config if config is not None else load_metrics_config()
    gates = cfg.get("core_metrics_gates")
    if isinstance(gates, dict):
        return gates
    return copy.deepcopy(DEFAULT_CORE_METRICS_GATES)


def get_metric_gate(
    key: str,
    default: Any = None,
    *,
    config: dict[str, Any] | None = None,
) -> Any:
    """Lookup a single metric gate threshold by key."""
    gates = get_core_gates(config)
    if key in gates:
        return gates[key]
    if default is not None:
        return default
    return DEFAULT_CORE_METRICS_GATES.get(key)


def get_metrics_overview(path: Path | str | None = None) -> dict[str, Any]:
    """Return the full metrics configuration and Phase 1-4 roadmap for Studio UI."""
    return load_metrics_config(path)
