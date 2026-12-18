"""Core tests for generalized commercial Code2Video agent, Readiness telemetry, live Critic, and benchmarks."""

from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from google.adk.models.llm_request import LlmRequest
from google.genai import errors as genai_errors
from google.genai import types

from ads_video_agent import (
    blender_tools,
    code_governance,
    critic_tools,
    job_store,
    metrics_config,
    plan_tools,
    reference_tools,
    root_agent,
)
from ads_video_agent.agent import fallback_on_unavailable_callback
from ads_video_agent.prompts import SYSTEM_INSTRUCTION
from ads_video_agent.schemas import (
    CriticEvaluation,
    CriticIssue,
    CriticScores,
    CriterionEvidence,
)
from benchmarks.evaluator import compute_diff_locality, evaluate_case_artifacts
from benchmarks.runner import load_benchmark_cases

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _require_live_api_key() -> str:
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise unittest.SkipTest("Live Gemini API key is not configured in environment/.env.")
    return api_key


def _make_valid_png_bytes(width: int = 128, height: int = 96, *, gradient: bool = True) -> bytes:
    """Create a valid RGB PNG using only Python stdlib (zlib + struct)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if gradient:
                r = int((x / max(1, width - 1)) * 220) + 20
                g = int((y / max(1, height - 1)) * 180) + 30
                b = 90
            else:
                r, g, b = 12, 14, 18
            raw.extend((r, g, b))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


GOOD_COMMERCIAL_SCENE_PY = """import os
from pathlib import Path
import bpy

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def setup_materials():
    amber = bpy.data.materials.new("Amber_Glass")
    bsdf = amber.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.78, 0.38, 0.08, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Transmission Weight"].default_value = 0.85

    gold = bpy.data.materials.new("Brushed_Gold")
    bsdf_g = gold.node_tree.nodes["Principled BSDF"]
    bsdf_g.inputs["Base Color"].default_value = (0.85, 0.68, 0.28, 1.0)
    bsdf_g.inputs["Metallic"].default_value = 0.95
    bsdf_g.inputs["Roughness"].default_value = 0.24

    stage = bpy.data.materials.new("Studio_Matte")
    bsdf_s = stage.node_tree.nodes["Principled BSDF"]
    bsdf_s.inputs["Base Color"].default_value = (0.08, 0.09, 0.11, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.75
    return {"amber": amber, "gold": gold, "stage": stage}

def build_product(materials):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.06))
    body = bpy.context.active_object
    body.name = "Perfume_Bottle_Body"
    body.scale = (0.08, 0.05, 0.12)
    bpy.ops.object.transform_apply(scale=True)
    body.data.materials.append(materials["amber"])

    bpy.ops.mesh.primitive_cylinder_add(radius=0.024, depth=0.045, location=(0.0, 0.0, 0.145))
    cap = bpy.context.active_object
    cap.name = "Brushed_Gold_Cap"
    cap.data.materials.append(materials["gold"])

    bpy.ops.mesh.primitive_plane_add(size=2.5, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Studio_Backdrop"
    floor.data.materials.append(materials["stage"])
    return {"body": body, "cap": cap}

def setup_stage_and_lighting(target_obj):
    key_data = bpy.data.lights.new("Key_Light", type="AREA")
    key_data.energy = 80.0
    key_data.size = 0.8
    key_obj = bpy.data.objects.new("Key_Light", key_data)
    bpy.context.collection.objects.link(key_obj)
    key_obj.location = (0.5, -0.6, 0.7)

def setup_camera(target_obj):
    cam_data = bpy.data.cameras.new("Commercial_Camera")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("Commercial_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.50, -0.68, 0.26)
    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    bpy.context.scene.camera = cam_obj
    return cam_obj

def animate_scene(parts, cam_obj):
    cap = parts["cap"]
    cap.keyframe_insert(data_path="location", frame=1)
    cap.location.z = 0.195
    cap.keyframe_insert(data_path="location", frame=48)

    cam_obj.keyframe_insert(data_path="location", frame=1)
    cam_obj.location = (-0.42, -0.68, 0.30)
    cam_obj.keyframe_insert(data_path="location", frame=48)

def build_scene():
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 48

    mats = setup_materials()
    parts = build_product(mats)
    target = bpy.data.objects.new("Product_Target", None)
    bpy.context.collection.objects.link(target)
    target.location = (0.0, 0.0, 0.11)
    setup_stage_and_lighting(target)
    cam = setup_camera(target)
    animate_scene(parts, cam)
"""

BAD_UNHYGIENIC_SCENE_PY = """import bpy

def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    bpy.ops.mesh.primitive_cube_add(size=100.0, location=(0.0, 0.0, 0.0))
    # Default name 'Cube', 100m scale, zero materials, zero keyframes!
    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -250.0, 50.0)
    scene.camera = cam_obj
"""


class AgentAndPromptHygieneTests(unittest.TestCase):
    def test_instruction_has_no_unresolved_template_vars(self) -> None:
        # ADK treats single-brace {identifier} patterns as session state keys.
        matches = re.findall(r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})", SYSTEM_INSTRUCTION)
        self.assertEqual(matches, [], f"Unexpected ADK template placeholders found: {matches}")

    def test_root_agent_generalized_tools(self) -> None:
        self.assertEqual(root_agent.name, "ads_video_agent")
        self.assertEqual(len(root_agent.tools), 15)
        self.assertNotIn("build_keycap_grid", SYSTEM_INSTRUCTION)
        self.assertIn("Downstream Readiness", SYSTEM_INSTRUCTION)


class JobStoreAndReferenceTests(unittest.TestCase):
    def test_reference_registration_and_storyboard_attach(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jobs_root = tmp_path / "jobs"
            ref_png = tmp_path / "perfume_ref.png"
            ref_png.write_bytes(_make_valid_png_bytes())

            added = job_store.add_reference_image(
                job_id=None,
                source_path=ref_png,
                role="product_hero",
                notes="Amber bottle hero silhouette",
                jobs_root=jobs_root,
            )
            job_id = added["job_id"]
            self.assertEqual(added["reference"]["ref_id"], "ref_01")
            self.assertEqual(added["reference"]["mime_type"], "image/png")

            refs = job_store.list_reference_images(job_id=job_id, jobs_root=jobs_root)
            self.assertEqual(len(refs), 1)
            self.assertTrue(Path(refs[0]["stored_path"]).is_file())

            with patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root):
                plan_res = asyncio.run(
                    plan_tools.save_storyboard_plan(
                        raw_prompt="Create perfume ad",
                        goal="Showcase amber perfume bottle",
                        design_spec="0.16m tall glass flacon with brushed gold cap",
                        product_name="amber_flacon",
                        product_category="fragrance",
                        scenes=[
                            {
                                "id": "hero_orbit",
                                "start_frame": 1,
                                "end_frame": 120,
                                "visual_goal": "Establish amber silhouette",
                                "camera_action": "Smooth 3/4 orbit",
                            }
                        ],
                        job_id=job_id,
                    )
                )
            self.assertEqual(plan_res["status"], "success")
            self.assertEqual(plan_res["job_id"], job_id)
            self.assertEqual(plan_res["reference_images"], [refs[0]["filename"]])

    def test_invalid_reference_and_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_file = tmp_path / "not_an_image.png"
            bad_file.write_text("hello world", encoding="utf-8")
            with self.assertRaises(ValueError):
                job_store.add_reference_image(
                    job_id=None,
                    source_path=bad_file,
                    jobs_root=tmp_path / "jobs",
                )
            with self.assertRaises(ValueError):
                job_store.validate_identifier("../escape", "job_id")


class RealBlenderTelemetryAndInspectorTests(unittest.TestCase):
    def _run_telemetry_only(self, script_text: str, out_dir: Path) -> dict:
        blender_bin = blender_tools.resolve_blender_bin()
        script_path = out_dir / "scene.py"
        script_path.write_text(script_text, encoding="utf-8")
        cmd = [
            blender_bin,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(blender_tools.RUNNER_PATH),
            "--",
            "--script",
            str(script_path),
            "--mode",
            "preview",
            "--telemetry-only",
        ]
        env = blender_tools.build_sandboxed_env(out_dir, mode="preview")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(proc.returncode, 0, f"Blender failed:\n{proc.stdout}\n{proc.stderr}")
        return json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))

    def test_metrics_config_loaded_and_valid(self) -> None:
        cfg = metrics_config.load_metrics_config()
        self.assertEqual(cfg["schema_version"], "llm-code2video-metrics-v1.0")
        gates = cfg["core_metrics_gates"]
        for prefix in [f"M{i:02d}_" for i in range(1, 19)]:
            self.assertTrue(
                any(k.startswith(prefix) for k in gates),
                f"Missing metric gate with prefix {prefix} in code2video_optimization_metrics.json",
            )
        self.assertEqual(gates["M03_pbr_material_ratio_min"], 0.85)
        self.assertEqual(gates["M11_bvh_mesh_penetrations_max"], 0)
        self.assertEqual(cfg["implementation_roadmap"]["phase_1"]["status"], "implemented")

    def test_good_commercial_scene_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = self._run_telemetry_only(GOOD_COMMERCIAL_SCENE_PY, Path(tmp))
        self.assertTrue(telemetry["scale_sanity"])
        self.assertTrue(telemetry["material_pbr_sanity"])
        self.assertTrue(telemetry["scene_hygiene"])
        self.assertTrue(telemetry["motion_detected"])
        self.assertEqual(telemetry["default_named_objects"], [])
        self.assertEqual(telemetry["bvh_penetration_count"], 0)
        self.assertTrue(telemetry["collision_safety_sanity"])
        self.assertLessEqual(telemetry["contact_vertical_gap_mm"], 0.5)
        self.assertLessEqual(telemetry["contact_tangential_slip_mm"], 0.1)
        self.assertTrue(telemetry["contact_placement_sanity"])
        self.assertLessEqual(telemetry["camera_trajectory_error_pct"], 2.0)
        self.assertLessEqual(telemetry["camera_heading_error_deg"], 1.5)
        self.assertTrue(telemetry["camera_trajectory_sanity"])
        self.assertEqual(telemetry["event_timing_error_frames"], 0)
        self.assertTrue(telemetry["timing_alignment_sanity"])
        readiness = telemetry["downstream_readiness"]
        self.assertTrue(readiness["cycles_ready"])
        self.assertIsNone(readiness["i2v_ready"])
        self.assertTrue(readiness["overall_ready"])
        self.assertEqual(readiness["readiness_score"], 1.0)

    def test_phase1_detects_bvh_penetration_and_floating_contact(self) -> None:
        colliding_floating_scene = """import bpy

def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 24

    mat = bpy.data.materials.new("Mat_Metal")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = 0.9

    # Floating 12mm above Studio_Floor (z=0.0)
    bpy.ops.mesh.primitive_cube_add(size=0.10, location=(0.0, 0.0, 0.062))
    body = bpy.context.active_object
    body.name = "Hero_Body"
    body.data.materials.append(mat)

    # Interpenetrates Hero_Body by 15mm vertically
    bpy.ops.mesh.primitive_cube_add(size=0.06, location=(0.0, 0.0, 0.127))
    cap = bpy.context.active_object
    cap.name = "Hero_Cap"
    cap.data.materials.append(mat)
    cap.keyframe_insert("location", frame=1)
    cap.location.z = 0.16
    cap.keyframe_insert("location", frame=24)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Studio_Floor"

    target = bpy.data.objects.new("Product_Target", None)
    bpy.context.collection.objects.link(target)
    target.location = (0.0, 0.0, 0.08)

    cam_data = bpy.data.cameras.new("Hero_Cam")
    cam = bpy.data.objects.new("Hero_Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.4, -0.5, 0.25)
    tr = cam.constraints.new(type="TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"
    scene.camera = cam
"""
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = self._run_telemetry_only(colliding_floating_scene, Path(tmp))
        self.assertGreaterEqual(telemetry["bvh_penetration_count"], 1)
        self.assertGreaterEqual(telemetry["max_penetration_depth_mm"], 5.0)
        self.assertFalse(telemetry["collision_safety_sanity"])
        self.assertGreaterEqual(telemetry["contact_vertical_gap_mm"], 10.0)
        self.assertFalse(telemetry["contact_placement_sanity"])
        self.assertFalse(telemetry["downstream_readiness"]["cycles_ready"])

    def test_phase1_ignores_flush_contact_and_fluid_immersion(self) -> None:
        flush_and_fluid_scene = """import bpy

def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 24

    mat = bpy.data.materials.new("Glass_PBR")
    # Body rests flush on Studio_Floor at z=0.0..0.10
    bpy.ops.mesh.primitive_cube_add(size=0.10, location=(0.0, 0.0, 0.05))
    body = bpy.context.active_object
    body.name = "Bottle_Body"
    body.data.materials.append(mat)

    # Collar sits flush at z=0.10..0.12 (coplanar seam, 0mm penetration)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=0.02, location=(0.0, 0.0, 0.11))
    collar = bpy.context.active_object
    collar.name = "Bottle_Collar"
    collar.data.materials.append(mat)

    # Fluid liquid core inside bottle + dip tube immersed in liquid
    bpy.ops.mesh.primitive_cube_add(size=0.06, location=(0.0, 0.0, 0.045))
    liquid = bpy.context.active_object
    liquid.name = "Perfume_Amber_Liquid"
    liquid.data.materials.append(mat)

    bpy.ops.mesh.primitive_cylinder_add(radius=0.003, depth=0.07, location=(0.0, 0.0, 0.055))
    tube = bpy.context.active_object
    tube.name = "Perfume_Dip_Tube"
    tube.data.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Studio_Floor"

    target = bpy.data.objects.new("Product_Target", None)
    bpy.context.collection.objects.link(target)
    target.location = (0.0, 0.0, 0.06)

    cam_data = bpy.data.cameras.new("Hero_Cam")
    cam = bpy.data.objects.new("Hero_Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.4, -0.5, 0.22)
    cam.keyframe_insert("location", frame=1)
    cam.location = (-0.35, -0.5, 0.24)
    cam.keyframe_insert("location", frame=24)
    tr = cam.constraints.new(type="TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"
    scene.camera = cam
"""
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = self._run_telemetry_only(flush_and_fluid_scene, Path(tmp))
        self.assertEqual(telemetry["bvh_penetration_count"], 0)
        self.assertTrue(telemetry["collision_safety_sanity"])
        m11 = telemetry["phase1_metrics"]["M11_collision"]
        self.assertTrue(
            any("Perfume_Amber_Liquid" in pair for pair in m11["fluid_immersion_pairs"]),
            f"Expected fluid immersion pair, got {m11['fluid_immersion_pairs']}",
        )

    def test_phase1_timing_alignment_against_plan_json(self) -> None:
        plan_payload = {
            "total_frames": 48,
            "scenes": [
                {"id": "shot_1", "start_frame": 1, "end_frame": 24},
                {"id": "shot_2", "start_frame": 25, "end_frame": 48},
            ],
        }
        # Misaligned: GOOD_COMMERCIAL_SCENE_PY only has keyframes at [1, 48], missing transition at 24/25
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "plan.json").write_text(json.dumps(plan_payload), encoding="utf-8")
            telemetry_bad = self._run_telemetry_only(GOOD_COMMERCIAL_SCENE_PY, tmp_path)
        self.assertGreater(telemetry_bad["event_timing_error_frames"], 2)
        self.assertFalse(telemetry_bad["timing_alignment_sanity"])

        # Aligned: insert keyframe at frame 24 on cap
        aligned_script = GOOD_COMMERCIAL_SCENE_PY.replace(
            'cap.keyframe_insert(data_path="location", frame=1)',
            'cap.keyframe_insert(data_path="location", frame=1)\n    cap.keyframe_insert(data_path="location", frame=24)',
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "plan.json").write_text(json.dumps(plan_payload), encoding="utf-8")
            telemetry_ok = self._run_telemetry_only(aligned_script, tmp_path)
        self.assertLessEqual(telemetry_ok["event_timing_error_frames"], 2)
        self.assertEqual(telemetry_ok["cut_timing_error_frames"], 0)
        self.assertTrue(telemetry_ok["timing_alignment_sanity"])

    def test_phase1_camera_trajectory_jitter_detected(self) -> None:
        jitter_cam_script = GOOD_COMMERCIAL_SCENE_PY.replace(
            '    cam_obj.keyframe_insert(data_path="location", frame=1)\n'
            '    cam_obj.location = (-0.42, -0.68, 0.30)\n'
            '    cam_obj.keyframe_insert(data_path="location", frame=48)',
            '    cam_obj.keyframe_insert(data_path="location", frame=1)\n'
            '    for f_i in range(2, 48):\n'
            '        cam_obj.location = (0.50 if f_i % 2 == 0 else -0.50, -0.68, 0.26)\n'
            '        cam_obj.keyframe_insert(data_path="location", frame=f_i)\n'
            '    cam_obj.location = (-0.42, -0.68, 0.30)\n'
            '    cam_obj.keyframe_insert(data_path="location", frame=48)',
        )
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = self._run_telemetry_only(jitter_cam_script, Path(tmp))
        self.assertGreater(telemetry["camera_trajectory_error_pct"], 2.0)
        self.assertFalse(telemetry["camera_trajectory_sanity"])

    def test_phase2_m14_ast_parameterization_and_m16_tuning_step(self) -> None:
        param_script = """SCENE_PARAMS = {
    "bottle_height_m": 0.16,
    "cap_lift_z": 0.20,
    "key_energy": 100.0,
    "roughness": 0.08,
    "lens_mm": 42.0,
}

def build_scene():
    h = SCENE_PARAMS["bottle_height_m"]
    z = SCENE_PARAMS["cap_lift_z"]
    return h + z
"""
        magic_script = """def build_scene():
    foo(0.16, 0.24, 0.38, 12.5, 45.2, 88.3, 0.77, 0.91)
    bar(3.14, 2.71, 9.81, 0.42, 0.13, 0.66)
"""
        m14_good = code_governance.analyze_parameterization(param_script)
        self.assertTrue(m14_good["has_scene_params"])
        self.assertGreaterEqual(m14_good["scene_params_count"], 5)
        self.assertGreaterEqual(m14_good["named_numeric_param_ratio"], 0.70)
        self.assertTrue(m14_good["passed"])

        m14_bad = code_governance.analyze_parameterization(magic_script)
        self.assertFalse(m14_bad["has_scene_params"])
        self.assertLess(m14_bad["named_numeric_param_ratio"], 0.70)
        self.assertFalse(m14_bad["passed"])

        # M16 fine-grained 15% tuning step vs coarse 100% jump
        fine_script = param_script.replace("100.0", "115.0").replace("0.20", "0.23")
        m16_fine = code_governance.analyze_refinement_step(param_script, fine_script)
        self.assertEqual(m16_fine["changed_param_count"], 2)
        self.assertAlmostEqual(m16_fine["median_step_size_pct"], 15.0, places=1)
        self.assertTrue(m16_fine["in_target_step_range"])
        self.assertFalse(m16_fine["coarse_jump_detected"])
        self.assertTrue(m16_fine["diff_locality_ok"])

        coarse_script = param_script.replace("100.0", "200.0").replace("0.20", "0.40")
        m16_coarse = code_governance.analyze_refinement_step(param_script, coarse_script)
        self.assertAlmostEqual(m16_coarse["median_step_size_pct"], 100.0, places=1)
        self.assertFalse(m16_coarse["in_target_step_range"])
        self.assertTrue(m16_coarse["coarse_jump_detected"])

    def test_phase2_m15_patch_regression_auto_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            with patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root):
                # 1. Baseline rev_001 passes all L1/L2/Phase 1 gates in preview mode
                r1 = asyncio.run(
                    blender_tools.run_blender_script(
                        script=GOOD_COMMERCIAL_SCENE_PY,
                        mode="preview",
                        revision_note="Clean baseline",
                    )
                )
                self.assertEqual(r1["status"], "success", r1)
                job_id = r1["job_id"]
                self.assertEqual(r1["revision"], "rev_001")
                self.assertIn("code_governance", r1)
                self.assertIn("M14_parameterization", r1["code_governance"])

                # 2. Patch rev_002 introduces 15mm floating + cap penetration regression
                r2 = asyncio.run(
                    blender_tools.patch_job_script(
                        job_id=job_id,
                        edits=[
                            {
                                "target": "bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.06))",
                                "replacement": "bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.075))",
                            }
                        ],
                        mode="preview",
                        revision_note="Regressing float edit",
                    )
                )
                self.assertEqual(r2["status"], "rolled_back_regression", r2)
                self.assertEqual(r2["revision"], "rev_002")
                self.assertEqual(r2["rolled_back_to"], "rev_001")
                self.assertTrue(
                    any("contact_placement_sanity" in c for c in r2["regressed_checks"]),
                    f"Expected contact_placement_sanity regression, got {r2['regressed_checks']}",
                )
                # Active baseline pointer must have rolled back to rev_001
                active = job_store.read_active_revision(job_id=job_id, jobs_root=jobs_root)
                self.assertEqual(active["revision"], "rev_001")

                # 3. Clean subsequent patch starts from rev_001 (not rolled-back rev_002) and succeeds
                r3 = asyncio.run(
                    blender_tools.patch_job_script(
                        job_id=job_id,
                        edits=[
                            {
                                "target": "key_data.energy = 80.0",
                                "replacement": "key_data.energy = 92.0",
                            }
                        ],
                        mode="preview",
                        revision_note="Fine 15% key light bump",
                    )
                )
                self.assertEqual(r3["status"], "success", r3)
                self.assertEqual(r3["revision"], "rev_003")
                self.assertFalse(r3["regression_report"]["regression_detected"])
                active_after = job_store.read_active_revision(job_id=job_id, jobs_root=jobs_root)
                self.assertEqual(active_after["revision"], "rev_003")

    def test_phase2_m17_early_stop_visual_prior_and_plateau(self) -> None:
        l2_ok = {"cycles_ready": True, "i2v_ready": True, "overall_ready": True}

        # (a) L2 passed + only visual_prior_only defects remaining -> early stop to cycles_gpu
        vp_issues = [
            CriticIssue(
                severity="major",
                category="lighting",
                defect_class="visual_prior_only",
                frame_refs=["frame_0001.png"],
                description="Subtle multi-bounce glass caustics limited by Eevee preview.",
                actionable_fix="Delegate to offline Cycles GPU path tracing.",
            )
        ]
        res_vp = code_governance.evaluate_early_stop_policy(
            evaluation_issues=vp_issues,
            overall_score=3.8,
            passed=False,
            critic_round=1,
            max_rounds=3,
            previous_scores=[],
            downstream_readiness=l2_ok,
        )
        self.assertEqual(res_vp["next_action"], "handoff_downstream_early_stop")
        self.assertTrue(res_vp["early_stop_triggered"])
        self.assertEqual(res_vp["recommended_downstream_handoff"], "cycles_gpu")
        self.assertEqual(res_vp["visual_prior_issue_count"], 1)
        self.assertEqual(res_vp["structural_issue_count"], 0)

        # (b) L2 passed + 2 consecutive rounds with delta < 0.25 -> plateau early stop
        struct_issues = [
            CriticIssue(
                severity="major",
                category="materials",
                defect_class="structural_code",
                frame_refs=["frame_0001.png"],
                description="Minor brushed metal specularity tuning.",
                actionable_fix="Adjust setup_materials roughness.",
            )
        ]
        res_plateau = code_governance.evaluate_early_stop_policy(
            evaluation_issues=struct_issues,
            overall_score=3.8,
            passed=False,
            critic_round=3,
            max_rounds=4,
            previous_scores=[3.6, 3.7],
            downstream_readiness=l2_ok,
        )
        self.assertEqual(res_plateau["next_action"], "handoff_downstream_early_stop")
        self.assertTrue(res_plateau["early_stop_triggered"])
        self.assertIn("plateaued", (res_plateau["early_stop_reason"] or "").lower())

        # (c) Structural blocking issue on round 1 -> keep refining
        res_keep = code_governance.evaluate_early_stop_policy(
            evaluation_issues=struct_issues,
            overall_score=3.4,
            passed=False,
            critic_round=1,
            max_rounds=3,
            previous_scores=[],
            downstream_readiness=l2_ok,
        )
        self.assertEqual(res_keep["next_action"], "revise_and_repreview")
        self.assertFalse(res_keep["early_stop_triggered"])

    def test_bad_scene_fails_readiness_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            telemetry = self._run_telemetry_only(BAD_UNHYGIENIC_SCENE_PY, Path(tmp))
        self.assertFalse(telemetry["scale_sanity"])
        self.assertFalse(telemetry["material_pbr_sanity"])
        self.assertFalse(telemetry["scene_hygiene"])
        self.assertFalse(telemetry["motion_detected"])
        self.assertIn("Cube", telemetry["default_named_objects"])
        readiness = telemetry["downstream_readiness"]
        self.assertFalse(readiness["cycles_ready"])
        self.assertFalse(readiness["overall_ready"])
        self.assertEqual(readiness["readiness_score"], 0.0)

    def test_seed_smart_speaker_asset_inspector(self) -> None:
        speaker_obj = (
            PROJECT_ROOT
            / "benchmarks"
            / "cases"
            / "case_03_speaker_asset_commercial"
            / "assets"
            / "smart_speaker.obj"
        )
        self.assertTrue(speaker_obj.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            with patch("ads_video_agent.asset_tools.DEFAULT_ASSETS_LIBRARY", Path(tmp) / "lib"):
                res = asyncio.run(
                    blender_tools_register_asset_helper(speaker_obj)
                )
        self.assertEqual(res["status"], "success")
        insp = res["inspection"]
        self.assertTrue(insp["import_ok"])
        self.assertEqual(insp["animation_readiness"], "ready_multi_part")
        self.assertEqual(insp["mesh_object_count"], 3)
        self.assertEqual(insp["animatable_part_count"], 3)
        self.assertIsNone(insp["scale_warning"])

    def test_expanded_multi_part_obj_assets_inspector(self) -> None:
        asset_specs = [
            (
                PROJECT_ROOT
                / "benchmarks"
                / "cases"
                / "case_06_camera_lens_asset_exploded"
                / "assets"
                / "cinema_lens.obj",
                "test_cinema_lens",
                4,
            ),
            (
                PROJECT_ROOT
                / "benchmarks"
                / "cases"
                / "case_07_espresso_machine_asset_hero"
                / "assets"
                / "espresso_machine.obj",
                "test_espresso_machine",
                4,
            ),
        ]
        for obj_path, asset_name, expected_parts in asset_specs:
            self.assertTrue(obj_path.is_file(), f"Missing OBJ asset: {obj_path}")
            with tempfile.TemporaryDirectory() as tmp:
                with patch("ads_video_agent.asset_tools.DEFAULT_ASSETS_LIBRARY", Path(tmp) / "lib"):
                    res = asyncio.run(
                        blender_tools_register_asset_helper(obj_path, asset_name=asset_name)
                    )
            self.assertEqual(res["status"], "success", f"Asset inspect failed for {obj_path}: {res}")
            insp = res["inspection"]
            self.assertTrue(insp["import_ok"])
            self.assertEqual(insp["animation_readiness"], "ready_multi_part")
            self.assertEqual(insp["mesh_object_count"], expected_parts)
            self.assertEqual(insp["animatable_part_count"], expected_parts)
            self.assertIsNone(insp["scale_warning"])


async def blender_tools_register_asset_helper(
    obj_path: Path, asset_name: str = "test_speaker"
) -> dict:
    from ads_video_agent import asset_tools

    return await asset_tools.register_and_inspect_3d_asset(
        source=str(obj_path),
        asset_name=asset_name,
        license_info="CC0-seed",
        render_preview=False,
    )


class CriticPassGateAndLiveTests(unittest.TestCase):
    def test_evaluate_pass_gate_rules(self) -> None:
        ev = CriterionEvidence(
            reference_and_design_fidelity="matches ref",
            framing_and_composition="centered",
            lighting_and_materials="clean 3-point",
            motion_and_temporal_coherence="smooth orbit",
            geometry_and_downstream_readiness="clean scale & PBR",
        )
        passing = CriticEvaluation(
            evidence=ev,
            scores=CriticScores(
                reference_and_design_fidelity=4,
                framing_and_composition=4,
                lighting_and_materials=4,
                motion_and_temporal_coherence=4,
                geometry_and_downstream_readiness=4,
            ),
            overall_score=4.0,
            summary="Good",
            issues=[],
        )
        overall, min_score, passed = critic_tools.evaluate_pass_gate(
            passing, pass_threshold=4.0, min_criterion_floor=3
        )
        self.assertEqual(overall, 4.0)
        self.assertEqual(min_score, 4)
        self.assertTrue(passed)

        low_floor = passing.model_copy(
            update={
                "scores": CriticScores(
                    reference_and_design_fidelity=5,
                    framing_and_composition=5,
                    lighting_and_materials=5,
                    motion_and_temporal_coherence=5,
                    geometry_and_downstream_readiness=2,
                )
            }
        )
        _, min_s2, passed2 = critic_tools.evaluate_pass_gate(
            low_floor, pass_threshold=4.0, min_criterion_floor=3
        )
        self.assertEqual(min_s2, 2)
        self.assertFalse(passed2)

        with_crit = passing.model_copy(
            update={
                "issues": [
                    CriticIssue(
                        severity="critical",
                        category="geometry",
                        frame_refs=["frame_0001.png"],
                        description="Broken mesh",
                        actionable_fix="Fix build_product",
                    )
                ]
            }
        )
        _, _, passed3 = critic_tools.evaluate_pass_gate(
            with_crit, pass_threshold=4.0, min_criterion_floor=3
        )
        self.assertFalse(passed3)

    def test_multi_provider_config_and_json_extraction(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            os.environ["GOOGLE_API_KEY"] = "test-gem"
            cfg_gem = critic_tools.resolve_critic_config()
            self.assertEqual(cfg_gem.provider, "gemini")
            self.assertEqual(cfg_gem.model, "gemini-4-hydrogen")
            self.assertEqual(cfg_gem.timeout_sec, 180)
            self.assertIsNone(cfg_gem.image_max_dim)
            self.assertIsNone(cfg_gem.reasoning_effort)

            cfg_oai = critic_tools.resolve_critic_config(provider="openai", api_key="sk-test")
            self.assertEqual(cfg_oai.provider, "openai")
            self.assertEqual(cfg_oai.model, "gpt-4o")
            self.assertEqual(cfg_oai.base_url, "https://api.openai.com/v1")
            self.assertEqual(cfg_oai.timeout_sec, 180)
            self.assertIsNone(cfg_oai.image_max_dim)
            self.assertIsNone(cfg_oai.reasoning_effort)

            os.environ["UNSLOTH_STUDIO_AUTH_TOKEN"] = "sk-unsloth-testtoken"
            cfg_unsloth = critic_tools.resolve_critic_config(provider="unsloth", api_mode="responses")
            self.assertEqual(cfg_unsloth.provider, "unsloth")
            self.assertEqual(cfg_unsloth.base_url, "http://127.0.0.1:8888/v1")
            self.assertEqual(cfg_unsloth.model, "default")
            self.assertEqual(cfg_unsloth.api_key, "sk-unsloth-testtoken")
            self.assertEqual(cfg_unsloth.api_mode, "responses")
            self.assertEqual(cfg_unsloth.timeout_sec, 600)
            self.assertEqual(cfg_unsloth.image_max_dim, 768)
            self.assertEqual(cfg_unsloth.reasoning_effort, "low")

            cfg_ds_local = critic_tools.resolve_critic_config(
                provider="deepseek", base_url="http://192.168.1.111:8888/v1", model="deepseek-vl2"
            )
            self.assertEqual(cfg_ds_local.provider, "deepseek")
            self.assertEqual(cfg_ds_local.api_key, "sk-unsloth-testtoken")
            self.assertEqual(cfg_ds_local.model, "deepseek-vl2")
            self.assertEqual(cfg_ds_local.timeout_sec, 600)
            self.assertEqual(cfg_ds_local.image_max_dim, 768)
            self.assertIsNone(cfg_ds_local.reasoning_effort)

            os.environ["CRITIC_IMAGE_MAX_DIM"] = "0"
            os.environ["CRITIC_REASONING_EFFORT"] = "none"
            cfg_unsloth_ovr = critic_tools.resolve_critic_config(provider="unsloth", api_mode="responses")
            self.assertIsNone(cfg_unsloth_ovr.image_max_dim)
            self.assertEqual(cfg_unsloth_ovr.reasoning_effort, "none")

            os.environ["CRITIC_IMAGE_MAX_DIM"] = "512"
            os.environ["CRITIC_REASONING_EFFORT"] = "auto"
            cfg_unsloth_ovr2 = critic_tools.resolve_critic_config(provider="unsloth", api_mode="responses")
            self.assertEqual(cfg_unsloth_ovr2.image_max_dim, 512)
            self.assertIsNone(cfg_unsloth_ovr2.reasoning_effort)

            from ads_video_agent import spec_extractor

            self.assertEqual(spec_extractor.resolve_extractor_config(provider="unsloth").timeout_sec, 600)
            self.assertEqual(spec_extractor.resolve_extractor_config(provider="gemini").timeout_sec, 45)
            self.assertEqual(spec_extractor.resolve_extractor_config(provider="openai_compatible").timeout_sec, 600)

        sample_json = json.dumps(
            {
                "evidence": {
                    "reference_and_design_fidelity": "matches ref",
                    "framing_and_composition": "centered",
                    "lighting_and_materials": "clean reflections",
                    "motion_and_temporal_coherence": "smooth orbit",
                    "geometry_and_downstream_readiness": "clean scale",
                },
                "scores": {
                    "reference_and_design_fidelity": 4,
                    "framing_and_composition": 5,
                    "lighting_and_materials": 4,
                    "motion_and_temporal_coherence": 4,
                    "geometry_and_downstream_readiness": 4,
                },
                "overall_score": 4.2,
                "summary": "Looks great.",
                "issues": [],
            }
        )
        wrapped = f"<think>Let me analyze frame_0001.png carefully...</think>\n```json\n{sample_json}\n```"
        parsed = critic_tools._extract_critic_json(wrapped)
        self.assertEqual(parsed.scores.framing_and_composition, 5)
        self.assertAlmostEqual(parsed.overall_score, 4.2, places=2)

    def test_openai_compatible_critic_mocked_and_fallback(self) -> None:
        import httpx

        sample_json = json.dumps(
            {
                "evidence": {
                    "reference_and_design_fidelity": "Matches silhouette",
                    "framing_and_composition": "Centered",
                    "lighting_and_materials": "Clean studio reflections",
                    "motion_and_temporal_coherence": "Smooth orbit",
                    "geometry_and_downstream_readiness": "Clean scale & PBR",
                },
                "scores": {
                    "reference_and_design_fidelity": 4,
                    "framing_and_composition": 4,
                    "lighting_and_materials": 4,
                    "motion_and_temporal_coherence": 5,
                    "geometry_and_downstream_readiness": 4,
                },
                "overall_score": 4.2,
                "summary": "Solid commercial pre-vis.",
                "issues": [],
            }
        )

        captured_payloads: list[dict] = []

        def fake_post(self_client, url, headers=None, json=None):  # noqa: A002
            captured_payloads.append(json)
            if "response_format" in json:
                return httpx.Response(
                    400,
                    text='{"error": "response_format is not supported by this local server"}',
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"<think>ok</think>\n{sample_json}"}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            with (
                patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root),
                patch.object(httpx.Client, "post", new=fake_post),
                patch.dict(
                    os.environ,
                    {
                        "CRITIC_PROVIDER": "qwen_local",
                        "CRITIC_API_MODE": "chat_completions",
                        "CRITIC_BASE_URL": "http://127.0.0.1:8000/v1",
                        "CRITIC_MODEL": "Qwen2.5-VL-7B-Instruct",
                        "CRITIC_API_KEY": "EMPTY",
                    },
                ),
            ):
                rev_ctx = job_store.create_or_next_revision(
                    script=GOOD_COMMERCIAL_SCENE_PY,
                    mode="preview",
                    jobs_root=jobs_root,
                )
                preview_dir = rev_ctx.rev_dir / "preview"
                preview_dir.mkdir(parents=True, exist_ok=True)
                (preview_dir / "frame_0001.png").write_bytes(_make_valid_png_bytes(gradient=True))
                (rev_ctx.rev_dir / "telemetry.json").write_text(
                    json.dumps({"downstream_readiness": {"cycles_ready": True, "overall_ready": True, "readiness_score": 1.0}}),
                    encoding="utf-8",
                )
                res = asyncio.run(critic_tools.evaluate_preview_with_critic(job_id=rev_ctx.job_id))

        self.assertEqual(res["status"], "success", res)
        self.assertEqual(res["report"]["model_used"], "qwen_local:Qwen2.5-VL-7B-Instruct")
        self.assertTrue(res["report"]["passed"])
        self.assertEqual(len(captured_payloads), 2)
        self.assertIn("response_format", captured_payloads[0])
        self.assertNotIn("response_format", captured_payloads[1])
        user_parts = captured_payloads[0]["messages"][1]["content"]
        self.assertTrue(any(p.get("type") == "image_url" for p in user_parts))

    def test_unsloth_responses_api_mocked_and_fallback(self) -> None:
        import httpx

        sample_json = json.dumps(
            {
                "evidence": {
                    "reference_and_design_fidelity": "Matches reference bottle cleanly",
                    "framing_and_composition": "Centered 3/4 framing",
                    "lighting_and_materials": "Crisp gold speculars",
                    "motion_and_temporal_coherence": "Smooth orbit and cap lift",
                    "geometry_and_downstream_readiness": "Clean meter scale & PBR",
                },
                "scores": {
                    "reference_and_design_fidelity": 4,
                    "framing_and_composition": 5,
                    "lighting_and_materials": 4,
                    "motion_and_temporal_coherence": 5,
                    "geometry_and_downstream_readiness": 4,
                },
                "overall_score": 4.4,
                "summary": "Unsloth Responses API critique passed.",
                "issues": [],
            }
        )

        captured_calls: list[tuple[str, dict, dict]] = []

        def fake_post(self_client, url, headers=None, json=None):  # noqa: A002
            captured_calls.append((url, headers or {}, json or {}))
            if "text" in (json or {}):
                return httpx.Response(400, text='{"error": "text.format json_object unsupported"}')
            return httpx.Response(
                200,
                json={
                    "id": "resp_unsloth_123",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": f"<think>Checking frames...</think>\n```json\n{sample_json}\n```",
                                }
                            ],
                        }
                    ],
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            with (
                patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root),
                patch.object(httpx.Client, "post", new=fake_post),
                patch.dict(
                    os.environ,
                    {
                        "CRITIC_PROVIDER": "unsloth",
                        "CRITIC_API_MODE": "responses",
                        "UNSLOTH_STUDIO_AUTH_TOKEN": "sk-unsloth-local-secret",
                    },
                    clear=False,
                ),
            ):
                os.environ.pop("CRITIC_MODEL", None)
                os.environ.pop("CRITIC_BASE_URL", None)
                os.environ.pop("CRITIC_API_KEY", None)
                rev_ctx = job_store.create_or_next_revision(
                    script=GOOD_COMMERCIAL_SCENE_PY,
                    mode="preview",
                    jobs_root=jobs_root,
                )
                preview_dir = rev_ctx.rev_dir / "preview"
                preview_dir.mkdir(parents=True, exist_ok=True)
                (preview_dir / "frame_0001.png").write_bytes(_make_valid_png_bytes(gradient=True))
                (rev_ctx.rev_dir / "telemetry.json").write_text(
                    json.dumps({"downstream_readiness": {"cycles_ready": True, "overall_ready": True, "readiness_score": 1.0}}),
                    encoding="utf-8",
                )
                res = asyncio.run(critic_tools.evaluate_preview_with_critic(job_id=rev_ctx.job_id))

        self.assertEqual(res["status"], "success", res)
        self.assertEqual(res["report"]["model_used"], "unsloth:default")
        self.assertTrue(res["report"]["passed"])
        self.assertEqual(len(captured_calls), 2)
        url0, hdrs0, body0 = captured_calls[0]
        self.assertEqual(url0, "http://127.0.0.1:8888/v1/responses")
        self.assertEqual(hdrs0.get("Authorization"), "Bearer sk-unsloth-local-secret")
        self.assertIn("instructions", body0)
        self.assertIn("text", body0)
        self.assertEqual(body0.get("reasoning"), {"effort": "low"})
        self.assertNotIn("text", captured_calls[1][2])
        content_blocks = body0["input"][0]["content"]
        self.assertTrue(any(b.get("type") == "input_text" for b in content_blocks))
        self.assertTrue(
            any(
                b.get("type") == "input_image" and str(b.get("image_url", "")).startswith("data:image/png;base64,")
                for b in content_blocks
            )
        )

    def test_local_critic_image_compression_and_reasoning_fallback(self) -> None:
        import httpx

        # 1. Tiny PNG should remain untouched (no upscaling)
        tiny_png = _make_valid_png_bytes(width=64, height=64, gradient=True)
        out_tiny, mime_tiny = critic_tools._prepare_critic_image(tiny_png, "image/png", max_dim=768, jpeg_quality=80)
        self.assertEqual(mime_tiny, "image/png")
        self.assertEqual(out_tiny, tiny_png)

        # 2. Large 1280x720 preview PNG should compress to JPEG well under 150 KB
        sample_720p = (
            PROJECT_ROOT
            / "jobs"
            / "generated"
            / "20261216_083619_434b"
            / "revisions"
            / "rev_004"
            / "preview"
            / "frame_0001.png"
        )
        large_png = sample_720p.read_bytes() if sample_720p.is_file() else _make_valid_png_bytes(width=1280, height=720, gradient=True)
        out_jpg, mime_jpg = critic_tools._prepare_critic_image(large_png, "image/png", max_dim=768, jpeg_quality=80)
        self.assertEqual(mime_jpg, "image/jpeg")
        self.assertLess(len(out_jpg), 150_000)
        self.assertLess(len(out_jpg), len(large_png))

        # 3. Mocked Responses API rejecting `reasoning` should strip it and succeed on retry
        sample_json = json.dumps(
            {
                "evidence": {
                    "reference_and_design_fidelity": "Matches reference",
                    "framing_and_composition": "Centered",
                    "lighting_and_materials": "Clean studio reflections",
                    "motion_and_temporal_coherence": "Smooth orbit",
                    "geometry_and_downstream_readiness": "Clean scale & PBR",
                },
                "scores": {
                    "reference_and_design_fidelity": 4,
                    "framing_and_composition": 4,
                    "lighting_and_materials": 4,
                    "motion_and_temporal_coherence": 4,
                    "geometry_and_downstream_readiness": 4,
                },
                "overall_score": 4.0,
                "summary": "Passed after stripping unsupported reasoning field.",
                "issues": [],
            }
        )
        seen_payloads: list[dict] = []

        def fake_post(self_client, url, headers=None, json=None):  # noqa: A002
            seen_payloads.append(dict(json or {}))
            if "reasoning" in (json or {}):
                return httpx.Response(400, text='{"error": "Unknown field reasoning"}')
            return httpx.Response(200, json={"output_text": sample_json})

        cfg = critic_tools.CriticConfig(
            provider="unsloth",
            model="default",
            base_url="http://127.0.0.1:8888/v1",
            api_key="EMPTY",
            api_mode="responses",
            timeout_sec=600,
            image_max_dim=768,
            reasoning_effort="low",
        )
        with patch.object(httpx.Client, "post", new=fake_post):
            ev, model_used = critic_tools._call_openai_responses_critic(
                [{"type": "text", "text": "Evaluate"}, {"type": "image", "data": tiny_png, "mime_type": "image/png"}],
                cfg,
            )
        self.assertEqual(model_used, "unsloth:default")
        self.assertAlmostEqual(ev.overall_score, 4.0, places=2)
        self.assertEqual(len(seen_payloads), 2)
        self.assertEqual(seen_payloads[0].get("reasoning"), {"effort": "low"})
        self.assertNotIn("reasoning", seen_payloads[1])

    def test_evaluate_preview_with_critic_live_with_reference(self) -> None:
        _require_live_api_key()
        ref_sheet = (
            PROJECT_ROOT
            / "benchmarks"
            / "cases"
            / "case_01_perfume_bottle_procedural"
            / "ref_perfume_sheet.png"
        )
        self.assertTrue(ref_sheet.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            with patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root):
                added = job_store.add_reference_image(
                    job_id=None,
                    source_path=ref_sheet,
                    role="product_hero",
                    notes="Amber flacon reference sheet",
                    jobs_root=jobs_root,
                )
                job_id = added["job_id"]
                rev_ctx = job_store.create_or_next_revision(
                    script=GOOD_COMMERCIAL_SCENE_PY,
                    mode="preview",
                    job_id=job_id,
                    jobs_root=jobs_root,
                )
                preview_dir = rev_ctx.rev_dir / "preview"
                preview_dir.mkdir(parents=True, exist_ok=True)
                (preview_dir / "frame_0001.png").write_bytes(_make_valid_png_bytes(gradient=True))
                (preview_dir / "frame_0048.png").write_bytes(_make_valid_png_bytes(gradient=True))
                (rev_ctx.rev_dir / "telemetry.json").write_text(
                    json.dumps(
                        {
                            "scale_sanity": True,
                            "material_pbr_sanity": True,
                            "scene_hygiene": True,
                            "motion_detected": True,
                            "min_camera_view_ratio": 1.0,
                            "downstream_readiness": {
                                "cycles_ready": True,
                                "i2v_ready": True,
                                "overall_ready": True,
                                "readiness_score": 1.0,
                            },
                        }
                    ),
                    encoding="utf-8",
                )

                res = asyncio.run(
                    critic_tools.evaluate_preview_with_critic(job_id=job_id)
                )

        self.assertEqual(res["status"], "success", f"Live critic failed: {res}")
        report = res["report"]
        self.assertEqual(report["rubric_version"], "v2.0-commercial-bars")
        self.assertEqual(len(report["evaluated_references"]), 1)
        self.assertIn("ref_perfume_sheet", report["evaluated_references"][0])
        self.assertEqual(report["evaluated_frames"], ["frame_0001.png", "frame_0048.png"])
        for val in report["scores"].values():
            self.assertIn(val, (1, 2, 3, 4, 5))

    def test_fallback_on_unavailable_callback_live(self) -> None:
        _require_live_api_key()
        req = LlmRequest(
            model="gemini-4-hydrogen",
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Reply with the single word: OK")],
                )
            ],
        )
        err = genai_errors.ServerError(503, {"error": {"code": 503, "message": "Service Unavailable"}}, None)
        with self.assertLogs("ads_video_agent.agent", level="WARNING") as captured:
            resp = asyncio.run(
                fallback_on_unavailable_callback(None, req, err)  # type: ignore[arg-type]
            )
        self.assertIsNotNone(resp)
        self.assertTrue(any("503 UNAVAILABLE" in msg for msg in captured.output))


class BenchmarkHarnessTests(unittest.TestCase):
    def test_seed_cases_and_dry_run_cli(self) -> None:
        cases = load_benchmark_cases(PROJECT_ROOT / "benchmarks" / "cases")
        self.assertEqual(len(cases), 9)
        track_counts: dict[str, int] = {}
        for _, case in cases:
            track_counts[case.track] = track_counts.get(case.track, 0) + 1
        self.assertEqual(
            track_counts,
            {
                "procedural_from_ref": 3,
                "asset_conditioned": 3,
                "incremental_edit": 3,
            },
        )

        proc = subprocess.run(
            [
                str(PROJECT_ROOT / ".venv" / "bin" / "python"),
                "-m",
                "benchmarks.runner",
                "--suite",
                "benchmarks/cases",
                "--dry-run",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Dry-run OK: 9 valid cases", proc.stdout)

    def test_evaluator_l1_to_l4_and_diff_locality(self) -> None:
        diff_text = "--- rev_001/scene.py\n+++ rev_002/scene.py\n@@ -1,3 +1,3 @@\n-x = 1\n+x = 2\n"
        changed, ratio = compute_diff_locality(diff_text, 100)
        self.assertEqual(changed, 2)
        self.assertEqual(ratio, 0.02)

        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            rev1 = job_store.create_or_next_revision(
                script=GOOD_COMMERCIAL_SCENE_PY,
                mode="preview",
                jobs_root=jobs_root,
            )
            job_id = rev1.job_id
            job_store.update_revision_status(rev1, "success")
            (rev1.rev_dir / "final.blend").write_bytes(b"BLENDER")
            job_store.save_critic_report(
                job_id,
                rev1.revision,
                {
                    "overall_score": 3.4,
                    "min_score_observed": 3,
                    "passed": False,
                    "scores": {
                        "reference_and_design_fidelity": 4,
                        "framing_and_composition": 3,
                        "lighting_and_materials": 3,
                        "motion_and_temporal_coherence": 3,
                        "geometry_and_downstream_readiness": 4,
                    },
                    "model_used": "gemini-4-hydrogen",
                },
                jobs_root=jobs_root,
            )

            rev2 = job_store.create_or_next_revision(
                script=GOOD_COMMERCIAL_SCENE_PY.replace("key_data.energy = 80.0", "key_data.energy = 120.0"),
                mode="preview",
                job_id=job_id,
                jobs_root=jobs_root,
            )
            job_store.update_revision_status(rev2, "success")
            (rev2.rev_dir / "final.blend").write_bytes(b"BLENDER")
            (rev2.rev_dir / "telemetry.json").write_text(
                json.dumps(
                    {
                        "objects_in_camera_view_ratio": 1.0,
                        "min_camera_view_ratio": 1.0,
                        "motion_detected": True,
                        "pbr_material_ratio": 1.0,
                        "downstream_readiness": {
                            "cycles_ready": True,
                            "i2v_ready": True,
                            "overall_ready": True,
                            "readiness_score": 1.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            job_store.save_critic_report(
                job_id,
                rev2.revision,
                {
                    "overall_score": 4.4,
                    "min_score_observed": 4,
                    "passed": True,
                    "scores": {
                        "reference_and_design_fidelity": 5,
                        "framing_and_composition": 4,
                        "lighting_and_materials": 4,
                        "motion_and_temporal_coherence": 4,
                        "geometry_and_downstream_readiness": 5,
                    },
                    "model_used": "gemini-4-hydrogen",
                },
                jobs_root=jobs_root,
            )

            _, case = load_benchmark_cases(PROJECT_ROOT / "benchmarks" / "cases", "case_02_earbuds_case_edit")[0]
            res = evaluate_case_artifacts(
                case, job_id, elapsed_seconds=12.5, jobs_root=jobs_root
            )
            self.assertEqual(res.status, "passed")
            self.assertTrue(res.exec_success)
            self.assertTrue(res.cycles_ready)
            self.assertTrue(res.i2v_ready)
            self.assertTrue(res.critic_evaluated)
            self.assertEqual(res.critic_rounds, 2)
            self.assertAlmostEqual(res.score_delta, 1.0, places=2)
            self.assertEqual(res.diff_changed_lines, 2)

    def test_mandatory_critic_blocks_final_render_and_benchmark_pass(self) -> None:
        from ads_video_agent import commercial_spec

        with tempfile.TemporaryDirectory() as tmp:
            jobs_root = Path(tmp) / "jobs"
            with patch.object(job_store, "DEFAULT_JOBS_DIR", jobs_root):
                rev1 = job_store.create_or_next_revision(
                    script=GOOD_COMMERCIAL_SCENE_PY,
                    mode="preview",
                    jobs_root=jobs_root,
                )
                job_id = rev1.job_id
                job_store.update_revision_status(rev1, "success")
                (rev1.rev_dir / "final.blend").write_bytes(b"BLENDER")
                (rev1.rev_dir / "telemetry.json").write_text(
                    json.dumps(
                        {
                            "resolution": [1280, 720],
                            "fps": 24,
                            "frame_range": [1, 240],
                            "min_camera_view_ratio": 1.0,
                            "motion_detected": True,
                            "pbr_material_ratio": 1.0,
                            "total_vertex_count": 1200,
                            "light_count": 4,
                            "max_dimension_m": 0.16,
                            "scale_sanity": True,
                            "preview_frame_stats": [
                                {"frame": 1, "mean": 0.2, "highlight_clip_ratio": 0.01, "crushed_black_ratio": 0.2}
                            ],
                            "downstream_readiness": {
                                "cycles_ready": True,
                                "i2v_ready": True,
                                "overall_ready": True,
                                "readiness_score": 1.0,
                            },
                        }
                    ),
                    encoding="utf-8",
                )

                # 1. render_final_revision MUST block when Critic has not run
                blocked_missing = asyncio.run(
                    blender_tools.render_final_revision(job_id=job_id, revision="rev_001")
                )
                self.assertEqual(blocked_missing["status"], "critic_required")

                # 2. Benchmark evaluator MUST NOT mark case 'passed' without Critic
                _, case = load_benchmark_cases(PROJECT_ROOT / "benchmarks" / "cases", "case_01_perfume_bottle_procedural")[0]
                bench_res = evaluate_case_artifacts(case, job_id, elapsed_seconds=5.0, jobs_root=jobs_root)
                self.assertEqual(bench_res.status, "completed_below_gate")
                self.assertFalse(bench_res.critic_evaluated)

                # 3. CommercialAdSpec gate MUST fail when preview exists without Critic
                spec = commercial_spec.CommercialAdSpec.model_validate(
                    commercial_spec.get_brand_presets()["luxury_fragrance_dark"]
                )
                tel = json.loads((rev1.rev_dir / "telemetry.json").read_text(encoding="utf-8"))
                sg = commercial_spec.evaluate_spec_gates(spec, tel, critic_report=None)
                self.assertFalse(sg["passed"])
                self.assertFalse(sg["checks"]["critic_score_gate"])

                # 4. Failing Critic (revise_and_repreview) MUST still block render_final_revision
                job_store.save_critic_report(
                    job_id,
                    "rev_001",
                    {
                        "revision": "rev_001",
                        "overall_score": 3.2,
                        "min_score_observed": 3,
                        "passed": False,
                        "next_action": "revise_and_repreview",
                    },
                    jobs_root=jobs_root,
                )
                blocked_fail = asyncio.run(
                    blender_tools.render_final_revision(job_id=job_id, revision="rev_001")
                )
                self.assertEqual(blocked_fail["status"], "critic_gate_blocked")

                # 5. Once Critic passes (next_action='render_final'), render_final_revision unlocks
                job_store.save_critic_report(
                    job_id,
                    "rev_001",
                    {
                        "revision": "rev_001",
                        "overall_score": 4.4,
                        "min_score_observed": 4,
                        "passed": True,
                        "next_action": "render_final",
                    },
                    jobs_root=jobs_root,
                )
                async def _fake_run_final(**kwargs):
                    return {"status": "success", "job_id": job_id, "revision": "rev_002", "mode": "final"}

                with patch.object(blender_tools, "run_blender_script", side_effect=_fake_run_final):
                    unlocked = asyncio.run(
                        blender_tools.render_final_revision(job_id=job_id, revision="rev_001")
                    )
                self.assertEqual(unlocked["status"], "success")
                self.assertTrue(unlocked["critic_gate_verified"])


class CommercialSpecAndGateTests(unittest.TestCase):
    def test_spec_presets_vertical_format_and_yaml_markdown_import(self) -> None:
        from ads_video_agent import commercial_spec

        presets = commercial_spec.get_brand_presets()
        self.assertIn("luxury_fragrance_dark", presets)
        self.assertIn("clean_skincare_vertical", presets)
        vert = commercial_spec.CommercialAdSpec.model_validate(presets["clean_skincare_vertical"])
        self.assertEqual((vert.deliverable.width, vert.deliverable.height), (1080, 1920))
        self.assertEqual(vert.deliverable.total_frames, 240)

        yaml_doc = """
brand_name: Nova Optics
product_name: cinema_50mm
physical_height_m: 0.14
deliverable:
  aspect_preset: 16:9_fhd
  fps: 24
  duration_seconds: 8.0
color:
  primary_hex: "#181C24"
  accent_hex: "#E08E26"
  backdrop_hex: "#0A0C10"
  color_mood: dark_luxury
surface:
  smoothness_preset: satin_brushed
gates:
  min_vertex_count: 600
  min_pbr_ratio: 0.95
  forbid_major_issues: true
"""
        parsed_yaml, warns_y = commercial_spec.parse_brand_spec_document(yaml_doc, filename="nova.yaml")
        self.assertEqual(warns_y, [])
        self.assertEqual(parsed_yaml.brand_name, "Nova Optics")
        self.assertEqual((parsed_yaml.deliverable.width, parsed_yaml.deliverable.height), (1920, 1080))
        self.assertTrue(parsed_yaml.gates.forbid_major_issues)

        md_doc = """
Brand: Aura Skincare
Product: emerald_dropper
Format: 9:16 vertical 30fps 8s, height 0.13m
Colors: #227056, #D6A838, #E9ECEB (bright minimal studio)
Surface: satin brushed glass dropper
Mandatory:
- minimalist stone plinth
- clear glass pipette
Forbidden:
- muddy black shadows
"""
        parsed_md, warns_m = commercial_spec.parse_brand_spec_document(md_doc, filename="aura_guide.md")
        self.assertTrue(len(warns_m) >= 1)
        self.assertEqual(parsed_md.brand_name, "Aura Skincare")
        self.assertEqual(parsed_md.deliverable.aspect_preset, "9:16_vertical")
        self.assertEqual(parsed_md.deliverable.fps, 30)
        self.assertEqual(parsed_md.color.primary_hex, "#227056")
        self.assertIn("minimalist stone plinth", parsed_md.mandatory_elements)
        self.assertIn("muddy black shadows", parsed_md.forbidden_elements)

    def test_compile_prompt_and_strict_spec_gate_enforcement(self) -> None:
        from ads_video_agent import commercial_spec

        spec = commercial_spec.CommercialAdSpec.model_validate(
            commercial_spec.get_brand_presets()["luxury_fragrance_dark"]
        )
        compiled = commercial_spec.compile_commercial_prompt("Hero perfume reveal.", spec)
        self.assertIn("1280x720", compiled)
        self.assertIn("#E08E26", compiled)
        self.assertIn("COMMERCIAL AD SPECIFICATION & MANDATORY HARD GATES", compiled)

        good_telemetry = {
            "resolution": [1280, 720],
            "fps": 24,
            "frame_range": [1, 240],
            "min_camera_view_ratio": 0.95,
            "motion_detected": True,
            "pbr_material_ratio": 1.0,
            "total_vertex_count": 1200,
            "light_count": 5,
            "max_dimension_m": 0.16,
            "scale_sanity": True,
            "preview_frame_stats": [
                {"frame": 1, "mean": 0.18, "highlight_clip_ratio": 0.01, "crushed_black_ratio": 0.25}
            ],
        }
        good_critic = {"overall_score": 4.4, "min_score_observed": 4, "issues": []}
        res_ok = commercial_spec.evaluate_spec_gates(spec, good_telemetry, good_critic)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertEqual(res_ok["score"], 1.0)

        bad_telemetry = {
            **good_telemetry,
            "resolution": [640, 360],
            "total_vertex_count": 200,
            "light_count": 1,
        }
        res_bad = commercial_spec.evaluate_spec_gates(spec, bad_telemetry, good_critic)
        self.assertFalse(res_bad["passed"])
        self.assertFalse(res_bad["checks"]["resolution_exact"])
        self.assertFalse(res_bad["checks"]["geometry_craft_gate"])
        self.assertFalse(res_bad["checks"]["lighting_rig_gate"])

    def test_heuristic_chinese_and_english_prompt_extraction(self) -> None:
        from ads_video_agent import spec_extractor

        zh_prompt = (
            "为品牌 Atelier Amber 制作一条 8秒、9:16 竖屏、30fps 的暗黑奢华香水广告。"
            "主体为镜面抛光琥珀水晶玻璃瓶（高0.16m，主色 #E08E26，拉丝香槟金瓶盖 #E2C058，背景 #14171D）。"
            "镜头先环绕后推近并垂直提盖，Vision Critic 评分 >= 4.2，零重大缺陷。"
        )
        res, used = spec_extractor.extract_commercial_spec(zh_prompt, provider="heuristic")
        self.assertEqual(used, "heuristic:deterministic_rules")
        self.assertEqual(res.spec.deliverable.aspect_preset, "9:16_vertical")
        self.assertEqual((res.spec.deliverable.width, res.spec.deliverable.height), (1080, 1920))
        self.assertEqual(res.spec.deliverable.fps, 30)
        self.assertEqual(res.spec.deliverable.duration_seconds, 8.0)
        self.assertEqual(res.spec.motion.camera_movement, "orbit_then_push_in")
        self.assertEqual(res.spec.motion.product_action, "cap_lift_reveal")
        self.assertEqual(res.spec.color.primary_hex, "#E08E26")
        self.assertEqual(res.spec.surface.smoothness_preset, "mirror_gloss")
        self.assertAlmostEqual(res.spec.gates.min_critic_overall_score, 4.2, places=2)
        self.assertTrue(res.spec.gates.forbid_major_issues)
        self.assertTrue(len(res.extracted_fields) >= 5)

    def test_small_model_unsloth_extractor_and_graceful_fallback(self) -> None:
        import httpx

        from ads_video_agent import spec_extractor

        mock_result = {
            "scene_summary": "Dark luxury 1080p titanium watch showcase on obsidian plinth.",
            "video_goal": "Highlight brushed titanium bezel and sweeping chronograph hands.",
            "normalized_scene_prompt": "Brushed titanium chronograph watch on dark obsidian stand.",
            "spec": {
                "brand_name": "ChronoLab",
                "product_name": "chrono_titanium",
                "deliverable": {"aspect_preset": "16:9_fhd", "fps": 24, "duration_seconds": 10.0},
                "motion": {"camera_movement": "turntable_360", "product_action": "turntable_spin"},
                "color": {"primary_hex": "#A4ACB8", "accent_hex": "#D69E7C", "backdrop_hex": "#0E1016"},
                "surface": {"smoothness_preset": "satin_brushed"},
            },
            "extracted_fields": ["16:9_fhd", "24fps", "turntable_360", "satin_brushed"],
            "assumptions": ["Defaulted safe margin to 85%."],
        }

        def fake_post_ok(self_client, url, headers=None, json=None):  # noqa: A002
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"<think>extracting</think>\n{json_dumps_str}"}}]},
            )

        json_dumps_str = json.dumps(mock_result)
        with patch.object(httpx.Client, "post", new=fake_post_ok):
            res, used = spec_extractor.extract_commercial_spec(
                "Create a 10s 1080p 24fps 360 turntable watch ad",
                provider="unsloth",
                model="default",
                base_url="http://127.0.0.1:8888/v1",
                api_key="sk-unsloth-test",
            )
        self.assertEqual(used, "unsloth:default")
        self.assertEqual(res.spec.brand_name, "ChronoLab")
        self.assertEqual((res.spec.deliverable.width, res.spec.deliverable.height), (1920, 1080))

        # Verify graceful fallback when small model endpoint fails
        def fake_post_fail(self_client, url, headers=None, json=None):  # noqa: A002
            raise httpx.ConnectError("connection refused")

        with patch.object(httpx.Client, "post", new=fake_post_fail):
            res_fb, used_fb = spec_extractor.extract_commercial_spec(
                "1080p 24fps dark luxury amber glass perfume bottle cap lift",
                provider="unsloth",
                model="default",
                base_url="http://127.0.0.1:8888/v1",
            )
        self.assertEqual(used_fb, "deterministic_fallback")
        self.assertEqual(res_fb.spec.deliverable.aspect_preset, "16:9_fhd")
        self.assertTrue(any("deterministic parser" in a for a in res_fb.assumptions))

    def test_build_sandboxed_env_propagates_local_metal_render_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ,
                {
                    "CODE2VIDEO_RENDER_ENGINE": "CYCLES",
                    "CODE2VIDEO_LOCAL_RENDER_PROFILE": "fast",
                    "CODE2VIDEO_CYCLES_UPGRADE_GLASS": "1",
                    "CODE2VIDEO_HW_ENCODE": "1",
                    "CODE2VIDEO_METALRT": "ON",
                    "GOOGLE_API_KEY": "should-not-leak",
                },
                clear=False,
            ):
                env = blender_tools.build_sandboxed_env(Path(tmp), mode="final")
        self.assertEqual(env.get("CODE2VIDEO_RENDER_ENGINE"), "CYCLES")
        self.assertEqual(env.get("CODE2VIDEO_LOCAL_RENDER_PROFILE"), "fast")
        self.assertEqual(env.get("CODE2VIDEO_CYCLES_UPGRADE_GLASS"), "1")
        self.assertEqual(env.get("CODE2VIDEO_HW_ENCODE"), "1")
        self.assertEqual(env.get("CODE2VIDEO_METALRT"), "ON")
        self.assertNotIn("GOOGLE_API_KEY", env)


if __name__ == "__main__":
    unittest.main()
