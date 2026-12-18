"""Unit tests for the Commercial 3D Code2Video Studio UI FastAPI backend."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ads_video_agent import colab_cli_runner, critic_tools, job_store
from studio.app import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_png(width: int = 32, height: int = 24) -> bytes:
    raw = bytearray()
    for _ in range(height):
        raw.append(0)
        raw.extend(b"\x20\x40\x60" * width)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class StudioApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.jobs_root = self.tmp_path / "jobs"
        self.results_root = self.tmp_path / "results"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.results_root.mkdir(parents=True, exist_ok=True)

        # Seed a mock job with reference, plan, 2 revisions, preview PNG, blend, and critic
        ref_src = self.tmp_path / "hero.png"
        ref_src.write_bytes(_make_png())
        added = job_store.add_reference_image(
            job_id=None,
            source_path=ref_src,
            role="product_hero",
            notes="Test hero ref",
            jobs_root=self.jobs_root,
        )
        self.job_id = added["job_id"]
        self.ref_filename = added["reference"]["filename"]

        job_store.save_job_plan(
            request_data={"raw_prompt": "Test product commercial"},
            plan_data={
                "product_name": "test_flacon",
                "product_category": "fragrance",
                "design_spec": "0.16m glass bottle",
                "duration_seconds": 8.0,
                "fps": 24,
                "resolution": [1280, 720],
                "approval_status": "draft",
                "scenes": [
                    {
                        "id": "orbit",
                        "start_frame": 1,
                        "end_frame": 192,
                        "visual_goal": "Orbit bottle",
                        "camera_action": "Smooth 3/4 orbit",
                    }
                ],
            },
            job_id=self.job_id,
            jobs_root=self.jobs_root,
        )

        rev1 = job_store.create_or_next_revision(
            script="import bpy\nx = 1\n",
            mode="preview",
            job_id=self.job_id,
            revision_note="Initial preview",
            jobs_root=self.jobs_root,
        )
        job_store.update_revision_status(rev1, "success")
        (rev1.rev_dir / "final.blend").write_bytes(b"BLENDER-v530-DUMMY")
        prev_dir = rev1.rev_dir / "preview"
        prev_dir.mkdir(parents=True, exist_ok=True)
        (prev_dir / "frame_0001.png").write_bytes(_make_png())

        rev2 = job_store.create_or_next_revision(
            script="import bpy\nx = 2\n",
            mode="final",
            job_id=self.job_id,
            revision_note="Final export",
            jobs_root=self.jobs_root,
        )
        job_store.update_revision_status(rev2, "success")
        (rev2.rev_dir / "final.blend").write_bytes(b"BLENDER-v530-DUMMY-REV2")
        (rev2.rev_dir / "final.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 128)
        (rev2.rev_dir / "final_cycles_1080p.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 256)

        # Seed a mock benchmark run
        run_dir = self.results_root / "run_20261213_000001"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "run_id": "run_20261213_000001",
                    "suite_dir": str(PROJECT_ROOT / "benchmarks" / "cases"),
                    "generator_model": "gemini-4-hydrogen",
                    "critic_model": "gemini-4-hydrogen",
                    "mode": "preview",
                    "timestamp": "2026-12-13T00:00:01+00:00",
                    "total_cases": 1,
                    "exec_pass_rate": 1.0,
                    "readiness_pass_rate": 1.0,
                    "critic_pass_rate": 1.0,
                    "avg_readiness_score": 1.0,
                    "avg_overall_score": 4.4,
                    "results": [],
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "report.md").write_text("# Mock Report\n", encoding="utf-8")

        self.app = create_app(
            jobs_root=self.jobs_root,
            cases_dir=PROJECT_ROOT / "benchmarks" / "cases",
            results_dir=self.results_root,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_index_and_health(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Code2Video Commercial Studio", resp.text)
        self.assertIn("/static/app.js?v=", resp.text)
        self.assertIn("no-store", resp.headers.get("cache-control", ""))

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        data = health.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["job_count"], 1)
        self.assertEqual(data["benchmark_case_count"], 9)
        self.assertEqual(data["benchmark_run_count"], 1)
        self.assertIn("default_critic_provider", data)
        self.assertIn("default_critic_model", data)
        self.assertIn("default_critic_api_mode", data)
        self.assertNotIn("GOOGLE_API_KEY", json.dumps(data))

        probe = self.client.post("/api/critic/test-connection", json={"provider": "gemini"})
        self.assertEqual(probe.status_code, 200)
        self.assertEqual(probe.json()["provider"], "gemini")

        metrics_resp = self.client.get("/api/metrics/config")
        self.assertEqual(metrics_resp.status_code, 200)
        m_data = metrics_resp.json()
        self.assertEqual(m_data["schema_version"], "llm-code2video-metrics-v1.0")
        self.assertIn("core_metrics_gates", m_data)
        self.assertEqual(m_data["implementation_roadmap"]["phase_1"]["status"], "implemented")
        self.assertEqual(m_data["implementation_roadmap"]["phase_2"]["status"], "implemented")

    def test_jobs_detail_diff_approval_and_colab_export(self) -> None:
        jobs_resp = self.client.get("/api/jobs")
        self.assertEqual(jobs_resp.status_code, 200)
        jobs = jobs_resp.json()["jobs"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["job_id"], self.job_id)
        self.assertTrue(jobs[0]["has_cycles_video"])

        detail_resp = self.client.get(f"/api/jobs/{self.job_id}")
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()
        self.assertEqual(len(detail["revisions"]), 2)
        self.assertEqual(len(detail["revisions"][1]["videos"]), 2)

        script_resp = self.client.get(f"/api/jobs/{self.job_id}/revisions/rev_002/script")
        self.assertEqual(script_resp.status_code, 200)
        self.assertIn("x = 2", script_resp.json()["script"])

        diff_resp = self.client.get(
            f"/api/jobs/{self.job_id}/diff", params={"from_rev": "rev_001", "to_rev": "rev_002"}
        )
        self.assertEqual(diff_resp.status_code, 200)
        self.assertEqual(diff_resp.json()["added_lines"], 1)
        self.assertEqual(diff_resp.json()["removed_lines"], 1)

        approve_resp = self.client.post(
            f"/api/jobs/{self.job_id}/plan/approval",
            json={"approval_status": "approved"},
        )
        self.assertEqual(approve_resp.status_code, 200)
        self.assertEqual(approve_resp.json()["approval_status"], "approved")

        # Serve reference, preview, media
        self.assertEqual(
            self.client.get(f"/api/jobs/{self.job_id}/references/{self.ref_filename}").status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/api/jobs/{self.job_id}/revisions/rev_001/preview/frame_0001.png").status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/api/jobs/{self.job_id}/revisions/rev_002/media/final_cycles_1080p.mp4").status_code,
            200,
        )

        # Colab Free Tier notebook export
        nb_resp = self.client.get(f"/api/jobs/{self.job_id}/revisions/rev_002/colab-notebook")
        self.assertEqual(nb_resp.status_code, 200)
        nb = json.loads(nb_resp.content.decode("utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 5)
        self.assertIn("T4 GPU", "".join(nb["cells"][0]["source"]))

        # Custom Colab Free Tier query params (vertical 9:16, 30fps, 48 samples, Drive sync)
        nb_custom = self.client.get(
            f"/api/jobs/{self.job_id}/revisions/rev_002/colab-notebook"
            "?width=1080&height=1920&fps=30&samples=48&save_to_drive=true"
        )
        self.assertEqual(nb_custom.status_code, 200)
        nb_text = nb_custom.content.decode("utf-8")
        self.assertIn('\\"1080\\"', nb_text)
        self.assertIn('\\"1920\\"', nb_text)
        self.assertIn("samples = 48", nb_text)
        self.assertIn('\\"30\\"', nb_text)
        self.assertIn("drive.mount", nb_text)

        # Upload Colab Cycles MP4 back into rev_001 + reject invalid non-MP4
        fake_mp4 = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 128
        up_ok = self.client.post(
            f"/api/jobs/{self.job_id}/revisions/rev_001/upload-cycles-video",
            files={"file": ("colab_out.mp4", fake_mp4, "video/mp4")},
        )
        self.assertEqual(up_ok.status_code, 200)
        self.assertEqual(up_ok.json()["filename"], "final_cycles_1080p.mp4")

        up_bad = self.client.post(
            f"/api/jobs/{self.job_id}/revisions/rev_001/upload-cycles-video",
            files={"file": ("bad.txt", b"not an mp4 file at all 12345678901234567890", "text/plain")},
        )
        self.assertEqual(up_bad.status_code, 400)

        # Render-video endpoint validates missing revision AND mandatory Critic gate
        rv_missing = self.client.post(
            f"/api/jobs/{self.job_id}/revisions/rev_999/render-video",
            json={"render_engine": "BLENDER_EEVEE"},
        )
        self.assertEqual(rv_missing.status_code, 404)

        rv_no_critic = self.client.post(
            f"/api/jobs/{self.job_id}/revisions/rev_001/render-video",
            json={"render_engine": "BLENDER_EEVEE"},
        )
        self.assertEqual(rv_no_critic.status_code, 400)
        self.assertIn("Vision Critic", rv_no_critic.json()["detail"])

        # Run Vision Critic endpoint on rev_001
        async def _fake_critic_eval(**kwargs):
            rep = {
                "job_id": self.job_id,
                "revision": "rev_001",
                "overall_score": 4.4,
                "min_score_observed": 4,
                "passed": True,
                "next_action": "render_final",
            }
            job_store.save_critic_report(self.job_id, "rev_001", rep, jobs_root=self.jobs_root)
            return {"status": "success", "job_id": self.job_id, "revision": "rev_001", "report": rep}

        with patch.object(critic_tools, "_evaluate_preview_with_critic_impl", side_effect=_fake_critic_eval):
            rc_resp = self.client.post(
                f"/api/jobs/{self.job_id}/revisions/rev_001/run-critic",
                json={"focus_notes": "Check luxury glass"},
            )
            self.assertEqual(rc_resp.status_code, 200)
            self.assertIn("task_id", rc_resp.json())

        # Ensure rev_001 has passing critic.json so Colab CLI gate passes in the test below
        job_store.save_critic_report(
            self.job_id,
            "rev_001",
            {
                "job_id": self.job_id,
                "revision": "rev_001",
                "overall_score": 4.4,
                "min_score_observed": 4,
                "passed": True,
                "next_action": "render_final",
            },
            jobs_root=self.jobs_root,
        )

        # Colab CLI status endpoint
        st_resp = self.client.get("/api/colab/status")
        self.assertEqual(st_resp.status_code, 200)
        st = st_resp.json()
        self.assertIn("installed", st)
        self.assertIn("authenticated", st)
        self.assertIn("auth_command", st)

        # Colab CLI direct render: 400 when unauthenticated, 404 when missing blend, 200 when ready
        with patch.object(
            colab_cli_runner,
            "check_colab_cli_status",
            return_value={
                "installed": True,
                "colab_bin": "/usr/local/bin/colab",
                "version": "0.8.1",
                "authenticated": False,
                "auth_command": "colab sessions",
                "message": "Not signed in",
            },
        ):
            r_unauth = self.client.post(
                f"/api/jobs/{self.job_id}/revisions/rev_002/render-colab-cli",
                json={"gpu": "T4"},
            )
            self.assertEqual(r_unauth.status_code, 400)

        r_missing = self.client.post(
            f"/api/jobs/{self.job_id}/revisions/rev_999/render-colab-cli",
            json={"gpu": "T4"},
        )
        self.assertEqual(r_missing.status_code, 404)

        with patch.object(
            colab_cli_runner,
            "check_colab_cli_status",
            return_value={
                "installed": True,
                "colab_bin": "/usr/local/bin/colab",
                "version": "0.8.1",
                "authenticated": True,
                "auth_command": "colab sessions",
                "message": "Ready",
            },
        ), patch.object(
            colab_cli_runner,
            "render_revision_on_colab_t4",
            return_value={
                "mp4_path": str(self.jobs_root / self.job_id / "revisions" / "rev_001" / "final_cycles_1080p.mp4"),
                "filename": "final_cycles_1080p.mp4",
                "size_bytes": 256,
                "video_metadata": {"valid": True, "width": 1920, "height": 1080},
                "session_name": "c2v_test",
            },
        ):
            r_ok = self.client.post(
                f"/api/jobs/{self.job_id}/revisions/rev_001/render-colab-cli",
                json={"width": 1920, "height": 1080, "fps": 24, "samples": "48", "gpu": "T4"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["gpu"], "T4")
            self.assertIn("task_id", r_ok.json())

        # Colab CLI in-Studio OAuth endpoints (start, submit, logout)
        with patch.object(
            colab_cli_runner,
            "start_colab_auth_flow",
            return_value={
                "already_authenticated": False,
                "auth_session_id": "cauth_12345678",
                "auth_url": "https://accounts.google.com/o/oauth2/auth?client_id=test",
                "message": "Open URL",
            },
        ):
            a_start = self.client.post("/api/colab/auth/start")
            self.assertEqual(a_start.status_code, 200)
            self.assertEqual(a_start.json()["auth_session_id"], "cauth_12345678")
            self.assertTrue(a_start.json()["auth_url"].startswith("https://accounts.google.com/"))

        with patch.object(
            colab_cli_runner,
            "submit_colab_auth_code",
            return_value={
                "ok": True,
                "status": {"installed": True, "authenticated": True, "version": "0.8.1"},
                "message": "Authenticated",
            },
        ):
            a_sub = self.client.post(
                "/api/colab/auth/submit",
                json={"auth_session_id": "cauth_12345678", "code": "4/0Atestcode123"},
            )
            self.assertEqual(a_sub.status_code, 200)
            self.assertTrue(a_sub.json()["ok"])

        with patch.object(
            colab_cli_runner,
            "submit_colab_auth_code",
            side_effect=RuntimeError("Sign-in session expired"),
        ):
            a_err = self.client.post(
                "/api/colab/auth/submit",
                json={"auth_session_id": "cauth_expired", "code": "badcode"},
            )
            self.assertEqual(a_err.status_code, 400)

        with patch.object(
            colab_cli_runner,
            "sign_out_colab_cli",
            return_value={
                "ok": True,
                "status": {"installed": True, "authenticated": False, "version": "0.8.1"},
                "message": "Signed out",
            },
        ):
            a_out = self.client.post("/api/colab/auth/logout")
            self.assertEqual(a_out.status_code, 200)
            self.assertTrue(a_out.json()["ok"])

    def test_benchmarks_cases_runs_and_path_traversal_protection(self) -> None:
        cases_resp = self.client.get("/api/benchmarks/cases")
        self.assertEqual(cases_resp.status_code, 200)
        payload = cases_resp.json()
        self.assertEqual(payload["count"], 9)
        self.assertEqual(
            payload["tracks"],
            {
                "procedural_from_ref": 3,
                "asset_conditioned": 3,
                "incremental_edit": 3,
            },
        )

        # Serve a benchmark case reference image
        ref_url = payload["cases"][0]["reference_images"][0]["url"]
        self.assertEqual(self.client.get(ref_url).status_code, 200)

        # Benchmark runs
        runs_resp = self.client.get("/api/benchmarks/runs")
        self.assertEqual(runs_resp.status_code, 200)
        self.assertEqual(runs_resp.json()["count"], 1)

        run_detail = self.client.get("/api/benchmarks/runs/run_20261213_000001")
        self.assertEqual(run_detail.status_code, 200)
        self.assertIn("Mock Report", run_detail.json()["report_md"])

        # Path traversal protection
        bad_urls = [
            f"/api/jobs/{self.job_id}/references/..%2Fjob_meta.json",
            f"/api/jobs/{self.job_id}/revisions/rev_002/media/scene.py",
            "/api/benchmarks/cases/case_01_perfume_bottle_procedural/file/..%2F..%2Frunner.py",
        ]
        for url in bad_urls:
            r = self.client.get(url)
            self.assertIn(r.status_code, (400, 404), f"Expected 400/404 for {url}, got {r.status_code}")

    def test_commercial_spec_presets_import_and_compile_endpoints(self) -> None:
        presets_resp = self.client.get("/api/specs/presets")
        self.assertEqual(presets_resp.status_code, 200)
        presets = presets_resp.json()["presets"]
        self.assertIn("luxury_fragrance_dark", presets)
        self.assertIn("clean_skincare_vertical", presets)

        # Import a Markdown brand guide via multipart upload
        md_bytes = (
            "Brand: Atelier Test\n"
            "Format: 9:16 30fps 8s\n"
            "Colors: #123456 #ABCDEF #0B0D12\n"
            "Mandatory:\n- brushed gold cap\n"
        ).encode("utf-8")
        imp_resp = self.client.post(
            "/api/specs/import",
            files={"file": ("brand_guide.md", md_bytes, "text/markdown")},
            data={"prompt": "Luxury reveal"},
        )
        self.assertEqual(imp_resp.status_code, 200)
        imp = imp_resp.json()
        self.assertEqual(imp["spec"]["brand_name"], "Atelier Test")
        self.assertEqual(imp["spec"]["deliverable"]["aspect_preset"], "9:16_vertical")
        self.assertIn("1080x1920", imp["compiled_preview"])

        # Compile endpoint
        comp_resp = self.client.post(
            "/api/specs/compile",
            json={"prompt": "Hero packshot", "spec": presets["luxury_fragrance_dark"]},
        )
        self.assertEqual(comp_resp.status_code, 200)
        self.assertEqual(comp_resp.json()["total_frames"], 240)
        self.assertIn("#E08E26", comp_resp.json()["compiled_prompt"])

        # Extract endpoint (Mode 1 Smart Parse)
        ext_resp = self.client.post(
            "/api/specs/extract",
            json={
                "prompt": "制作一条8秒 9:16 30fps 祖母绿玻璃精华滴管瓶广告，镜面高光，提盖展示，评分 >= 4.2",
                "provider": "heuristic",
            },
        )
        self.assertEqual(ext_resp.status_code, 200)
        ext_payload = ext_resp.json()
        self.assertEqual(ext_payload["extractor_used"], "heuristic:deterministic_rules")
        self.assertEqual(ext_payload["extraction"]["spec"]["deliverable"]["aspect_preset"], "9:16_vertical")
        self.assertEqual(ext_payload["total_frames"], 240)
        self.assertIn("1080x1920", ext_payload["compiled_prompt"])

        # Local render profile request model accepts CYCLES + fast/balanced/quality
        from studio.app import RenderVideoRequest

        req_fast = RenderVideoRequest(render_engine="CYCLES", render_profile="fast")
        self.assertEqual(req_fast.render_engine, "CYCLES")
        self.assertEqual(req_fast.render_profile, "fast")


if __name__ == "__main__":
    unittest.main()
