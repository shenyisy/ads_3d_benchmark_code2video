"""Unit and integration tests for Open-Source VBench / VBench++ video evaluation & Studio UI APIs."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ads_video_agent import colab_cli_runner, job_store, telemetry_otel, video_benchmark
from studio.app import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_MP4 = PROJECT_ROOT / "jobs" / "generated" / "20261216_083619_434b" / "revisions" / "rev_004" / "final.mp4"
SAMPLE_REF = (
    PROJECT_ROOT
    / "jobs"
    / "generated"
    / "20261216_083619_434b"
    / "references"
    / "ref_01_ref_perfume_sheet.png"
)


class VideoBenchmarkVBenchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.jobs_root = self.root / "jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.root / "_otel" / "traces.jsonl"
        telemetry_otel.init_otel_telemetry(
            service_name="test-vbench",
            local_trace_file=self.trace_file,
            jobs_root=self.jobs_root,
            force_reinit=True,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_status_catalog_lists_all_eight_vbench_dimensions(self) -> None:
        st = video_benchmark.check_video_benchmark_status()
        self.assertTrue(st["builtin_available"], st)
        self.assertIsNotNone(st["ffmpeg_bin"])
        dim_keys = [d["key"] for d in st["dimensions"]]
        self.assertEqual(len(dim_keys), 8)
        for expected in (
            "subject_consistency",
            "background_consistency",
            "temporal_flickering",
            "motion_smoothness",
            "dynamic_degree",
            "aesthetic_quality",
            "imaging_quality",
            "i2v_subject",
        ):
            self.assertIn(expected, dim_keys)

    def test_live_vbench_eval_on_real_mp4_and_otel_emission(self) -> None:
        if not SAMPLE_MP4.is_file():
            self.skipTest(f"Sample MP4 not found: {SAMPLE_MP4}")

        refs = [SAMPLE_REF] if SAMPLE_REF.is_file() else []
        report = video_benchmark.evaluate_video_vbench(
            SAMPLE_MP4,
            reference_image_paths=refs,
            backend="builtin_vbench_lite",
            job_id="test_job_vbench",
            revision="rev_004",
        )
        self.assertEqual(report["backend_used"], "builtin_vbench_lite")
        self.assertEqual(report["video_filename"], "final.mp4")
        self.assertGreaterEqual(report["overall_score"], 0.0)
        self.assertLessEqual(report["overall_score"], 1.0)
        self.assertLess(report["elapsed_seconds"], 15.0)
        self.assertEqual(len(report["per_dimension"]), 8)

        for key, info in report["per_dimension"].items():
            if not info.get("skipped"):
                self.assertGreaterEqual(info["score"], 0.0, key)
                self.assertLessEqual(info["score"], 1.0, key)

        if refs:
            self.assertFalse(report["per_dimension"]["i2v_subject"]["skipped"])

        # Verify OTel span and metrics were emitted
        recs = telemetry_otel._load_span_records(trace_file=self.trace_file)
        vb_spans = [r for r in recs if r["name"] == "code2video.video_benchmark.eval"]
        self.assertEqual(len(vb_spans), 1)
        self.assertAlmostEqual(
            float(vb_spans[0]["attributes"]["code2video.vbench.overall_score"]),
            report["overall_score"],
            places=3,
        )
        snap = telemetry_otel.get_metrics_snapshot()
        m_names = {m["name"] for m in snap["metrics"]}
        self.assertIn("code2video.vbench.duration_ms", m_names)
        self.assertIn("code2video.vbench.overall_score", m_names)

    def test_studio_interactive_vbench_workflow_endpoints(self) -> None:
        if not SAMPLE_MP4.is_file():
            self.skipTest(f"Sample MP4 not found: {SAMPLE_MP4}")

        rev_ctx = job_store.create_or_next_revision(
            script="def build_scene(): pass\n",
            mode="final",
            jobs_root=self.jobs_root,
        )
        shutil.copy2(SAMPLE_MP4, rev_ctx.rev_dir / "final.mp4")

        app = create_app(jobs_root=self.jobs_root)
        with TestClient(app) as client:
            st = client.get("/api/video-benchmark/status")
            self.assertEqual(st.status_code, 200)
            self.assertEqual(len(st.json()["dimensions"]), 8)

            start_resp = client.post(
                f"/api/jobs/{rev_ctx.job_id}/revisions/{rev_ctx.revision}/video-benchmark",
                json={
                    "video_filename": "final.mp4",
                    "backend": "builtin_vbench_lite",
                    "dimensions": ["subject_consistency", "temporal_flickering", "imaging_quality"],
                },
            )
            self.assertEqual(start_resp.status_code, 200, start_resp.text)
            task_id = start_resp.json()["task_id"]

            # Wait briefly for background task to complete
            final_task = None
            for _ in range(40):
                t_resp = client.get(f"/api/tasks/{task_id}")
                self.assertEqual(t_resp.status_code, 200)
                final_task = t_resp.json()
                if final_task["status"] in ("completed", "failed"):
                    break
                time.sleep(0.25)

            self.assertIsNotNone(final_task)
            assert final_task is not None
            self.assertEqual(final_task["status"], "completed", final_task)

            rep_resp = client.get(
                f"/api/jobs/{rev_ctx.job_id}/revisions/{rev_ctx.revision}/video-benchmark"
            )
            self.assertEqual(rep_resp.status_code, 200)
            reports = rep_resp.json()["reports"]
            self.assertIn("final.mp4", reports)
            self.assertEqual(
                set(reports["final.mp4"]["per_dimension"].keys()),
                {"subject_consistency", "temporal_flickering", "imaging_quality"},
            )

            # Verify GET /api/jobs/{job_id} embeds video_benchmarks for Studio UI rendering
            detail_resp = client.get(f"/api/jobs/{rev_ctx.job_id}")
            self.assertEqual(detail_resp.status_code, 200)
            revs = detail_resp.json()["revisions"]
            self.assertIn("final.mp4", revs[0]["video_benchmarks"])

            # Verify Colab VBench .ipynb notebook download endpoint
            nb_resp = client.get(
                f"/api/jobs/{rev_ctx.job_id}/revisions/{rev_ctx.revision}/vbench-colab-notebook"
                "?video_filename=final.mp4&dimensions=subject_consistency,imaging_quality"
            )
            self.assertEqual(nb_resp.status_code, 200)
            nb = json.loads(nb_resp.content.decode("utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertEqual(nb["metadata"]["colab"]["gpuType"], "T4")
            self.assertIn("subject_consistency", "".join(nb["cells"][2]["source"]))

            # Verify unauthenticated Colab CLI returns HTTP 400 when vbench_colab_t4 is requested
            with patch.object(
                colab_cli_runner,
                "check_colab_cli_status",
                return_value={"installed": True, "authenticated": False, "colab_bin": "/usr/bin/colab", "auth_command": "colab sessions", "message": "not signed in"},
            ):
                bad_colab = client.post(
                    f"/api/jobs/{rev_ctx.job_id}/revisions/{rev_ctx.revision}/video-benchmark",
                    json={"video_filename": "final.mp4", "backend": "vbench_colab_t4"},
                )
                self.assertEqual(bad_colab.status_code, 400)

    def test_dual_gpu_backends_local_m1_mps_and_colab_t4_auto_push_mocked(self) -> None:
        if not SAMPLE_MP4.is_file():
            self.skipTest(f"Sample MP4 not found: {SAMPLE_MP4}")

        st = video_benchmark.check_video_benchmark_status()
        self.assertIn("local_m1_gpu_available", st)
        self.assertIn("colab_t4_available", st)
        self.assertEqual(len(st["backends"]), 3)

        # 1. Mocked Local M1 GPU Official VBench (PyTorch MPS + PYTORCH_ENABLE_MPS_FALLBACK=1)
        captured_env: dict[str, str] = {}

        def fake_m1_run(cmd, capture_output=True, text=True, timeout=600, env=None, stdin=None):
            if env:
                captured_env.update(env)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='VBENCH_JSON:{"device":"mps","scores":{"subject_consistency":{"score":0.91,"note":"Official VBench (local mps)"},"imaging_quality":{"score":0.84,"note":"Official VBench (local mps)"}}}\n',
                stderr="",
            )

        with (
            patch.object(video_benchmark, "resolve_vbench_python", return_value="/fake/.venv-vbench/bin/python"),
            patch.object(subprocess, "run", side_effect=fake_m1_run),
        ):
            m1_rep = video_benchmark.evaluate_video_vbench(
                SAMPLE_MP4,
                dimensions=["subject_consistency", "imaging_quality"],
                backend="vbench_local_m1",
                job_id="job_m1_test",
                revision="rev_001",
            )
        self.assertEqual(m1_rep["backend_used"], "vbench_local_m1")
        self.assertEqual(m1_rep["device"], "mps")
        self.assertEqual(captured_env.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")
        self.assertTrue(m1_rep["passed"])

        # 2. Mocked Colab Free Tier T4 GPU Auto-Push (new -> upload -> exec -> download -> stop)
        colab_cmds: list[list[str]] = []

        def fake_colab_run(cmd, capture_output=True, text=True, timeout=600, stdin=None):
            colab_cmds.append(list(cmd))
            if len(cmd) >= 2 and cmd[1] == "download":
                local_out = Path(cmd[-1])
                local_out.write_text(
                    json.dumps(
                        {
                            "device": "cuda:T4",
                            "gpu_name": "Tesla T4",
                            "scores": {
                                "subject_consistency": {"score": 0.93, "note": "Official VBench CUDA"},
                                "imaging_quality": {"score": 0.86, "note": "Official VBench CUDA"},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

        with (
            patch.object(
                colab_cli_runner,
                "check_colab_cli_status",
                return_value={"installed": True, "authenticated": True, "colab_bin": "/fake/colab", "auth_command": "colab sessions", "message": "ok"},
            ),
            patch.object(colab_cli_runner.subprocess, "run", side_effect=fake_colab_run),
        ):
            t4_rep = video_benchmark.evaluate_video_vbench(
                SAMPLE_MP4,
                dimensions=["subject_consistency", "imaging_quality"],
                backend="vbench_colab_t4",
                job_id="job_t4_test",
                revision="rev_001",
                rev_dir=self.root,
            )
        self.assertEqual(t4_rep["backend_used"], "vbench_colab_t4")
        self.assertEqual(t4_rep["device"], "cuda:T4")
        self.assertTrue(t4_rep["passed"])
        subcmds = [c[1] for c in colab_cmds if len(c) >= 2 and c[0] == "/fake/colab"]
        self.assertEqual(subcmds, ["new", "upload", "exec", "download", "stop"])
        self.assertTrue((self.root / "colab_vbench.log").is_file())

        # Verify both OTel spans were recorded
        recs = telemetry_otel._load_span_records(trace_file=self.trace_file)
        span_names = {r["name"] for r in recs}
        self.assertIn("code2video.colab.vbench", span_names)
        self.assertIn("code2video.video_benchmark.eval", span_names)


if __name__ == "__main__":
    unittest.main()
