"""Unit tests for OpenTelemetry (OTel) tracing, metrics, OTLP/HTTP JSON export, and Studio Trace APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from ads_video_agent import critic_tools, job_store, spec_extractor, telemetry_otel
from studio.app import create_app


def _make_tiny_png() -> bytes:
    w, h = 16, 16
    raw = b"".join(b"\x00" + bytes([120, 90, 40]) * w for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


class OpenTelemetryObservabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.jobs_root = self.root / "jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.root / "_otel" / "traces.jsonl"
        telemetry_otel.init_otel_telemetry(
            service_name="test-code2video-agent",
            local_trace_file=self.trace_file,
            jobs_root=self.jobs_root,
            force_reinit=True,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_nested_w3c_spans_jsonl_persistence_and_redaction(self) -> None:
        job_id = "20261218_000001_abcd"
        (self.jobs_root / job_id).mkdir(parents=True, exist_ok=True)

        with telemetry_otel.trace_span(
            "code2video.agent.session",
            {
                "code2video.job_id": job_id,
                "gen_ai.request.model": "gemini-4-hydrogen",
                "api_key": "SUPER_SECRET_KEY",
                "authorization": "Bearer SECRET_TOKEN",
            },
        ) as root_span:
            root_tid = telemetry_otel.current_trace_id()
            self.assertIsNotNone(root_tid)
            self.assertEqual(len(root_tid or ""), 32)
            with telemetry_otel.trace_span(
                "code2video.blender.run",
                {"code2video.job_id": job_id, "code2video.render.backend": "METAL"},
            ):
                child_tid = telemetry_otel.current_trace_id()
                self.assertEqual(child_tid, root_tid)
            root_span.add_event("code2video.artifacts_injected", {"count": 2})

        telemetry_otel.force_flush()
        self.assertTrue(self.trace_file.is_file())
        raw_text = self.trace_file.read_text(encoding="utf-8")
        self.assertNotIn("SUPER_SECRET_KEY", raw_text)
        self.assertNotIn("SECRET_TOKEN", raw_text)

        per_job_file = self.jobs_root / job_id / "otel_traces.jsonl"
        self.assertTrue(per_job_file.is_file())
        per_job_lines = [json.loads(line) for line in per_job_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(per_job_lines), 2)

        traces = telemetry_otel.list_traces(job_id=job_id, limit=10)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["trace_id"], root_tid)
        self.assertEqual(traces[0]["span_count"], 2)

        detail = telemetry_otel.get_trace_detail(root_tid or "")
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual([s["depth"] for s in detail["spans"]], [0, 1])
        self.assertEqual(detail["spans"][0]["name"], "code2video.agent.session")
        self.assertEqual(detail["spans"][1]["name"], "code2video.blender.run")
        self.assertGreaterEqual(detail["spans"][1]["offset_ms"], 0.0)

    def test_otlp_http_json_exporter_payload_and_headers(self) -> None:
        captured: list[tuple[str, dict, dict]] = []

        def fake_post(self_client, url, headers=None, json=None):  # noqa: A002
            captured.append((url, dict(headers or {}), dict(json or {})))
            return httpx.Response(200, json={"partialSuccess": {}})

        exporter = telemetry_otel.OtlpHttpJsonSpanExporter(
            "http://127.0.0.1:4318",
            headers=telemetry_otel._parse_otlp_headers("Authorization=Bearer otlp-test-hdr,X-Tenant=ads"),
        )
        with telemetry_otel.trace_span("code2video.test.otlp", {"code2video.int_attr": 42, "code2video.flag": True}):
            pass

        # Export the latest recorded span via spans_to_otlp_payload & mocked OtlpHttpJsonSpanExporter
        recs = telemetry_otel._load_span_records(trace_file=self.trace_file)
        otlp = telemetry_otel.spans_to_otlp_payload(recs)
        self.assertIn("resourceSpans", otlp)
        self.assertTrue(len(otlp["resourceSpans"]) >= 1)
        first_span = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        self.assertIn("traceId", first_span)
        self.assertIn("spanId", first_span)
        self.assertEqual(first_span["kind"], 1)
        attr_map = {a["key"]: a["value"] for a in first_span["attributes"]}
        self.assertEqual(attr_map["code2video.int_attr"], {"intValue": "42"})
        self.assertEqual(attr_map["code2video.flag"], {"boolValue": True})

        # Verify exporter endpoint normalization & HTTP post
        with patch.object(httpx.Client, "post", new=fake_post):
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor

            tp = TracerProvider()
            tp.add_span_processor(SimpleSpanProcessor(exporter))
            with tp.get_tracer("otlp-test").start_as_current_span("otlp.export.check"):
                pass

        self.assertEqual(len(captured), 1)
        url, hdrs, body = captured[0]
        self.assertEqual(url, "http://127.0.0.1:4318/v1/traces")
        self.assertEqual(hdrs.get("Authorization"), "Bearer otlp-test-hdr")
        self.assertEqual(hdrs.get("X-Tenant"), "ads")
        self.assertIn("resourceSpans", body)

    def test_spec_extractor_and_critic_emit_genai_spans_and_metrics(self) -> None:
        # 1. Spec Extractor heuristic span + metric
        res, used = spec_extractor.extract_commercial_spec(
            "Create an 8s 9:16 30fps luxury amber glass perfume commercial",
            provider="heuristic",
        )
        self.assertEqual(used, "heuristic:deterministic_rules")
        self.assertEqual(res.spec.deliverable.aspect_preset, "9:16_vertical")

        # 2. Critic mocked Unsloth Responses API span + usage tokens + metrics
        sample_json = json.dumps(
            {
                "evidence": {
                    "reference_and_design_fidelity": "Matches reference",
                    "framing_and_composition": "Centered",
                    "lighting_and_materials": "Clean amber glass",
                    "motion_and_temporal_coherence": "Smooth orbit",
                    "geometry_and_downstream_readiness": "Clean scale & PBR",
                },
                "scores": {
                    "reference_and_design_fidelity": 4,
                    "framing_and_composition": 5,
                    "lighting_and_materials": 4,
                    "motion_and_temporal_coherence": 4,
                    "geometry_and_downstream_readiness": 4,
                },
                "overall_score": 4.2,
                "summary": "Great render.",
                "issues": [],
            }
        )

        def fake_post(self_client, url, headers=None, json=None):  # noqa: A002
            return httpx.Response(
                200,
                json={
                    "id": "resp_otel_1",
                    "status": "completed",
                    "output_text": sample_json,
                    "usage": {"input_tokens": 512, "output_tokens": 128},
                },
            )

        rev_ctx = job_store.create_or_next_revision(
            script="def build_scene(): pass\n",
            mode="preview",
            jobs_root=self.jobs_root,
        )
        prev_dir = rev_ctx.rev_dir / "preview"
        prev_dir.mkdir(parents=True, exist_ok=True)
        (prev_dir / "frame_0001.png").write_bytes(_make_tiny_png())
        (rev_ctx.rev_dir / "telemetry.json").write_text(
            json.dumps({"downstream_readiness": {"cycles_ready": True, "overall_ready": True, "readiness_score": 1.0}}),
            encoding="utf-8",
        )

        with (
            patch.object(httpx.Client, "post", new=fake_post),
            patch.dict(
                os.environ,
                {
                    "CRITIC_PROVIDER": "unsloth",
                    "CRITIC_API_MODE": "responses",
                    "CRITIC_BASE_URL": "http://127.0.0.1:8888/v1",
                    "CRITIC_MODEL": "default",
                },
                clear=False,
            ),
        ):
            critic_res = asyncio.run(
                critic_tools._evaluate_preview_with_critic_impl(
                    job_id=rev_ctx.job_id,
                    revision=rev_ctx.revision,
                    jobs_root=self.jobs_root,
                )
            )
        self.assertEqual(critic_res["status"], "success", critic_res)

        recs = telemetry_otel._load_span_records(trace_file=self.trace_file)
        critic_spans = [r for r in recs if r["name"] == "gen_ai.chat.critic"]
        self.assertEqual(len(critic_spans), 1)
        c_attrs = critic_spans[0]["attributes"]
        self.assertEqual(c_attrs.get("gen_ai.system"), "unsloth")
        self.assertEqual(c_attrs.get("gen_ai.usage.input_tokens"), 512)
        self.assertEqual(c_attrs.get("gen_ai.usage.output_tokens"), 128)
        self.assertAlmostEqual(float(c_attrs.get("code2video.critic.overall_score")), 4.2, places=2)
        self.assertTrue(c_attrs.get("code2video.critic.passed"))

        snap = telemetry_otel.get_metrics_snapshot()
        metric_names = {m["name"] for m in snap["metrics"]}
        self.assertIn("code2video.spec_extractor.duration_ms", metric_names)
        self.assertIn("code2video.critic.duration_ms", metric_names)
        self.assertIn("code2video.critic.overall_score", metric_names)

    def test_log_correlation_filter_and_studio_otel_api(self) -> None:
        log_filter = telemetry_otel.OtelTraceLogFilter(service_name="test-code2video-agent")
        rec = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        with telemetry_otel.trace_span("code2video.log.test"):
            active_tid = telemetry_otel.current_trace_id()
            active_sid = telemetry_otel.current_span_id()
            log_filter.filter(rec)
        self.assertEqual(getattr(rec, "otelTraceID", None), active_tid)
        self.assertEqual(getattr(rec, "otelSpanID", None), active_sid)

        app = create_app(jobs_root=self.jobs_root)
        client = TestClient(app)

        # Call a traced API endpoint and verify X-Trace-Id header
        comp = client.post("/api/specs/compile", json={"prompt": "Hero glass bottle", "spec": {}})
        self.assertEqual(comp.status_code, 200)
        trace_id = comp.headers.get("x-trace-id")
        self.assertIsNotNone(trace_id)
        self.assertEqual(len(trace_id or ""), 32)

        st = client.get("/api/otel/status")
        self.assertEqual(st.status_code, 200)
        self.assertTrue(st.json()["enabled"])

        tr_list = client.get("/api/otel/traces")
        self.assertEqual(tr_list.status_code, 200)
        ids = [t["trace_id"] for t in tr_list.json()["traces"]]
        self.assertIn(trace_id, ids)

        tr_ui = client.get(f"/api/otel/traces/{trace_id}")
        self.assertEqual(tr_ui.status_code, 200)
        self.assertEqual(tr_ui.json()["trace_id"], trace_id)
        self.assertGreaterEqual(tr_ui.json()["span_count"], 1)

        tr_otlp = client.get(f"/api/otel/traces/{trace_id}?format=otlp")
        self.assertEqual(tr_otlp.status_code, 200)
        self.assertIn("resourceSpans", tr_otlp.json())

        met = client.get("/api/otel/metrics")
        self.assertEqual(met.status_code, 200)
        self.assertIn("metrics", met.json())


if __name__ == "__main__":
    unittest.main()
