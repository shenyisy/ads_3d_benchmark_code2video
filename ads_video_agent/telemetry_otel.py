"""Standard OpenTelemetry (OTel) tracing, metrics, log correlation, and OTLP/HTTP JSON export.

Captures both:
  1. Google ADK native GenAI semantic-convention spans (agent_run, call_llm, execute_tool)
  2. Domain pipeline spans (spec extraction, Blender 5.3 render + L2/L4 gates, Vision Critic,
     Colab T4 GPU render, Studio HTTP requests)

Exports simultaneously to:
  - Local JSONL persistence (`jobs/generated/_otel/traces.jsonl` + per-job `otel_traces.jsonl`)
    and an in-memory ring buffer for the Studio UI Trace Waterfall viewer
  - Standard OTLP/HTTP JSON (`POST {OTEL_EXPORTER_OTLP_ENDPOINT}/v1/traces`) when configured
    (compatible with OpenTelemetry Collector, Jaeger, Grafana Tempo, Arize Phoenix, Langfuse)
  - Optional ConsoleSpanExporter when `OTEL_CONSOLE_EXPORT=true`
"""

from __future__ import annotations

import collections
import json
import logging
import os
import platform
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import httpx
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)

DEFAULT_SERVICE_NAME = "ads-3d-code2video-agent"
SERVICE_VERSION = "1.0.0"
DEFAULT_JOBS_DIR = Path(__file__).resolve().parent.parent / "jobs" / "generated"
DEFAULT_LOCAL_TRACE_REL = Path("_otel") / "traces.jsonl"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SECRET_KEY_TOKENS = (
    "api_key",
    "apikey",
    "authorization",
    "auth_token",
    "access_token",
    "refresh_token",
    "id_token",
    "bearer_token",
    "session_token",
    "secret",
    "password",
    "cookie",
)
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

_SPAN_KIND_TO_OTLP_INT: dict[SpanKind, int] = {
    SpanKind.INTERNAL: 1,
    SpanKind.SERVER: 2,
    SpanKind.CLIENT: 3,
    SpanKind.PRODUCER: 4,
    SpanKind.CONSUMER: 5,
}
_SPAN_KIND_NAME_TO_OTLP_INT: dict[str, int] = {
    "INTERNAL": 1,
    "SERVER": 2,
    "CLIENT": 3,
    "PRODUCER": 4,
    "CONSUMER": 5,
}
_STATUS_CODE_TO_OTLP_INT: dict[str, int] = {
    "UNSET": 0,
    "OK": 1,
    "ERROR": 2,
}


def _is_secret_key(key: str) -> bool:
    low = (key or "").lower()
    return any(tok in low for tok in _SECRET_KEY_TOKENS)


def _coerce_attr_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        if isinstance(val, str) and len(val) > 4096:
            return val[:4093] + "..."
        return val
    if isinstance(val, (list, tuple)):
        out: list[Any] = []
        for item in val[:64]:
            if isinstance(item, (bool, int, float, str)):
                out.append(item)
            elif item is not None:
                out.append(str(item))
        return out
    return str(val)[:4096]


def set_span_attributes(span: Span | None, attrs: dict[str, Any] | None) -> None:
    """Safely attach non-secret, OTel-typed attributes to an active span."""
    if span is None or not attrs or not span.is_recording():
        return
    for key, raw_val in attrs.items():
        if not key or _is_secret_key(key):
            continue
        coerced = _coerce_attr_value(raw_val)
        if coerced is None:
            continue
        try:
            span.set_attribute(key, coerced)
        except Exception:
            continue


def _encode_otlp_any_value(val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"boolValue": val}
    if isinstance(val, int):
        return {"intValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, (list, tuple)):
        return {"arrayValue": {"values": [_encode_otlp_any_value(v) for v in val]}}
    return {"stringValue": str(val)}


def _encode_otlp_attributes(attrs: dict[str, Any] | None) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for k, v in (attrs or {}).items():
        if v is None or _is_secret_key(k):
            continue
        encoded.append({"key": str(k), "value": _encode_otlp_any_value(v)})
    return encoded


def _readable_span_to_record(span: ReadableSpan) -> dict[str, Any]:
    ctx = span.context
    trace_id = f"{ctx.trace_id:032x}" if ctx and ctx.trace_id else ""
    span_id = f"{ctx.span_id:016x}" if ctx and ctx.span_id else ""
    parent_id = (
        f"{span.parent.span_id:016x}"
        if span.parent is not None and span.parent.span_id
        else None
    )
    start_ns = int(span.start_time or 0)
    end_ns = int(span.end_time or start_ns)
    duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 3)

    attrs: dict[str, Any] = {}
    for k, v in (span.attributes or {}).items():
        if _is_secret_key(k):
            continue
        coerced = _coerce_attr_value(v)
        if coerced is not None:
            attrs[str(k)] = coerced

    events: list[dict[str, Any]] = []
    for ev in span.events or ():
        ev_attrs = {
            str(k): _coerce_attr_value(v)
            for k, v in (ev.attributes or {}).items()
            if not _is_secret_key(k) and v is not None
        }
        events.append(
            {
                "name": ev.name,
                "time_unix_nano": int(ev.timestamp or 0),
                "attributes": ev_attrs,
            }
        )

    res_attrs = {
        str(k): _coerce_attr_value(v)
        for k, v in (span.resource.attributes or {}).items()
        if not _is_secret_key(k) and v is not None
    } if span.resource else {}

    scope = span.instrumentation_scope
    scope_dict = {
        "name": getattr(scope, "name", "ads_video_agent") if scope else "ads_video_agent",
        "version": getattr(scope, "version", "") or "",
    }

    status_code = span.status.status_code.name if span.status else "UNSET"
    status_message = (span.status.description or "") if span.status else ""

    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_id,
        "name": span.name,
        "kind": span.kind.name if span.kind else "INTERNAL",
        "start_time_unix_nano": start_ns,
        "end_time_unix_nano": end_ns,
        "duration_ms": duration_ms,
        "status_code": status_code,
        "status_message": status_message,
        "attributes": attrs,
        "events": events,
        "resource": res_attrs,
        "scope": scope_dict,
    }


def spans_to_otlp_payload(span_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Convert normalized span records into standard OTLP/HTTP JSON v1.3 ExportTraceServiceRequest."""
    by_resource: dict[str, tuple[dict[str, Any], dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]]] = {}

    for rec in span_records:
        res_attrs = rec.get("resource") or {}
        res_key = json.dumps(res_attrs, sort_keys=True, ensure_ascii=False)
        scope = rec.get("scope") or {"name": "ads_video_agent", "version": ""}
        scope_key = f"{scope.get('name', '')}|{scope.get('version', '')}"

        if res_key not in by_resource:
            by_resource[res_key] = (res_attrs, {})
        scope_map = by_resource[res_key][1]
        if scope_key not in scope_map:
            scope_map[scope_key] = (scope, [])

        otlp_span: dict[str, Any] = {
            "traceId": rec.get("trace_id", ""),
            "spanId": rec.get("span_id", ""),
            "name": rec.get("name", ""),
            "kind": _SPAN_KIND_NAME_TO_OTLP_INT.get(str(rec.get("kind", "INTERNAL")), 1),
            "startTimeUnixNano": str(int(rec.get("start_time_unix_nano", 0))),
            "endTimeUnixNano": str(int(rec.get("end_time_unix_nano", 0))),
            "attributes": _encode_otlp_attributes(rec.get("attributes")),
            "events": [
                {
                    "timeUnixNano": str(int(ev.get("time_unix_nano", 0))),
                    "name": ev.get("name", ""),
                    "attributes": _encode_otlp_attributes(ev.get("attributes")),
                }
                for ev in (rec.get("events") or [])
            ],
            "status": {
                "code": _STATUS_CODE_TO_OTLP_INT.get(str(rec.get("status_code", "UNSET")), 0),
                "message": rec.get("status_message", ""),
            },
        }
        if rec.get("parent_span_id"):
            otlp_span["parentSpanId"] = rec["parent_span_id"]
        scope_map[scope_key][1].append(otlp_span)

    resource_spans: list[dict[str, Any]] = []
    for res_attrs, scope_map in by_resource.values():
        scope_spans: list[dict[str, Any]] = []
        for scope, spans_list in scope_map.values():
            scope_obj: dict[str, Any] = {"name": scope.get("name", "ads_video_agent")}
            if scope.get("version"):
                scope_obj["version"] = scope["version"]
            scope_spans.append({"scope": scope_obj, "spans": spans_list})
        resource_spans.append(
            {
                "resource": {"attributes": _encode_otlp_attributes(res_attrs)},
                "scopeSpans": scope_spans,
            }
        )
    return {"resourceSpans": resource_spans}


class LocalJsonlSpanExporter(SpanExporter):
    """Exports spans to an in-memory ring buffer, global JSONL log, and per-job JSONL log."""

    def __init__(
        self,
        *,
        local_trace_file: Path,
        jobs_root: Path,
        maxlen: int = 600,
    ) -> None:
        self._lock = threading.Lock()
        self.local_trace_file = local_trace_file
        self.jobs_root = jobs_root
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)

    def reconfigure(self, *, local_trace_file: Path, jobs_root: Path, clear_buffer: bool = False) -> None:
        with self._lock:
            self.local_trace_file = local_trace_file
            self.jobs_root = jobs_root
            if clear_buffer:
                self._ring.clear()

    def buffered_spans(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._ring)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        records = [_readable_span_to_record(s) for s in spans]
        lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in records]

        with self._lock:
            for r in records:
                self._ring.append(r)
            trace_file = self.local_trace_file
            jobs_root = self.jobs_root

        try:
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            with trace_file.open("a", encoding="utf-8") as fh:
                fh.writelines(lines)
        except OSError as exc:
            logger.debug("LocalJsonlSpanExporter failed writing %s: %s", trace_file, exc)

        # Also persist spans tagged with code2video.job_id inside that job directory
        per_job: dict[str, list[str]] = {}
        for rec, line in zip(records, lines):
            jid = (rec.get("attributes") or {}).get("code2video.job_id")
            if isinstance(jid, str) and _SAFE_ID_RE.match(jid):
                per_job.setdefault(jid, []).append(line)

        for jid, jlines in per_job.items():
            try:
                job_dir = (jobs_root / jid).resolve()
                if not job_dir.is_relative_to(jobs_root.resolve()):
                    continue
                if job_dir.is_dir():
                    with (job_dir / "otel_traces.jsonl").open("a", encoding="utf-8") as jfh:
                        jfh.writelines(jlines)
            except OSError:
                continue

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def _parse_otlp_headers(raw: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if not raw:
        return headers
    for part in raw.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k:
            headers[k] = v
    return headers


class OtlpHttpJsonSpanExporter(SpanExporter):
    """Standard OTLP/HTTP JSON exporter (`POST /v1/traces`) over httpx."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        cleaned = endpoint.strip().rstrip("/")
        if not cleaned.endswith("/v1/traces"):
            cleaned = f"{cleaned}/v1/traces"
        self.endpoint = cleaned
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.timeout_sec = timeout_sec

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        records = [_readable_span_to_record(s) for s in spans]
        payload = spans_to_otlp_payload(records)
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(self.endpoint, headers=self.headers, json=payload)
            if 200 <= resp.status_code < 300:
                return SpanExportResult.SUCCESS
            logger.debug("OTLP/HTTP export returned HTTP %s: %s", resp.status_code, resp.text[:200])
            return SpanExportResult.FAILURE
        except Exception as exc:
            logger.debug("OTLP/HTTP export to %s failed: %s", self.endpoint, exc)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


class OtelTraceLogFilter(logging.Filter):
    """Injects standard OTel trace correlation fields onto Python LogRecords."""

    def __init__(self, service_name: str = DEFAULT_SERVICE_NAME) -> None:
        super().__init__()
        self.service_name = service_name

    def filter(self, record: logging.LogRecord) -> bool:
        record.otelTraceID = current_trace_id() or "0" * 32  # type: ignore[attr-defined]
        record.otelSpanID = current_span_id() or "0" * 16  # type: ignore[attr-defined]
        record.otelServiceName = self.service_name  # type: ignore[attr-defined]
        return True


# ---------------------------------------------------------------------------
# Process-wide OTel state (singleton provider + resettable exporter routing)
# ---------------------------------------------------------------------------

_INIT_LOCK = threading.Lock()
_INITIALIZED = False
_ENABLED = True
_SERVICE_NAME = DEFAULT_SERVICE_NAME
_OTLP_ENDPOINT: str | None = None
_CONSOLE_EXPORT = False
_TRACER_PROVIDER: TracerProvider | None = None
_LOCAL_EXPORTER: LocalJsonlSpanExporter | None = None
_METER_PROVIDER: MeterProvider | None = None
_METRIC_READER: InMemoryMetricReader | None = None
_INSTRUMENTS: dict[str, Any] = {}


def _resolve_otlp_traces_endpoint(explicit: str | None = None) -> str | None:
    if explicit is not None:
        cleaned = explicit.strip()
        return cleaned or None
    traces_ep = (os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or "").strip()
    if traces_ep:
        return traces_ep
    base_ep = (os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    return base_ep or None


def init_otel_telemetry(
    *,
    service_name: str | None = None,
    local_trace_file: Path | str | None = None,
    jobs_root: Path | str | None = None,
    otlp_endpoint: str | None = None,
    console_export: bool | None = None,
    force_reinit: bool = False,
) -> dict[str, Any]:
    """Initialize (or reconfigure local paths for) OpenTelemetry TracerProvider & MeterProvider."""
    global _INITIALIZED, _ENABLED, _SERVICE_NAME, _OTLP_ENDPOINT, _CONSOLE_EXPORT
    global _TRACER_PROVIDER, _LOCAL_EXPORTER, _METER_PROVIDER, _METRIC_READER, _INSTRUMENTS

    with _INIT_LOCK:
        enabled_env = os.getenv("OTEL_TRACES_ENABLED", "true").strip().lower()
        _ENABLED = enabled_env not in _FALSY

        resolved_jobs = Path(jobs_root).expanduser().resolve() if jobs_root else DEFAULT_JOBS_DIR
        if local_trace_file is not None:
            resolved_trace_file = Path(local_trace_file).expanduser().resolve()
        else:
            env_file = (os.getenv("OTEL_LOCAL_TRACE_FILE") or "").strip()
            resolved_trace_file = (
                Path(env_file).expanduser().resolve()
                if env_file
                else (resolved_jobs.parent / DEFAULT_LOCAL_TRACE_REL)
            )

        resolved_service = (
            (service_name or os.getenv("OTEL_SERVICE_NAME", DEFAULT_SERVICE_NAME)).strip()
            or DEFAULT_SERVICE_NAME
        )
        resolved_otlp = _resolve_otlp_traces_endpoint(otlp_endpoint)
        resolved_console = (
            bool(console_export)
            if console_export is not None
            else (os.getenv("OTEL_CONSOLE_EXPORT", "false").strip().lower() in _TRUTHY)
        )

        _SERVICE_NAME = resolved_service
        _OTLP_ENDPOINT = resolved_otlp
        _CONSOLE_EXPORT = resolved_console

        if _INITIALIZED and not force_reinit:
            if _LOCAL_EXPORTER is not None:
                _LOCAL_EXPORTER.reconfigure(
                    local_trace_file=resolved_trace_file,
                    jobs_root=resolved_jobs,
                    clear_buffer=False,
                )
            return get_otel_status()

        if _INITIALIZED and force_reinit and _LOCAL_EXPORTER is not None:
            _LOCAL_EXPORTER.reconfigure(
                local_trace_file=resolved_trace_file,
                jobs_root=resolved_jobs,
                clear_buffer=True,
            )
            return get_otel_status()

        resource = Resource.create(
            {
                "service.name": resolved_service,
                "service.version": SERVICE_VERSION,
                "deployment.environment": os.getenv("OTEL_DEPLOYMENT_ENV", "local").strip() or "local",
                "host.arch": platform.machine(),
                "os.type": platform.system().lower(),
            }
        )

        _LOCAL_EXPORTER = LocalJsonlSpanExporter(
            local_trace_file=resolved_trace_file,
            jobs_root=resolved_jobs,
        )

        if _ENABLED:
            provider = TracerProvider(resource=resource)
            provider.add_span_processor(SimpleSpanProcessor(_LOCAL_EXPORTER))

            if resolved_otlp:
                otlp_headers = _parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS"))
                otlp_exporter = OtlpHttpJsonSpanExporter(resolved_otlp, headers=otlp_headers)
                provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

            if resolved_console:
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

            _TRACER_PROVIDER = provider
            try:
                trace.set_tracer_provider(provider)
            except Exception:
                pass

        _METRIC_READER = InMemoryMetricReader()
        _METER_PROVIDER = MeterProvider(resource=resource, metric_readers=[_METRIC_READER])
        try:
            metrics.set_meter_provider(_METER_PROVIDER)
        except Exception:
            pass

        meter = _METER_PROVIDER.get_meter("ads_video_agent", SERVICE_VERSION)
        _INSTRUMENTS = {
            "agent_runs": meter.create_counter(
                name="code2video.agent.runs",
                description="Total ADK agent / benchmark executions",
                unit="1",
            ),
            "blender_duration_ms": meter.create_histogram(
                name="code2video.blender.duration_ms",
                description="Blender script execution and render duration",
                unit="ms",
            ),
            "critic_duration_ms": meter.create_histogram(
                name="code2video.critic.duration_ms",
                description="Vision Critic evaluation latency",
                unit="ms",
            ),
            "critic_overall_score": meter.create_histogram(
                name="code2video.critic.overall_score",
                description="Vision Critic 5x5 BARS overall score",
                unit="1",
            ),
            "spec_extractor_duration_ms": meter.create_histogram(
                name="code2video.spec_extractor.duration_ms",
                description="Commercial brief parameter extraction latency",
                unit="ms",
            ),
            "l4_rollbacks": meter.create_counter(
                name="code2video.l4.rollbacks",
                description="M15 automatic patch regression rollbacks",
                unit="1",
            ),
            "vbench_duration_ms": meter.create_histogram(
                name="code2video.vbench.duration_ms",
                description="VBench / VBench++ video evaluation duration",
                unit="ms",
            ),
            "vbench_overall_score": meter.create_histogram(
                name="code2video.vbench.overall_score",
                description="VBench / VBench++ composite video quality score",
                unit="1",
            ),
        }

        _INITIALIZED = True
        return get_otel_status()


def get_tracer(name: str = "ads_video_agent") -> trace.Tracer:
    if not _INITIALIZED:
        init_otel_telemetry()
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER.get_tracer(name, SERVICE_VERSION)
    return trace.get_tracer(name, SERVICE_VERSION)


def current_trace_id() -> str | None:
    span = trace.get_current_span()
    if span is None:
        return None
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return f"{ctx.trace_id:032x}"


def current_span_id() -> str | None:
    span = trace.get_current_span()
    if span is None:
        return None
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return f"{ctx.span_id:016x}"


@contextmanager
def trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
    tracer_name: str = "ads_video_agent",
) -> Iterator[Span]:
    """Context manager starting an OTel span with automatic error status & safe attribute coercion."""
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(name, kind=kind) as span:
        set_span_attributes(span, attributes)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)[:300]))
            raise


def record_agent_run(*, status: str, mode: str) -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    inst = _INSTRUMENTS.get("agent_runs")
    if inst is not None:
        inst.add(1, {"status": str(status), "mode": str(mode)})


def record_blender_duration(
    duration_ms: float,
    *,
    mode: str,
    engine: str = "unknown",
    backend: str = "unknown",
    profile: str = "balanced",
    status: str = "success",
) -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    inst = _INSTRUMENTS.get("blender_duration_ms")
    if inst is not None:
        inst.record(
            float(max(0.0, duration_ms)),
            {
                "mode": str(mode),
                "engine": str(engine),
                "backend": str(backend),
                "profile": str(profile),
                "status": str(status),
            },
        )


def record_critic_metrics(
    duration_ms: float,
    *,
    provider: str,
    api_mode: str,
    overall_score: float | None = None,
    passed: bool | None = None,
) -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    dur = _INSTRUMENTS.get("critic_duration_ms")
    if dur is not None:
        dur.record(
            float(max(0.0, duration_ms)),
            {
                "provider": str(provider),
                "api_mode": str(api_mode),
                "passed": str(passed).lower() if passed is not None else "error",
            },
        )
    if overall_score is not None:
        sc = _INSTRUMENTS.get("critic_overall_score")
        if sc is not None:
            sc.record(float(overall_score), {"provider": str(provider)})


def record_spec_extractor_duration(
    duration_ms: float,
    *,
    provider: str,
    fallback: bool,
) -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    inst = _INSTRUMENTS.get("spec_extractor_duration_ms")
    if inst is not None:
        inst.record(
            float(max(0.0, duration_ms)),
            {"provider": str(provider), "fallback": str(bool(fallback)).lower()},
        )


def record_l4_rollback(reason: str = "regression") -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    inst = _INSTRUMENTS.get("l4_rollbacks")
    if inst is not None:
        inst.add(1, {"reason": str(reason)})


def record_vbench_metrics(
    duration_ms: float,
    *,
    backend: str,
    overall_score: float | None = None,
    passed: bool | None = None,
) -> None:
    if not _INITIALIZED:
        init_otel_telemetry()
    dur = _INSTRUMENTS.get("vbench_duration_ms")
    if dur is not None:
        dur.record(
            float(max(0.0, duration_ms)),
            {
                "backend": str(backend),
                "passed": str(passed).lower() if passed is not None else "error",
            },
        )
    if overall_score is not None:
        sc = _INSTRUMENTS.get("vbench_overall_score")
        if sc is not None:
            sc.record(float(overall_score), {"backend": str(backend)})


def force_flush(timeout_millis: int = 5000) -> bool:
    ok = True
    if _TRACER_PROVIDER is not None:
        try:
            ok = bool(_TRACER_PROVIDER.force_flush(timeout_millis=timeout_millis))
        except Exception:
            ok = False
    return ok


def get_metrics_snapshot() -> dict[str, Any]:
    """Read live OTel metrics from InMemoryMetricReader into a JSON-serializable summary."""
    if not _INITIALIZED:
        init_otel_telemetry()
    if _METRIC_READER is None:
        return {"service_name": _SERVICE_NAME, "metrics": []}

    data = _METRIC_READER.get_metrics_data()
    out: list[dict[str, Any]] = []
    if data is None:
        return {"service_name": _SERVICE_NAME, "metrics": out}

    for rm in getattr(data, "resource_metrics", ()) or ():
        for sm in getattr(rm, "scope_metrics", ()) or ():
            for m in getattr(sm, "metrics", ()) or ():
                points_out: list[dict[str, Any]] = []
                mdata = getattr(m, "data", None)
                for dp in getattr(mdata, "data_points", ()) or ():
                    attrs = dict(getattr(dp, "attributes", None) or {})
                    if hasattr(dp, "count") and hasattr(dp, "sum"):
                        cnt = int(dp.count)
                        total = float(dp.sum)
                        points_out.append(
                            {
                                "type": "histogram",
                                "attributes": attrs,
                                "count": cnt,
                                "sum": round(total, 3),
                                "avg": round(total / cnt, 3) if cnt > 0 else 0.0,
                                "min": round(float(dp.min), 3) if getattr(dp, "min", None) is not None else None,
                                "max": round(float(dp.max), 3) if getattr(dp, "max", None) is not None else None,
                            }
                        )
                    elif hasattr(dp, "value"):
                        points_out.append(
                            {
                                "type": "counter",
                                "attributes": attrs,
                                "value": dp.value,
                            }
                        )
                out.append(
                    {
                        "name": m.name,
                        "description": getattr(m, "description", "") or "",
                        "unit": getattr(m, "unit", "") or "",
                        "data_points": points_out,
                    }
                )
    return {
        "service_name": _SERVICE_NAME,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": out,
    }


def _load_span_records(trace_file: Path | None = None, max_lines: int = 4000) -> list[dict[str, Any]]:
    """Combine persisted JSONL spans with in-memory buffered spans, deduplicated by span_id."""
    seen: dict[str, dict[str, Any]] = {}
    target_file = trace_file or (_LOCAL_EXPORTER.local_trace_file if _LOCAL_EXPORTER else None)
    if target_file is not None and target_file.is_file():
        try:
            raw_lines = target_file.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in raw_lines[-max_lines:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sid = rec.get("span_id")
                    if sid:
                        seen[sid] = rec
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass

    if _LOCAL_EXPORTER is not None and trace_file is None:
        for rec in _LOCAL_EXPORTER.buffered_spans():
            sid = rec.get("span_id")
            if sid:
                seen[sid] = rec

    return list(seen.values())


def list_traces(
    *,
    job_id: str | None = None,
    limit: int = 50,
    trace_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Return grouped OTel traces ordered newest-first for Studio UI and CLI inspection."""
    records = _load_span_records(trace_file=trace_file)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        tid = rec.get("trace_id")
        if tid:
            grouped.setdefault(tid, []).append(rec)

    summaries: list[dict[str, Any]] = []
    for tid, spans in grouped.items():
        spans.sort(key=lambda s: int(s.get("start_time_unix_nano", 0)))
        start_ns = min(int(s.get("start_time_unix_nano", 0)) for s in spans)
        end_ns = max(int(s.get("end_time_unix_nano", 0)) for s in spans)
        duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 2)

        span_ids = {s.get("span_id") for s in spans}
        roots = [s for s in spans if not s.get("parent_span_id") or s.get("parent_span_id") not in span_ids]
        root = roots[0] if roots else spans[0]

        found_job_id: str | None = None
        models: set[str] = set()
        error_count = 0
        for s in spans:
            if s.get("status_code") == "ERROR":
                error_count += 1
            attrs = s.get("attributes") or {}
            if not found_job_id and isinstance(attrs.get("code2video.job_id"), str):
                found_job_id = attrs["code2video.job_id"]
            for mk in ("gen_ai.request.model", "gen_ai.response.model"):
                mv = attrs.get(mk)
                if isinstance(mv, str) and mv.strip():
                    models.add(mv.strip())

        if job_id and found_job_id != job_id:
            continue

        start_iso = (
            datetime.fromtimestamp(start_ns / 1_000_000_000.0, tz=timezone.utc).isoformat(timespec="seconds")
            if start_ns > 0
            else ""
        )
        summaries.append(
            {
                "trace_id": tid,
                "root_name": root.get("name", "unknown"),
                "start_time_unix_nano": start_ns,
                "start_time": start_iso,
                "duration_ms": duration_ms,
                "span_count": len(spans),
                "error_count": error_count,
                "status": "ERROR" if error_count > 0 else "OK",
                "job_id": found_job_id,
                "models": sorted(models),
            }
        )

    summaries.sort(key=lambda t: int(t.get("start_time_unix_nano", 0)), reverse=True)
    return summaries[: max(1, min(int(limit), 200))]


def get_trace_detail(trace_id: str, *, trace_file: Path | None = None) -> dict[str, Any] | None:
    """Return full parent-child waterfall tree for a specific 32-hex W3C trace_id."""
    records = [r for r in _load_span_records(trace_file=trace_file) if r.get("trace_id") == trace_id]
    if not records:
        return None

    records.sort(key=lambda s: int(s.get("start_time_unix_nano", 0)))
    trace_start_ns = min(int(s.get("start_time_unix_nano", 0)) for s in records)
    trace_end_ns = max(int(s.get("end_time_unix_nano", 0)) for s in records)
    total_ms = round(max(0, trace_end_ns - trace_start_ns) / 1_000_000.0, 2)

    by_id = {r["span_id"]: r for r in records}
    children: dict[str | None, list[dict[str, Any]]] = {}
    for r in records:
        pid = r.get("parent_span_id")
        if pid not in by_id:
            pid = None
        children.setdefault(pid, []).append(r)

    ordered: list[dict[str, Any]] = []

    def _walk(parent_id: str | None, depth: int) -> None:
        for node in sorted(children.get(parent_id, []), key=lambda s: int(s.get("start_time_unix_nano", 0))):
            offset_ms = round(max(0, int(node.get("start_time_unix_nano", 0)) - trace_start_ns) / 1_000_000.0, 2)
            ordered.append({**node, "depth": depth, "offset_ms": offset_ms})
            _walk(node["span_id"], depth + 1)

    _walk(None, 0)

    error_count = sum(1 for r in ordered if r.get("status_code") == "ERROR")
    job_id = next(
        (
            (r.get("attributes") or {}).get("code2video.job_id")
            for r in ordered
            if isinstance((r.get("attributes") or {}).get("code2video.job_id"), str)
        ),
        None,
    )
    return {
        "trace_id": trace_id,
        "root_name": ordered[0]["name"] if ordered else "unknown",
        "start_time_unix_nano": trace_start_ns,
        "duration_ms": total_ms,
        "span_count": len(ordered),
        "error_count": error_count,
        "status": "ERROR" if error_count > 0 else "OK",
        "job_id": job_id,
        "spans": ordered,
    }


def get_otel_status() -> dict[str, Any]:
    """Return active OTel configuration and live span/trace counts."""
    trace_file = str(_LOCAL_EXPORTER.local_trace_file) if _LOCAL_EXPORTER else None
    traces = list_traces(limit=200) if _INITIALIZED else []
    return {
        "enabled": _ENABLED,
        "initialized": _INITIALIZED,
        "service_name": _SERVICE_NAME,
        "service_version": SERVICE_VERSION,
        "otlp_endpoint": _OTLP_ENDPOINT,
        "otlp_configured": bool(_OTLP_ENDPOINT),
        "console_export": _CONSOLE_EXPORT,
        "local_trace_file": trace_file,
        "trace_count": len(traces),
        "buffered_span_count": len(_LOCAL_EXPORTER.buffered_spans()) if _LOCAL_EXPORTER else 0,
    }
