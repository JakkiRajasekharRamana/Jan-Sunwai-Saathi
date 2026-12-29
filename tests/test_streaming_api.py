"""Offline tests for pipeline on_event callback, POST /api/analyze/stream, and CSP img-src (Block 9B Part A)."""

import json
import time
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pymupdf
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import GeminiUnavailableError
from app.main import create_app
from app.services import pipeline as pipeline_module

_FILLER_PROSE = (
    "Environmental Impact Assessment Report for the Proposed Industrial Unit. "
    "This executive summary outlines the project description, environmental setting, "
    "baseline monitoring methodology, air quality, water management, noise control, "
    "greenbelt development, and public hearing disclosures prepared in accordance with "
    "the EIA Notification 2006. All measurements are reported for public consultation."
)


def _make_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for idx, text in enumerate(pages_text):
        page = doc.new_page()
        body = f"{text}\n\n{_FILLER_PROSE}" if idx == 0 else text
        page.insert_text((50, 72), body, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,
        GEMINI_API_KEY=SecretStr("AIzaSy_STREAM_TEST_SECRET_12345"),
        GEMINI_MAX_RETRIES=0,
    )


def _fake_gemini(payload: dict[str, Any] | Exception, *, delay_s: float = 0.0) -> Any:
    class _Interactions:
        def create(self, **kwargs: Any) -> Any:
            if delay_s > 0:
                time.sleep(delay_s)
            if isinstance(payload, Exception):
                raise payload
            return SimpleNamespace(
                id="",
                status="completed",
                output_text=json.dumps(payload),
                usage=SimpleNamespace(
                    total_input_tokens=200,
                    total_output_tokens=80,
                    total_thought_tokens=None,
                    total_tokens=280,
                ),
            )

    return SimpleNamespace(interactions=_Interactions())


def _fake_osm(elements: list[dict[str, Any]]) -> httpx.Client:
    def _handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"elements": elements})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def _sample_fixture() -> tuple[bytes, dict[str, Any], list[dict[str, Any]]]:
    coord_q = "Project site coordinates: 17.385000 N, 78.486700 E (Datum: WGS84)."
    claim_q = "Waria Railway Station is 1 km from the project site."
    other_q = (
        "The nearest railway station Waria RS of Eastern Railway under Durgapur Railway Division "
        "is located at 1.5 Km (NNW) from the project site."
    )
    pdf_bytes = _make_pdf([f"{coord_q}\n{claim_q}", other_q])
    payload = {
        "project_name": "Stream Test Project",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "17.385000 N, 78.486700 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": coord_q,
            }
        ],
        "claims": [
            {
                "category": "transport_infra",
                "feature_name": "Waria Railway Station",
                "claimed_text_summary": "1 km from project site",
                "operator": "exact",
                "claimed_distance_km": 1.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": claim_q,
            }
        ],
    }
    elements = [
        {
            "type": "node",
            "id": 3001,
            "lat": 17.394000,
            "lon": 78.486700,
            "tags": {"railway": "station", "name": "Waria Railway Station"},
        }
    ]
    return pdf_bytes, payload, elements


def test_pipeline_event_order_and_identical_output_with_and_without_callback() -> None:
    pdf_bytes, payload, elements = _sample_fixture()
    events: list[dict[str, Any]] = []

    with _fake_osm(elements) as osm1, _fake_osm(elements) as osm2:
        resp_without = pipeline_module.analyze_pdf(
            pdf_bytes,
            "report.pdf",
            "req-ident-1",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload),
            http_client=osm1,
            sleep_fn=lambda _: None,
        )
        resp_with = pipeline_module.analyze_pdf(
            pdf_bytes,
            "report.pdf",
            "req-ident-1",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload),
            http_client=osm2,
            sleep_fn=lambda _: None,
            on_event=events.append,
        )

    # Identical AnalysisResponse (ignoring dynamic client_request_id/retrieved_at/latency_ms)
    assert resp_without.request_id == resp_with.request_id
    assert resp_without.coverage == resp_with.coverage
    assert resp_without.summary == resp_with.summary
    assert resp_without.project_location == resp_with.project_location
    assert len(resp_without.claims) == len(resp_with.claims)
    assert resp_without.claims[0].verdict == resp_with.claims[0].verdict
    assert resp_without.claims[0].reason_code == resp_with.claims[0].reason_code
    assert resp_without.claims[0].explanation == resp_with.claims[0].explanation

    # Exact event order (page_progress starts at 0, then final page 2, before pages_selected)
    event_names = [e["event"] for e in events]
    assert event_names == [
        "page_progress",
        "page_progress",
        "pages_selected",
        "thumbnails",
        "gemini_started",
        "gemini_finished",
        "quotes_checked",
        "places_checked",
        "result",
    ]
    assert events[0] == {"event": "page_progress", "pages_read": 0, "total_pages": 2}
    assert events[1] == {"event": "page_progress", "pages_read": 2, "total_pages": 2}
    assert events[2]["total_pages"] == 2
    assert len(events[3]["thumbnails"]) == 2
    assert events[4]["page_count"] == 2
    assert events[5]["claim_count"] == 1
    assert events[6]["verified"] == 1 and events[6]["total"] == 1
    assert events[7]["found"] == 1 and events[7]["total"] == 1

    result_evt = events[-1]
    assert "data" in result_evt
    assert "evidence" in result_evt
    assert "other_mentions" in result_evt
    assert len(result_evt["other_mentions"]) == 1
    assert result_evt["other_mentions"][0]["distance_km"] == 1.5
    assert len(result_evt["other_mentions"][0]["rects"]) >= 1
    assert "2" in result_evt["other_mentions"][0]["rects_by_page"]


def test_stream_endpoint_ndjson_headers_and_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_bytes, payload, elements = _sample_fixture()
    real_analyze = pipeline_module.analyze_pdf

    def _patched_analyze(
        pdf_data: bytes, fname: str | None, req_id: str, *, settings: Settings, on_event: Any = None
    ) -> Any:
        with _fake_osm(elements) as osm:
            return real_analyze(
                pdf_data,
                fname,
                req_id,
                settings=settings,
                gemini_client=_fake_gemini(payload, delay_s=0.06),
                http_client=osm,
                sleep_fn=lambda _: None,
                on_event=on_event,
            )

    monkeypatch.setattr("app.main.analyze_pdf", _patched_analyze)
    monkeypatch.setattr("app.main._STREAM_PING_INTERVAL_SECONDS", 0.02)

    client = TestClient(create_app(_test_settings()))
    resp = client.post(
        "/api/analyze/stream",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert "application/x-ndjson" in resp.headers.get("content-type", "")
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.headers.get("x-accel-buffering") == "no"
    assert resp.headers.get("x-request-id")

    lines = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [e["event"] for e in lines]
    assert "ping" in event_names
    non_ping = [name for name in event_names if name != "ping"]
    assert non_ping == [
        "page_progress",
        "page_progress",
        "pages_selected",
        "thumbnails",
        "gemini_started",
        "gemini_finished",
        "quotes_checked",
        "places_checked",
        "result",
    ]


def test_stream_errors_before_and_during_streaming_never_leak_tracebacks_or_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(create_app(Settings(_env_file=None, MAX_UPLOAD_MB=1)))

    # 1. Pre-stream errors return normal JSON ErrorResponse & HTTP status
    r_empty = client.post("/api/analyze/stream", files={"file": ("e.pdf", b"", "application/pdf")})
    assert r_empty.status_code == 400
    assert r_empty.json()["error_code"] == "INVALID_PDF"

    r_bad = client.post("/api/analyze/stream", files={"file": ("b.pdf", b"not a pdf", "application/pdf")})
    assert r_bad.status_code == 400
    assert r_bad.json()["error_code"] == "INVALID_PDF"

    r_cl = client.post(
        "/api/analyze/stream",
        content=b"small",
        headers={
            "Content-Type": "multipart/form-data; boundary=test",
            "Content-Length": str(3 * 1024 * 1024),
        },
    )
    assert r_cl.status_code == 413
    assert r_cl.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    pdf_bytes, _, _ = _sample_fixture()

    # 2. AppError during streaming -> safe error event
    def _fail_gemini(*args: Any, **kwargs: Any) -> Any:
        raise GeminiUnavailableError("Gemini extraction failed across all configured models.")

    monkeypatch.setattr("app.main.analyze_pdf", _fail_gemini)
    r_app_err = client.post(
        "/api/analyze/stream",
        files={"file": ("r.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_app_err.status_code == 200
    err_events = [json.loads(l) for l in r_app_err.text.splitlines() if l.strip()]
    assert err_events[-1]["event"] == "error"
    assert err_events[-1]["error_code"] == "GEMINI_API_UNAVAILABLE"
    assert err_events[-1]["request_id"]

    # 3. Unexpected exception during streaming -> generic safe error, ZERO traceback or secret
    def _fail_unexpected(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("INTERNAL_SECRET_TOKEN_XYZ Traceback details")

    monkeypatch.setattr("app.main.analyze_pdf", _fail_unexpected)
    r_unexp = client.post(
        "/api/analyze/stream",
        files={"file": ("r.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_unexp.status_code == 200
    assert "INTERNAL_SECRET_TOKEN_XYZ" not in r_unexp.text
    assert "Traceback" not in r_unexp.text
    unexp_events = [json.loads(l) for l in r_unexp.text.splitlines() if l.strip()]
    assert unexp_events[-1]["event"] == "error"
    assert unexp_events[-1]["error_code"] == "INTERNAL_SERVER_ERROR"
    assert unexp_events[-1]["request_id"]


def test_csp_allows_img_src_self_and_blob_only() -> None:
    client = TestClient(create_app(_test_settings()))
    resp = client.get("/")
    assert resp.status_code == 200
    csp = resp.headers.get("content-security-policy", "")
    assert "img-src 'self' blob: https://tile.openstreetmap.org;" in csp
    assert "script-src 'self';" in csp
    assert "style-src 'self';" in csp


def test_extract_pdf_document_emits_page_progress_every_8_pages() -> None:
    from app.services.pdf_processor import extract_pdf_document

    pages_text = [f"Page {i} text with environmental assessment details." for i in range(1, 21)]
    pdf_bytes = _make_pdf(pages_text)
    seen: list[tuple[int, int]] = []
    extract_pdf_document(
        pdf_bytes,
        "twenty.pdf",
        settings=_test_settings(),
        on_page_progress=lambda r, t: seen.append((r, t)),
    )
    assert seen == [(0, 20), (8, 20), (16, 20), (20, 20)]
