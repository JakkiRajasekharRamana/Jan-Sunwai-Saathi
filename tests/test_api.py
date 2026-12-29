"""Offline API, security header, size-limit, and static-asset audit tests (Block 8 — P0.9)."""

from html.parser import HTMLParser
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pymupdf
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import GeminiUnavailableError
from app.logging_config import JsonLogFormatter
from app.main import STATIC_DIR, create_app
from app.services import pipeline as pipeline_module

_FILLER_PROSE = (
    "Environmental Impact Assessment Report for the Proposed Industrial Unit. "
    "This executive summary outlines the project description, environmental setting, "
    "baseline monitoring methodology, air quality, water management, noise control, "
    "greenbelt development, and public hearing disclosures prepared in accordance with "
    "the EIA Notification 2006. All measurements are reported for public consultation "
    "and community review during the thirty day statutory notice period."
)


def _make_text_pdf(body: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), f"{body}\n\n{_FILLER_PROSE}", fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf() -> bytes:
    """Create a valid PDF with no extractable text layer."""
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def _test_settings(*, max_upload_mb: int = 30, api_key: str = "AIzaSy_API_TEST_SECRET_777") -> Settings:
    return Settings(
        _env_file=None,
        GEMINI_API_KEY=SecretStr(api_key),
        GEMINI_MAX_RETRIES=0,
        MAX_UPLOAD_MB=max_upload_mb,
    )


def _fake_gemini_client(payload: dict[str, Any] | Exception) -> Any:
    class _Interactions:
        def create(self, **kwargs: Any) -> Any:
            if isinstance(payload, Exception):
                raise payload
            return SimpleNamespace(
                id="",
                status="completed",
                output_text=json.dumps(payload),
                usage=SimpleNamespace(
                    total_input_tokens=100,
                    total_output_tokens=50,
                    total_thought_tokens=None,
                    total_tokens=150,
                ),
            )

    return SimpleNamespace(interactions=_Interactions())


def _osm_http_client(
    elements: list[dict[str, Any]] | None = None,
    *,
    fail_all: bool = False,
) -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        if fail_all:
            return httpx.Response(503, text="Overpass down")
        if "nominatim" in str(request.url):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"elements": elements or []})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def test_06_api_overpass_failure_returns_200_with_osm_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 6 (API): Overpass + mirror fail -> HTTP 200 with OSM_UNAVAILABLE claim."""
    coord_quote = "Project site coordinates: 17.385000 N, 78.486700 E (Datum: WGS84)."
    claim_quote = "Rampur Railway Station is 5 km from the project site."
    pdf_bytes = _make_text_pdf(f"{coord_quote}\n{claim_quote}")
    payload = {
        "project_name": "API Outage Test",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "17.385000 N, 78.486700 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": coord_quote,
            }
        ],
        "claims": [
            {
                "category": "transport_infra",
                "feature_name": "Rampur Railway Station",
                "claimed_text_summary": "5 km from site",
                "operator": "exact",
                "claimed_distance_km": 5.0,
                "distance_basis": "aerial",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": claim_quote,
            }
        ],
    }

    real_analyze = pipeline_module.analyze_pdf

    def _patched_analyze(pdf_data: bytes, fname: str | None, req_id: str, *, settings: Settings) -> Any:
        with _osm_http_client(fail_all=True) as osm_client:
            return real_analyze(
                pdf_data,
                fname,
                req_id,
                settings=settings,
                gemini_client=_fake_gemini_client(payload),
                http_client=osm_client,
                sleep_fn=lambda _: None,
            )

    monkeypatch.setattr("app.main.analyze_pdf", _patched_analyze)
    client = TestClient(create_app(_test_settings()))

    resp = client.post(
        "/api/analyze",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.headers.get("x-request-id")
    body = resp.json()
    assert body["claims"][0]["reason_code"] == "OSM_UNAVAILABLE"
    assert body["claims"][0]["verdict"] == "Cannot Verify"


def test_08_api_no_claims_returns_200_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 8 (API): Zero claims returns HTTP 200 with neutral pages-checked warning."""
    pdf_bytes = _make_text_pdf("General narrative with no proximity claims.")
    payload = {"project_name": "Empty Claims", "coordinate_candidates": [], "claims": []}
    real_analyze = pipeline_module.analyze_pdf

    def _patched_analyze(pdf_data: bytes, fname: str | None, req_id: str, *, settings: Settings) -> Any:
        with _osm_http_client([]) as osm_client:
            return real_analyze(
                pdf_data,
                fname,
                req_id,
                settings=settings,
                gemini_client=_fake_gemini_client(payload),
                http_client=osm_client,
                sleep_fn=lambda _: None,
            )

    monkeypatch.setattr("app.main.analyze_pdf", _patched_analyze)
    client = TestClient(create_app(_test_settings()))

    resp = client.post(
        "/api/analyze",
        files={"file": ("empty_claims.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["claims"] == []
    assert any("pages checked" in w.lower() for w in body["warnings"])


def test_09_api_gemini_total_failure_returns_503_with_no_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 9 (API): Complete Gemini failure returns HTTP 503 ErrorResponse and no claims."""
    pdf_bytes = _make_text_pdf("Project site coordinates: 17.385000 N, 78.486700 E (WGS84).")

    def _failing_analyze(*args: Any, **kwargs: Any) -> Any:
        raise GeminiUnavailableError("Gemini extraction failed across all configured models.")

    monkeypatch.setattr("app.main.analyze_pdf", _failing_analyze)
    client = TestClient(create_app(_test_settings()))

    resp = client.post(
        "/api/analyze",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 503
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["error_code"] == "GEMINI_API_UNAVAILABLE"
    assert body["request_id"]
    assert "claims" not in body


def test_10_validation_and_pdf_error_codes_use_standard_error_json() -> None:
    """Scenario 10: Corrupt PDF 400, empty 400, scanned 422, missing file 422, text field 422."""
    client = TestClient(create_app(_test_settings()))

    # Corrupt PDF -> 400 INVALID_PDF
    r_corrupt = client.post(
        "/api/analyze",
        files={"file": ("bad.pdf", b"not-a-pdf-at-all", "application/pdf")},
    )
    assert r_corrupt.status_code == 400
    b_corrupt = r_corrupt.json()
    assert b_corrupt["error_code"] == "INVALID_PDF"
    assert b_corrupt["request_id"]

    # Empty file -> 400 INVALID_PDF
    r_empty = client.post(
        "/api/analyze",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r_empty.status_code == 400
    b_empty = r_empty.json()
    assert b_empty["error_code"] == "INVALID_PDF"
    assert b_empty["request_id"]

    # Scanned PDF -> 422 SCANNED_PDF_UNSUPPORTED
    r_scanned = client.post(
        "/api/analyze",
        files={"file": ("scanned.pdf", _make_scanned_pdf(), "application/pdf")},
    )
    assert r_scanned.status_code == 422
    b_scanned = r_scanned.json()
    assert b_scanned["error_code"] == "SCANNED_PDF_UNSUPPORTED"
    assert b_scanned["request_id"]

    # Missing file -> 422 REQUEST_VALIDATION_ERROR with sanitized {loc, msg, type} only
    r_missing = client.post("/api/analyze")
    assert r_missing.status_code == 422
    b_missing = r_missing.json()
    assert b_missing["error_code"] == "REQUEST_VALIDATION_ERROR"
    assert b_missing["request_id"]
    for err in b_missing["details"]["errors"]:
        assert set(err.keys()) == {"loc", "msg", "type"}

    # Plain text sent instead of a file -> 422 REQUEST_VALIDATION_ERROR, never echoes input
    secret_input = "SENSITIVE_PLAIN_TEXT_PAYLOAD_NOT_ECHOED"
    r_text = client.post("/api/analyze", data={"file": secret_input})
    assert r_text.status_code == 422
    assert secret_input not in r_text.text
    b_text = r_text.json()
    assert b_text["error_code"] == "REQUEST_VALIDATION_ERROR"
    assert b_text["request_id"]
    for err in b_text["details"]["errors"]:
        assert set(err.keys()) == {"loc", "msg", "type"}


def test_11_payload_too_large_by_content_length_and_actual_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 11: Oversized Content-Length -> 413 before pipeline; oversized bytes -> 413."""
    called = False

    def _spy_analyze(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Pipeline must not run for oversized uploads.")

    monkeypatch.setattr("app.main.analyze_pdf", _spy_analyze)
    # Use 1 MB limit so tests stay fast and memory-light
    client = TestClient(create_app(_test_settings(max_upload_mb=1)))

    # 11a. Content-Length > (1 + 1) MB -> rejected in middleware before form parsing
    oversized_header = str(3 * 1024 * 1024)
    r_header = client.post(
        "/api/analyze",
        content=b"small",
        headers={
            "Content-Type": "multipart/form-data; boundary=testboundary",
            "Content-Length": oversized_header,
        },
    )
    assert r_header.status_code == 413
    assert called is False
    assert r_header.headers.get("x-request-id")
    assert r_header.headers.get("cache-control") == "no-store"
    b_header = r_header.json()
    assert b_header["error_code"] == "PAYLOAD_TOO_LARGE"
    assert b_header["request_id"] == r_header.headers.get("x-request-id")

    # 11b. Actual bytes > 1 MB (but Content-Length <= 2 MB so it reaches endpoint bounded read)
    over_limit_bytes = b"%PDF-1.4\n" + (b"A" * (1024 * 1024 + 100))
    r_actual = client.post(
        "/api/analyze",
        files={"file": ("big.pdf", over_limit_bytes, "application/pdf")},
    )
    assert r_actual.status_code == 413
    assert called is False
    assert r_actual.headers.get("x-request-id")
    assert r_actual.headers.get("cache-control") == "no-store"
    b_actual = r_actual.json()
    assert b_actual["error_code"] == "PAYLOAD_TOO_LARGE"
    assert b_actual["request_id"]

    # 11c. Production default 30 MB limit rejects Content-Length > 31 MB with 413
    default_client = TestClient(create_app(_test_settings(max_upload_mb=30)))
    r_over_30mb = default_client.post(
        "/api/analyze",
        content=b"small",
        headers={
            "Content-Type": "multipart/form-data; boundary=testboundary",
            "Content-Length": str(32 * 1024 * 1024),
        },
    )
    assert r_over_30mb.status_code == 413
    assert r_over_30mb.json()["error_code"] == "PAYLOAD_TOO_LARGE"
    assert called is False


def test_12_static_and_index_security_headers_and_api_no_store() -> None:
    """Scenario 12: / and /static have strict 'self' CSP & nosniff; /api/analyze has no-store."""
    client = TestClient(create_app(_test_settings()))

    for path, expected_ct in (
        ("/", "text/html"),
        ("/static/styles.css", "text/css"),
        ("/static/app.js", "javascript"),
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed to load {path}"
        assert expected_ct in resp.headers.get("content-type", "").lower()
        assert resp.headers.get("x-content-type-options") == "nosniff"
        csp = resp.headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "style-src 'self'" in csp
        assert "unsafe-inline" not in csp
        assert "unsafe-eval" not in csp
        assert resp.headers.get("x-request-id")

    # /api/analyze must include Cache-Control: no-store even on error
    r_api = client.post("/api/analyze", files={"file": ("e.pdf", b"", "application/pdf")})
    assert r_api.headers.get("cache-control") == "no-store"


def test_13_static_assets_contain_no_banned_calls_inline_code_or_outside_urls() -> None:
    """Scenario 13: Static security audit of index.html and app.js."""
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    mapview_js = (STATIC_DIR / "mapview.js").read_text(encoding="utf-8")

    # Banned DOM/JS sinks
    banned_js_patterns = (
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
        r"\bnew\s+Function\s*\(",
    )
    for pattern in banned_js_patterns:
        assert not re.search(pattern, app_js), f"Banned pattern {pattern} found in app.js"
        assert not re.search(pattern, mapview_js), f"Banned pattern {pattern} found in mapview.js"
        assert not re.search(pattern, index_html), f"Banned pattern {pattern} found in index.html"

    # No inline scripts (any <script> without src= or with body text)
    script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", index_html, flags=re.I | re.S)
    assert len(script_tags) == 2
    srcs = [attrs for attrs, _ in script_tags]
    assert any('src="/static/mapview.js"' in a for a in srcs)
    assert any('src="/static/app.js"' in a for a in srcs)
    assert all(body.strip() == "" for _, body in script_tags)

    # No inline <style>, style="...", or on*="..." event handlers in index.html
    assert not re.search(r"<style\b", index_html, flags=re.I)
    assert not re.search(r"\bstyle\s*=", index_html, flags=re.I)
    assert not re.search(r"\bon[a-z]+\s*=", index_html, flags=re.I)

    # No external URLs except openstreetmap.org, Google Maps search links (ADR-09), and W3C SVG namespace
    for name, content in (("index.html", index_html), ("app.js", app_js), ("mapview.js", mapview_js)):
        urls = re.findall(r"https?://[^\s\"'<>`]+", content, flags=re.I)
        for url in urls:
            is_allowed = (
                "openstreetmap.org" in url.lower()
                or url.lower().startswith("https://www.google.com/maps/search/")
                or url == "http://www.w3.org/2000/svg"
            )
            assert is_allowed, f"Unexpected external URL {url} in {name}"

    # Accessibility structure checks:
    # 1. #elapsed-time must be outside every aria-live or role="status" element.
    # 2. Visible Results <h2> with tabindex="-1" must exist inside #results-section.
    class _StructureAuditParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[tuple[str, dict[str, str]]] = []
            self.timer_found = False
            self.timer_in_live_region = False
            self.results_heading_found = False
            self.results_heading_text = ""
            self._capturing_results_heading = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            self.stack.append((tag.lower(), attr_map))

            if attr_map.get("id") == "elapsed-time":
                self.timer_found = True
                for _, ancestor_attrs in self.stack:
                    if "aria-live" in ancestor_attrs or ancestor_attrs.get("role") == "status":
                        self.timer_in_live_region = True

            if (
                tag.lower() == "h2"
                and attr_map.get("id") == "results-heading"
                and attr_map.get("tabindex") == "-1"
            ):
                in_results = any(
                    anc_attrs.get("id") == "results-section" for _, anc_attrs in self.stack[:-1]
                )
                if in_results:
                    self.results_heading_found = True
                    self._capturing_results_heading = True

        def handle_data(self, data: str) -> None:
            if self._capturing_results_heading:
                self.results_heading_text += data

        def handle_endtag(self, tag: str) -> None:
            tag_l = tag.lower()
            if tag_l == "h2" and self._capturing_results_heading:
                self._capturing_results_heading = False
            while self.stack:
                popped_tag, _ = self.stack.pop()
                if popped_tag == tag_l:
                    break

    audit = _StructureAuditParser()
    audit.feed(index_html)
    assert audit.timer_found, "#elapsed-time element not found in index.html"
    assert not audit.timer_in_live_region, "#elapsed-time must not be inside an aria-live or role='status' element"
    assert audit.results_heading_found, "Expected <h2 id='results-heading' tabindex='-1'> inside #results-section"
    assert audit.results_heading_text.strip() == "0 claims found"

    # New 4-view paper-and-ink Evidence Screen structure checks
    styles_css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    assert 'id="view-start"' in index_html
    assert 'id="view-reading"' in index_html
    assert 'id="results-section"' in index_html
    assert 'id="view-questions"' in index_html
    assert 'id="watch-demo-btn"' in index_html
    assert 'id="live-test-btn"' in index_html
    assert 'id="sheet-grid"' in index_html
    assert 'id="finding-ruler-svg"' in index_html
    assert 'id="finding-connector-svg"' in index_html
    assert 'id="how-checked-drawer"' in index_html
    assert 'id="questions-list"' in index_html
    assert "Questions for the hearing" in index_html
    assert "This quote was not found in the PDF." in index_html
    assert "https://www.openstreetmap.org/copyright" in index_html

    assert "/api/analyze/stream" in app_js
    assert "/static/demo/recorded_run.ndjson" in app_js
    assert "URL.revokeObjectURL" in app_js
    assert "@media (prefers-reduced-motion: reduce)" in styles_css
    assert "prefers-reduced-motion: reduce" in app_js
    assert "@media print" in styles_css

    # ADR-06 UI label checks
    assert "✓ Consistent" in app_js
    assert "map datum not named" in app_js
    assert "Map spelling: " in app_js
    assert "places measured" in app_js

    # Block 9D critical screen checks
    assert re.search(r"\[hidden\]\s*\{\s*display\s*:\s*none\s*!important\s*;", styles_css), (
        "Expected [hidden] { display: none !important; } rule in styles.css"
    )
    assert "PDF page 61" not in index_html
    assert "Waria Railway Station" not in index_html
    assert "Durgapur Railway Station" not in index_html
    assert 'id="verdict-filters"' not in index_html
    assert 'id="empty-reset-btn"' in index_html

    # Block 9F/9J Overview, real tile map, lake panel, and second demo button checks
    assert 'id="view-overview"' in index_html
    assert 'id="overview-map-real"' in index_html
    assert 'id="overview-list"' in index_html
    assert 'id="lake-detail-panel"' in index_html
    assert 'id="header-overview-btn"' in index_html
    assert 'id="back-to-overview-btn"' not in index_html
    assert 'id="watch-hyderabad-btn"' in index_html
    assert 'id="finding-gmaps-link"' in index_html
    assert "Nearby, but not found in the report" in app_js
    assert "This sentence was not clear enough to check automatically." in app_js
    assert "/static/demo/recorded_hyderabad.ndjson" in app_js
    assert 'h2[tabindex="-1"]:focus' in styles_css

    # If a user-generated recorded_run.ndjson exists, validate every line is JSON,
    # first is "recording", last is "result", and it contains no API key or local path.
    rec_path = STATIC_DIR / "demo" / "recorded_run.ndjson"
    if rec_path.exists():
        raw_text = rec_path.read_text(encoding="utf-8")
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        assert len(lines) >= 2
        parsed_events = [json.loads(ln) for ln in lines]
        assert parsed_events[0].get("event") == "recording"
        assert parsed_events[-1].get("event") == "result"
        assert "AIza" not in raw_text
        assert "GEMINI_API_KEY" not in raw_text
        assert not re.search(r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)", raw_text)


def test_14_api_logs_contain_no_quote_feature_name_or_api_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Scenario 14 (API): End-to-end API request logs never leak quote, feature name, or API key."""
    secret_key = "AIzaSy_API_LOG_SECRET_CHECK_54321"
    unique_feature = "Cobalt Nagar Railway Station"
    unique_quote = f"{unique_feature} is 5 km from the project site."
    coord_quote = "Project site coordinates: 17.385000 N, 78.486700 E (Datum: WGS84)."

    pdf_bytes = _make_text_pdf(f"{coord_quote}\n{unique_quote}")
    payload = {
        "project_name": "API Privacy Check",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "17.385000 N, 78.486700 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": coord_quote,
            }
        ],
        "claims": [
            {
                "category": "transport_infra",
                "feature_name": unique_feature,
                "claimed_text_summary": "5 km from project site",
                "operator": "exact",
                "claimed_distance_km": 5.0,
                "distance_basis": "aerial",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": unique_quote,
            }
        ],
    }

    real_analyze = pipeline_module.analyze_pdf

    def _patched_analyze(pdf_data: bytes, fname: str | None, req_id: str, *, settings: Settings) -> Any:
        elements = [
            {
                "type": "node",
                "id": 9001,
                "lat": 17.430000,
                "lon": 78.486700,
                "tags": {"railway": "station", "name": unique_feature},
            }
        ]
        with _osm_http_client(elements) as osm_client:
            return real_analyze(
                pdf_data,
                fname,
                req_id,
                settings=settings,
                gemini_client=_fake_gemini_client(payload),
                http_client=osm_client,
                sleep_fn=lambda _: None,
            )

    monkeypatch.setattr("app.main.analyze_pdf", _patched_analyze)
    client = TestClient(create_app(_test_settings(api_key=secret_key)))

    formatter = JsonLogFormatter()
    with caplog.at_level(logging.DEBUG):
        resp = client.post(
            "/api/analyze",
            files={"file": ("privacy.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 200
    combined = "\n".join(formatter.format(rec) for rec in caplog.records)
    assert unique_quote not in combined
    assert unique_feature not in combined
    assert secret_key not in combined
