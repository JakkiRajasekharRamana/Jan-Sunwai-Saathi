"""Offline tests for Block 9G (Final Polish) and Block 10A (Prepare for Cloud Run)."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import _SlidingWindowRateLimiter, create_app
from app.models.contracts import QuoteVerificationResult
from app.models.gemini_schemas import GeminiClaimCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceBasis,
    DistanceOperator,
    LatLng,
    MeasurementReference,
    ProjectLocation,
)
from app.services.geo_resolver import (
    MIRROR_OVERPASS_URL,
    PRIMARY_OVERPASS_URL,
    resolve_claims_features,
)
from app.services.quote_verifier import VerifiedClaimCandidate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"


def _settings(*, rate_limit: int = 10) -> Settings:
    return Settings(
        _env_file=None,
        GEMINI_API_KEY="test-key-never-logged",
        RATE_LIMIT_PER_HOUR=rate_limit,
    )


def test_9g_01_overpass_429_and_504_retry_same_server_once_before_mirror() -> None:
    """429 then 200 waits 3 s and succeeds on primary WITHOUT calling mirror; same for 504."""
    for busy_code in (429, 504):
        urls_called: list[str] = []
        slept: list[float] = []
        attempt_count = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal attempt_count
            urls_called.append(str(req.url))
            attempt_count += 1
            if attempt_count == 1:
                return httpx.Response(busy_code, text="Busy")
            return httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "node",
                            "id": 101,
                            "lat": 17.43,
                            "lon": 78.50,
                            "tags": {"railway": "station", "name": "Secunderabad Railway Station"},
                        }
                    ]
                },
            )

        q = "Secunderabad Railway Station is 5 km from the project site."
        vc = VerifiedClaimCandidate(
            candidate=GeminiClaimCandidate(
                category=ClaimCategory.TRANSPORT_INFRA,
                feature_name="Secunderabad Railway Station",
                claimed_text_summary="5 km",
                operator=DistanceOperator.EXACT,
                claimed_distance_km=5.0,
                distance_basis=DistanceBasis.UNSPECIFIED,
                stated_measurement_reference=MeasurementReference.UNSPECIFIED,
                gemini_reported_page=1,
                exact_quote=q,
            ),
            verification=QuoteVerificationResult(
                quote_verified=True,
                quote_match_method="exact",
                gemini_reported_page=1,
                matched_pdf_page=1,
                page_mismatch=False,
                page_mismatch_warning=None,
                context_snippet=q,
            ),
        )
        loc = ProjectLocation(
            status="exact_point",
            datum_status=DatumStatus.WGS84_EXPLICIT,
            datum_stated_text="WGS84",
            point=LatLng(lat=17.385, lng=78.4867),
            precision_radius_km=0.001,
            quote_verified=True,
        )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = resolve_claims_features(
                [vc], loc, http_client=client, sleep_fn=slept.append
            )

        assert res[0].status == "found"
        assert urls_called == [PRIMARY_OVERPASS_URL, PRIMARY_OVERPASS_URL]
        assert MIRROR_OVERPASS_URL not in urls_called
        assert slept == [3.0]


def test_9g_02_static_polish_checks() -> None:
    """Verify Block 9G UI polish markers across app.js, mapview.js, and styles.css."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    mapview_js = (STATIC_DIR / "mapview.js").read_text(encoding="utf-8")
    styles_css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    assert "getBBox()" in mapview_js or "getBBox()" in app_js
    assert "Measured to mid-river" in app_js
    assert "To the village centre" in app_js
    assert "water bodies nearby are not mentioned." in app_js
    assert "Too many reports checked from this connection." in app_js
    assert "content: attr(data-label)" in styles_css
    assert ".is-empty-cell" in styles_css


def test_10a_01_api_health_matches_healthz() -> None:
    """GET /api/health returns the exact same body as GET /healthz."""
    client = TestClient(create_app(_settings()))
    r1 = client.get("/healthz")
    r2 = client.get("/api/health")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()
    assert r2.json()["status"] == "ok"


def test_10a_02_shared_rate_limit_across_analyze_and_stream_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared 1-hour limit across /api/analyze and /api/analyze/stream returns 429 RATE_LIMITED + Retry-After before reading upload."""
    monkeypatch.delenv("K_SERVICE", raising=False)
    app = create_app(_settings(rate_limit=2))
    client = TestClient(app)

    # 1st call to /api/analyze (hits 400 INVALID_PDF on empty bytes, still counts toward rate limit)
    r1 = client.post("/api/analyze", files={"file": ("a.pdf", b"", "application/pdf")})
    assert r1.status_code == 400

    # 2nd call to /api/analyze/stream (shared bucket)
    r2 = client.post("/api/analyze/stream", files={"file": ("b.pdf", b"", "application/pdf")})
    assert r2.status_code == 400

    # 3rd call exceeds limit -> 429 RATE_LIMITED with Retry-After, before upload parsing
    r3 = client.post("/api/analyze", files={"file": ("c.pdf", b"not-even-read", "application/pdf")})
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert r3.headers.get("Cache-Control") == "no-store"
    assert r3.headers.get("X-Request-ID")
    body = r3.json()
    assert body["error_code"] == "RATE_LIMITED"
    assert body["message"] == (
        "Too many reports checked from this connection. "
        "Please try again later, or watch a recorded check."
    )
    assert body["request_id"] == r3.headers["X-Request-ID"]


def test_10a_03_x_forwarded_for_respected_only_when_k_service_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without K_SERVICE, X-Forwarded-For is ignored; with K_SERVICE, LAST entry is used."""
    # 1. Without K_SERVICE: changing X-Forwarded-For does NOT bypass limit
    monkeypatch.delenv("K_SERVICE", raising=False)
    client_no_k = TestClient(create_app(_settings(rate_limit=1)))
    r1 = client_no_k.post(
        "/api/analyze",
        headers={"X-Forwarded-For": "1.1.1.1"},
        files={"file": ("a.pdf", b"", "application/pdf")},
    )
    assert r1.status_code == 400
    r2 = client_no_k.post(
        "/api/analyze",
        headers={"X-Forwarded-For": "2.2.2.2"},
        files={"file": ("b.pdf", b"", "application/pdf")},
    )
    assert r2.status_code == 429

    # 2. With K_SERVICE set: LAST X-Forwarded-For entry identifies the client
    monkeypatch.setenv("K_SERVICE", "jan-sunwai-saathi")
    client_with_k = TestClient(create_app(_settings(rate_limit=1)))
    ra = client_with_k.post(
        "/api/analyze",
        headers={"X-Forwarded-For": "10.0.0.1, 203.0.113.5"},
        files={"file": ("a.pdf", b"", "application/pdf")},
    )
    assert ra.status_code == 400
    # Different spoofed first IP, SAME last IP (203.0.113.5) -> blocked!
    rb = client_with_k.post(
        "/api/analyze/stream",
        headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.5"},
        files={"file": ("b.pdf", b"", "application/pdf")},
    )
    assert rb.status_code == 429
    # Different last IP (203.0.113.6) -> allowed!
    rc = client_with_k.post(
        "/api/analyze",
        headers={"X-Forwarded-For": "10.0.0.1, 203.0.113.6"},
        files={"file": ("c.pdf", b"", "application/pdf")},
    )
    assert rc.status_code == 400


def test_10a_04_rate_limiter_forgets_old_clients() -> None:
    """Sliding window prunes expired entries and drops stale client keys."""
    now = [1000.0]
    lim = _SlidingWindowRateLimiter(1, window_seconds=3600.0, clock_fn=lambda: now[0])
    assert lim.check_and_record("client-a") == (True, 0)
    allowed, retry = lim.check_and_record("client-a")
    assert not allowed and retry == 3600

    # Advance past 1 hour -> client-a is forgotten when another check runs
    now[0] += 3601.0
    assert lim.check_and_record("client-b") == (True, 0)
    assert "client-a" not in lim._buckets


def test_10a_05_app_starts_without_dotenv_file_from_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App loads settings cleanly from environment variables with no .env file present."""
    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / ".env").exists()
    monkeypatch.setenv("GEMINI_API_KEY", "env-only-fake-key")
    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "7")

    cfg = Settings()
    assert cfg.gemini_api_key is not None
    assert cfg.gemini_api_key.get_secret_value() == "env-only-fake-key"
    assert cfg.rate_limit_per_hour == 7

    client = TestClient(create_app(cfg))
    assert client.get("/api/health").status_code == 200


def test_10a_06_dockerfile_and_ignore_files_match_cloud_run_spec() -> None:
    """Dockerfile, .dockerignore, and .gcloudignore exist and follow Cloud Run security rules."""
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "--no-cache-dir" in dockerfile
    assert "PYTHONUNBUFFERED=1" in dockerfile
    assert "COPY app" in dockerfile
    assert "USER appuser" in dockerfile
    assert "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}" in dockerfile

    for name in (".dockerignore", ".gcloudignore"):
        txt = (PROJECT_ROOT / name).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        assert lines[0] == "*"
        assert "!Dockerfile" in lines
        assert "!requirements.txt" in lines
        assert "!app/" in lines and "!app/**" in lines
        assert "**/__pycache__/" in lines
