"""Tests for FastAPI /healthz, /api/config, secret non-exposure, and uniform ErrorResponse."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import ScannedPdfError
from app.main import create_app


def test_healthz_endpoint() -> None:
    cfg = Settings(_env_file=None)
    client = TestClient(create_app(cfg))
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == cfg.app_version
    assert "X-Request-ID" in resp.headers


def test_public_config_never_exposes_gemini_api_key(monkeypatch) -> None:
    fake_secret = "AIzaSy_SUPER_SECRET_KEY_NEVER_EXPOSE"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    cfg = Settings(_env_file=None)
    client = TestClient(create_app(cfg))

    resp = client.get("/api/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["max_upload_mb"] == 30
    assert body["max_pages"] == 500
    assert "gemini_api_key" not in body
    assert fake_secret not in resp.text


def test_app_error_handler_returns_uniform_error_response() -> None:
    cfg = Settings(_env_file=None)
    app = create_app(cfg)

    @app.get("/_test-scanned-error")
    async def trigger_error() -> None:
        raise ScannedPdfError(
            "Scanned PDFs are not supported.",
            details={"page_count": 12, "text_pages_found": 0},
        )

    client = TestClient(app)
    resp = client.get("/_test-scanned-error")
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "SCANNED_PDF_UNSUPPORTED"
    assert body["message"] == "Scanned PDFs are not supported."
    assert body["request_id"]
    assert body["details"] == {"page_count": 12, "text_pages_found": 0}
