"""Offline tests for Block 9J (ADR-10: New Start Page and Real Map)."""

from pathlib import Path
import re

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"


def _settings() -> Settings:
    return Settings(_env_file=None, GEMINI_API_KEY="test-key-never-logged")


def test_9j_01_mapview_assets_served_with_security_headers() -> None:
    """mapview.js and mapview.css are served under /static with CSP and nosniff."""
    client = TestClient(create_app(_settings()))

    r_js = client.get("/static/mapview.js")
    assert r_js.status_code == 200
    assert "javascript" in r_js.headers.get("content-type", "").lower()
    assert r_js.headers.get("x-content-type-options") == "nosniff"
    assert "content-security-policy" in r_js.headers

    r_css = client.get("/static/mapview.css")
    assert r_css.status_code == 200
    assert "css" in r_css.headers.get("content-type", "").lower()
    assert r_css.headers.get("x-content-type-options") == "nosniff"


def test_9j_02_csp_img_src_allows_only_self_blob_and_tile_osm_no_referrer_policy() -> None:
    """CSP img-src allows only 'self', blob:, and https://tile.openstreetmap.org; no Referrer-Policy header."""
    client = TestClient(create_app(_settings()))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "referrer-policy" not in {k.lower() for k in resp.headers.keys()}

    csp = resp.headers.get("content-security-policy", "")
    m = re.search(r"img-src\s+([^;]+);", csp)
    assert m is not None
    tokens = m.group(1).split()
    assert tokens == ["'self'", "blob:", "https://tile.openstreetmap.org"]


def test_9j_03_osm_credit_and_updated_privacy_note_present() -> None:
    """OpenStreetMap credit and updated map-pictures privacy note are present."""
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    mapview_js = (STATIC_DIR / "mapview.js").read_text(encoding="utf-8")

    assert (
        "Text from selected pages is sent to Google Gemini. "
        "Place names and site coordinates search OpenStreetMap, which also supplies the map pictures. "
        "The app does not save your PDF."
    ) in index_html
    assert "OpenStreetMap contributors" in index_html
    assert "openstreetmap.org/copyright" in index_html
    assert "OpenStreetMap" in mapview_js
