"""Offline end-to-end tests for app.services.pipeline.analyze_pdf (Block 8 — P0.9).

Uses PyMuPDF-generated PDFs, a fake Gemini client, and httpx.MockTransport.
Zero live Gemini, Overpass, or Nominatim calls.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import GeminiUnavailableError
from app.logging_config import JsonLogFormatter
from app.models.schemas import EvidenceConfidence, Verdict
from app.services.pipeline import analyze_pdf

_FILLER_PROSE = (
    "Environmental Impact Assessment Report for the Proposed Industrial Unit. "
    "This executive summary outlines the project description, environmental setting, "
    "baseline monitoring methodology, air quality, water management, noise control, "
    "greenbelt development, and public hearing disclosures prepared in accordance with "
    "the EIA Notification 2006. All measurements are reported for public consultation "
    "and community review during the thirty day statutory notice period."
)

# Project site: 17.385000 N, 78.486700 E
# ~4.98 km north: 17.430000 N, 78.486700 E
# ~9.96 km north: 17.475000 N, 78.486700 E
_SITE_LAT = 17.385000
_SITE_LNG = 78.486700
_NEAR_LAT = 17.430000
_FAR_LAT = 17.475000


def _make_pdf(pages_text: list[str]) -> bytes:
    """Create a valid text-based PDF in memory with enough alphanumeric text to pass validation."""
    doc = pymupdf.open()
    for idx, text in enumerate(pages_text):
        page = doc.new_page()
        body = f"{text}\n\n{_FILLER_PROSE}" if idx == 0 else text
        page.insert_text((50, 72), body, fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _fake_gemini_client(payload: dict[str, Any] | Exception) -> Any:
    """Return a minimal fake google-genai client compatible with Interactions API."""

    class _Interactions:
        def create(self, **kwargs: Any) -> Any:
            assert kwargs.get("store") is False
            if isinstance(payload, Exception):
                raise payload
            usage = SimpleNamespace(
                total_input_tokens=320,
                total_output_tokens=140,
                total_thought_tokens=None,
                total_tokens=460,
            )
            return SimpleNamespace(
                id="",
                status="completed",
                output_text=json.dumps(payload),
                usage=usage,
            )

    return SimpleNamespace(interactions=_Interactions())


def _osm_http_client(
    elements: list[dict[str, Any]] | None = None,
    *,
    fail_all: bool = False,
) -> httpx.Client:
    """Return an offline httpx.Client backed by MockTransport."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if fail_all:
            return httpx.Response(503, text="Overpass unavailable")
        if "nominatim" in str(request.url):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"elements": elements or []})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def _test_settings(*, api_key: str = "AIzaSy_TEST_SECRET_KEY_PIPELINE_12345") -> Settings:
    return Settings(
        _env_file=None,
        GEMINI_API_KEY=SecretStr(api_key),
        GEMINI_MAX_RETRIES=0,
    )


def _station_element(name: str, lat: float, lng: float, osm_id: int = 1001) -> dict[str, Any]:
    return {
        "type": "node",
        "id": osm_id,
        "lat": lat,
        "lon": lng,
        "tags": {"railway": "station", "name": name},
    }


def _coord_quote_wgs84() -> str:
    return "Project site coordinates: 17.385000 N, 78.486700 E (Datum: WGS84)."


def _coord_candidate_wgs84(page: int = 1) -> dict[str, Any]:
    return {
        "raw_coordinate_text": "17.385000 N, 78.486700 E",
        "datum_text": "WGS84",
        "gemini_reported_page": page,
        "exact_quote": _coord_quote_wgs84(),
    }


def _station_claim(
    *,
    feature_name: str = "Rampur Railway Station",
    distance_km: float = 5.0,
    page: int = 1,
    exact_quote: str = "Rampur Railway Station is 5 km from the project site.",
) -> dict[str, Any]:
    return {
        "category": "transport_infra",
        "feature_name": feature_name,
        "claimed_text_summary": f"{distance_km:g} km from project site",
        "operator": "exact",
        "claimed_distance_km": distance_km,
        "distance_basis": "aerial",
        "stated_measurement_reference": "unspecified",
        "gemini_reported_page": page,
        "exact_quote": exact_quote,
    }


def test_01_wgs84_site_and_near_osm_station_consistent_with_disclaimer() -> None:
    """Scenario 1: WGS84 site + OSM station near claimed 5 km -> Consistent with OSM disclaimer."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "Rampur Railway Station is 5 km from the project site."
        ]
    )
    payload = {
        "project_name": "Rampur Industrial Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [_station_claim()],
    }

    with _osm_http_client([_station_element("Rampur Railway Station", _NEAR_LAT, _SITE_LNG)]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "rampur_eia.pdf",
            "req-test-01",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.request_id == "req-test-01"
    assert resp.summary.claims_extracted == 1
    assert resp.summary.consistent_count == 1
    assert resp.summary.inconsistent_count == 0
    assert resp.summary.cannot_verify_count == 0
    assert len(resp.claims) == 1
    claim = resp.claims[0]
    assert claim.claim_id == "claim-1"
    assert claim.verdict == Verdict.CONSISTENT
    assert claim.evidence_confidence == EvidenceConfidence.OPEN_COMMUNITY_AGREEMENT
    assert "Agrees with OpenStreetMap, measured to the point." in claim.explanation
    assert "This is community map data, not an official survey." in claim.explanation
    assert len(claim.measurements) == 1
    assert claim.measurements[0].geodesic_km is not None
    assert 4.9 <= claim.measurements[0].geodesic_km <= 5.1


def test_02_wgs84_site_and_far_osm_station_cannot_verify_rule_16() -> None:
    """Scenario 2: OSM station far from claimed distance -> Cannot Verify (Rule 16)."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "Rampur Railway Station is 5 km from the project site."
        ]
    )
    payload = {
        "project_name": "Rampur Industrial Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [_station_claim()],
    }

    with _osm_http_client([_station_element("Rampur Railway Station", _FAR_LAT, _SITE_LNG)]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "rampur_eia.pdf",
            "req-test-02",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.summary.cannot_verify_count == 1
    assert resp.summary.inconsistent_count == 0
    claim = resp.claims[0]
    assert claim.verdict == Verdict.CANNOT_VERIFY
    assert claim.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"


def test_03_no_datum_in_report_gives_datum_not_stated() -> None:
    """Scenario 3: Report omits datum -> DATUM_NOT_STATED."""
    coord_quote = "Project site coordinates: 17.385000 N, 78.486700 E."
    pdf_bytes = _make_pdf(
        [
            f"{coord_quote}\n"
            "Rampur Railway Station is 5 km from the project site."
        ]
    )
    payload = {
        "project_name": "No Datum Project",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "17.385000 N, 78.486700 E",
                "datum_text": None,
                "gemini_reported_page": 1,
                "exact_quote": coord_quote,
            }
        ],
        "claims": [_station_claim()],
    }

    with _osm_http_client([_station_element("Rampur Railway Station", _NEAR_LAT, _SITE_LNG)]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "nodatum.pdf",
            "req-test-03",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    # ADR-06: Inside India, NOT_STATED uses Kalianpur datum margin (>= 0.30 km) and continues to verdict
    assert resp.summary.consistent_count == 1
    assert resp.summary.cannot_verify_count == 0
    assert resp.summary.inconsistent_count == 0
    claim = resp.claims[0]
    assert claim.verdict == Verdict.CONSISTENT
    assert "The report does not name its map datum. We allowed" in claim.explanation
    assert len(claim.measurements) == 1
    m = claim.measurements[0]
    assert m.geodesic_km is not None
    assert 4.9 <= m.geodesic_km <= 5.1
    assert m.datum_margin_km is not None and m.datum_margin_km >= 0.30
    assert m.d_min_km is not None and m.d_max_km is not None
    assert m.indicative_km is None


def test_04_invented_quote_kept_as_cannot_verify_and_counted_as_dropped() -> None:
    """Scenario 4: Invented quote is never dropped from claims; marked QUOTE_NOT_VERIFIED and counted."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "The project site is situated in an industrial estate."
        ]
    )
    payload = {
        "project_name": "Invented Quote Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [
            _station_claim(
                exact_quote="Rampur Railway Station is 5 km from the project site (hallucinated)."
            )
        ],
    }

    with _osm_http_client([_station_element("Rampur Railway Station", _NEAR_LAT, _SITE_LNG)]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "invented.pdf",
            "req-test-04",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.summary.claims_extracted == 1
    assert resp.summary.quotes_verified == 0
    assert resp.summary.quotes_dropped == 1
    assert resp.summary.cannot_verify_count == 1
    claim = resp.claims[0]
    assert claim.quote_verified is False
    assert claim.matched_pdf_page is None
    assert claim.verdict == Verdict.CANNOT_VERIFY
    assert claim.reason_code == "QUOTE_NOT_VERIFIED"


def test_05_quote_on_next_page_preserves_both_pages_and_uses_matched_page_text() -> None:
    """Scenario 5: Quote on page 2 while Gemini reports page 1 -> both preserved, matched text used."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\nGeneral project overview on page one.",
            "Environmental setting: Rampur Railway Station is 5 km from the project site.",
        ]
    )
    payload = {
        "project_name": "Adjacent Page Project",
        "coordinate_candidates": [_coord_candidate_wgs84(page=1)],
        "claims": [_station_claim(page=1)],  # Gemini reports page 1, actually on page 2
    }

    with _osm_http_client([_station_element("Rampur Railway Station", _NEAR_LAT, _SITE_LNG)]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "adjacent.pdf",
            "req-test-05",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.summary.page_mismatches_count == 1
    claim = resp.claims[0]
    assert claim.gemini_reported_page == 1
    assert claim.matched_pdf_page == 2
    assert claim.page_mismatch is True
    assert claim.page_mismatch_warning
    # Grounding succeeded using page 2's full text -> Consistent
    assert claim.verdict == Verdict.CONSISTENT


def test_06_overpass_and_mirror_fail_gives_osm_unavailable() -> None:
    """Scenario 6 (pipeline): Overpass primary and mirror both fail -> OSM_UNAVAILABLE."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "Rampur Railway Station is 5 km from the project site."
        ]
    )
    payload = {
        "project_name": "Overpass Outage Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [_station_claim()],
    }

    with _osm_http_client(fail_all=True) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "outage.pdf",
            "req-test-06",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.summary.cannot_verify_count == 1
    claim = resp.claims[0]
    assert claim.verdict == Verdict.CANNOT_VERIFY
    assert claim.reason_code == "OSM_UNAVAILABLE"
    assert claim.measurements == []


def test_07_multiple_claims_preserve_order_ids_and_counts() -> None:
    """Scenario 7: Mixed outcomes preserve Gemini order, claim-1..N ids, and exact summary counts."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "Rampur Railway Station is 5 km from the project site.\n"
            "Kazipet Railway Station is 5 km from the project site.\n"
            "NH-44 National Highway is 2 km from the project site.",
        ]
    )
    payload = {
        "project_name": "Multi-Claim Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [
            _station_claim(
                feature_name="Rampur Railway Station",
                distance_km=5.0,
                exact_quote="Rampur Railway Station is 5 km from the project site.",
            ),
            _station_claim(
                feature_name="Kazipet Railway Station",
                distance_km=5.0,
                exact_quote="Kazipet Railway Station is 5 km from the project site.",
            ),
            {
                "category": "transport_infra",
                "feature_name": "NH-44 National Highway",
                "claimed_text_summary": "2 km from project site",
                "operator": "exact",
                "claimed_distance_km": 2.0,
                "distance_basis": "aerial",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": "NH-44 National Highway is 2 km from the project site.",
            },
            _station_claim(
                feature_name="Phantom Railway Station",
                distance_km=4.0,
                exact_quote="Phantom Railway Station is 4 km from the project site.",
            ),
        ],
    }

    elements = [
        _station_element("Rampur Railway Station", _NEAR_LAT, _SITE_LNG, osm_id=101),
        _station_element("Kazipet Railway Station", _FAR_LAT, _SITE_LNG, osm_id=102),
    ]
    with _osm_http_client(elements) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "multi.pdf",
            "req-test-07",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert [c.claim_id for c in resp.claims] == ["claim-1", "claim-2", "claim-3", "claim-4"]
    assert [c.feature_name for c in resp.claims] == [
        "Rampur Railway Station",
        "Kazipet Railway Station",
        "NH-44 National Highway",
        "Phantom Railway Station",
    ]
    assert resp.claims[0].verdict == Verdict.CONSISTENT
    assert resp.claims[1].verdict == Verdict.CANNOT_VERIFY
    assert resp.claims[1].reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"
    assert resp.claims[2].verdict == Verdict.CANNOT_VERIFY
    # ADR-06: NH-44 is now a supported highway; absent from mock elements -> FEATURE_NOT_FOUND
    assert resp.claims[2].reason_code == "FEATURE_NOT_FOUND"
    assert resp.claims[3].verdict == Verdict.CANNOT_VERIFY
    assert resp.claims[3].reason_code == "QUOTE_NOT_VERIFIED"

    assert resp.summary.claims_extracted == 4
    assert resp.summary.quotes_verified == 3
    assert resp.summary.quotes_dropped == 1
    assert resp.summary.consistent_count == 1
    assert resp.summary.inconsistent_count == 0
    assert resp.summary.cannot_verify_count == 3


def test_08_no_claims_returns_warning_about_pages_checked() -> None:
    """Scenario 8: Zero claims adds a neutral warning scoped to the pages checked."""
    pdf_bytes = _make_pdf([f"{_coord_quote_wgs84()}\nNo proximity table on this page."])
    payload = {
        "project_name": "Zero Claims Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [],
    }

    with _osm_http_client([]) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "zero_claims.pdf",
            "req-test-08",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.claims == []
    assert resp.summary.claims_extracted == 0
    assert any("pages checked" in w.lower() for w in resp.warnings)
    # Must never assert the entire report has no claims
    assert not any("the report has none" in w.lower() or "report has no claims" in w.lower() for w in resp.warnings)


def test_09_gemini_failure_propagates_503_error_without_inventing_results() -> None:
    """Scenario 9 (pipeline): Total Gemini failure raises GeminiUnavailableError (503)."""
    pdf_bytes = _make_pdf([f"{_coord_quote_wgs84()}\nRampur Railway Station is 5 km away."])

    with _osm_http_client([]) as client:
        with pytest.raises(GeminiUnavailableError) as exc_info:
            analyze_pdf(
                pdf_bytes,
                "fail_gemini.pdf",
                "req-test-09",
                settings=_test_settings(),
                gemini_client=_fake_gemini_client(TimeoutError("Gemini timed out")),
                http_client=client,
                sleep_fn=lambda _: None,
            )

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_code == "GEMINI_API_UNAVAILABLE"


def test_resolution_count_mismatch_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guardrail: pipeline stops with RuntimeError if resolver count != claims count."""
    pdf_bytes = _make_pdf(
        [
            f"{_coord_quote_wgs84()}\n"
            "Rampur Railway Station is 5 km from the project site."
        ]
    )
    payload = {
        "project_name": "Mismatch Guard Project",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [_station_claim()],
    }

    monkeypatch.setattr(
        "app.services.pipeline.resolve_claims_features",
        lambda *args, **kwargs: [],
    )

    with pytest.raises(RuntimeError, match="different number of results"):
        analyze_pdf(
            pdf_bytes,
            "mismatch.pdf",
            "req-mismatch",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            sleep_fn=lambda _: None,
        )


def test_14_pipeline_logs_never_contain_quote_feature_name_or_api_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Scenario 14: Structured logs contain only request_id, counts, and durations."""
    secret_key = "AIzaSy_UNIQUE_SECRET_KEY_LOG_CHECK_98765"
    unique_feature = "Zirconium Junction Railway Station"
    unique_quote = f"{unique_feature} is 5 km from the project site."

    pdf_bytes = _make_pdf([f"{_coord_quote_wgs84()}\n{unique_quote}"])
    payload = {
        "project_name": "Privacy Log Test",
        "coordinate_candidates": [_coord_candidate_wgs84()],
        "claims": [
            _station_claim(
                feature_name=unique_feature,
                exact_quote=unique_quote,
            )
        ],
    }

    formatter = JsonLogFormatter()
    with caplog.at_level(logging.DEBUG):
        with _osm_http_client([_station_element(unique_feature, _NEAR_LAT, _SITE_LNG)]) as client:
            analyze_pdf(
                pdf_bytes,
                "privacy_log_test.pdf",
                "req-log-privacy-14",
                settings=_test_settings(api_key=secret_key),
                gemini_client=_fake_gemini_client(payload),
                http_client=client,
                sleep_fn=lambda _: None,
            )

    formatted_lines = [formatter.format(rec) for rec in caplog.records]
    combined = "\n".join(formatted_lines)
    assert "req-log-privacy-14" in combined
    assert unique_quote not in combined
    assert unique_feature not in combined
    assert secret_key not in combined


def test_synthetic_demo_pdf_end_to_end_with_mocked_gemini_and_osm() -> None:
    """Offline end-to-end check on samples/synthetic_demo_report.pdf."""
    demo_pdf_path = Path(__file__).resolve().parent.parent / "samples" / "synthetic_demo_report.pdf"
    assert demo_pdf_path.is_file(), "samples/synthetic_demo_report.pdf must exist"
    pdf_bytes = demo_pdf_path.read_bytes()

    payload = {
        "project_name": "Fictional Demo Project",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "Latitude 23.519167 N and Longitude 87.265556 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": (
                    "The project site is located at Latitude 23.519167 N and "
                    "Longitude 87.265556 E (Datum: WGS84)."
                ),
            }
        ],
        "claims": [
            {
                "category": "transport_infra",
                "feature_name": "Durgapur Railway Station",
                "claimed_text_summary": "about 6 km aerial distance from project site",
                "operator": "approximate",
                "claimed_distance_km": 6.0,
                "distance_basis": "aerial",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 2,
                "exact_quote": (
                    "Durgapur Railway Station is located at an aerial distance "
                    "of about 6 km from the project site."
                ),
            },
            {
                "category": "transport_infra",
                "feature_name": "Waria Railway Station",
                "claimed_text_summary": "about 1 km aerial distance from project site",
                "operator": "approximate",
                "claimed_distance_km": 1.0,
                "distance_basis": "aerial",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 2,
                "exact_quote": (
                    "Waria Railway Station is located at an aerial distance "
                    "of about 1 km from the project site."
                ),
            },
            {
                "category": "wildlife_sanctuary",
                "feature_name": "National Park",
                "claimed_text_summary": "no National Park within 10 km",
                "operator": "none_within",
                "claimed_distance_km": 10.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 2,
                "exact_quote": "No National Park is located within 10 km of the project site.",
            },
        ],
    }

    elements = [
        _station_element("Durgapur Railway Station", 23.49486, 87.31818, osm_id=5001),
        _station_element("Waria Railway Station", 23.53848, 87.24630, osm_id=5002),
    ]

    with _osm_http_client(elements) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "synthetic_demo_report.pdf",
            "req-synthetic-demo",
            settings=_test_settings(),
            gemini_client=_fake_gemini_client(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.coverage.total_pages == 2
    assert resp.project_location.status == "exact_point"
    assert resp.project_location.point is not None
    assert resp.project_location.point.lat == pytest.approx(23.519167, abs=1e-5)
    assert resp.project_location.point.lng == pytest.approx(87.265556, abs=1e-5)

    assert len(resp.claims) == 3
    durgapur, waria, park = resp.claims

    # Durgapur: Consistent, ~6.01 km
    assert durgapur.verdict == Verdict.CONSISTENT
    assert len(durgapur.measurements) == 1
    assert durgapur.measurements[0].geodesic_km == pytest.approx(6.01, abs=0.05)

    # Waria: Cannot Verify / OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE, ~2.91 km
    assert waria.verdict == Verdict.CANNOT_VERIFY
    assert waria.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"
    assert len(waria.measurements) == 1
    assert waria.measurements[0].geodesic_km == pytest.approx(2.91, abs=0.05)

    # National Park: Cannot Verify
    assert park.verdict == Verdict.CANNOT_VERIFY
    assert park.reason_code == "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES"
