"""Offline tests for Block 9M (ADR-13: The Report's Sentence Beside the Map)."""

import math
from pathlib import Path

import httpx
from pyproj import Geod

from app.models.contracts import ClaimResolutionResult, QuoteVerificationResult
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
from app.services.distance_calculator import build_source_measurements
from app.services.geo_resolver import resolve_claims_features
from app.services.quote_verifier import VerifiedClaimCandidate
from app.services.verdict_engine import evaluate_claim

_GEOD = Geod(ellps="WGS84")
_SITE = LatLng(lat=17.3920, lng=78.3320)
_STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


def _point_at(origin: LatLng, azimuth_deg: float, dist_km: float) -> LatLng:
    lon2, lat2, _ = _GEOD.fwd(origin.lng, origin.lat, azimuth_deg, dist_km * 1000.0)
    return LatLng(lat=lat2, lng=lon2)


def _square_geom(center: LatLng, half_side_km: float) -> list[dict[str, float]]:
    n = _point_at(center, 0.0, half_side_km)
    s = _point_at(center, 180.0, half_side_km)
    ne = _point_at(n, 90.0, half_side_km)
    nw = _point_at(n, 270.0, half_side_km)
    se = _point_at(s, 90.0, half_side_km)
    sw = _point_at(s, 270.0, half_side_km)
    return [
        {"lat": nw.lat, "lon": nw.lng},
        {"lat": ne.lat, "lon": ne.lng},
        {"lat": se.lat, "lon": se.lng},
        {"lat": sw.lat, "lon": sw.lng},
        {"lat": nw.lat, "lon": nw.lng},
    ]


def _exact_loc() -> ProjectLocation:
    return ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_SITE,
        precision_radius_km=0.001,
        quote_verified=True,
    )


def _vclaim(
    name: str,
    quote: str,
    dist_km: float,
    *,
    cat: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
) -> VerifiedClaimCandidate:
    return VerifiedClaimCandidate(
        candidate=GeminiClaimCandidate(
            category=cat,
            feature_name=name,
            claimed_text_summary=f"{dist_km} km",
            operator=DistanceOperator.EXACT,
            claimed_distance_km=dist_km,
            distance_basis=DistanceBasis.UNSPECIFIED,
            stated_measurement_reference=MeasurementReference.UNSPECIFIED,
            gemini_reported_page=1,
            exact_quote=quote,
        ),
        verification=QuoteVerificationResult(
            quote_verified=True,
            quote_match_method="exact",
            gemini_reported_page=1,
            matched_pdf_page=1,
            page_mismatch=False,
            page_mismatch_warning=None,
            context_snippet=quote,
        ),
    )


def test_9m_01_quote_cut_before_respectively_reads_from_page() -> None:
    """When a quote stops just before 'respectively', that word is read from the page; swapped distances fail."""
    loc = _exact_loc()
    res_nf = ClaimResolutionResult(
        status="not_found", candidates=[], searched_radius_km=25.0, message="Not found."
    )
    full_page = (
        "Waria & Durgapur Railway station is at a distance of "
        "1 Km & 6 Km respectively from the project site."
    )
    cut_quote = "Waria & Durgapur Railway station is at a distance of 1 Km & 6 Km"

    waria_ok = evaluate_claim(
        "c-waria-ok",
        _vclaim("Waria Railway Station", cut_quote, 1.0),
        loc,
        res_nf,
        [],
        full_page,
    )
    durgapur_ok = evaluate_claim(
        "c-durgapur-ok",
        _vclaim("Durgapur Railway Station", cut_quote, 6.0),
        loc,
        res_nf,
        [],
        full_page,
    )
    waria_swapped = evaluate_claim(
        "c-waria-swap",
        _vclaim("Waria Railway Station", cut_quote, 6.0),
        loc,
        res_nf,
        [],
        full_page,
    )
    assert waria_ok.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"
    assert durgapur_ok.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"
    assert waria_swapped.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9m_02_quote_covering_airport_and_village_rows_splits_on_distance_from_nearest() -> None:
    """'Distance from Nearest ...' starts a new table row when a quote spans both airport and village rows."""
    loc = _exact_loc()
    res_nf = ClaimResolutionResult(
        status="not_found", candidates=[], searched_radius_km=25.0, message="Not found."
    )
    multi_row_quote = (
        "Distance from Nearest Air Port Rajiv Gandhi International Airport : 21.7 Kms "
        "Distance from Nearest Village Kokapet village : 1.5 Kms"
    )

    airport = evaluate_claim(
        "c-air",
        _vclaim("Rajiv Gandhi International Airport", multi_row_quote, 21.7),
        loc,
        res_nf,
        [],
        multi_row_quote,
    )
    village = evaluate_claim(
        "c-vil",
        _vclaim("Kokapet village", multi_row_quote, 1.5, cat=ClaimCategory.SETTLEMENT),
        loc,
        res_nf,
        [],
        multi_row_quote,
    )
    airport_wrong = evaluate_claim(
        "c-air-wrong",
        _vclaim("Rajiv Gandhi International Airport", multi_row_quote, 1.5),
        loc,
        res_nf,
        [],
        multi_row_quote,
    )
    assert airport.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"
    assert village.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"
    assert airport_wrong.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9m_03_himayath_sagar_matches_himayat_sagar_with_two_outlines() -> None:
    """'Himayath Sagar' matches OSM 'Himayat Sagar' (th/t spelling fold) across two outlines."""
    loc = _exact_loc()
    near_basin = _point_at(_SITE, 180.0, 4.2)  # half_side 0.2 -> nearest edge ~4.0 km
    far_basin = _point_at(_SITE, 180.0, 6.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 9501,
                        "tags": {"natural": "water", "name": "Himayat Sagar"},
                        "geometry": _square_geom(near_basin, 0.2),
                    },
                    {
                        "type": "way",
                        "id": 9502,
                        "tags": {"natural": "water", "name": "Himayat Sagar"},
                        "geometry": _square_geom(far_basin, 0.2),
                    },
                ]
            },
        )

    quote = "Himayath Sagar Lake is 4 km from the project site."
    vc = _vclaim("Himayath Sagar Lake", quote, 4.0, cat=ClaimCategory.WATER_BODY)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found" and len(res.candidates) == 2
    assert all(c.feature_matched_name == "Himayat Sagar" for c in res.candidates)
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 2
    assert all(m.measured_to == "nearest edge" for m in meas)
    nearest_km = min(m.geodesic_km for m in meas if m.geodesic_km is not None)
    assert math.isclose(nearest_km, 4.0, abs_tol=0.15)


def test_9m_04_sentence_box_markers_in_static_assets() -> None:
    """Verify the report sentence box and dashed connector exist in app.js, mapview.js, and mapview.css."""
    app_js = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")
    mapview_js = (_STATIC_DIR / "mapview.js").read_text(encoding="utf-8")
    mapview_css = (_STATIC_DIR / "mapview.css").read_text(encoding="utf-8")

    assert "ov-slip" in app_js
    assert "window.JSSMap.pageCrop" in app_js
    assert "window.JSSMap.connect" in app_js

    assert "function pageCrop(" in mapview_js
    assert "function connect(" in mapview_js
    assert "slip-link" in mapview_js
    assert "stroke-dasharray" in mapview_js

    assert ".ov-slip" in mapview_css
    assert ".ov-slip-crop" in mapview_css
    assert ".slip-link" in mapview_css
