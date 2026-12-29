"""Offline tests for Block 9K (ADR-11: Make Real Reports Work)."""

import math

import fitz
import httpx
from pyproj import Geod

from app.models.contracts import ClaimResolutionResult, QuoteVerificationResult
from app.models.gemini_schemas import GeminiClaimCandidate, GeminiCoordinateCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceBasis,
    DistanceOperator,
    LatLng,
    MeasurementReference,
    ProjectLocation,
    Verdict,
)
from app.services.coordinate_parser import parse_project_location
from app.services.distance_calculator import build_source_measurements
from app.services.geo_resolver import resolve_claims_features
from app.services.pdf_processor import (
    extract_pdf_document,
    repair_raised_zero_degrees,
    separate_glued_lines,
)
from app.services.quote_verifier import VerifiedClaimCandidate, VerifiedCoordinateCandidate
from app.services.verdict_engine import evaluate_claim

_GEOD = Geod(ellps="WGS84")
_KOKAPET = LatLng(lat=17.3920, lng=78.3320)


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


def _vcoord(raw_text: str, quote: str, page: int = 1, datum: str | None = "WGS84") -> VerifiedCoordinateCandidate:
    return VerifiedCoordinateCandidate(
        candidate=GeminiCoordinateCandidate(
            raw_coordinate_text=raw_text,
            datum_text=datum,
            gemini_reported_page=page,
            exact_quote=quote,
        ),
        verification=QuoteVerificationResult(
            quote_verified=True,
            quote_match_method="exact",
            gemini_reported_page=page,
            matched_pdf_page=page,
            page_mismatch=False,
            page_mismatch_warning=None,
            context_snippet=quote,
        ),
    )


def _vclaim(
    name: str,
    quote: str,
    dist_km: float,
    *,
    op: DistanceOperator = DistanceOperator.EXACT,
    cat: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
) -> VerifiedClaimCandidate:
    return VerifiedClaimCandidate(
        candidate=GeminiClaimCandidate(
            category=cat,
            feature_name=name,
            claimed_text_summary=f"{dist_km} km",
            operator=op,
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


def test_9k_01_glued_lines_separated_during_pdf_extraction() -> None:
    """Words glued across printed lines are separated cleanly during PDF extraction."""
    repaired = separate_glued_lines(
        "The station is 5.2km fromthe project site.",
        "The station is 5.2km from\nthe project site.",
    )
    assert "fromthe" not in repaired
    assert "from the project site" in repaired

    doc = fitz.open()
    try:
        page = doc.new_page()
        page.insert_text((50, 72), "The nearest railway station is located 5.2 km from", fontsize=10)
        page.insert_text((50, 86), "the project site in Hyderabad district, Telangana.", fontsize=10)
        pdf_bytes = doc.tobytes()
    finally:
        doc.close()

    extracted = extract_pdf_document(pdf_bytes, "glued.pdf")
    txt = extracted.pages[1]
    assert "fromthe" not in txt.lower()
    assert "from" in txt and "the project site" in txt


def test_9k_02_raised_zero_degree_sign_and_80_24_left_alone() -> None:
    """Impossible 170 N / 780 E is read as 17° / 78°, while valid 80 24' N is NOT altered to 8°."""
    raw_quote = "Project site coordinates (WGS84): 170 23' 31\" N, 780 19' 55\" E."
    repaired_quote = repair_raised_zero_degrees(raw_quote)
    assert "17° 23' 31\" N" in repaired_quote
    assert "78° 19' 55\" E" in repaired_quote

    loc = parse_project_location(
        [_vcoord("17° 23' 31\" N, 78° 19' 55\" E", repaired_quote)],
        {1: repaired_quote},
    )
    assert loc.status == "exact_point" and loc.point is not None
    assert math.isclose(loc.point.lat, 17 + 23 / 60 + 31 / 3600, abs_tol=1e-4)
    assert math.isclose(loc.point.lng, 78 + 19 / 60 + 55 / 3600, abs_tol=1e-4)

    # Valid 80 24' 00" N (possible latitude <= 90) must NEVER be rewritten to 8°
    valid_80 = "80 24' 00\" N"
    assert repair_raised_zero_degrees(valid_80) == valid_80


def test_9k_03_site_corners_within_1km_accepted_and_over_1km_refused() -> None:
    """Explicit site-corners sentence within 1 km yields exact_point; corners > 1 km apart are refused."""
    page_close = (
        "The site is situated at following latitudes and longitudes (Datum: WGS84):\n"
        "A: 17° 23' 30\" N, 78° 19' 54\" E\n"
        "B: 17° 23' 35\" N, 78° 19' 58\" E\n"
    )
    loc_close = parse_project_location([], {1: page_close})
    assert loc_close.status == "exact_point" and loc_close.point is not None
    assert math.isclose(loc_close.point.lat, 17.3923, abs_tol=0.01)

    page_far = (
        "The site is situated at following latitudes and longitudes (Datum: WGS84):\n"
        "A: 17° 20' 00\" N, 78° 15' 00\" E\n"
        "B: 17° 25' 00\" N, 78° 25' 00\" E\n"
    )
    loc_far = parse_project_location([], {1: page_far})
    assert loc_far.status != "exact_point"


def test_9k_04_respectively_with_directions_passes_grounding() -> None:
    """'respectively' with compass directions like (NNW) and (SSE) passes grounding."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    res_nf = ClaimResolutionResult(status="not_found", candidates=[], searched_radius_km=25.0, message="Not found.")
    quote = (
        "Waria & Durgapur Railway station is at a distance of "
        "1 Km (NNW) & 6 Km (SSE) respectively from the project site."
    )
    out_w = evaluate_claim("c1", _vclaim("Waria Railway Station", quote, 1.0), loc, res_nf, [], quote)
    out_d = evaluate_claim("c2", _vclaim("Durgapur Railway Station", quote, 6.0), loc, res_nf, [], quote)
    assert out_w.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"
    assert out_d.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9k_05_lake_edge_distance_and_kokapet_tank_matches_kokapet_lake() -> None:
    """'Kokapet Tank' matches OSM 'Kokapet Lake' outline and measures to nearest edge."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    lake_center = _point_at(_KOKAPET, 45.0, 1.4)  # half_side 0.2 km -> nearest edge ~1.2 km

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 801,
                        "tags": {"natural": "water", "name": "Kokapet Lake"},
                        "geometry": _square_geom(lake_center, 0.2),
                    }
                ]
            },
        )

    q = "Kokapet Tank is 1.2 km from the project site."
    vc = _vclaim("Kokapet Tank", q, 1.2, cat=ClaimCategory.WATER_BODY)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found"
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 1
    assert meas[0].measured_to == "nearest edge"
    assert meas[0].geodesic_km is not None and math.isclose(meas[0].geodesic_km, 1.2, abs_tol=0.15)


def test_9k_06_nominatim_backup_when_both_overpass_servers_fail() -> None:
    """When both Overpass servers return 503, Nominatim backup resolves the station."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    st_pt = _point_at(_KOKAPET, 90.0, 5.0)

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "osm_type": "node",
                        "osm_id": 444,
                        "category": "railway",
                        "type": "station",
                        "name": "Lingampally Railway Station",
                        "lat": str(st_pt.lat),
                        "lon": str(st_pt.lng),
                    }
                ],
            )
        return httpx.Response(503, text="Overpass down")

    q = "Lingampally Railway Station is 5 km from the project site."
    vc = _vclaim("Lingampally Railway Station", q, 5.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found"
    assert res.candidates[0].source_name == "OpenStreetMap (Nominatim)"
