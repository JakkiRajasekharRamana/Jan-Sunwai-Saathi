"""Offline tests for Block 9D: Three Engine Corrections + Screen/Recording Checks."""

from urllib.parse import parse_qs

import httpx
from pyproj import Geod

from app.models.contracts import (
    ClaimResolutionResult,
    QuoteVerificationResult,
    ResolvedFeatureCandidate,
)
from app.models.gemini_schemas import GeminiClaimCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceBasis,
    DistanceOperator,
    GeometryFidelity,
    LatLng,
    MeasurementReference,
    ProjectLocation,
    SourceTier,
    Verdict,
)
from app.services.distance_calculator import build_source_measurement, build_source_measurements
from app.services.geo_resolver import resolve_claims_features
from app.services.quote_verifier import VerifiedClaimCandidate
from app.services.verdict_engine import evaluate_claim

_GEOD = Geod(ellps="WGS84")
_SITE = LatLng(lat=23.51916667, lng=87.26555556)


def _point_at(origin: LatLng, azimuth_deg: float, dist_km: float) -> LatLng:
    lon2, lat2, _ = _GEOD.fwd(origin.lng, origin.lat, azimuth_deg, dist_km * 1000.0)
    return LatLng(lat=lat2, lng=lon2)


def _vclaim(
    *,
    feature_name: str,
    quote: str,
    claimed_km: float,
    operator: DistanceOperator = DistanceOperator.EXACT,
    category: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
) -> VerifiedClaimCandidate:
    cand = GeminiClaimCandidate(
        category=category,
        feature_name=feature_name,
        claimed_text_summary=f"{claimed_km} km",
        operator=operator,
        claimed_distance_km=claimed_km,
        claimed_distance_max_km=None,
        distance_basis=DistanceBasis.UNSPECIFIED,
        stated_measurement_reference=MeasurementReference.UNSPECIFIED,
        gemini_reported_page=1,
        exact_quote=quote,
    )
    ver = QuoteVerificationResult(
        quote_verified=True,
        quote_match_method="exact",
        gemini_reported_page=1,
        matched_pdf_page=1,
        page_mismatch=False,
        page_mismatch_warning=None,
        context_snippet=quote,
    )
    return VerifiedClaimCandidate(candidate=cand, verification=ver)


def _wgs84_site() -> ProjectLocation:
    return ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_SITE,
        precision_radius_km=0.001,
        quote_verified=True,
    )


def test_9d_01_none_within_uses_exact_claimed_radius_and_excludes_52km_area_and_forests() -> None:
    """NONE_WITHIN 10 km queries around:10000 for protected_area/national_park/nature_reserve only; 52 km hill never named."""
    seen_queries: list[str] = []
    hill_52km = _point_at(_SITE, 270.0, 52.0)

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("utf-8", errors="ignore")
        q = parse_qs(body).get("data", [""])[0]
        seen_queries.append(q)
        # Simulate Overpass around:10000 returning nothing for a 52 km hill,
        # and also test that a landuse=forest inside 10 km is ignored.
        if "around:10000," in q:
            return httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "way",
                            "id": 77,
                            "center": {"lat": _SITE.lat, "lon": _SITE.lng},
                            "tags": {"landuse": "forest", "name": "Local Forest"},
                        }
                    ]
                },
            )
        # Any 50 km Batch 2 query would have returned the 52 km hill
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 88,
                        "center": {"lat": hill_52km.lat, "lon": hill_52km.lng},
                        "tags": {"boundary": "protected_area", "name": "Susunia Hill 52km"},
                    }
                ]
            },
        )

    loc = _wgs84_site()
    q_nw = "No National Park is located within 10 km of the project site."
    vc = _vclaim(
        feature_name="National Park",
        quote=q_nw,
        claimed_km=10.0,
        operator=DistanceOperator.NONE_WITHIN,
        category=ClaimCategory.WILDLIFE_SANCTUARY,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert len(seen_queries) == 1
    assert "around:10000," in seen_queries[0]
    assert "landuse" not in seen_queries[0]
    assert "natural" not in seen_queries[0]
    assert res.status == "not_found"

    out = evaluate_claim("c1", vc, loc, res, [], q_nw)
    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.explanation == "OpenStreetMap shows none within 10 km. That is not proof."
    assert "Susunia Hill 52km" not in out.explanation
    assert "Local Forest" not in out.explanation


def test_9d_02_none_within_hit_uses_exact_ask_company_wording() -> None:
    """When a protected_area/national_park/nature_reserve IS within X km, use exact wording."""
    near_park = _point_at(_SITE, 45.0, 6.5)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 91,
                        "center": {"lat": near_park.lat, "lon": near_park.lng},
                        "tags": {"leisure": "nature_reserve", "name": "Ramnabagan Sanctuary"},
                    }
                ]
            },
        )

    loc = _wgs84_site()
    q_nw = "No Wildlife Sanctuary is located within 10 km of the project site."
    vc = _vclaim(
        feature_name="Wildlife Sanctuary",
        quote=q_nw,
        claimed_km=10.0,
        operator=DistanceOperator.NONE_WITHIN,
        category=ClaimCategory.WILDLIFE_SANCTUARY,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    meas = build_source_measurements(loc, res.candidates)
    out = evaluate_claim("c1", vc, loc, res, meas, q_nw)
    assert out.verdict == Verdict.CANNOT_VERIFY
    assert "The report says there are none within 10 km." in out.explanation
    assert "Ramnabagan Sanctuary, a nature reserve" in out.explanation
    assert "The legal category may differ. Ask the company to explain." in out.explanation


def test_9d_03_claimed_distance_beyond_searched_radius_explains_search_limit() -> None:
    """Claimed distance > searched radius states the search limit without implying the place is missing."""
    loc = _wgs84_site()
    q_air = "Netaji Subhas Chandra Bose Airport is 157 km from the project site."
    vc = _vclaim(feature_name="Netaji Subhas Chandra Bose Airport", quote=q_air, claimed_km=157.0)
    res = ClaimResolutionResult(
        status="not_found",
        candidates=[],
        searched_radius_km=50.0,
        message="No matching feature found within 50.0 km.",
    )
    out = evaluate_claim("c1", vc, loc, res, [], q_air)
    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.reason_code == "FEATURE_NOT_FOUND"
    assert out.explanation == "The report puts this 157 km away. We only searched 50 km around the site."


def test_9d_04_consistent_wording_names_measured_to_for_point_road_and_outline() -> None:
    """Consistent wording reflects measured_to ('point', 'nearest road point', 'nearest edge')."""
    loc = _wgs84_site()

    # 1. Road -> nearest road point
    p1 = _point_at(_SITE, 0.0, 3.1)
    p2 = _point_at(p1, 90.0, 2.0)
    road_cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="line",
        geometry_fidelity=GeometryFidelity.LINE_FEATURE,
        feature_matched_name="NH-19",
        point=p1,
        geometry_coords=[[p1, p2]],
        feature_kind="road",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    road_meas = build_source_measurement(loc, road_cand)
    q_road = "NH-19 is about 3 km from the project site."
    vc_road = _vclaim(feature_name="NH-19", quote=q_road, claimed_km=3.0, operator=DistanceOperator.APPROXIMATE)
    out_road = evaluate_claim(
        "c-road",
        vc_road,
        loc,
        ClaimResolutionResult(status="found", candidates=[road_cand], searched_radius_km=15.0),
        [road_meas],
        q_road,
    )
    assert out_road.verdict == Verdict.CONSISTENT
    assert (
        out_road.explanation
        == "Agrees with OpenStreetMap, measured to the nearest road point. This is community map data, not an official survey."
    )

    # 2. Airport outline -> nearest edge
    a1 = _point_at(_SITE, 350.0, 9.86)
    a2 = _point_at(_SITE, 350.0, 14.0)
    area_cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="polygon",
        geometry_fidelity=GeometryFidelity.APPROXIMATE_POLYGON,
        feature_matched_name="Kazi Nazrul Islam Airport",
        point=a1,
        geometry_coords=[[a1, a2]],
        feature_kind="area",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    area_meas = build_source_measurement(loc, area_cand)
    q_air = "Kazi Nazrul Islam Airport is about 9.5 km from the project site."
    vc_air = _vclaim(
        feature_name="Kazi Nazrul Islam Airport",
        quote=q_air,
        claimed_km=9.5,
        operator=DistanceOperator.APPROXIMATE,
    )
    out_air = evaluate_claim(
        "c-air",
        vc_air,
        loc,
        ClaimResolutionResult(status="found", candidates=[area_cand], searched_radius_km=25.0),
        [area_meas],
        q_air,
    )
    assert out_air.verdict == Verdict.CONSISTENT
    assert (
        out_air.explanation
        == "Agrees with OpenStreetMap, measured to the nearest edge. This is community map data, not an official survey."
    )
