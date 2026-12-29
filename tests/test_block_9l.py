"""Offline tests for Block 9L (ADR-12: Clear Results Instead of 'Not Certain')."""

import math

import httpx
from pyproj import Geod

from app.models.contracts import ClaimResolutionResult, QuoteVerificationResult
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
    Verdict,
)
from app.services.distance_calculator import build_source_measurements
from app.services.geo_resolver import resolve_claims_features
from app.services.quote_verifier import VerifiedClaimCandidate
from app.services.verdict_engine import evaluate_claim

_GEOD = Geod(ellps="WGS84")
_SITE = LatLng(lat=17.3920, lng=78.3320)


def _point_at(origin: LatLng, azimuth_deg: float, dist_km: float) -> LatLng:
    lon2, lat2, _ = _GEOD.fwd(origin.lng, origin.lat, azimuth_deg, dist_km * 1000.0)
    return LatLng(lat=lat2, lng=lon2)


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
    cat: ClaimCategory = ClaimCategory.SETTLEMENT,
    op: DistanceOperator = DistanceOperator.EXACT,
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


def test_9l_01_respectively_quote_starting_at_second_name() -> None:
    """'respectively' quote starting at the second name pairs using page context; swapped distance is refused."""
    loc = _exact_loc()
    res_nf = ClaimResolutionResult(
        status="not_found", candidates=[], searched_radius_km=25.0, message="Not found."
    )
    full_page = (
        "Waria & Durgapur Railway station is at a distance of "
        "1 Km & 6 Km respectively from the project site."
    )
    # Quote starts at the second name ("Durgapur Railway station...")
    second_quote = "Durgapur Railway station is at a distance of 1 Km & 6 Km respectively from the project site."

    right = evaluate_claim(
        "c-right",
        _vclaim("Durgapur Railway Station", second_quote, 6.0, cat=ClaimCategory.TRANSPORT_INFRA),
        loc,
        res_nf,
        [],
        full_page,
    )
    assert right.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    swapped = evaluate_claim(
        "c-swap",
        _vclaim("Durgapur Railway Station", second_quote, 1.0, cat=ClaimCategory.TRANSPORT_INFRA),
        loc,
        res_nf,
        [],
        full_page,
    )
    assert swapped.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9l_02_airport_table_label_passes_grounding() -> None:
    """'Distance from Nearest Air Port X : 21.7 Kms' is accepted as a table label."""
    loc = _exact_loc()
    res_nf = ClaimResolutionResult(
        status="not_found", candidates=[], searched_radius_km=25.0, message="Not found."
    )
    quote = "Distance from Nearest Air Port Rajiv Gandhi International Airport : 21.7 Kms"
    out = evaluate_claim(
        "c-air",
        _vclaim(
            "Rajiv Gandhi International Airport",
            quote,
            21.7,
            cat=ClaimCategory.TRANSPORT_INFRA,
        ),
        loc,
        res_nf,
        [],
        quote,
    )
    assert out.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9l_03_village_gets_indicative_km_only_and_cannot_verify() -> None:
    """A village gets indicative_km to its centre, geodesic_km stays None, and verdict is Cannot Verify."""
    loc = _exact_loc()
    v_pt = _point_at(_SITE, 90.0, 2.5)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 9101,
                        "lat": v_pt.lat,
                        "lon": v_pt.lng,
                        "tags": {"place": "village", "name": "Janwada"},
                    }
                ]
            },
        )

    quote = "Janwada village is 2.5 km from the project site."
    vc = _vclaim("Janwada village", quote, 2.5)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found" and len(res.candidates) == 1
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 1
    assert meas[0].geometry_fidelity == GeometryFidelity.CENTROID_ONLY
    assert meas[0].geodesic_km is None
    assert meas[0].indicative_km is not None and math.isclose(meas[0].indicative_km, 2.5, abs_tol=0.05)

    verdict = evaluate_claim("c-v1", vc, loc, res, meas, quote)
    assert verdict.verdict == Verdict.CANNOT_VERIFY


def test_9l_04_far_same_name_village_ignored_when_one_within_15km() -> None:
    """If one village of the name is within 15 km and another is 31 km away, the far one is ignored."""
    loc = _exact_loc()
    near_pt = _point_at(_SITE, 45.0, 3.0)
    far_pt = _point_at(_SITE, 225.0, 31.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 9201,
                        "lat": near_pt.lat,
                        "lon": near_pt.lng,
                        "tags": {"place": "village", "name": "Rampur"},
                    },
                    {
                        "type": "node",
                        "id": 9202,
                        "lat": far_pt.lat,
                        "lon": far_pt.lng,
                        "tags": {"place": "village", "name": "Rampur"},
                    },
                ]
            },
        )

    quote = "Rampur village is 3 km from the project site."
    vc = _vclaim("Rampur village", quote, 3.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found" and len(res.candidates) == 1
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 1
    assert meas[0].indicative_km is not None and math.isclose(meas[0].indicative_km, 3.0, abs_tol=0.05)
    assert meas[0].geodesic_km is None


def test_9l_05_two_nearby_same_name_villages_give_no_distance() -> None:
    """When two same-name villages are both within 15 km, no distance is shown."""
    loc = _exact_loc()
    p1 = _point_at(_SITE, 60.0, 2.0)
    p2 = _point_at(_SITE, 240.0, 6.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 9301,
                        "lat": p1.lat,
                        "lon": p1.lng,
                        "tags": {"place": "village", "name": "Kothapet"},
                    },
                    {
                        "type": "node",
                        "id": 9302,
                        "lat": p2.lat,
                        "lon": p2.lng,
                        "tags": {"place": "village", "name": "Kothapet"},
                    },
                ]
            },
        )

    quote = "Kothapet village is 2 km from the project site."
    vc = _vclaim("Kothapet village", quote, 2.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found" and len(res.candidates) == 2
    meas = build_source_measurements(loc, res.candidates)
    assert all(m.geodesic_km is None and m.indicative_km is None for m in meas)


def test_9l_06_suburb_matches_village_claim() -> None:
    """A settlement tagged place=suburb matches a village claim and gets indicative_km."""
    loc = _exact_loc()
    sub_pt = _point_at(_SITE, 120.0, 1.8)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 9401,
                        "lat": sub_pt.lat,
                        "lon": sub_pt.lng,
                        "tags": {"place": "suburb", "name": "Narsingi"},
                    }
                ]
            },
        )

    quote = "Narsingi village is 1.8 km from the project site."
    vc = _vclaim("Narsingi village", quote, 1.8)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found" and len(res.candidates) == 1
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 1
    assert meas[0].geodesic_km is None
    assert meas[0].indicative_km is not None and math.isclose(meas[0].indicative_km, 1.8, abs_tol=0.05)
