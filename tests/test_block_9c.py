"""Offline tests for Block 9C (ADR-06: Stronger Measurements)."""

import json
import math
from types import SimpleNamespace
from typing import Any

import fitz
import httpx
import pytest
from pyproj import Geod

from app.config import Settings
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
from app.services.distance_calculator import (
    build_source_measurement,
    build_source_measurements,
    compute_kalianpur_datum_margin_km,
    compute_point_to_segment_distance_km,
    is_inside_india,
)
from app.services.geo_resolver import (
    _safe_spelling_equal,
    normalize_highway_ref,
    resolve_claims_features,
)
from app.services.pipeline import analyze_pdf
from app.services.quote_verifier import VerifiedClaimCandidate
from app.services.verdict_engine import evaluate_claim

_GEOD = Geod(ellps="WGS84")
_DURGAPUR_SITE = LatLng(lat=23.51916667, lng=87.26555556)


def _point_at(origin: LatLng, azimuth_deg: float, dist_km: float) -> LatLng:
    lon2, lat2, _ = _GEOD.fwd(origin.lng, origin.lat, azimuth_deg, dist_km * 1000.0)
    return LatLng(lat=lat2, lng=lon2)


def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_text((50, 72), text, fontsize=10)
        return doc.tobytes()
    finally:
        doc.close()


def _test_settings() -> Settings:
    return Settings(
        gemini_api_key="test-key-never-logged",
        primary_gemini_model="gemini-3.5-flash-lite",
        fallback_gemini_model="gemini-3.1-flash-lite",
        max_upload_mb=30,
        max_pdf_pages=500,
        max_gemini_pages=40,
        gemini_timeout_seconds=10,
    )


def _fake_gemini(payload: dict[str, Any]) -> Any:
    raw = json.dumps(payload)

    class _Interactions:
        def create(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                id="",
                status="completed",
                output_text=raw,
                usage=SimpleNamespace(
                    total_input_tokens=100,
                    total_output_tokens=50,
                    total_thought_tokens=None,
                    total_tokens=150,
                ),
            )

    return SimpleNamespace(interactions=_Interactions())


def _vclaim(
    *,
    feature_name: str,
    quote: str,
    claimed_km: float | None = 5.0,
    operator: DistanceOperator = DistanceOperator.EXACT,
    category: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
    basis: DistanceBasis = DistanceBasis.UNSPECIFIED,
) -> VerifiedClaimCandidate:
    cand = GeminiClaimCandidate(
        category=category,
        feature_name=feature_name,
        claimed_text_summary=f"{claimed_km} km" if claimed_km is not None else "n/a",
        operator=operator,
        claimed_distance_km=claimed_km,
        claimed_distance_max_km=None,
        distance_basis=basis,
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


def _india_unstated_site() -> ProjectLocation:
    return ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.NOT_STATED,
        point=_DURGAPUR_SITE,
        coordinate_precision_radius_km=0.001,
        quote_verified=True,
    )


def test_01_kalianpur_datum_shift_and_margin_durgapur_site() -> None:
    """Site 23.51916667, 87.26555556 has Kalianpur 1975 shift ~0.269 km -> margin 0.30 km."""
    assert is_inside_india(_DURGAPUR_SITE)
    margin = compute_kalianpur_datum_margin_km(_DURGAPUR_SITE)
    assert math.isclose(margin, 0.30, abs_tol=1e-6)

    # Outside India check
    assert not is_inside_india(LatLng(lat=51.5074, lng=-0.1278))


def test_02_durgapur_6_vs_6_01_consistent_with_unstated_datum_margin() -> None:
    """Durgapur Railway Station: 6 km vs 6.01 km -> Consistent with ±0.30 km datum margin."""
    pt = _point_at(_DURGAPUR_SITE, 130.0, 6.01)
    cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="point",
        geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        feature_matched_name="Durgapur Railway Station",
        point=pt,
        feature_kind="point",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    loc = _india_unstated_site()
    meas = build_source_measurement(loc, cand)
    assert meas.geodesic_km is not None and math.isclose(meas.geodesic_km, 6.01, abs_tol=0.01)
    assert meas.datum_margin_km == pytest.approx(0.30, abs=1e-6)
    assert meas.measured_to == "point"
    assert meas.indicative_km is None

    quote = "Durgapur Railway Station is 6 km from the project site."
    vc = _vclaim(feature_name="Durgapur Railway Station", quote=quote, claimed_km=6.0)
    res = ClaimResolutionResult(status="found", candidates=[cand], searched_radius_km=25.0)
    out = evaluate_claim("claim-1", vc, loc, res, [meas], quote)

    assert out.verdict == Verdict.CONSISTENT
    assert "The report does not name its map datum. We allowed 0.30 km for that." in out.explanation


def test_03_nh19_road_segment_distance_consistent_and_wrong_roads_rejected() -> None:
    """NH-19 about 3 km vs nearest segment point 3.12 km -> Consistent; NH-190 / NH-9 rejected."""
    assert normalize_highway_ref("NH-19") == "nh19"
    assert normalize_highway_ref("NH 19") == "nh19"
    assert normalize_highway_ref("NH19") == "nh19"
    assert normalize_highway_ref("NH-190") == "nh190"

    # Build a two-point road segment whose midpoint (closest point on segment) is 3.12 km north,
    # while both endpoints are ~5 km away (verifying point-to-SEGMENT, not just corners!).
    mid = _point_at(_DURGAPUR_SITE, 0.0, 3.12)
    end_w = _point_at(mid, 270.0, 4.0)
    end_e = _point_at(mid, 90.0, 4.0)
    seg_dist, _ = compute_point_to_segment_distance_km(_DURGAPUR_SITE, end_w, end_e)
    assert math.isclose(seg_dist, 3.12, abs_tol=0.02)

    # Also test full geo_resolver + distance_calculator + verdict_engine for NH-19 with multi-piece & semicolon ref
    far_piece_a = _point_at(_DURGAPUR_SITE, 90.0, 9.0)
    far_piece_b = _point_at(_DURGAPUR_SITE, 90.0, 11.0)
    wrong_road_a = _point_at(_DURGAPUR_SITE, 180.0, 1.0)
    wrong_road_b = _point_at(_DURGAPUR_SITE, 180.0, 2.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 1001,
                        "tags": {"highway": "trunk", "ref": "NH19;AH1", "name": "Grand Trunk Road"},
                        "geometry": [
                            {"lat": end_w.lat, "lon": end_w.lng},
                            {"lat": end_e.lat, "lon": end_e.lng},
                        ],
                    },
                    {
                        "type": "way",
                        "id": 1002,
                        "tags": {"highway": "trunk", "ref": "NH 19"},
                        "geometry": [
                            {"lat": far_piece_a.lat, "lon": far_piece_a.lng},
                            {"lat": far_piece_b.lat, "lon": far_piece_b.lng},
                        ],
                    },
                    {
                        "type": "way",
                        "id": 1003,
                        "tags": {"highway": "primary", "ref": "NH-190", "name": "NH-19 Link"},
                        "geometry": [
                            {"lat": wrong_road_a.lat, "lon": wrong_road_a.lng},
                            {"lat": wrong_road_b.lat, "lon": wrong_road_b.lng},
                        ],
                    },
                ]
            },
        )

    loc = _india_unstated_site()
    q_nh19 = "NH-19 is about 3 km from the project site."
    q_nh9 = "NH-9 is about 3 km from the project site."
    claims = [
        _vclaim(feature_name="NH-19", quote=q_nh19, claimed_km=3.0, operator=DistanceOperator.APPROXIMATE),
        _vclaim(feature_name="NH-9", quote=q_nh9, claimed_km=3.0, operator=DistanceOperator.APPROXIMATE),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resolutions = resolve_claims_features(claims, loc, http_client=client, sleep_fn=lambda _: None)

    assert resolutions[0].status == "found"
    assert len(resolutions[0].candidates) == 1  # Multiple pieces combined into one feature
    assert resolutions[1].status == "not_found"  # Wrong road never matched

    meas_nh19 = build_source_measurements(loc, resolutions[0].candidates)
    assert len(meas_nh19) == 1
    assert meas_nh19[0].measured_to == "nearest road point"
    assert meas_nh19[0].geodesic_km is not None and math.isclose(meas_nh19[0].geodesic_km, 3.12, abs_tol=0.03)

    verdict_nh19 = evaluate_claim("claim-1", claims[0], loc, resolutions[0], meas_nh19, q_nh19)
    assert verdict_nh19.verdict == Verdict.CONSISTENT


def test_04_airport_area_edge_consistent_and_safe_spelling_rules() -> None:
    """Airport about 9.5 km vs nearest edge 9.86 km, farthest 14.0 km -> Consistent + safe spelling."""
    # Safe spelling unit tests
    assert _safe_spelling_equal("Kaji Nazrul Islam Airport, Andal", "Kazi Nazrul Islam Airport", "aerodrome")
    assert not _safe_spelling_equal("Durgapur", "Durga", "place")
    assert not _safe_spelling_equal("Durgapur Airstrip", "Kazi Nazrul Islam Airport", "aerodrome")

    near_pt = _point_at(_DURGAPUR_SITE, 350.0, 9.86)
    far_pt = _point_at(_DURGAPUR_SITE, 350.0, 14.0)
    side_pt = _point_at(_DURGAPUR_SITE, 355.0, 11.5)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 2001,
                        "tags": {"aeroway": "aerodrome", "name": "Kazi Nazrul Islam Airport"},
                        "geometry": [
                            {"lat": near_pt.lat, "lon": near_pt.lng},
                            {"lat": side_pt.lat, "lon": side_pt.lng},
                            {"lat": far_pt.lat, "lon": far_pt.lng},
                            {"lat": near_pt.lat, "lon": near_pt.lng},
                        ],
                    }
                ]
            },
        )

    loc = _india_unstated_site()
    q_air = "Kaji Nazrul Islam Airport, Andal is about 9.5 km from the project site."
    q_strip = "Durgapur Airstrip is 5 km from the project site."
    claims = [
        _vclaim(
            feature_name="Kaji Nazrul Islam Airport, Andal",
            quote=q_air,
            claimed_km=9.5,
            operator=DistanceOperator.APPROXIMATE,
        ),
        _vclaim(
            feature_name="Durgapur Airstrip",
            quote=q_strip,
            claimed_km=5.0,
            operator=DistanceOperator.EXACT,
        ),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resolutions = resolve_claims_features(claims, loc, http_client=client, sleep_fn=lambda _: None)

    assert resolutions[0].status == "found"
    assert resolutions[1].status == "skipped"  # Airstrip never matches Andal airport

    meas = build_source_measurements(loc, resolutions[0].candidates)
    assert len(meas) == 1
    m = meas[0]
    assert m.measured_to == "nearest edge"
    assert m.geodesic_km is not None and math.isclose(m.geodesic_km, 9.86, abs_tol=0.05)
    assert m.farthest_edge_km is not None and math.isclose(m.farthest_edge_km, 14.0, abs_tol=0.05)
    assert m.map_spelling == "Kazi Nazrul Islam Airport"

    out = evaluate_claim("claim-1", claims[0], loc, resolutions[0], meas, q_air)
    assert out.verdict == Verdict.CONSISTENT


def test_05_barrage_7_vs_6_00_to_6_17_cannot_verify_too_close() -> None:
    """Barrage 7 km vs 6.00..6.17 km (with ±0.30 margin) -> Cannot Verify (straddles tolerance)."""
    p_near = _point_at(_DURGAPUR_SITE, 210.0, 6.00)
    p_far = _point_at(_DURGAPUR_SITE, 210.0, 6.17)
    cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="polygon",
        geometry_fidelity=GeometryFidelity.APPROXIMATE_POLYGON,
        feature_matched_name="Durgapur Barrage",
        point=p_near,
        geometry_coords=[[p_near, p_far]],
        feature_kind="area",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    loc = _india_unstated_site()
    meas = build_source_measurement(loc, cand)
    assert meas.measured_to == "nearest edge"
    assert meas.geodesic_km is not None and math.isclose(meas.geodesic_km, 6.00, abs_tol=0.02)
    assert meas.farthest_edge_km is not None and math.isclose(meas.farthest_edge_km, 6.17, abs_tol=0.02)

    q = "Durgapur Barrage is 7 km from the project site."
    vc = _vclaim(feature_name="Durgapur Barrage", quote=q, claimed_km=7.0, category=ClaimCategory.OTHER_GEOGRAPHIC)
    res = ClaimResolutionResult(status="found", candidates=[cand], searched_radius_km=25.0)
    out = evaluate_claim("claim-1", vc, loc, res, [meas], q)

    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.reason_code == "PRECISION_INTERVAL_STRADDLES_TOLERANCE"


def test_06_river_1_67_shown_with_no_verdict_river_bank_not_mapped() -> None:
    """River centre line 1.67 km -> Cannot Verify / RIVER_BANK_NOT_MAPPED with exact explanation."""
    r1 = _point_at(_DURGAPUR_SITE, 180.0, 1.67)
    r2 = _point_at(r1, 90.0, 2.0)
    cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="line",
        geometry_fidelity=GeometryFidelity.LINE_FEATURE,
        feature_matched_name="Damodar River",
        point=r1,
        geometry_coords=[[r1, r2]],
        feature_kind="river",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    loc = _india_unstated_site()
    meas = build_source_measurement(loc, cand)
    assert meas.measured_to == "river centre line"
    assert meas.geodesic_km is not None and math.isclose(meas.geodesic_km, 1.67, abs_tol=0.02)

    q = "Damodar River is 1 km from the project site."
    vc = _vclaim(feature_name="Damodar River", quote=q, claimed_km=1.0, category=ClaimCategory.WATER_BODY)
    res = ClaimResolutionResult(status="found", candidates=[cand], searched_radius_km=15.0)
    out = evaluate_claim("claim-1", vc, loc, res, [meas], q)

    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.reason_code == "RIVER_BANK_NOT_MAPPED"
    assert "Measured to the middle of the river. The bank is closer." in out.explanation
    assert len(out.measurements) == 1 and out.measurements[0].geodesic_km is not None


def test_07_waria_1_vs_2_91_osm_disagrees_cannot_verify_never_inconsistent() -> None:
    """Waria Railway Station 1 km vs 2.91 km -> Cannot Verify / OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE."""
    pt = _point_at(_DURGAPUR_SITE, 320.0, 2.91)
    cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="point",
        geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        feature_matched_name="Waria Railway Station",
        point=pt,
        feature_kind="point",
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    loc = _india_unstated_site()
    meas = build_source_measurement(loc, cand)
    q = "Waria Railway Station is 1 km from the project site."
    vc = _vclaim(feature_name="Waria Railway Station", quote=q, claimed_km=1.0)
    res = ClaimResolutionResult(status="found", candidates=[cand], searched_radius_km=25.0)
    out = evaluate_claim("claim-1", vc, loc, res, [meas], q)

    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"


def test_08_strict_two_item_respectively_grounding() -> None:
    """Supports Waria 1 & Durgapur 6; rejects Waria 6, Durgapur 1, and 3-item lists."""
    quote = (
        "Waria & Durgapur Railway station is at a distance of "
        "1 Km & 6 Km respectively from the project site."
    )
    loc = _india_unstated_site()
    res_nf = ClaimResolutionResult(
        status="not_found",
        candidates=[],
        searched_radius_km=25.0,
        message="No matching feature found.",
    )

    # Waria 1 -> passes grounding (proceeds past GROUNDING_GATE to RULE_07 FEATURE_NOT_FOUND)
    vc_w1 = _vclaim(feature_name="Waria Railway Station", quote=quote, claimed_km=1.0)
    out_w1 = evaluate_claim("c1", vc_w1, loc, res_nf, [], quote)
    assert out_w1.reason_code == "FEATURE_NOT_FOUND"

    # Durgapur 6 -> passes grounding
    vc_d6 = _vclaim(feature_name="Durgapur Railway Station", quote=quote, claimed_km=6.0)
    out_d6 = evaluate_claim("c2", vc_d6, loc, res_nf, [], quote)
    assert out_d6.reason_code == "FEATURE_NOT_FOUND"

    # Waria 6 -> rejected by grounding gate
    vc_w6 = _vclaim(feature_name="Waria Railway Station", quote=quote, claimed_km=6.0)
    out_w6 = evaluate_claim("c3", vc_w6, loc, res_nf, [], quote)
    assert out_w6.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    # Durgapur 1 -> rejected by grounding gate
    vc_d1 = _vclaim(feature_name="Durgapur Railway Station", quote=quote, claimed_km=1.0)
    out_d1 = evaluate_claim("c4", vc_d1, loc, res_nf, [], quote)
    assert out_d1.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    # 3-item respectively -> rejected
    q3 = "Alpha, Beta and Gamma Railway Station are at 1 km, 2 km and 3 km respectively from the project site."
    vc_3 = _vclaim(feature_name="Alpha Railway Station", quote=q3, claimed_km=1.0)
    out_3 = evaluate_claim("c5", vc_3, loc, res_nf, [], q3)
    assert out_3.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_09_intake_safety_net_and_duplicate_dedup_in_pipeline() -> None:
    """Intake quote with feature_name='Damodar River' becomes 'Intake on Damodar River' and is not measured to river; duplicates removed."""
    coord_q = "Project site: 23.519167 N, 87.265556 E (Datum: WGS84)."
    intake_q = "The intake on Damodar River is located around 7 km from the project site."
    dup_q = "Durgapur Railway Station is 6 km from the project site."
    pdf_bytes = _make_pdf([f"{coord_q}\n{intake_q}\n{dup_q}"])

    payload = {
        "project_name": "Intake Test",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "23.519167 N, 87.265556 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": coord_q,
            }
        ],
        "claims": [
            {
                "category": "water_body",
                "feature_name": "Damodar River",
                "claimed_text_summary": "around 7 km",
                "operator": "approximate",
                "claimed_distance_km": 7.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": intake_q,
            },
            {
                "category": "transport_infra",
                "feature_name": "Durgapur Railway Station",
                "claimed_text_summary": "6 km",
                "operator": "exact",
                "claimed_distance_km": 6.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": dup_q,
            },
            # Exact duplicate (same place, distance, page) -> must be removed
            {
                "category": "transport_infra",
                "feature_name": "Durgapur Railway Station",
                "claimed_text_summary": "6 km",
                "operator": "exact",
                "claimed_distance_km": 6.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": dup_q,
            },
        ],
    }

    st_pt = _point_at(_DURGAPUR_SITE, 130.0, 6.01)
    riv_a = _point_at(_DURGAPUR_SITE, 180.0, 1.67)
    riv_b = _point_at(riv_a, 90.0, 2.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 10,
                        "lat": st_pt.lat,
                        "lon": st_pt.lng,
                        "tags": {"railway": "station", "name": "Durgapur Railway Station"},
                    },
                    {
                        "type": "way",
                        "id": 20,
                        "tags": {"waterway": "river", "name": "Damodar River"},
                        "geometry": [
                            {"lat": riv_a.lat, "lon": riv_a.lng},
                            {"lat": riv_b.lat, "lon": riv_b.lng},
                        ],
                    },
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "intake.pdf",
            "req-intake",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert len(resp.claims) == 2  # Duplicate dropped!
    intake_claim = resp.claims[0]
    assert intake_claim.feature_name == "Intake on Damodar River"
    assert intake_claim.verdict == Verdict.CANNOT_VERIFY
    assert intake_claim.measurements == []
    assert resp.claims[1].verdict == Verdict.CONSISTENT


def test_10_none_within_reports_osm_none_nearest_or_failure() -> None:
    """NONE_WITHIN keeps Cannot Verify and reports none / nearest found / lookup failed."""
    loc = _india_unstated_site()
    q = "No National Park is located within 10 km of the project site."
    vc = _vclaim(
        feature_name="National Park",
        quote=q,
        claimed_km=10.0,
        operator=DistanceOperator.NONE_WITHIN,
        category=ClaimCategory.WILDLIFE_SANCTUARY,
    )

    # 1. None found in OSM
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"elements": []}))
    ) as client:
        res_none = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]
    out_none = evaluate_claim("c1", vc, loc, res_none, [], q)
    assert out_none.verdict == Verdict.CANNOT_VERIFY
    assert out_none.reason_code == "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES"
    assert "OpenStreetMap shows none within 10 km. That is not proof." in out_none.explanation

    # 2. Protected area found in OSM
    park_pt = _point_at(_DURGAPUR_SITE, 45.0, 8.2)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "way",
                            "id": 3001,
                            "center": {"lat": park_pt.lat, "lon": park_pt.lng},
                            "tags": {"boundary": "national_park", "name": "Ramnabagan Wildlife Sanctuary"},
                        }
                    ]
                },
            )
        )
    ) as client:
        res_found = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]
    meas_found = build_source_measurements(loc, res_found.candidates)
    out_found = evaluate_claim("c2", vc, loc, res_found, meas_found, q)
    assert out_found.verdict == Verdict.CANNOT_VERIFY
    assert "Ramnabagan Wildlife Sanctuary" in out_found.explanation

    # 3. Overpass failed -> NEVER report as "none"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="Overloaded"))
    ) as client:
        res_fail = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]
    out_fail = evaluate_claim("c3", vc, loc, res_fail, [], q)
    assert out_fail.verdict == Verdict.CANNOT_VERIFY
    assert "failed" in out_fail.explanation.lower()
    assert "shows none within" not in out_fail.explanation.lower()


def test_11_failed_geometry_query_does_not_break_other_claims() -> None:
    """If Batch 3 (highways) fails with 503, Batch 1 (railway station) still succeeds."""
    st_pt = _point_at(_DURGAPUR_SITE, 130.0, 6.01)

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("utf-8", errors="ignore")
        if "motorway" in body:
            return httpx.Response(503, text="Geometry query busy")
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 99,
                        "lat": st_pt.lat,
                        "lon": st_pt.lng,
                        "tags": {"railway": "station", "name": "Durgapur Railway Station"},
                    }
                ]
            },
        )

    loc = _india_unstated_site()
    q_st = "Durgapur Railway Station is 6 km from the project site."
    q_hw = "NH-19 is about 3 km from the project site."
    claims = [
        _vclaim(feature_name="Durgapur Railway Station", quote=q_st, claimed_km=6.0),
        _vclaim(feature_name="NH-19", quote=q_hw, claimed_km=3.0, operator=DistanceOperator.APPROXIMATE),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resolutions = resolve_claims_features(claims, loc, http_client=client, sleep_fn=lambda _: None)

    assert resolutions[0].status == "found"
    assert resolutions[1].status == "osm_unavailable"

    meas0 = build_source_measurements(loc, resolutions[0].candidates)
    out0 = evaluate_claim("claim-1", claims[0], loc, resolutions[0], meas0, q_st)
    out1 = evaluate_claim("claim-2", claims[1], loc, resolutions[1], [], q_hw)
    assert out0.verdict == Verdict.CONSISTENT
    assert out1.verdict == Verdict.CANNOT_VERIFY and out1.reason_code == "OSM_UNAVAILABLE"


def test_12_site_outside_india_keeps_datum_not_stated() -> None:
    """Outside India, NOT_STATED keeps RULE_04 / DATUM_NOT_STATED."""
    london = LatLng(lat=51.5074, lng=-0.1278)
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.NOT_STATED,
        point=london,
        coordinate_precision_radius_km=0.001,
        quote_verified=True,
    )
    st_pt = _point_at(london, 90.0, 5.0)
    cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        source_completeness="incomplete_or_crowdsourced",
        geometry_type="point",
        geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        feature_matched_name="Stratford Railway Station",
        point=st_pt,
        retrieved_at_utc="2026-12-29T00:00:00Z",
    )
    meas = build_source_measurement(loc, cand)
    assert meas.geodesic_km is None
    assert meas.datum_margin_km is None
    assert meas.indicative_km is not None

    q = "Stratford Railway Station is 5 km from the project site."
    vc = _vclaim(feature_name="Stratford Railway Station", quote=q, claimed_km=5.0)
    res = ClaimResolutionResult(status="found", candidates=[cand], searched_radius_km=25.0)
    out = evaluate_claim("claim-1", vc, loc, res, [meas], q)
    assert out.verdict == Verdict.CANNOT_VERIFY
    assert out.reason_code == "DATUM_NOT_STATED"
    assert out.rule_applied == "RULE_04"
