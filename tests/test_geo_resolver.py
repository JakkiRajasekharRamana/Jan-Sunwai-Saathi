"""Offline unit tests for Block 6 OpenStreetMap Geo-Resolver (httpx.MockTransport only)."""

import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app.models.contracts import (
    ClaimResolutionResult,
    QuoteVerificationResult,
    ResolvedFeatureCandidate,
)
from app.models.gemini_schemas import GeminiClaimCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceOperator,
    GeometryFidelity,
    LatLng,
    ProjectLocation,
    SourceTier,
)
from app.services.distance_calculator import build_source_measurements
from app.services.geo_resolver import (
    MIRROR_OVERPASS_URL,
    NOMINATIM_SEARCH_URL,
    PRIMARY_OVERPASS_URL,
    USER_AGENT,
    resolve_claims_features,
)
from app.services.quote_verifier import VerifiedClaimCandidate


def _project_loc(
    *,
    status: str = "exact_point",
    datum: DatumStatus = DatumStatus.WGS84_EXPLICIT,
    lat: float = 17.3850,
    lng: float = 78.4867,
) -> ProjectLocation:
    return ProjectLocation(
        status=status,  # type: ignore[arg-type]
        datum_status=datum,
        precision_radius_km=0.021,
        point=LatLng(lat=lat, lng=lng) if status == "exact_point" else None,
        quote_verified=True,
    )


def _claim(
    feature_name: str,
    *,
    category: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
    claimed_km: float | None = 5.0,
    claimed_max_km: float | None = None,
    quote_verified: bool = True,
) -> VerifiedClaimCandidate:
    return VerifiedClaimCandidate(
        candidate=GeminiClaimCandidate(
            category=category,
            feature_name=feature_name,
            claimed_text_summary=f"{feature_name} is {claimed_km} km away",
            operator=DistanceOperator.EXACT,
            claimed_distance_km=claimed_km,
            claimed_distance_max_km=claimed_max_km,
            gemini_reported_page=1,
            exact_quote=f"{feature_name} is located nearby.",
        ),
        verification=QuoteVerificationResult(
            gemini_reported_page=1,
            matched_pdf_page=1 if quote_verified else None,
            quote_verified=quote_verified,
            quote_match_method="exact" if quote_verified else "failed",
            page_mismatch=False,
        ),
    )


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_two_stations_same_name_both_returned_and_far_feature_not_shrunk() -> None:
    seen_queries: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("User-Agent") == USER_AGENT
        body = req.content.decode("utf-8")
        seen_queries.append(body)
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 101,
                        "lat": 17.41,
                        "lon": 78.50,
                        "tags": {"railway": "station", "name": "Rampur"},
                    },
                    {
                        "type": "node",
                        "id": 102,
                        "lat": 17.57,
                        "lon": 78.60,
                        "tags": {"railway": "station", "name": "Rampur Junction"},
                    },
                ]
            },
        )

    res = resolve_claims_features(
        [_claim("Rampur Railway Station", claimed_km=2.0)],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert len(res) == 1
    assert res[0].status == "found"
    assert len(res[0].candidates) == 2
    assert all(c.source_tier == SourceTier.OPEN_COMMUNITY for c in res[0].candidates)
    assert all(c.source_completeness == "incomplete_or_crowdsourced" for c in res[0].candidates)
    # Radius must be at least 25000 m (never shrunk to fit claimed 2.0 km)
    assert "around%3A25000" in seen_queries[0] or "around:25000" in seen_queries[0]


def test_strict_name_matching_no_substring_and_distinguishing_words_kept() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json={
                "elements": [
                    {"type": "node", "id": 1, "lat": 17.4, "lon": 78.5, "tags": {"railway": "station", "name": "Rampur Road"}},
                    {"type": "node", "id": 2, "lat": 17.4, "lon": 78.5, "tags": {"railway": "station", "name": "New Rampur"}},
                    {"type": "node", "id": 3, "lat": 17.4, "lon": 78.5, "tags": {"amenity": "school", "name": "Rampur High School"}},
                ]
            },
        )

    res = resolve_claims_features(
        [
            _claim("Rampur Railway Station"),
            _claim("Rampur Primary School", category=ClaimCategory.SCHOOL_INSTITUTION),
        ],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert res[0].status == "not_found"
    assert "does not prove real-world absence" in (res[0].message or "")
    assert res[1].status == "not_found"


def test_type_matching_ghatkesar_balaji_begumpet_charminar_uc_and_arts_college() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json={
                "elements": [
                    {"type": "node", "id": 10, "lat": 17.45, "lon": 78.68, "tags": {"railway": "station", "name": "Ghatkesar"}},
                    {"type": "node", "id": 11, "lat": 17.45, "lon": 78.68, "tags": {"place": "village", "name": "Ghatkesar"}},
                    {"type": "node", "id": 20, "lat": 17.40, "lon": 78.50, "tags": {"amenity": "school", "name": "Balaji School"}},
                    {"type": "node", "id": 21, "lat": 17.40, "lon": 78.50, "tags": {"amenity": "hospital", "name": "Balaji Hospital"}},
                    {"type": "node", "id": 30, "lat": 17.44, "lon": 78.46, "tags": {"railway": "station", "name": "Begumpet"}},
                    {"type": "node", "id": 31, "lat": 17.44, "lon": 78.46, "tags": {"railway": "station", "station": "subway", "name": "Begumpet"}},
                    {"type": "node", "id": 40, "lat": 17.36, "lon": 78.47, "tags": {"railway": "station", "station": "subway", "name": "Charminar (u/c)"}},
                    {"type": "node", "id": 50, "lat": 17.41, "lon": 78.52, "tags": {"railway": "station", "name": "Arts College"}},
                ]
            },
        )

    claims = [
        _claim("Ghatkesar Railway Station"),
        _claim("Balaji School", category=ClaimCategory.SCHOOL_INSTITUTION),
        _claim("Begumpet Railway Station"),
        _claim("Begumpet Metro Station"),
        _claim("Charminar Metro Station"),
        _claim("Arts College Railway Station"),
    ]
    res = resolve_claims_features(
        claims, _project_loc(), http_client=_mock_client(handler), sleep_fn=lambda _: None
    )

    # 1. Ghatkesar -> only station node (id 10)
    assert res[0].status == "found" and len(res[0].candidates) == 1
    assert res[0].candidates[0].source_url == "https://www.openstreetmap.org/node/10"

    # 2. Balaji School -> only school node (id 20)
    assert res[1].status == "found" and len(res[1].candidates) == 1
    assert res[1].candidates[0].source_url == "https://www.openstreetmap.org/node/20"

    # 3. Begumpet Railway -> only railway node (id 30); Begumpet Metro -> only subway node (id 31)
    assert res[2].status == "found" and len(res[2].candidates) == 1
    assert res[2].candidates[0].source_url == "https://www.openstreetmap.org/node/30"
    assert res[3].status == "found" and len(res[3].candidates) == 1
    assert res[3].candidates[0].source_url == "https://www.openstreetmap.org/node/31"

    # 4. Charminar Metro vs "Charminar (u/c)" -> not_found
    assert res[4].status == "not_found"

    # 5. Arts College Railway Station vs station named "Arts College" -> found
    assert res[5].status == "found" and len(res[5].candidates) == 1
    assert res[5].candidates[0].source_url == "https://www.openstreetmap.org/node/50"


def test_unsupported_generic_and_precondition_failures_make_zero_http_requests() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"elements": []})

    client = _mock_client(handler)

    # Unsupported / generic names -> skipped, zero requests (NH-65 is now supported under ADR-06)
    res_unsupported = resolve_claims_features(
        [
            _claim("Golconda Fort", category=ClaimCategory.OTHER_GEOGRAPHIC),
            _claim("Rampur Police Station", category=ClaimCategory.OTHER_GEOGRAPHIC),
            _claim("Rampur Bus Stand", category=ClaimCategory.TRANSPORT_INFRA),
            _claim("school", category=ClaimCategory.SCHOOL_INSTITUTION),
        ],
        _project_loc(),
        http_client=client,
    )
    assert calls == 0
    assert all(r.status == "skipped" and r.message for r in res_unsupported)

    # Datum NON_WGS84_STATED -> zero requests
    res_non_wgs84 = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(datum=DatumStatus.NON_WGS84_STATED),
        http_client=client,
    )
    assert calls == 0
    assert res_non_wgs84[0].status == "skipped"

    # Project uncertain -> zero requests
    res_uncertain = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(status="uncertain"),
        http_client=client,
    )
    assert calls == 0
    assert res_uncertain[0].status == "skipped"

    # Project polygon/range deferred -> zero requests
    res_polygon = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(status="polygon_or_range_deferred"),
        http_client=client,
    )
    assert calls == 0
    assert res_polygon[0].status == "skipped"


def test_not_stated_datum_runs_osm_lookup_for_indicative_distance() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 7701,
                        "lat": 17.4300,
                        "lon": 78.4867,
                        "tags": {"railway": "station", "name": "Secunderabad Railway Station"},
                    }
                ]
            },
        )

    client = _mock_client(handler)
    res = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(datum=DatumStatus.NOT_STATED),
        http_client=client,
    )
    assert calls == 1
    assert res[0].status == "found"
    assert len(res[0].candidates) == 1
    assert res[0].candidates[0].feature_matched_name == "Secunderabad Railway Station"


def test_sanctuary_relation_river_line_building_no_and_building_yes() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "relation",
                        "id": 900,
                        "center": {"lat": 17.50, "lon": 78.60},
                        "tags": {"boundary": "protected_area", "name": "KBR Wildlife Sanctuary"},
                    },
                    {
                        "type": "way",
                        "id": 901,
                        "center": {"lat": 17.37, "lon": 78.48},
                        "tags": {"waterway": "river", "name": "Musi River"},
                    },
                    {
                        "type": "way",
                        "id": 902,
                        "center": {"lat": 17.41, "lon": 78.51},
                        "tags": {"amenity": "school", "building": "no", "name": "Open Campus School"},
                    },
                    {
                        "type": "way",
                        "id": 903,
                        "center": {"lat": 17.42, "lon": 78.52},
                        "tags": {"amenity": "school", "building": "yes", "name": "Mapped Building School"},
                    },
                ]
            },
        )

    proj = _project_loc()
    res = resolve_claims_features(
        [
            _claim("KBR Wildlife Sanctuary", category=ClaimCategory.WILDLIFE_SANCTUARY),
            _claim("Musi River", category=ClaimCategory.WATER_BODY),
            _claim("Open Campus School", category=ClaimCategory.SCHOOL_INSTITUTION),
            _claim("Mapped Building School", category=ClaimCategory.SCHOOL_INSTITUTION),
        ],
        proj,
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )

    # Extra test 8: Sanctuary relation -> APPROXIMATE_POLYGON, no distance
    assert res[0].status == "found"
    assert res[0].candidates[0].geometry_fidelity == GeometryFidelity.APPROXIMATE_POLYGON
    assert build_source_measurements(proj, res[0].candidates)[0].geodesic_km is None

    # Extra test 9: River way -> LINE_FEATURE, point is None, no distance
    assert res[1].status == "found"
    assert res[1].candidates[0].geometry_fidelity == GeometryFidelity.LINE_FEATURE
    assert res[1].candidates[0].point is None
    assert build_source_measurements(proj, res[1].candidates)[0].geodesic_km is None

    # Extra test 10: building=no -> NOT EXACT_POINT_FACILITY
    assert res[2].status == "found"
    assert res[2].candidates[0].geometry_fidelity != GeometryFidelity.EXACT_POINT_FACILITY

    # building=yes way -> geometry_type="polygon", EXACT_POINT_FACILITY, "building centre used"
    assert res[3].status == "found"
    assert res[3].candidates[0].geometry_type == "polygon"
    assert res[3].candidates[0].geometry_fidelity == GeometryFidelity.EXACT_POINT_FACILITY
    assert "building centre used" in res[3].candidates[0].limitations


def test_overpass_mirror_sticky_switch_both_fail_and_http_200_error_remark() -> None:
    urls_called: list[str] = []

    def handler_mirror_works(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        urls_called.append(url)
        if url == PRIMARY_OVERPASS_URL:
            return httpx.Response(503, text="Busy")
        return httpx.Response(
            200,
            json={
                "elements": [
                    {"type": "node", "id": 1, "lat": 17.43, "lon": 78.50, "tags": {"railway": "station", "name": "Secunderabad"}},
                    {"type": "way", "id": 2, "center": {"lat": 17.37, "lon": 78.48}, "tags": {"waterway": "river", "name": "Musi"}},
                ]
            },
        )

    res = resolve_claims_features(
        [
            _claim("Secunderabad Railway Station"),
            _claim("Musi River", category=ClaimCategory.WATER_BODY),
        ],
        _project_loc(),
        http_client=_mock_client(handler_mirror_works),
    )
    assert res[0].status == "found" and res[1].status == "found"
    # Batch 1 tried primary -> mirror; Batch 2 tried mirror FIRST (sticky switch)
    assert urls_called == [PRIMARY_OVERPASS_URL, MIRROR_OVERPASS_URL, MIRROR_OVERPASS_URL]

    # Both fail -> osm_unavailable (never not_found)
    def handler_both_fail(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Too many requests")

    res_fail = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler_both_fail),
    )
    assert res_fail[0].status == "osm_unavailable"

    # HTTP 200 with runtime-error remark -> osm_unavailable, never not_found
    def handler_remark(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"elements": [], "remark": "runtime error: Query timed out in \"query\" at line 3."},
        )

    res_remark = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler_remark),
    )
    assert res_remark[0].status == "osm_unavailable"


def test_45s_budget_exhausted_stops_requests_and_marks_osm_unavailable() -> None:
    now = [0.0]
    overpass_calls = 0

    def fake_clock() -> float:
        return now[0]

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal overpass_calls
        if "overpass" in str(req.url):
            overpass_calls += 1
        now[0] += 50.0  # exhausts 45 s budget on the very first attempt
        raise httpx.ReadTimeout("Simulated slow server")

    res = resolve_claims_features(
        [_claim("Secunderabad Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler),
        clock_fn=fake_clock,
    )
    # Primary timed out after 50 s -> Overpass mirror must NOT be called (ADR-11 allows Nominatim backup)
    assert overpass_calls == 1
    assert res[0].status == "osm_unavailable"


def test_nominatim_wrong_type_wrong_name_and_failure_after_clean_overpass_stay_not_found() -> None:
    def handler_wrong_nom(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(
                200,
                json=[
                    {"osm_type": "node", "osm_id": 1, "category": "place", "type": "village", "name": "Kazipet", "lat": "17.97", "lon": "79.51"},
                    {"osm_type": "node", "osm_id": 2, "category": "railway", "type": "station", "name": "Kazipet Town", "lat": "17.97", "lon": "79.51"},
                ],
            )
        return httpx.Response(200, json={"elements": []})

    res_wrong = resolve_claims_features(
        [_claim("Kazipet Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler_wrong_nom),
        sleep_fn=lambda _: None,
    )
    assert res_wrong[0].status == "not_found"

    # Extra test 13: Nominatim fails after clean Overpass answer -> stays not_found
    def handler_nom_fail(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(503, text="Nominatim busy")
        return httpx.Response(200, json={"elements": []})

    res_nom_fail = resolve_claims_features(
        [_claim("Kazipet Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler_nom_fail),
        sleep_fn=lambda _: None,
    )
    assert res_nom_fail[0].status == "not_found"


def test_pdf_feature_name_with_quotes_and_overpass_syntax_never_in_query() -> None:
    injected_name = 'Rampur"]; out body; node["secret"="1 Railway Station'
    overpass_bodies: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[])
        overpass_bodies.append(req.content.decode("utf-8"))
        return httpx.Response(200, json={"elements": []})

    resolve_claims_features(
        [_claim(injected_name)],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert len(overpass_bodies) == 1
    assert "Rampur" not in overpass_bodies[0]
    assert "out body" not in overpass_bodies[0]
    assert "secret" not in overpass_bodies[0]


def test_claim_resolution_result_contract_rejects_invalid_combinations() -> None:
    dummy_cand = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        source_completeness="incomplete_or_crowdsourced",
        feature_matched_name="Test",
        geometry_type="point",
        point=LatLng(lat=17.4, lng=78.5),
        retrieved_at_utc="2026-12-28T12:00:00Z",
    )

    # found with 0 candidates -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(status="found", candidates=[], searched_radius_km=25.0)

    # not_found with candidates -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(
            status="not_found",
            candidates=[dummy_cand],
            searched_radius_km=25.0,
            message="Not found",
        )

    # not_found without searched_radius_km -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(status="not_found", candidates=[], message="Not found")

    # osm_unavailable without message -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(status="osm_unavailable", candidates=[], searched_radius_km=25.0)

    # skipped without message -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(status="skipped", candidates=[])

    # skipped with candidates -> invalid
    with pytest.raises(ValidationError):
        ClaimResolutionResult(status="skipped", candidates=[dummy_cand], message="Skipped")


# --- Block 6 Small Patch Tests (1–7) ---


def test_patch_1_nominatim_jsonv2_category_node_found_exact_point() -> None:
    nom_item = {
        "osm_type": "node",
        "osm_id": 1974699692,
        "lat": "17.4528558",
        "lon": "78.6782985",
        "category": "railway",
        "type": "station",
        "name": "Ghatkesar",
        "extratags": {"train": "yes", "public_transport": "station"},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[nom_item])
        return httpx.Response(200, json={"elements": []})

    res = resolve_claims_features(
        [_claim("Ghatkesar Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert res[0].status == "found"
    assert len(res[0].candidates) == 1
    cand = res[0].candidates[0]
    assert cand.geometry_fidelity == GeometryFidelity.EXACT_POINT_FACILITY
    assert cand.source_name == "OpenStreetMap (Nominatim)"


def test_patch_2_nominatim_subway_extratags_rejected_for_railway_claim() -> None:
    nom_item = {
        "osm_type": "node",
        "osm_id": 1974699692,
        "lat": "17.4528558",
        "lon": "78.6782985",
        "category": "railway",
        "type": "station",
        "name": "Ghatkesar",
        "extratags": {"station": "subway"},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[nom_item])
        return httpx.Response(200, json={"elements": []})

    res = resolve_claims_features(
        [_claim("Ghatkesar Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert res[0].status == "not_found"


def test_patch_3_nominatim_way_with_building_yes_is_approximate_polygon_no_distance() -> None:
    nom_way = {
        "osm_type": "way",
        "osm_id": 555111,
        "lat": "17.401",
        "lon": "78.501",
        "category": "amenity",
        "type": "school",
        "name": "Balaji School",
        "extratags": {"building": "yes"},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[nom_way])
        return httpx.Response(200, json={"elements": []})

    proj = _project_loc()
    res = resolve_claims_features(
        [_claim("Balaji School", category=ClaimCategory.SCHOOL_INSTITUTION)],
        proj,
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert res[0].status == "found"
    assert res[0].candidates[0].geometry_fidelity == GeometryFidelity.APPROXIMATE_POLYGON
    assert build_source_measurements(proj, res[0].candidates)[0].geodesic_km is None


def test_patch_4_nominatim_request_params_and_user_agent() -> None:
    nom_requests: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            nom_requests.append(req)
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"elements": []})

    resolve_claims_features(
        [_claim("Ghatkesar Railway Station")],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert len(nom_requests) == 1
    req = nom_requests[0]
    assert req.url.params.get("q") == "Ghatkesar Railway Station"
    assert req.url.params.get("bounded") == "1"
    assert req.url.params.get("viewbox")
    assert req.headers.get("User-Agent") == USER_AGENT


def test_patch_5_nominatim_cap_3_and_1s_rate_limit_waits() -> None:
    now = [0.0]
    sleeps: list[float] = []
    nom_calls = 0

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal nom_calls
        if "nominatim" in str(req.url):
            nom_calls += 1
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"elements": []})

    claims = [
        _claim("Alpha Railway Station"),
        _claim("Beta Railway Station"),
        _claim("Gamma Railway Station"),
        _claim("Delta Railway Station"),
    ]
    resolve_claims_features(
        claims,
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    assert nom_calls == 3
    assert sleeps == [pytest.approx(1.0), pytest.approx(1.0)]


def test_patch_6_unverified_quote_is_skipped_with_zero_requests() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"elements": []})

    res = resolve_claims_features(
        [_claim("Secunderabad Railway Station", quote_verified=False)],
        _project_loc(),
        http_client=_mock_client(handler),
    )
    assert calls == 0
    assert res[0].status == "skipped"


def test_patch_7_radius_expansion_for_range_max_and_50km_cap() -> None:
    bodies: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "nominatim" in str(req.url):
            return httpx.Response(200, json=[])
        bodies.append(req.content.decode("utf-8"))
        return httpx.Response(200, json={"elements": []})

    # Range 5 to 35 km -> radius = (35 + 10) * 1000 = 45000
    resolve_claims_features(
        [_claim("Alpha Railway Station", claimed_km=5.0, claimed_max_km=35.0)],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert "around%3A45000" in bodies[-1] or "around:45000" in bodies[-1]

    # Claimed 70 km -> capped at 50000
    resolve_claims_features(
        [_claim("Beta Railway Station", claimed_km=70.0)],
        _project_loc(),
        http_client=_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    assert "around%3A50000" in bodies[-1] or "around:50000" in bodies[-1]
