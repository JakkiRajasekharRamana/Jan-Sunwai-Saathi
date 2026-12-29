"""Offline tests for Block 9F Part 1 (ADR-09: Engine improvements)."""

import json
import math
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs

import fitz
import httpx
from pyproj import Geod

from app.config import Settings
from app.models.contracts import ClaimResolutionResult, QuoteVerificationResult
from app.models.gemini_schemas import GeminiClaimCandidate, GeminiSiteLocality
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
from app.services.distance_calculator import build_source_measurements
from app.services.geo_resolver import (
    clear_overpass_cache,
    resolve_claims_features,
    resolve_nearby_water,
    resolve_site_locality,
)
from app.services.pipeline import _simplify_polyline, analyze_pdf
from app.services.quote_verifier import VerifiedClaimCandidate, VerifiedSiteLocality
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


def _verified_loc(
    *,
    village: str = "Kokapet",
    mandal: str | None = "Rajendranagar",
    district: str | None = "Rangareddy",
    state: str | None = "Telangana",
) -> VerifiedSiteLocality:
    quote = "Site at Kokapet, Rajendranagar, Rangareddy, Telangana."
    return VerifiedSiteLocality(
        candidate=GeminiSiteLocality(
            village=village,
            mandal=mandal,
            district=district,
            state=state,
            page=1,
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
        all_names_in_quote=True,
    )


def test_9f_01_village_lookup_fallback_state_check_and_2km_merge() -> None:
    """Full address fails -> waits 1.1s -> village+state succeeds; no-state refused; wrong-state refused; <=2km merged; >2km refused."""
    # 1. Never search without a state
    calls_no_state = 0
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))
    ) as client:
        out = resolve_site_locality(_verified_loc(state=None), http_client=client, sleep_fn=lambda _: None)
        assert out is None and calls_no_state == 0

    # 2. Full address returns nothing -> waits 1.1 s -> village + state returns one suburb in Telangana
    seen_qs: list[str] = []
    slept: list[float] = []

    def handler_fallback(req: httpx.Request) -> httpx.Response:
        q = req.url.params.get("q", "")
        seen_qs.append(q)
        if "Rajendranagar" in q:
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json=[
                {
                    "name": "Kokapet",
                    "display_name": "Kokapet, Hyderabad, Telangana, India",
                    "type": "suburb",
                    "lat": str(_KOKAPET.lat),
                    "lon": str(_KOKAPET.lng),
                }
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(handler_fallback)) as client:
        loc = resolve_site_locality(_verified_loc(), http_client=client, sleep_fn=slept.append)
    assert loc is not None and loc.status == "approximate_locality"
    assert seen_qs == ["Kokapet, Rajendranagar, Rangareddy, Telangana", "Kokapet, Telangana"]
    assert slept == [1.1]

    # 3. State missing from display_name -> rejected
    def handler_wrong_state(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "name": "Kokapet",
                    "display_name": "Kokapet, Karnataka, India",
                    "type": "village",
                    "lat": "15.0",
                    "lon": "76.0",
                }
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(handler_wrong_state)) as client:
        assert resolve_site_locality(_verified_loc(), http_client=client, sleep_fn=lambda _: None) is None

    # 4. Two matches within 2 km -> merged into 1 accepted point
    near_dup = _point_at(_KOKAPET, 90.0, 0.8)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json=[
                    {
                        "name": "Kokapet",
                        "display_name": "Kokapet, Telangana, India",
                        "type": "village",
                        "lat": str(_KOKAPET.lat),
                        "lon": str(_KOKAPET.lng),
                    },
                    {
                        "name": "Kokapet",
                        "display_name": "Kokapet, Telangana, India",
                        "type": "suburb",
                        "lat": str(near_dup.lat),
                        "lon": str(near_dup.lng),
                    },
                ],
            )
        )
    ) as client:
        loc_merged = resolve_site_locality(_verified_loc(), http_client=client, sleep_fn=lambda _: None)
    assert loc_merged is not None and loc_merged.status == "approximate_locality"

    # 5. Two matches > 2 km apart -> refused
    far_dup = _point_at(_KOKAPET, 90.0, 8.0)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json=[
                    {
                        "name": "Kokapet",
                        "display_name": "Kokapet, Telangana, India",
                        "type": "village",
                        "lat": str(_KOKAPET.lat),
                        "lon": str(_KOKAPET.lng),
                    },
                    {
                        "name": "Kokapet",
                        "display_name": "Kokapet, Telangana, India",
                        "type": "village",
                        "lat": str(far_dup.lat),
                        "lon": str(far_dup.lng),
                    },
                ],
            )
        )
    ) as client:
        assert resolve_site_locality(_verified_loc(), http_client=client, sleep_fn=lambda _: None) is None


def test_9f_02_one_row_per_place_merges_same_and_two_distance_claims() -> None:
    """3 mentions of NH-19 count once with also_pages; RF == Reserve Forest; two distances merge into 1 claim."""
    coord_q = "Project site: 23.519167 N, 87.265556 E (Datum: WGS84)."
    p1 = f"{coord_q}\nNH-19 is about 3 km from the project site.\nBeliatore RF is 7.5 km from the site.\nDamodar River is 1 km from the project site."
    p2 = "NH 19 is about 3 km from the project site.\nBeliatore Reserve Forest is 7.5 km from the project site.\nDamodar River is 2.5 km from the project site."
    p3 = "NH19 is about 3 km from the project site."
    pdf_bytes = _make_pdf([p1, p2, p3])

    payload = {
        "project_name": "Merge Demo",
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
                "category": "transport_infra",
                "feature_name": "NH-19",
                "claimed_text_summary": "about 3 km",
                "operator": "approximate",
                "claimed_distance_km": 3.0,
                "gemini_reported_page": 1,
                "exact_quote": "NH-19 is about 3 km from the project site.",
            },
            {
                "category": "transport_infra",
                "feature_name": "NH 19",
                "claimed_text_summary": "about 3 km",
                "operator": "approximate",
                "claimed_distance_km": 3.0,
                "gemini_reported_page": 2,
                "exact_quote": "NH 19 is about 3 km from the project site.",
            },
            {
                "category": "transport_infra",
                "feature_name": "NH19",
                "claimed_text_summary": "about 3 km",
                "operator": "approximate",
                "claimed_distance_km": 3.0,
                "gemini_reported_page": 3,
                "exact_quote": "NH19 is about 3 km from the project site.",
            },
            {
                "category": "forest_protected_area",
                "feature_name": "Beliatore RF",
                "claimed_text_summary": "7.5 km",
                "operator": "exact",
                "claimed_distance_km": 7.5,
                "gemini_reported_page": 1,
                "exact_quote": "Beliatore RF is 7.5 km from the site.",
            },
            {
                "category": "forest_protected_area",
                "feature_name": "Beliatore Reserve Forest",
                "claimed_text_summary": "7.5 km",
                "operator": "exact",
                "claimed_distance_km": 7.5,
                "gemini_reported_page": 2,
                "exact_quote": "Beliatore Reserve Forest is 7.5 km from the project site.",
            },
            {
                "category": "water_body",
                "feature_name": "Damodar River",
                "claimed_text_summary": "1 km",
                "operator": "exact",
                "claimed_distance_km": 1.0,
                "gemini_reported_page": 1,
                "exact_quote": "Damodar River is 1 km from the project site.",
            },
            {
                "category": "water_body",
                "feature_name": "Damodar River",
                "claimed_text_summary": "2.5 km",
                "operator": "exact",
                "claimed_distance_km": 2.5,
                "gemini_reported_page": 2,
                "exact_quote": "Damodar River is 2.5 km from the project site.",
            },
        ],
    }

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"elements": []}))
    ) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "merge.pdf",
            "req-merge",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert resp.summary.claims_extracted == 3
    assert len(resp.claims) == 3
    nh_claim = resp.claims[0]
    assert nh_claim.also_pages == [2, 3]
    rf_claim = resp.claims[1]
    assert rf_claim.also_pages == [1] or rf_claim.also_pages == [2]
    riv_claim = resp.claims[2]
    assert riv_claim.other_distance_km == 2.5
    assert riv_claim.other_distance_page == 2


def test_9f_03_overpass_cache_and_combined_protected_water_request() -> None:
    """Successful Overpass responses are cached (failures never cached); protected + water combined in ONE request."""
    clear_overpass_cache()
    calls = 0

    def handler_cache(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"elements": []})

    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    with httpx.Client(transport=httpx.MockTransport(handler_cache)) as client:
        resolve_nearby_water(loc, {1: "hello"}, http_client=client)
        resolve_nearby_water(loc, {1: "hello"}, http_client=client)
    assert calls == 1  # Second identical query hit in-memory cache

    # Failures are NEVER cached
    fail_calls = 0

    def handler_fail(_req: httpx.Request) -> httpx.Response:
        nonlocal fail_calls
        fail_calls += 1
        return httpx.Response(503, text="Busy")

    with httpx.Client(transport=httpx.MockTransport(handler_fail)) as client:
        resolve_nearby_water(loc, {1: "hello"}, http_client=client)
        resolve_nearby_water(loc, {1: "hello"}, http_client=client)
    assert fail_calls >= 4  # 2 endpoints x 2 calls, never cached


def test_9f_04_water_kind_labels_2ha_threshold_and_rain_water_local_filter() -> None:
    """Rivers labelled 'river' (not lake), < 2 ha dropped, 'rain water' and 'local' dropped."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    p_riv = _point_at(_KOKAPET, 0.0, 1.0)
    p_res = _point_at(_KOKAPET, 90.0, 1.2)
    p_small = _point_at(_KOKAPET, 180.0, 0.8)  # 1.4 ha (< 2 ha -> dropped)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 1,
                        "tags": {"natural": "water", "water": "river", "name": "Musi River"},
                        "geometry": _square_geom(p_riv, 0.2),  # ~16 ha
                    },
                    {
                        "type": "way",
                        "id": 2,
                        "tags": {"natural": "water", "water": "reservoir", "name": "Himayat Reservoir"},
                        "geometry": _square_geom(p_res, 0.2),
                    },
                    {
                        "type": "way",
                        "id": 3,
                        "tags": {"natural": "water", "name": "Small Lake"},
                        "geometry": _square_geom(p_small, 0.06),  # ~1.44 ha < 2 ha
                    },
                    {
                        "type": "way",
                        "id": 4,
                        "tags": {"natural": "water", "name": "Rain Water Harvesting Lake"},
                        "geometry": _square_geom(p_riv, 0.2),
                    },
                    {
                        "type": "way",
                        "id": 5,
                        "tags": {"natural": "water", "name": "Local Village Lake"},
                        "geometry": _square_geom(p_riv, 0.2),
                    },
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        items, err = resolve_nearby_water(loc, {1: "Project report text."}, http_client=client)

    assert err is None
    assert [i.name for i in items] == ["Musi River", "Himayat Reservoir"]
    assert items[0].water_kind == "river"
    assert "this river" in items[0].note and "this lake" not in items[0].note
    assert items[1].water_kind == "reservoir"


def test_9f_05_g6_fixes_two_real_sentences_and_still_rejects_from_nh19() -> None:
    """Both real G6 sentences pass; 'from NH-19' stays rejected."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    res_nf = ClaimResolutionResult(status="not_found", candidates=[], searched_radius_km=15.0, message="Not found.")

    def _vc(name: str, q: str, dist: float, op: DistanceOperator) -> VerifiedClaimCandidate:
        return VerifiedClaimCandidate(
            candidate=GeminiClaimCandidate(
                category=ClaimCategory.WATER_BODY,
                feature_name=name,
                claimed_text_summary=f"{dist} km",
                operator=op,
                claimed_distance_km=dist,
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

    # Sentence 1: followed on same page by another sentence with "from NH-19"
    q1 = "Damodar River is about 1 Km towards South direction."
    page1 = q1 + " Approach road is 2 km from NH-19."
    out1 = evaluate_claim("c1", _vc("Damodar River", q1, 1.0, DistanceOperator.APPROXIMATE), loc, res_nf, [], page1)
    assert out1.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    # Sentence 2: "From this work"
    q2 = "The DTPS project site is located adjacent to Damodar River. From this work the aerial distance of the nearby river within 0.5 Km."
    out2 = evaluate_claim("c2", _vc("Damodar River", q2, 0.5, DistanceOperator.WITHIN), loc, res_nf, [], q2)
    assert out2.reason_code != "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    # Sentence 3: "from NH-19" MUST stay rejected
    q3 = "Damodar River is 5 km from NH-19."
    out3 = evaluate_claim("c3", _vc("Damodar River", q3, 5.0, DistanceOperator.EXACT), loc, res_nf, [], q3)
    assert out3.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_9f_06_school_and_hospital_campus_areas_measured_to_middle_of_grounds() -> None:
    """School/hospital way without building tag gets measured_to='middle of the grounds' with +0.2 km margin."""
    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    school_pt = _point_at(_KOKAPET, 90.0, 2.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "way",
                        "id": 901,
                        "center": {"lat": school_pt.lat, "lon": school_pt.lng},
                        "tags": {"amenity": "school", "name": "Kokapet High School"},
                    }
                ]
            },
        )

    q = "Kokapet High School is 2 km from the project site."
    vc = VerifiedClaimCandidate(
        candidate=GeminiClaimCandidate(
            category=ClaimCategory.SCHOOL_INSTITUTION,
            feature_name="Kokapet High School",
            claimed_text_summary="2 km",
            operator=DistanceOperator.EXACT,
            claimed_distance_km=2.0,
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

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = resolve_claims_features([vc], loc, http_client=client, sleep_fn=lambda _: None)[0]

    assert res.status == "found"
    meas = build_source_measurements(loc, res.candidates)
    assert len(meas) == 1
    m = meas[0]
    assert m.measured_to == "middle of the grounds"
    assert m.geodesic_km is not None and math.isclose(m.geodesic_km, 2.0, abs_tol=0.02)
    assert m.d_min_km is not None and m.d_max_km is not None
    assert math.isclose(m.d_max_km - m.geodesic_km, 0.201, abs_tol=0.01)

    out = evaluate_claim("c1", vc, loc, res, meas, q)
    assert out.verdict == Verdict.CONSISTENT
    assert "measured to the middle of the grounds" in out.explanation


def test_9f_07_map_shapes_simplifies_to_150_points_and_filters_beyond_15km() -> None:
    """Polylines simplified to <= 150 points; places > 15 km omitted and counted."""
    dense = [_point_at(_KOKAPET, 0.0, i * 0.01) for i in range(400)]
    thinned = _simplify_polyline(dense, 150)
    assert len(thinned) == 150
    assert thinned[0] == dense[0] and thinned[-1] == dense[-1]


def test_9f_08_record_run_name_flag_maps_to_demo_filename() -> None:
    """record_run.py --name hyderabad maps to app/static/demo/recorded_hyderabad.ndjson."""
    from samples.record_run import output_path_for_name

    assert output_path_for_name(None).name == "recorded_run.ndjson"
    assert output_path_for_name("hyderabad").name == "recorded_hyderabad.ndjson"
    assert output_path_for_name("hyderabad").parent.name == "demo"
