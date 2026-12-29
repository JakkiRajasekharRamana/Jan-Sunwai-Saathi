"""Offline tests for Block 9E (ADR-08: Back to the Environment)."""

import json
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs

import fitz
import httpx
from pyproj import Geod

from app.config import Settings
from app.models.schemas import (
    ClaimCategory,
    DistanceOperator,
    EvidenceConfidence,
    LatLng,
    MeasurementReference,
    Verdict,
    VerifiedClaim,
)
from app.services.geo_resolver import (
    _water_name_mentioned_on_page,
    resolve_nearby_water,
    resolve_site_locality,
)
from app.services.mention_scanner import find_conflicting_claim_pairs
from app.services.pdf_processor import count_distance_pairs, select_candidate_pages
from app.services.pipeline import analyze_pdf
from app.services.quote_verifier import verify_extraction_quotes

_GEOD = Geod(ellps="WGS84")
_KOKAPET = LatLng(lat=17.3920, lng=78.3320)


def _point_at(origin: LatLng, azimuth_deg: float, dist_km: float) -> LatLng:
    lon2, lat2, _ = _GEOD.fwd(origin.lng, origin.lat, azimuth_deg, dist_km * 1000.0)
    return LatLng(lat=lat2, lng=lon2)


def _square_polygon_geom(center: LatLng, half_side_km: float) -> list[dict[str, float]]:
    """Build a closed square polygon outline around center with area ~(2*half_side_km)^2 km^2."""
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


def test_9e_01_page_selection_prioritizes_school_and_village_pages_ahead_of_extra_coords() -> None:
    """Page 1 + up to 6 coord pages come first, then school table & village-distance pages ahead of extra coord pages."""
    assert count_distance_pairs("Wind speed is 12 km/h over 50 sq km near the village.") == 0
    assert count_distance_pairs("Government High School is 1.2 km from the site.") == 1

    pages: dict[int, str] = {1: "Executive Summary: Proposed Project at Kokapet Village."}
    # Pages 2..16: 15 coordinate-heavy pages (tier 1)
    for p in range(2, 17):
        pages[p] = (
            f"Pillar {p} Coordinates: Latitude 17°23'31\"N Longitude 78°19'55\"E Datum WGS84 "
            "Survey of India Toposheet."
        )
    # Page 17: school table (no coordinates, high distance pairs)
    pages[17] = (
        "Nearby Schools and Hospitals:\n"
        "Zilla Parishad School - 1.2 km\n"
        "Primary Health Hospital - 2.4 km\n"
        "Government College - 3.1 km\n"
        "Ramalayam Temple - 0.9 km\n"
    )
    # Page 18: village & lake distances (no coordinates, high distance pairs)
    pages[18] = (
        "Environmental Setting:\n"
        "Kokapet village is 0.8 km west.\n"
        "Musi River flows 2.5 km south.\n"
        "Osman Sagar Lake is 1.1 km southwest.\n"
    )

    selected, _, _ = select_candidate_pages(
        pages, max_candidate_pages=10, max_candidate_chars=120_000
    )
    assert 1 in selected
    assert 17 in selected, "School table page must be chosen ahead of extra coordinate pages"
    assert 18 in selected, "Village/lake distance page must be chosen ahead of extra coordinate pages"


def test_9e_02_same_place_different_distances_flags_both_with_reference_points() -> None:
    """Two verified claims for the same place on different pages flag both with reference points, never 'error'."""
    def _vc(cid: str, page: int, dist: float, ref: MeasurementReference, quote: str) -> VerifiedClaim:
        return VerifiedClaim(
            claim_id=cid,
            category=ClaimCategory.WATER_BODY,
            feature_name="Damodar River",
            claimed_text_summary=f"{dist} km",
            operator=DistanceOperator.EXACT,
            claimed_distance_km=dist,
            stated_measurement_reference=ref,
            validated_measurement_reference=ref,
            gemini_reported_page=page,
            matched_pdf_page=page,
            exact_quote=quote,
            quote_verified=True,
            quote_match_method="exact",
            verdict=Verdict.CANNOT_VERIFY,
            evidence_confidence=EvidenceConfidence.INSUFFICIENT_OR_UNCERTAIN,
            reason_code="RIVER_BANK_NOT_MAPPED",
            rule_applied="RULE_09",
            explanation="Measured to the middle of the river.",
            measurement_method="Direct Karney.",
            measurements=[],
        )

    c1 = _vc("claim-1", 12, 1.0, MeasurementReference.PROJECT_BOUNDARY, "Damodar River is 1 km from boundary.")
    c2 = _vc("claim-2", 34, 2.5, MeasurementReference.UNSPECIFIED, "Damodar River is 2.5 km from site.")

    pairs = find_conflicting_claim_pairs([c1, c2])
    assert len(pairs) == 2
    by_cid = {p["claim_id"]: p for p in pairs}
    assert by_cid["claim-1"]["page"] == 34 and by_cid["claim-1"]["distance_km"] == 2.5
    assert by_cid["claim-2"]["page"] == 12 and by_cid["claim-2"]["distance_km"] == 1.0
    assert "site boundary" in by_cid["claim-1"]["reference_note"]
    assert "error" not in by_cid["claim-1"]["reference_note"].lower()


def test_9e_03_expected_no_coords_village_none_within_and_unmentioned_lake() -> None:
    """Full ADR-08 fixture: no coords + village + 'no reserved forests within 10 km' + park 3.2 km + reserve 8.4 km + unmentioned lake 0.8 km."""
    loc_quote = "The proposed site is located at Kokapet village, Gandipet mandal, Rangareddy district, Telangana."
    nw_quote = "No reserved forests or national parks are located within 10 km of the project site."
    st_quote = "Lingampally Railway Station is 5 km from the project site."
    road_text = "Approach via Osman Sagar Road is 0.4 km from the gate."
    pdf_bytes = _make_pdf([f"{loc_quote}\n{nw_quote}\n{st_quote}", road_text])

    payload = {
        "project_name": "Kokapet Demo",
        "coordinate_candidates": [],
        "site_locality": {
            "village": "Kokapet",
            "mandal": "Gandipet",
            "district": "Rangareddy",
            "state": "Telangana",
            "page": 1,
            "exact_quote": loc_quote,
        },
        "claims": [
            {
                "category": "forest_protected_area",
                "feature_name": "Reserved Forests",
                "claimed_text_summary": "none within 10 km",
                "operator": "none_within",
                "claimed_distance_km": 10.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": nw_quote,
            },
            {
                "category": "transport_infra",
                "feature_name": "Lingampally Railway Station",
                "claimed_text_summary": "5 km",
                "operator": "exact",
                "claimed_distance_km": 5.0,
                "distance_basis": "unspecified",
                "stated_measurement_reference": "unspecified",
                "gemini_reported_page": 1,
                "exact_quote": st_quote,
            },
        ],
    }

    park_3_2 = _point_at(_KOKAPET, 0.0, 3.4)  # half_side 0.2 km -> nearest edge ~3.2 km
    res_8_4 = _point_at(_KOKAPET, 90.0, 8.6)  # half_side 0.2 km -> nearest edge ~8.4 km
    lake_0_8 = _point_at(_KOKAPET, 225.0, 1.0)  # half_side 0.2 km -> nearest edge ~0.8 km, area ~16 ha
    tiny_pond = _point_at(_KOKAPET, 180.0, 0.5)  # half_side 0.02 km -> area ~0.16 ha (< 1 ha, dropped)
    station_5 = _point_at(_KOKAPET, 45.0, 5.0)

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "nominatim" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "Kokapet",
                        "display_name": "Kokapet, Gandipet, Rangareddy, Telangana, India",
                        "type": "village",
                        "lat": str(_KOKAPET.lat),
                        "lon": str(_KOKAPET.lng),
                    }
                ],
            )
        body = req.content.decode("utf-8", errors="ignore")
        q = parse_qs(body).get("data", [""])[0]
        if 'natural"="water' in q or "around:10000," in q:
            combined: list[dict[str, Any]] = []
            if 'natural"="water' in q:
                combined.extend(
                    [
                        {
                            "type": "way",
                            "id": 501,
                            "tags": {"natural": "water", "name": "Osman Sagar Lake"},
                            "geometry": _square_polygon_geom(lake_0_8, 0.2),
                        },
                        {
                            "type": "way",
                            "id": 502,
                            "tags": {"natural": "water", "name": "Tiny Garden Pond"},
                            "geometry": _square_polygon_geom(tiny_pond, 0.02),
                        },
                        {
                            "type": "way",
                            "id": 503,
                            "tags": {"natural": "water", "name": "Overhead Storage Tank"},
                            "geometry": _square_polygon_geom(lake_0_8, 0.2),
                        },
                    ]
                )
            if "around:10000," in q:
                combined.extend(
                    [
                        {
                            "type": "way",
                            "id": 601,
                            "tags": {"boundary": "national_park", "name": "Mrugavani National Park"},
                            "geometry": _square_polygon_geom(park_3_2, 0.2),
                        },
                        {
                            "type": "way",
                            "id": 602,
                            "tags": {"leisure": "nature_reserve", "name": "Chilkur Reserve"},
                            "geometry": _square_polygon_geom(res_8_4, 0.2),
                        },
                        {
                            "type": "way",
                            "id": 603,
                            "tags": {
                                "leisure": "nature_reserve",
                                "natural": "water",
                                "name": "Fake Water Reserve",
                            },
                            "geometry": _square_polygon_geom(lake_0_8, 0.2),
                        },
                    ]
                )
            return httpx.Response(200, json={"elements": combined})
        return httpx.Response(
            200,
            json={
                "elements": [
                    {
                        "type": "node",
                        "id": 701,
                        "lat": station_5.lat,
                        "lon": station_5.lng,
                        "tags": {"railway": "station", "name": "Lingampally Railway Station"},
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resp = analyze_pdf(
            pdf_bytes,
            "kokapet.pdf",
            "req-9e-03",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    # Approximate locality resolved and labelled
    assert resp.project_location.status == "approximate_locality"
    assert resp.project_location.locality_name == "Kokapet"
    assert resp.project_location.precision_radius_km == 3.0
    assert "Measured from the middle of Kokapet. The report gives no coordinates." in resp.project_location.notes

    # Claim 1: NONE_WITHIN 10 km names Mrugavani (~3.2 km, inside) and Chilkur (~8.4 km, close to the limit), excludes water reserve
    c_nw = resp.claims[0]
    assert c_nw.verdict == Verdict.CANNOT_VERIFY
    assert "Mrugavani National Park, a national park, about 3.2 km away." in c_nw.explanation
    assert "Chilkur Reserve, a nature reserve, about 8.4 km away (close to the limit)." in c_nw.explanation
    assert "The legal category may differ. Ask the company to explain." in c_nw.explanation
    assert "Fake Water Reserve" not in c_nw.explanation

    # Claim 2: Approximate locality NEVER gives Consistent or Inconsistent, but still shows measured distance
    c_st = resp.claims[1]
    assert c_st.verdict == Verdict.CANNOT_VERIFY
    assert c_st.reason_code == "SITE_LOCATION_APPROXIMATE"
    assert len(c_st.measurements) == 1 and c_st.measurements[0].geodesic_km is not None

    # Nearby water: Osman Sagar Lake (~0.8 km) listed as NOT mentioned ("Osman Sagar Road" doesn't count!)
    water_names = [w.name for w in resp.nearby_water]
    assert "Osman Sagar Lake" in water_names
    assert "Tiny Garden Pond" not in water_names
    assert "Overhead Storage Tank" not in water_names
    w = next(w for w in resp.nearby_water if w.name == "Osman Sagar Lake")
    assert w.name == "Osman Sagar Lake"
    assert 0.7 <= w.nearest_edge_km <= 0.9
    assert w.mentioned is False
    assert "Our search did not find this lake in the report's text." in w.note
    assert "Full Tank Level (FTL)" in w.note
    assert w.question == "How far is Osman Sagar Lake from the site boundary, and can you show the official FTL map?"


def test_9e_04_village_edge_cases_and_coords_never_use_village() -> None:
    """Zero matches, two matches, village missing from quote -> rejected; report with coords never calls Nominatim for village."""
    loc_quote = "The proposed site is located at Kokapet village, Telangana."
    pdf_bytes = _make_pdf(
        [f"{loc_quote}\nEnvironmental Impact Assessment executive summary for the proposed project."]
    )

    # 1. Village name missing from quote -> rejected, zero Nominatim calls
    nom_calls = 0

    def nom_counter(_req: httpx.Request) -> httpx.Response:
        nonlocal nom_calls
        nom_calls += 1
        return httpx.Response(200, json=[])

    payload_missing = {
        "project_name": "Bad Locality",
        "coordinate_candidates": [],
        "site_locality": {
            "village": "InventedVillage",
            "page": 1,
            "exact_quote": loc_quote,
        },
        "claims": [],
    }
    with httpx.Client(transport=httpx.MockTransport(nom_counter)) as client:
        resp_missing = analyze_pdf(
            pdf_bytes,
            "bad.pdf",
            "req-bad",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload_missing),
            http_client=client,
            sleep_fn=lambda _: None,
        )
    assert resp_missing.project_location.status == "uncertain"
    assert nom_calls == 0

    # 2. Zero Nominatim matches -> stays uncertain
    payload_ok = {
        "project_name": "Kokapet",
        "coordinate_candidates": [],
        "site_locality": {"village": "Kokapet", "state": "Telangana", "page": 1, "exact_quote": loc_quote},
        "claims": [],
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[]))
    ) as client:
        resp_zero = analyze_pdf(
            pdf_bytes,
            "zero.pdf",
            "req-zero",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload_ok),
            http_client=client,
            sleep_fn=lambda _: None,
        )
    assert resp_zero.project_location.status == "uncertain"

    # 3. Two Nominatim settlement matches -> stays uncertain
    two_matches = [
        {"name": "Kokapet", "type": "village", "lat": "17.39", "lon": "78.33"},
        {"name": "Kokapet", "type": "town", "lat": "17.45", "lon": "78.40"},
    ]
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=two_matches))
    ) as client:
        resp_two = analyze_pdf(
            pdf_bytes,
            "two.pdf",
            "req-two",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload_ok),
            http_client=client,
            sleep_fn=lambda _: None,
        )
    assert resp_two.project_location.status == "uncertain"

    # 4. Report WITH coordinates NEVER calls Nominatim for site_locality
    coord_q = "Project site: 17.392000 N, 78.332000 E (Datum: WGS84)."
    pdf_coords = _make_pdf([f"{coord_q}\n{loc_quote}"])
    payload_with_coords = {
        "project_name": "Has Coords",
        "coordinate_candidates": [
            {
                "raw_coordinate_text": "17.392000 N, 78.332000 E",
                "datum_text": "WGS84",
                "gemini_reported_page": 1,
                "exact_quote": coord_q,
            }
        ],
        "site_locality": {"village": "Kokapet", "page": 1, "exact_quote": loc_quote},
        "claims": [],
    }
    nom_called_when_coords = False

    def handler_coords(req: httpx.Request) -> httpx.Response:
        nonlocal nom_called_when_coords
        if "nominatim" in str(req.url):
            nom_called_when_coords = True
        return httpx.Response(200, json={"elements": []})

    with httpx.Client(transport=httpx.MockTransport(handler_coords)) as client:
        resp_coords = analyze_pdf(
            pdf_coords,
            "coords.pdf",
            "req-coords",
            settings=_test_settings(),
            gemini_client=_fake_gemini(payload_with_coords),
            http_client=client,
            sleep_fn=lambda _: None,
        )
    assert resp_coords.project_location.status == "exact_point"
    assert not nom_called_when_coords


def test_9e_05_failed_nearby_water_query_reports_error_never_no_lakes() -> None:
    """Failed Overpass query for nearby water populates nearby_water_error and never hides the failure."""
    from app.models.schemas import DatumStatus, ProjectLocation

    loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text="WGS84",
        point=_KOKAPET,
        precision_radius_km=0.001,
        quote_verified=True,
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="Busy"))
    ) as client:
        items, err = resolve_nearby_water(loc, {1: "Page 1 text"}, http_client=client)

    assert items == []
    assert err is not None and len(err) > 0
    assert not _water_name_mentioned_on_page("Osman Sagar Lake", "Approach via Osman Sagar Road.")
    assert _water_name_mentioned_on_page("Osman Sagar Lake", "The project lies near Osman Sagar Lake.")
