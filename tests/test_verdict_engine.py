"""Offline unit tests for Block 7 Pre-Verdict Grounding Gate & Conservative Verdict Engine."""

import pytest

from app.models.contracts import ClaimResolutionResult, QuoteVerificationResult, ResolvedFeatureCandidate
from app.models.gemini_schemas import GeminiClaimCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceBasis,
    DistanceOperator,
    EvidenceConfidence,
    GeometryFidelity,
    LatLng,
    MeasurementReference,
    ProjectLocation,
    SourceMeasurement,
    SourceTier,
    Verdict,
)
from app.services.quote_verifier import VerifiedClaimCandidate
from app.services.verdict_engine import evaluate_claim

_DEFAULT_QUOTE = "Rampur Railway Station is 5 km from the project site."
_R_PREC = 0.02


def _project(
    *,
    status: str = "exact_point",
    datum: DatumStatus = DatumStatus.WGS84_EXPLICIT,
    datum_text: str | None = "WGS84",
) -> ProjectLocation:
    return ProjectLocation(
        status=status,  # type: ignore[arg-type]
        datum_status=datum,
        datum_stated_text=datum_text,
        precision_radius_km=_R_PREC if status == "exact_point" else None,
        point=LatLng(lat=17.385, lng=78.4867) if status == "exact_point" else None,
        quote_verified=True,
    )


def _vclaim(
    *,
    feature_name: str = "Rampur Railway Station",
    category: ClaimCategory = ClaimCategory.TRANSPORT_INFRA,
    operator: DistanceOperator = DistanceOperator.EXACT,
    claimed_km: float | None = 5.0,
    claimed_max_km: float | None = None,
    basis: DistanceBasis = DistanceBasis.UNSPECIFIED,
    ref: MeasurementReference = MeasurementReference.UNSPECIFIED,
    quote: str = _DEFAULT_QUOTE,
    quote_verified: bool = True,
) -> VerifiedClaimCandidate:
    return VerifiedClaimCandidate(
        candidate=GeminiClaimCandidate(
            category=category,
            feature_name=feature_name,
            claimed_text_summary=quote,
            operator=operator,
            claimed_distance_km=claimed_km,
            claimed_distance_max_km=claimed_max_km,
            distance_basis=basis,
            stated_measurement_reference=ref,
            gemini_reported_page=1,
            exact_quote=quote,
        ),
        verification=QuoteVerificationResult(
            gemini_reported_page=1,
            matched_pdf_page=1 if quote_verified else None,
            quote_verified=quote_verified,
            quote_match_method="exact" if quote_verified else "failed",
            page_mismatch=False,
            context_snippet=quote if quote_verified else None,
        ),
    )


def _meas(
    d_km: float | None,
    *,
    source_name: str = "OpenStreetMap (Overpass)",
    tier: SourceTier = SourceTier.OPEN_COMMUNITY,
    completeness: str = "incomplete_or_crowdsourced",
    fidelity: GeometryFidelity = GeometryFidelity.EXACT_POINT_FACILITY,
    geom_type: str = "point",
    name: str = "Rampur",
) -> SourceMeasurement:
    d_min = max(0.0, d_km - _R_PREC) if d_km is not None else None
    d_max = (d_km + _R_PREC) if d_km is not None else None
    return SourceMeasurement(
        source_name=source_name,
        source_tier=tier,
        geometry_fidelity=fidelity,
        source_completeness=completeness,  # type: ignore[arg-type]
        feature_matched_name=name,
        geometry_type=geom_type,  # type: ignore[arg-type]
        geodesic_km=d_km,
        d_min_km=d_min,
        d_max_km=d_max,
        project_point=LatLng(lat=17.385, lng=78.4867),
        feature_point=LatLng(lat=17.43, lng=78.50) if geom_type != "line" else None,
        retrieved_at_utc="2026-12-28T12:00:00Z",
    )


def _found_res() -> ClaimResolutionResult:
    return ClaimResolutionResult(
        status="found",
        searched_radius_km=25.0,
        candidates=[
            ResolvedFeatureCandidate(
                source_name="OpenStreetMap (Overpass)",
                source_tier=SourceTier.OPEN_COMMUNITY,
                geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
                source_completeness="incomplete_or_crowdsourced",
                feature_matched_name="Rampur",
                geometry_type="point",
                point=LatLng(lat=17.43, lng=78.50),
                retrieved_at_utc="2026-12-28T12:00:00Z",
            )
        ],
    )


# --- Tests 1–15: Core Verdict Rules ---


def test_01_osm_consistent_open_community_agreement() -> None:
    res = evaluate_claim("c1", _vclaim(), _project(), _found_res(), [_meas(5.2)], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CONSISTENT
    assert res.evidence_confidence == EvidenceConfidence.OPEN_COMMUNITY_AGREEMENT
    assert res.reason_code == "MEASURED_WITHIN_TOLERANCE"
    assert "Agrees with OpenStreetMap, measured to the point." in res.explanation
    assert "This is community map data, not an official survey." in res.explanation


def test_01b_official_consistent_official_verified() -> None:
    off = _meas(5.2, source_name="Official Indian Railways", tier=SourceTier.OFFICIAL, completeness="complete_register")
    res = evaluate_claim("c1b", _vclaim(), _project(), _found_res(), [off], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CONSISTENT
    assert res.evidence_confidence == EvidenceConfidence.OFFICIAL_VERIFIED
    assert res.reason_code == "MEASURED_WITHIN_TOLERANCE"
    assert res.rule_applied == "RULE_14"


def test_02_osm_only_disagrees_gives_cannot_verify_rule_16() -> None:
    res = evaluate_claim("c2", _vclaim(), _project(), _found_res(), [_meas(7.0)], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CANNOT_VERIFY
    assert res.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"
    assert res.rule_applied == "RULE_16"
    assert res.evidence_confidence == EvidenceConfidence.INSUFFICIENT_OR_UNCERTAIN
    for banned in ("false", "wrong", "misleading", "lie"):
        assert banned not in res.explanation.lower()


def test_03_official_source_disagrees_gives_inconsistent() -> None:
    off = _meas(7.0, source_name="Official Indian Railways", tier=SourceTier.OFFICIAL, completeness="complete_register")
    res = evaluate_claim("c3", _vclaim(), _project(), _found_res(), [off], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.INCONSISTENT
    assert res.evidence_confidence == EvidenceConfidence.OFFICIAL_VERIFIED
    assert res.reason_code == "ALL_SOURCES_DISAGREE_WITH_OFFICIAL"


def test_04_official_and_osm_disagree_gives_sources_disagree() -> None:
    off = _meas(5.2, source_name="Official Indian Railways", tier=SourceTier.OFFICIAL)
    osm = _meas(7.0, source_name="OpenStreetMap (Overpass)", tier=SourceTier.OPEN_COMMUNITY)
    res = evaluate_claim("c4", _vclaim(), _project(), _found_res(), [off, osm], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CANNOT_VERIFY
    assert res.reason_code == "SOURCES_DISAGREE"
    assert res.rule_applied == "RULE_13"


def test_05_precision_interval_straddles_tolerance() -> None:
    res = evaluate_claim("c5", _vclaim(), _project(), _found_res(), [_meas(5.49)], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CANNOT_VERIFY
    assert res.reason_code == "PRECISION_INTERVAL_STRADDLES_TOLERANCE"


def test_06_within_5_km_consistent_too_close_and_rule_16() -> None:
    q = "Rampur Railway Station is within 5 km of the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c6a", vc, _project(), _found_res(), [_meas(4.4)], q).verdict == Verdict.CONSISTENT
    r_close = evaluate_claim("c6b", vc, _project(), _found_res(), [_meas(4.8)], q)
    assert r_close.verdict == Verdict.CANNOT_VERIFY and r_close.reason_code == "TOO_CLOSE_TO_CALL"
    r_out = evaluate_claim("c6c", vc, _project(), _found_res(), [_meas(5.6)], q)
    assert r_out.verdict == Verdict.CANNOT_VERIFY and r_out.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"


def test_07_more_than_10_km_consistent_and_too_close() -> None:
    q = "Rampur Railway Station is more than 10 km from the project site."
    vc = _vclaim(operator=DistanceOperator.BEYOND, claimed_km=10.0, quote=q)
    assert evaluate_claim("c7a", vc, _project(), _found_res(), [_meas(10.6)], q).verdict == Verdict.CONSISTENT
    r_close = evaluate_claim("c7b", vc, _project(), _found_res(), [_meas(10.2)], q)
    assert r_close.verdict == Verdict.CANNOT_VERIFY and r_close.reason_code == "TOO_CLOSE_TO_CALL"


def test_08_about_10_km_vs_exact_10_km() -> None:
    q_approx = "Rampur Railway Station is about 10 km from the project site."
    vc_approx = _vclaim(operator=DistanceOperator.APPROXIMATE, claimed_km=10.0, quote=q_approx)
    assert evaluate_claim("c8a", vc_approx, _project(), _found_res(), [_meas(12.0)], q_approx).verdict == Verdict.CONSISTENT

    q_exact = "Rampur Railway Station is 10 km from the project site."
    vc_exact = _vclaim(operator=DistanceOperator.EXACT, claimed_km=10.0, quote=q_exact)
    r_exact = evaluate_claim("c8b", vc_exact, _project(), _found_res(), [_meas(12.0)], q_exact)
    assert r_exact.verdict == Verdict.CANNOT_VERIFY and r_exact.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"


def test_09_range_5_to_10_km_consistent() -> None:
    q = "Rampur Railway Station is 5 to 10 km from the project site."
    vc = _vclaim(operator=DistanceOperator.RANGE, claimed_km=5.0, claimed_max_km=10.0, quote=q)
    res = evaluate_claim("c9", vc, _project(), _found_res(), [_meas(10.4)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_10_road_distance_incomparable_rule_16_and_official_inconsistent() -> None:
    q = "Rampur Railway Station is 5 km by road from the project site."
    vc = _vclaim(basis=DistanceBasis.ROAD, claimed_km=5.0, quote=q)

    r4 = evaluate_claim("c10a", vc, _project(), _found_res(), [_meas(4.0)], q)
    assert r4.verdict == Verdict.CANNOT_VERIFY and r4.reason_code == "ROAD_DISTANCE_NOT_DIRECTLY_COMPARABLE"

    r7_osm = evaluate_claim("c10b", vc, _project(), _found_res(), [_meas(7.0)], q)
    assert r7_osm.verdict == Verdict.CANNOT_VERIFY and r7_osm.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"

    off = _meas(7.0, source_name="Official Survey", tier=SourceTier.OFFICIAL)
    r7_off = evaluate_claim("c10c", vc, _project(), _found_res(), [off], q)
    assert r7_off.verdict == Verdict.INCONSISTENT


def test_11_two_osm_stations_conflicting_outcomes_ambiguous() -> None:
    res = evaluate_claim("c11", _vclaim(), _project(), _found_res(), [_meas(5.1), _meas(18.0)], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CANNOT_VERIFY and res.reason_code == "AMBIGUOUS_FEATURE_MATCH"


def test_12_exact_plus_area_same_name_ambiguous() -> None:
    m_exact = _meas(5.1)
    m_area = _meas(None, fidelity=GeometryFidelity.APPROXIMATE_POLYGON, geom_type="polygon")
    res = evaluate_claim("c12", _vclaim(), _project(), _found_res(), [m_exact, m_area], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CANNOT_VERIFY and res.reason_code == "AMBIGUOUS_FEATURE_MATCH"


def test_13_rule_9_river_sanctuary_and_village_codes() -> None:
    q_riv = "Musi River is 5 km from the project site."
    r_riv = evaluate_claim(
        "c13a",
        _vclaim(feature_name="Musi River", category=ClaimCategory.WATER_BODY, quote=q_riv),
        _project(),
        _found_res(),
        [_meas(None, fidelity=GeometryFidelity.LINE_FEATURE, geom_type="line")],
        q_riv,
    )
    assert r_riv.reason_code == "LINE_GEOMETRY_DEFERRED"

    q_sanc = "KBR Sanctuary is 5 km from the project site."
    r_sanc = evaluate_claim(
        "c13b",
        _vclaim(feature_name="KBR Sanctuary", category=ClaimCategory.WILDLIFE_SANCTUARY, quote=q_sanc),
        _project(),
        _found_res(),
        [_meas(None, fidelity=GeometryFidelity.APPROXIMATE_POLYGON, geom_type="polygon")],
        q_sanc,
    )
    assert r_sanc.reason_code == "POLYGON_GEOMETRY_DEFERRED"

    q_vil = "Kothur Village is 5 km from the project site."
    r_vil = evaluate_claim(
        "c13c",
        _vclaim(feature_name="Kothur Village", category=ClaimCategory.SETTLEMENT, quote=q_vil),
        _project(),
        _found_res(),
        [_meas(None, fidelity=GeometryFidelity.CENTROID_ONLY, geom_type="point")],
        q_vil,
    )
    assert r_vil.reason_code == "CENTROID_APPROXIMATION_INSUFFICIENT"


def test_14_remaining_rules_1_to_7_10_and_precedence() -> None:
    # Rule 1 beats Rule 2 when both apply
    r1 = evaluate_claim("r1", _vclaim(quote_verified=False), _project(status="uncertain"), _found_res(), [], _DEFAULT_QUOTE)
    assert r1.reason_code == "QUOTE_NOT_VERIFIED" and r1.rule_applied == "RULE_01"

    # Rule 2: PROJECT_LOCATION_UNCERTAIN
    assert evaluate_claim("r2", _vclaim(), _project(status="uncertain"), _found_res(), [], _DEFAULT_QUOTE).reason_code == "PROJECT_LOCATION_UNCERTAIN"

    # Rule 3: POLYGON_OR_RANGE_GEOMETRY_DEFERRED
    assert evaluate_claim("r3", _vclaim(), _project(status="polygon_or_range_deferred"), _found_res(), [], _DEFAULT_QUOTE).reason_code == "POLYGON_OR_RANGE_GEOMETRY_DEFERRED"

    # Rule 4: DATUM_NOT_STATED (outside India under ADR-06) & NON_WGS84_DATUM_UNSUPPORTED
    outside_india_loc = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.NOT_STATED,
        point=LatLng(lat=51.5000, lng=-0.1200),
        coordinate_precision_radius_km=0.001,
        quote_verified=True,
    )
    assert evaluate_claim("r4a", _vclaim(), outside_india_loc, _found_res(), [], _DEFAULT_QUOTE).reason_code == "DATUM_NOT_STATED"
    assert evaluate_claim("r4b", _vclaim(), _project(datum=DatumStatus.NON_WGS84_STATED, datum_text="Everest 1956"), _found_res(), [], _DEFAULT_QUOTE).reason_code == "NON_WGS84_DATUM_UNSUPPORTED"

    # Rule 5: NO_NUMERIC_CLAIM (None or range missing upper value)
    assert evaluate_claim("r5a", _vclaim(claimed_km=None), _project(), _found_res(), [], _DEFAULT_QUOTE).reason_code == "NO_NUMERIC_CLAIM"
    assert evaluate_claim("r5b", _vclaim(operator=DistanceOperator.RANGE, claimed_km=5.0, claimed_max_km=None), _project(), _found_res(), [], _DEFAULT_QUOTE).reason_code == "NO_NUMERIC_CLAIM"

    # Rule 6: NONE_WITHIN
    assert evaluate_claim("r6", _vclaim(operator=DistanceOperator.NONE_WITHIN, claimed_km=10.0), _project(), _found_res(), [], _DEFAULT_QUOTE).reason_code == "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES"

    # Rule 7: OSM_UNAVAILABLE, FEATURE_TYPE_NOT_SUPPORTED, FEATURE_NOT_FOUND
    res_unavail = ClaimResolutionResult(status="osm_unavailable", searched_radius_km=25.0, message="Overpass timed out.")
    assert evaluate_claim("r7a", _vclaim(), _project(), res_unavail, [], _DEFAULT_QUOTE).reason_code == "OSM_UNAVAILABLE"

    res_skip = ClaimResolutionResult(status="skipped", message="Unsupported feature type.")
    assert evaluate_claim("r7b", _vclaim(), _project(), res_skip, [], _DEFAULT_QUOTE).reason_code == "FEATURE_TYPE_NOT_SUPPORTED"

    res_nf = ClaimResolutionResult(
        status="not_found",
        searched_radius_km=25.0,
        message="No matching OpenStreetMap feature found within 25.0 km; absence from OpenStreetMap does not prove real-world absence.",
    )
    r7c = evaluate_claim("r7c", _vclaim(), _project(), res_nf, [], _DEFAULT_QUOTE)
    assert r7c.reason_code == "FEATURE_NOT_FOUND"
    assert "25.0 km" in r7c.explanation and "absence from OpenStreetMap does not prove" in r7c.explanation

    # Rule 10: REFERENCE_POINT_COORDINATES_MISSING & BOUNDARY_GEOMETRY_DEFERRED
    assert evaluate_claim("r10a", _vclaim(ref=MeasurementReference.PROJECT_ENTRANCE_OR_REF_POINT), _project(), _found_res(), [_meas(5.0)], _DEFAULT_QUOTE).reason_code == "REFERENCE_POINT_COORDINATES_MISSING"
    q_bnd = "Rampur Railway Station is 5 km from the project boundary."
    assert evaluate_claim("r10b", _vclaim(quote=q_bnd), _project(), _found_res(), [_meas(5.0)], q_bnd).reason_code == "BOUNDARY_GEOMETRY_DEFERRED"


def test_15_ahmedabad_station_rule_16_shows_both_distances() -> None:
    q = "Nearest Railway Station Ahmedabad Railway Station : 6.8 km towards SW"
    vc = _vclaim(feature_name="Ahmedabad Railway Station", claimed_km=6.8, quote=q)
    res = evaluate_claim("c15", vc, _project(), _found_res(), [_meas(5.63, name="Ahmedabad")], q)
    assert res.verdict == Verdict.CANNOT_VERIFY
    assert res.reason_code == "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE"
    assert "6.8" in res.explanation and "5.63" in res.explanation


# --- Tests 16–23: Must give CLAIM_NOT_SUPPORTED_BY_QUOTE even when d matches ---


def test_16_claimed_8km_when_quote_says_5km() -> None:
    res = evaluate_claim("c16", _vclaim(claimed_km=8.0), _project(), _found_res(), [_meas(8.0)], _DEFAULT_QUOTE)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_17_wrong_feature_name_against_default_quote() -> None:
    res = evaluate_claim("c17", _vclaim(feature_name="Kazipet Railway Station"), _project(), _found_res(), [_meas(5.0)], _DEFAULT_QUOTE)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_18_clipped_range_quote_starting_at_upper_bound() -> None:
    page = "5 to 10 km from the project site is Rampur Railway Station."
    quote = "10 km from the project site is Rampur Railway Station."
    vc = _vclaim(claimed_km=10.0, quote=quote)
    res = evaluate_claim("c18", vc, _project(), _found_res(), [_meas(10.0)], page)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_19_negated_within_quote_fails_grounding() -> None:
    q = "Rampur Railway Station is not within 5 km of the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    res = evaluate_claim("c19", vc, _project(), _found_res(), [_meas(4.0)], q)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_20_respectively_multiple_distances_fails_grounding() -> None:
    q = "Waria and Durgapur Railway Station are 1 km and 6 km respectively from the project site."
    vc = _vclaim(feature_name="Durgapur Railway Station", claimed_km=1.0, quote=q)
    res = evaluate_claim("c20", vc, _project(), _found_res(), [_meas(1.0)], q)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_21_non_project_starting_point_from_kothur_village_fails() -> None:
    q = "Rampur Railway Station is 5 km from Kothur village."
    vc = _vclaim(claimed_km=5.0, quote=q)
    res = evaluate_claim("c21", vc, _project(), _found_res(), [_meas(5.0)], q)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_22_missing_type_word_in_quote_fails() -> None:
    q = "Rampur is 5 km from the project site."
    vc = _vclaim(feature_name="Rampur Railway Station", claimed_km=5.0, quote=q)
    res = evaluate_claim("c22", vc, _project(), _found_res(), [_meas(5.0)], q)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_23_operator_mismatch_within_vs_more_than_fails() -> None:
    q = "Rampur Railway Station is more than 5 km from the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    res = evaluate_claim("c23", vc, _project(), _found_res(), [_meas(4.0)], q)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


# --- Tests 24–27: Must stay supported (Consistent when d matches) ---


def test_24_500_metres_converts_to_0_5_km_consistent() -> None:
    q = "Rampur School is 500 m from the project site."
    vc = _vclaim(feature_name="Rampur School", category=ClaimCategory.SCHOOL_INSTITUTION, claimed_km=0.5, quote=q)
    res = evaluate_claim("c24", vc, _project(), _found_res(), [_meas(0.5)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_25_survey_no_45_not_negation_and_from_feature_name_allowed() -> None:
    q = "Project site at Survey No. 45 is 5 km from Rampur Railway Station."
    vc = _vclaim(claimed_km=5.0, quote=q)
    res = evaluate_claim("c25", vc, _project(), _found_res(), [_meas(5.0)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_26_two_separate_clauses_with_distinct_features_and_distances() -> None:
    q = "Rampur Railway Station is 5 km, Kazipet Railway Station is 12 km from the project site."
    vc = _vclaim(feature_name="Rampur Railway Station", claimed_km=5.0, quote=q)
    res = evaluate_claim("c26", vc, _project(), _found_res(), [_meas(5.0)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_27_gemini_project_area_normalized_to_unspecified_when_quote_says_site() -> None:
    vc = _vclaim(ref=MeasurementReference.PROJECT_AREA, quote=_DEFAULT_QUOTE)
    res = evaluate_claim("c27", vc, _project(), _found_res(), [_meas(5.0)], _DEFAULT_QUOTE)
    assert res.verdict == Verdict.CONSISTENT
    assert res.validated_measurement_reference == MeasurementReference.UNSPECIFIED


# --- Block 7 Patch Tests (28–46) ---


def test_28_approx_with_dot_is_approximate() -> None:
    q = "Rampur Railway Station is approx. 10 km from the project site."
    vc = _vclaim(claimed_km=10.0, quote=q)
    res = evaluate_claim("c28", vc, _project(), _found_res(), [_meas(12.0)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_29_approx_parenthetical_after_distance() -> None:
    q = "Rampur Railway Station is 10 km (approx.) from the project site."
    vc = _vclaim(claimed_km=10.0, quote=q)
    res = evaluate_claim("c29", vc, _project(), _found_res(), [_meas(12.0)], q)
    assert res.verdict == Verdict.CONSISTENT


def test_30_within_radius_of_and_upto() -> None:
    q1 = "Rampur Railway Station is within a radius of 5 km of the project site."
    vc1 = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q1)
    assert evaluate_claim("c30a", vc1, _project(), _found_res(), [_meas(4.4)], q1).verdict == Verdict.CONSISTENT

    q2 = "Rampur Railway Station is upto 5 km from the project site."
    vc2 = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q2)
    assert evaluate_claim("c30b", vc2, _project(), _found_res(), [_meas(4.4)], q2).verdict == Verdict.CONSISTENT


def test_31_not_more_than_is_within_not_negation() -> None:
    q = "Rampur Railway Station is not more than 5 km from the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c31", vc, _project(), _found_res(), [_meas(4.4)], q).verdict == Verdict.CONSISTENT


def test_32_not_less_than_is_beyond_not_negation() -> None:
    q = "Rampur Railway Station is not less than 10 km from the project site."
    vc = _vclaim(operator=DistanceOperator.BEYOND, claimed_km=10.0, quote=q)
    assert evaluate_claim("c32", vc, _project(), _found_res(), [_meas(10.6)], q).verdict == Verdict.CONSISTENT


def test_33_thousands_comma_1500_m_and_rejects_500_m_substring() -> None:
    q = "Rampur Railway Station is 1,500 m from the project site."
    vc_ok = _vclaim(claimed_km=1.5, quote=q)
    assert evaluate_claim("c33a", vc_ok, _project(), _found_res(), [_meas(1.5)], q).verdict == Verdict.CONSISTENT

    vc_bad = _vclaim(claimed_km=0.5, quote=q)
    assert evaluate_claim("c33b", vc_bad, _project(), _found_res(), [_meas(0.5)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_34_quote_ending_with_distance_uses_page_words_after_for_from_project_site() -> None:
    q = "Rampur Railway Station is 5 km"
    page = "Rampur Railway Station is 5 km from the project site."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c34", vc, _project(), _found_res(), [_meas(5.0)], page).verdict == Verdict.CONSISTENT


def test_35_approximate_road_uses_approximate_tolerance() -> None:
    q = "Rampur Railway Station is about 10 km by road from the project site."
    vc = _vclaim(operator=DistanceOperator.APPROXIMATE, basis=DistanceBasis.ROAD, claimed_km=10.0, quote=q)
    off = _meas(11.5, source_name="Official Survey", tier=SourceTier.OFFICIAL)
    res = evaluate_claim("c35", vc, _project(), _found_res(), [off], q)
    assert res.reason_code == "ROAD_DISTANCE_NOT_DIRECTLY_COMPARABLE"


def test_36_rule_8_ambiguity_runs_before_rule_10_boundary() -> None:
    q = "Rampur Railway Station is 5 km from the project boundary."
    vc = _vclaim(claimed_km=5.0, quote=q)
    res = evaluate_claim("c36", vc, _project(), _found_res(), [_meas(5.1), _meas(18.0)], q)
    assert res.reason_code == "AMBIGUOUS_FEATURE_MATCH"


def test_37_rly_dot_does_not_disable_negation_check() -> None:
    q = "Rampur Rly. Station is not within 5 km of the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c37", vc, _project(), _found_res(), [_meas(4.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_38_within_5_km_of_kothur_village_rejected() -> None:
    q = "Rampur Railway Station is within 5 km of Kothur village."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c38", vc, _project(), _found_res(), [_meas(4.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_39_from_kothur_village_before_distance_rejected() -> None:
    q = "The distance of Rampur Railway Station from Kothur village is 5 km."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c39", vc, _project(), _found_res(), [_meas(5.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_40_from_named_hyderabad_airport_rejected() -> None:
    q = "Rampur Railway Station is 5 km from Hyderabad Airport."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c40", vc, _project(), _found_res(), [_meas(5.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_41_from_rampur_village_not_accepted_as_rampur_railway_station() -> None:
    q = "Rampur Railway Station is 5 km from Rampur village."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c41", vc, _project(), _found_res(), [_meas(5.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_42_kothur_village_is_5_km_from_rampur_railway_station_rejected() -> None:
    q = "Kothur village is 5 km from Rampur Railway Station."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c42", vc, _project(), _found_res(), [_meas(5.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_43_quote_ending_with_distance_clipped_before_from_kothur_village() -> None:
    q = "Rampur Railway Station is 5 km"
    page = "Rampur Railway Station is 5 km from Kothur village."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c43", vc, _project(), _found_res(), [_meas(5.0)], page).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_44_clipped_range_with_unit_5_km_to_10_km() -> None:
    page = "5 km to 10 km from the project site is Rampur Railway Station."
    q = "10 km from the project site is Rampur Railway Station."
    vc = _vclaim(claimed_km=10.0, quote=q)
    assert evaluate_claim("c44", vc, _project(), _found_res(), [_meas(10.0)], page).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_45_clipped_operator_more_than_before_quote() -> None:
    page = "More than 5 km from the project site is Rampur Railway Station."
    q = "5 km from the project site is Rampur Railway Station."
    vc = _vclaim(claimed_km=5.0, quote=q)
    assert evaluate_claim("c45", vc, _project(), _found_res(), [_meas(5.0)], page).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_46_missing_matched_page_text_fails_grounding() -> None:
    res = evaluate_claim("c46", _vclaim(), _project(), _found_res(), [_meas(5.0)], None)
    assert res.reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


# --- Block 7 Last Small Fix Tests (47–57) ---


def test_47_no_space_unit_5km_500m_and_5_to_10km_range() -> None:
    q1 = "Rampur Railway Station is 5km from the project site."
    assert evaluate_claim("c47a", _vclaim(claimed_km=5.0, quote=q1), _project(), _found_res(), [_meas(5.0)], q1).verdict == Verdict.CONSISTENT

    q2 = "Rampur Railway Station is 500m from the project site."
    assert evaluate_claim("c47b", _vclaim(claimed_km=0.5, quote=q2), _project(), _found_res(), [_meas(0.5)], q2).verdict == Verdict.CONSISTENT

    q3 = "Rampur Railway Station is 5-10km from the project site."
    vc3 = _vclaim(operator=DistanceOperator.RANGE, claimed_km=5.0, claimed_max_km=10.0, quote=q3)
    assert evaluate_claim("c47c", vc3, _project(), _found_res(), [_meas(8.0)], q3).verdict == Verdict.CONSISTENT


def test_48_approx_dot_no_space_before_10_km() -> None:
    q = "Rampur Railway Station is approx.10 km from the project site."
    assert evaluate_claim("c48", _vclaim(claimed_km=10.0, quote=q), _project(), _found_res(), [_meas(12.0)], q).verdict == Verdict.CONSISTENT


def test_49_from_project_site_to_feature_ends_x_at_to() -> None:
    q = "The distance from the project site to Rampur Railway Station is 5 km."
    assert evaluate_claim("c49", _vclaim(claimed_km=5.0, quote=q), _project(), _found_res(), [_meas(5.0)], q).verdict == Verdict.CONSISTENT


def test_50_within_5_km_radius_of_project_site() -> None:
    q = "Rampur Railway Station is within 5 km radius of the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c50", vc, _project(), _found_res(), [_meas(4.4)], q).verdict == Verdict.CONSISTENT


def test_51_5_km_north_of_project_site() -> None:
    q = "Rampur Railway Station is 5 km north of the project site."
    assert evaluate_claim("c51", _vclaim(claimed_km=5.0, quote=q), _project(), _found_res(), [_meas(5.0)], q).verdict == Verdict.CONSISTENT


def test_52_within_5_km_radius_of_kothur_village_rejected() -> None:
    q = "Rampur Railway Station is within 5 km radius of Kothur village."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c52", vc, _project(), _found_res(), [_meas(4.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_53_compass_of_kothur_village_rejected() -> None:
    q1 = "Rampur Railway Station is 5 km north-west of Kothur village."
    assert evaluate_claim("c53a", _vclaim(claimed_km=5.0, quote=q1), _project(), _found_res(), [_meas(5.0)], q1).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"

    q2 = "Rampur Railway Station is 5 km to the south of Kothur village."
    assert evaluate_claim("c53b", _vclaim(claimed_km=5.0, quote=q2), _project(), _found_res(), [_meas(5.0)], q2).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_54_negation_inside_second_clause_of_multi_distance_quote() -> None:
    q = "Kazipet Railway Station is within 5 km of the project site, Rampur Railway Station is not within 5 km of the project site."
    vc = _vclaim(operator=DistanceOperator.WITHIN, claimed_km=5.0, quote=q)
    assert evaluate_claim("c54", vc, _project(), _found_res(), [_meas(4.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_55_quote_ending_with_from_reads_x_from_page() -> None:
    q = "Rampur Railway Station is 5 km from"
    page = "Rampur Railway Station is 5 km from Kothur village."
    assert evaluate_claim("c55", _vclaim(claimed_km=5.0, quote=q), _project(), _found_res(), [_meas(5.0)], page).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_56_quote_ending_with_compass_word_reads_of_x_from_page() -> None:
    q = "Rampur Railway Station is 5 km north"
    page = "Rampur Railway Station is 5 km north of Kothur village."
    assert evaluate_claim("c56", _vclaim(claimed_km=5.0, quote=q), _project(), _found_res(), [_meas(5.0)], page).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_57_leading_dot_point_five_km_never_read_as_5_km() -> None:
    q = "Rampur Railway Station is .5 km from the project site."
    assert evaluate_claim("c57", _vclaim(claimed_km=5.0, quote=q), _project(), _found_res(), [_meas(5.0)], q).reason_code == "CLAIM_NOT_SUPPORTED_BY_QUOTE"


def test_58_unsupported_aerial_downgraded_to_unspecified_and_explicit_aerial_kept() -> None:
    # Unstated basis with Gemini distance_basis='aerial' -> UNSPECIFIED
    q_beliatore = "Beliatore Reserve Forest is about 7.5 Km towards Southern side"
    vc_beliatore = _vclaim(
        feature_name="Beliatore Reserve Forest",
        category=ClaimCategory.FOREST_PROTECTED_AREA,
        operator=DistanceOperator.APPROXIMATE,
        claimed_km=7.5,
        basis=DistanceBasis.AERIAL,
        quote=q_beliatore,
    )
    res_beliatore = evaluate_claim(
        "c58a", vc_beliatore, _project(datum=DatumStatus.NOT_STATED), _found_res(), [], q_beliatore
    )
    assert res_beliatore.distance_basis == DistanceBasis.UNSPECIFIED
    # ADR-06: India NOT_STATED proceeds past Rule 4 (with empty measurements -> FEATURE_NOT_FOUND)
    assert res_beliatore.reason_code == "FEATURE_NOT_FOUND"

    # Explicit aerial wording -> stays AERIAL
    q_explicit = "Durgapur Railway Station is located at an aerial distance of about 6 km from the project site."
    vc_explicit = _vclaim(
        feature_name="Durgapur Railway Station",
        operator=DistanceOperator.APPROXIMATE,
        claimed_km=6.0,
        basis=DistanceBasis.AERIAL,
        quote=q_explicit,
    )
    res_explicit = evaluate_claim(
        "c58b", vc_explicit, _project(), _found_res(), [_meas(6.01)], q_explicit
    )
    assert res_explicit.distance_basis == DistanceBasis.AERIAL
    assert res_explicit.verdict == Verdict.CONSISTENT

    # 'aerial survey' does not count -> UNSPECIFIED
    q_survey = "Based on the aerial survey, Rampur Railway Station is 5 km from the project site."
    vc_survey = _vclaim(basis=DistanceBasis.AERIAL, quote=q_survey)
    res_survey = evaluate_claim("c58c", vc_survey, _project(), _found_res(), [_meas(5.0)], q_survey)
    assert res_survey.distance_basis == DistanceBasis.UNSPECIFIED
    assert res_survey.verdict == Verdict.CONSISTENT

    # none_within claim without aerial wording -> UNSPECIFIED
    q_none = "No National Park is located within 10 km of the project site."
    vc_none = _vclaim(
        feature_name="National Park",
        category=ClaimCategory.WILDLIFE_SANCTUARY,
        operator=DistanceOperator.NONE_WITHIN,
        claimed_km=10.0,
        basis=DistanceBasis.AERIAL,
        quote=q_none,
    )
    res_none = evaluate_claim("c58d", vc_none, _project(), _found_res(), [], q_none)
    assert res_none.distance_basis == DistanceBasis.UNSPECIFIED
    assert res_none.reason_code == "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES"

    # Unverified quote (even if quote text says 'aerial') -> UNSPECIFIED
    vc_unver = _vclaim(basis=DistanceBasis.AERIAL, quote=q_explicit, quote_verified=False)
    res_unver = evaluate_claim("c58e", vc_unver, _project(), _found_res(), [], None)
    assert res_unver.distance_basis == DistanceBasis.UNSPECIFIED
    assert res_unver.reason_code == "QUOTE_NOT_VERIFIED"
