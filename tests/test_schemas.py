"""Tests for Pydantic v2 schemas, structural validators, Gemini JSON schema, and stage contracts."""

import pytest
from pydantic import ValidationError

from app.models import (
    AnalysisSummary,
    ClaimCategory,
    DistanceBasis,
    DistanceOperator,
    DocumentCoverage,
    EvidenceConfidence,
    ExtractedPdfDocument,
    GeminiCallTelemetry,
    GeminiClaimCandidate,
    GeminiCoordinateCandidate,
    GeminiExtractionOutput,
    GeminiExtractionResult,
    GeometryFidelity,
    LatLng,
    MeasurementReference,
    ProjectLocation,
    QuoteVerificationResult,
    ResolvedFeatureCandidate,
    SourceMeasurement,
    SourceTier,
    Verdict,
    VerifiedClaim,
)


def _valid_coverage() -> DocumentCoverage:
    return DocumentCoverage(
        total_pages=100,
        selected_pages=[1, 2, 10, 34],
        selected_pages_count=4,
        unselected_pages_count=96,
        coverage_ratio=0.04,
        is_partial_analysis=True,
        selection_methodology="Deterministic keyword/coordinate scoring",
    )


def test_latlng_bounds() -> None:
    pt = LatLng(lat=17.385, lng=78.4867)
    assert pt.lat == 17.385
    with pytest.raises(ValidationError):
        LatLng(lat=91.0, lng=78.0)
    with pytest.raises(ValidationError):
        LatLng(lat=17.0, lng=181.0)


def test_document_coverage_invariants() -> None:
    cov = _valid_coverage()
    assert cov.is_partial_analysis is True

    # Mismatched count vs len(selected_pages)
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=10,
            selected_pages=[1, 2],
            selected_pages_count=3,
            unselected_pages_count=7,
            coverage_ratio=0.3,
            is_partial_analysis=True,
            selection_methodology="test",
        )

    # Duplicate page numbers
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=10,
            selected_pages=[1, 1],
            selected_pages_count=2,
            unselected_pages_count=8,
            coverage_ratio=0.2,
            is_partial_analysis=True,
            selection_methodology="test",
        )

    # Out-of-range page number
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=10,
            selected_pages=[1, 11],
            selected_pages_count=2,
            unselected_pages_count=8,
            coverage_ratio=0.2,
            is_partial_analysis=True,
            selection_methodology="test",
        )

    # Wrong is_partial_analysis when all pages selected and none truncated
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=2,
            selected_pages=[1, 2],
            selected_pages_count=2,
            unselected_pages_count=0,
            coverage_ratio=1.0,
            is_partial_analysis=True,
            selection_methodology="test",
        )


def test_document_coverage_truncated_pages_invariants() -> None:
    # Backward compatibility: omitting truncated_pages defaults to []
    cov_default = _valid_coverage()
    assert cov_default.truncated_pages == []

    # Valid single-page PDF with truncated content: unselected=0, truncated=[1], is_partial=True
    cov_trunc = DocumentCoverage(
        total_pages=1,
        selected_pages=[1],
        selected_pages_count=1,
        unselected_pages_count=0,
        truncated_pages=[1],
        coverage_ratio=1.0,
        is_partial_analysis=True,
        selection_methodology="test",
    )
    assert cov_trunc.truncated_pages == [1]
    assert cov_trunc.unselected_pages_count == 0
    assert cov_trunc.is_partial_analysis is True

    # Must reject is_partial_analysis=False when truncated_pages is non-empty
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=1,
            selected_pages=[1],
            selected_pages_count=1,
            unselected_pages_count=0,
            truncated_pages=[1],
            coverage_ratio=1.0,
            is_partial_analysis=False,
            selection_methodology="test",
        )

    # Reject duplicate truncated page numbers
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=2,
            selected_pages=[1, 2],
            selected_pages_count=2,
            unselected_pages_count=0,
            truncated_pages=[1, 1],
            coverage_ratio=1.0,
            is_partial_analysis=True,
            selection_methodology="test",
        )

    # Reject unsorted truncated page numbers
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=3,
            selected_pages=[1, 2, 3],
            selected_pages_count=3,
            unselected_pages_count=0,
            truncated_pages=[3, 1],
            coverage_ratio=1.0,
            is_partial_analysis=True,
            selection_methodology="test",
        )

    # Reject truncated page not present in selected_pages
    with pytest.raises(ValidationError):
        DocumentCoverage(
            total_pages=3,
            selected_pages=[1, 2],
            selected_pages_count=2,
            unselected_pages_count=1,
            truncated_pages=[3],
            coverage_ratio=round(2 / 3, 6),
            is_partial_analysis=True,
            selection_methodology="test",
        )


def test_verified_claim_preserves_reported_and_matched_pages_independently() -> None:
    claim = VerifiedClaim(
        claim_id="c-1",
        category=ClaimCategory.TRANSPORT_INFRA,
        feature_name="Secunderabad Railway Station",
        claimed_text_summary="5 km from project",
        operator=DistanceOperator.EXACT,
        claimed_distance_km=5.0,
        distance_basis=DistanceBasis.AERIAL,
        stated_measurement_reference=MeasurementReference.PROJECT_CENTROID,
        validated_measurement_reference=MeasurementReference.PROJECT_CENTROID,
        gemini_reported_page=34,
        matched_pdf_page=35,
        page_mismatch=True,
        page_mismatch_warning="Gemini cited page 34, verified on page 35.",
        exact_quote="Secunderabad Railway Station is 5 km from the site.",
        quote_verified=True,
        quote_match_method="adjacent_page_normalized",
        verdict=Verdict.CANNOT_VERIFY,
        evidence_confidence=EvidenceConfidence.INSUFFICIENT_OR_UNCERTAIN,
        reason_code="DATUM_NOT_STATED",
        rule_applied="RULE_04",
        explanation="Datum not stated in EIA.",
        measurement_method="Deferred",
    )
    assert claim.gemini_reported_page == 34
    assert claim.matched_pdf_page == 35
    assert claim.page_mismatch is True

    # Must fail if page_mismatch flag disagrees with actual page numbers
    with pytest.raises(ValidationError):
        VerifiedClaim(**{**claim.model_dump(), "page_mismatch": False})

    # Must fail if quote_verified=False yet matched_pdf_page is provided
    with pytest.raises(ValidationError):
        VerifiedClaim(
            **{
                **claim.model_dump(),
                "quote_verified": False,
                "quote_match_method": "failed",
            }
        )


def test_source_measurement_bounds_validation() -> None:
    with pytest.raises(ValidationError):
        SourceMeasurement(
            source_name="OpenStreetMap",
            source_tier=SourceTier.OPEN_COMMUNITY,
            geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
            source_completeness="incomplete_or_crowdsourced",
            feature_matched_name="Test Station",
            geometry_type="point",
            geodesic_km=5.0,
            d_min_km=6.0,
            d_max_km=4.0,
            retrieved_at_utc="2026-12-28T09:00:00Z",
        )


def test_gemini_telemetry_enforces_store_false_and_normalizes_empty_id() -> None:
    telemetry = GeminiCallTelemetry(
        client_request_id="req-1",
        call_name="extract_claims",
        model="gemini-3.5-flash-lite",
        interaction_id="",
        api_status="completed",
        total_input_tokens=19,
        total_output_tokens=22,
        total_thought_tokens=0,
        total_tokens=41,
        latency_ms=750,
        status="success",
    )
    assert telemetry.store_enabled is False
    assert telemetry.interaction_id is None

    with pytest.raises(ValidationError):
        GeminiCallTelemetry(
            client_request_id="req-2",
            call_name="extract_claims",
            model="gemini-3.5-flash-lite",
            store_enabled=True,  # type: ignore[arg-type]
            latency_ms=100,
            status="success",
        )


def test_analysis_summary_count_invariants() -> None:
    with pytest.raises(ValidationError):
        AnalysisSummary(
            filename="sample.pdf",
            claims_extracted=3,
            quotes_verified=2,
            quotes_dropped=0,
            page_mismatches_count=0,
            consistent_count=1,
            inconsistent_count=0,
            cannot_verify_count=2,
        )


def test_gemini_extraction_output_json_schema_and_contracts() -> None:
    schema = GeminiExtractionOutput.model_json_schema()
    assert schema["type"] == "object"
    assert "coordinate_candidates" in schema["properties"]
    assert "claims" in schema["properties"]

    output = GeminiExtractionOutput(
        project_name="Sample Project",
        coordinate_candidates=[
            GeminiCoordinateCandidate(
                raw_coordinate_text="17°23'06\"N, 78°29'12\"E",
                datum_text="WGS84",
                gemini_reported_page=12,
                exact_quote="Project coordinates: 17°23'06\"N, 78°29'12\"E (WGS84).",
            )
        ],
        claims=[
            GeminiClaimCandidate(
                category=ClaimCategory.SCHOOL_INSTITUTION,
                feature_name="Govt High School",
                claimed_text_summary="2 km from site",
                operator=DistanceOperator.EXACT,
                claimed_distance_km=2.0,
                gemini_reported_page=15,
                exact_quote="Govt High School is located 2 km from the site.",
            )
        ],
    )

    pdf_doc = ExtractedPdfDocument(
        filename="sample.pdf",
        pages={1: "Page 1", 2: "Page 2", 10: "Page 10", 34: "Page 34"},
        coverage=_valid_coverage(),
        candidate_text_for_llm="=== PDF PAGE 1 ===\nPage 1",
    )
    assert pdf_doc.coverage.selected_pages_count == 4

    extraction_result = GeminiExtractionResult(output=output, telemetry=[])
    assert len(extraction_result.output.claims) == 1

    quote_res = QuoteVerificationResult(
        gemini_reported_page=15,
        matched_pdf_page=16,
        quote_verified=True,
        quote_match_method="adjacent_page_normalized",
        page_mismatch=True,
        page_mismatch_warning="Found on adjacent page 16.",
    )
    assert quote_res.page_mismatch is True

    feature = ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        geometry_fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        source_completeness="incomplete_or_crowdsourced",
        feature_matched_name="Govt High School",
        geometry_type="point",
        point=LatLng(lat=17.39, lng=78.49),
        retrieved_at_utc="2026-12-28T09:00:00Z",
    )
    assert feature.point is not None

    loc = ProjectLocation(
        status="exact_point",
        gemini_reported_page=12,
        matched_pdf_page=12,
        page_mismatch=False,
        quote_verified=True,
    )
    assert loc.page_mismatch is False


@pytest.mark.parametrize("bad_page", [True, False, "5", 5.0, None, 0, -1, -42])
def test_quote_verification_result_contract_invariants_reject_verified_invalid_pages(
    bad_page: object,
) -> None:
    # For None/0/negative, set page_mismatch=True + warning (and matched_pdf_page=1 for 0)
    # so ONLY the reported-page invariant can reject them (never TypeError).
    is_missing_or_non_pos = bad_page is None or (
        isinstance(bad_page, int) and not isinstance(bad_page, bool) and bad_page < 1
    )
    matched_page = 1 if bad_page == 0 and not isinstance(bad_page, bool) else 5
    with pytest.raises(ValidationError) as exc_info:
        QuoteVerificationResult(
            gemini_reported_page=bad_page,  # type: ignore[arg-type]
            matched_pdf_page=matched_page,
            quote_verified=True,
            quote_match_method="adjacent_page_normalized" if is_missing_or_non_pos else "exact",
            page_mismatch=True if is_missing_or_non_pos else False,
            page_mismatch_warning="Mismatch warning" if is_missing_or_non_pos else None,
        )
    err_text = str(exc_info.value)
    assert "gemini_reported_page" in err_text
    if is_missing_or_non_pos:
        assert "must be a strict integer >= 1" in err_text


@pytest.mark.parametrize("failed_page", [None, 0, -1, -10])
def test_quote_verification_result_allows_missing_or_invalid_page_only_on_failed_results(
    failed_page: int | None,
) -> None:
    res = QuoteVerificationResult(
        gemini_reported_page=failed_page,
        matched_pdf_page=None,
        quote_verified=False,
        quote_match_method="failed",
        page_mismatch=False,
    )
    assert res.gemini_reported_page == failed_page
    assert res.quote_verified is False
    assert res.matched_pdf_page is None
    assert res.page_mismatch is False

    # Failed result with missing/invalid page must still reject a matched_pdf_page
    with pytest.raises(ValidationError):
        QuoteVerificationResult(
            gemini_reported_page=failed_page,
            matched_pdf_page=1,
            quote_verified=False,
            quote_match_method="failed",
            page_mismatch=False,
        )


def test_quote_verification_result_frozen_and_strict_method_warning_invariants() -> None:
    valid = QuoteVerificationResult(
        gemini_reported_page=4,
        matched_pdf_page=4,
        quote_verified=True,
        quote_match_method="exact",
        page_mismatch=False,
    )
    # Frozen model: assigning to any attribute must raise ValidationError
    with pytest.raises(ValidationError):
        valid.quote_verified = False  # type: ignore[misc]

    # StrictBool quote_verified rejects truthy/falsy coercions
    for bad_bool in (1, 0, "true", "false"):
        with pytest.raises(ValidationError):
            QuoteVerificationResult(
                gemini_reported_page=4,
                matched_pdf_page=4,
                quote_verified=bad_bool,  # type: ignore[arg-type]
                quote_match_method="exact",
                page_mismatch=False,
            )

    # StrictInt matched_pdf_page rejects bool/str/float coercions
    for bad_matched in (True, "4", 4.0):
        with pytest.raises(ValidationError):
            QuoteVerificationResult(
                gemini_reported_page=4,
                matched_pdf_page=bad_matched,  # type: ignore[arg-type]
                quote_verified=True,
                quote_match_method="exact",
                page_mismatch=False,
            )

    # exact/normalized require matched_pdf_page == gemini_reported_page
    for method in ("exact", "normalized"):
        with pytest.raises(ValidationError):
            QuoteVerificationResult(
                gemini_reported_page=4,
                matched_pdf_page=5,
                quote_verified=True,
                quote_match_method=method,  # type: ignore[arg-type]
                page_mismatch=True,
                page_mismatch_warning="Mismatch warning",
            )

    # adjacent_page_normalized requires abs(matched - reported) == 1
    for bad_adj_matched in (4, 6):
        with pytest.raises(ValidationError):
            QuoteVerificationResult(
                gemini_reported_page=4,
                matched_pdf_page=bad_adj_matched,
                quote_verified=True,
                quote_match_method="adjacent_page_normalized",
                page_mismatch=(bad_adj_matched != 4),
                page_mismatch_warning="Mismatch warning" if bad_adj_matched != 4 else None,
            )

    # Warning required when page_mismatch=True and forbidden when page_mismatch=False
    with pytest.raises(ValidationError):
        QuoteVerificationResult(
            gemini_reported_page=4,
            matched_pdf_page=5,
            quote_verified=True,
            quote_match_method="adjacent_page_normalized",
            page_mismatch=True,
            page_mismatch_warning=None,
        )
    with pytest.raises(ValidationError):
        QuoteVerificationResult(
            gemini_reported_page=4,
            matched_pdf_page=4,
            quote_verified=True,
            quote_match_method="exact",
            page_mismatch=False,
            page_mismatch_warning="Should not be allowed",
        )

    # Failed results must carry no context_snippet and no page_mismatch_warning
    with pytest.raises(ValidationError):
        QuoteVerificationResult(
            gemini_reported_page=4,
            matched_pdf_page=None,
            quote_verified=False,
            quote_match_method="failed",
            page_mismatch=False,
            context_snippet="Forbidden on failed result",
        )
    with pytest.raises(ValidationError):
        QuoteVerificationResult(
            gemini_reported_page=4,
            matched_pdf_page=None,
            quote_verified=False,
            quote_match_method="failed",
            page_mismatch=False,
            page_mismatch_warning="Forbidden on failed result",
        )
