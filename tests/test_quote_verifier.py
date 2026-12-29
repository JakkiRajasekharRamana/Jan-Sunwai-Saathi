"""Local offline unit tests for Block 4 Deterministic Quote Gate (zero network/Gemini calls)."""

import copy
import logging
import socket

import pytest

from app.models.contracts import ExtractedPdfDocument
from app.models.gemini_schemas import (
    GeminiClaimCandidate,
    GeminiCoordinateCandidate,
    GeminiExtractionOutput,
)
from app.models.schemas import (
    ClaimCategory,
    DistanceBasis,
    DistanceOperator,
    DocumentCoverage,
    MeasurementReference,
)
from app.services.quote_verifier import (
    _normalize_with_offset_map,
    normalize_quote_text,
    verify_claim_candidate,
    verify_coordinate_candidate,
    verify_extraction_quotes,
    verify_quote,
)


def _build_pdf_doc(
    pages: dict[int, str],
    *,
    selected_pages: list[int] | None = None,
    truncated_pages: list[int] | None = None,
    candidate_text_for_llm: str | None = None,
) -> ExtractedPdfDocument:
    total = max(pages.keys())
    sel = selected_pages if selected_pages is not None else sorted(pages.keys())
    trunc = truncated_pages if truncated_pages is not None else []
    unselected = total - len(sel)
    coverage = DocumentCoverage(
        total_pages=total,
        selected_pages=sel,
        selected_pages_count=len(sel),
        unselected_pages_count=unselected,
        truncated_pages=trunc,
        coverage_ratio=round(len(sel) / total, 6),
        is_partial_analysis=(unselected > 0 or len(trunc) > 0),
        selection_methodology="Test fixture selection",
    )
    cand_text = (
        candidate_text_for_llm
        if candidate_text_for_llm is not None
        else "\n\n".join(f"=== PDF PAGE {p} ===\n{pages[p]}" for p in sel)
    )
    return ExtractedPdfDocument(
        filename="eia_quote_test.pdf",
        pages=pages,
        coverage=coverage,
        candidate_text_for_llm=cand_text,
    )


def test_exact_match_on_reported_page() -> None:
    pages = {
        1: "Executive Summary: Secunderabad Railway Station is 5.0 km from the project site.",
        2: "Annexure: Additional baseline air quality monitoring tables.",
    }
    res = verify_quote(
        "Secunderabad Railway Station is 5.0 km from the project site.",
        1,
        pages,
        total_pages=2,
    )
    assert res.quote_verified is True
    assert res.gemini_reported_page == 1
    assert res.matched_pdf_page == 1
    assert res.quote_match_method == "exact"
    assert res.page_mismatch is False
    assert res.page_mismatch_warning is None
    assert res.context_snippet is not None
    assert "Secunderabad Railway Station is 5.0 km" in res.context_snippet
    assert len(res.context_snippet) <= 500


def test_normalized_match_with_unicode_variation() -> None:
    # PDF text has ligature ﬁ, non-breaking space \u00a0, curly quotes/apostrophe, soft hyphen, uppercase
    pages = {
        3: "THE PRO\u00adJECT\u2019S \ufb01RST \u201cBUFFER\u00a0ZONE\u201d IS 10 KM.",
    }
    res = verify_quote(
        'The project\'s first "buffer zone" is 10 km.',
        3,
        pages,
        total_pages=3,
    )
    assert res.quote_verified is True
    assert res.gemini_reported_page == 3
    assert res.matched_pdf_page == 3
    assert res.quote_match_method == "normalized"
    assert res.page_mismatch is False
    assert res.page_mismatch_warning is None
    assert res.context_snippet is not None
    # Snippet is sliced from original unmodified text (still has original Unicode chars)
    assert "\ufb01RST" in res.context_snippet


def test_normalized_match_across_whitespace_and_linebreak_hyphenation() -> None:
    raw_page = (
        "Baseline Study:   No   wildlife   sanctu-\n"
        "ary   exists   within   the   10 km   eco-\r\n"
        "sensitive   radius   of   the   lease."
    )
    pages = {4: raw_page}
    res = verify_quote(
        "No wildlife sanctuary exists within the 10 km ecosensitive radius",
        4,
        pages,
        total_pages=4,
    )
    assert res.quote_verified is True
    assert res.gemini_reported_page == 4
    assert res.matched_pdf_page == 4
    assert res.quote_match_method == "normalized"
    assert res.page_mismatch is False
    assert res.context_snippet is not None
    # Must return evidence context from original page text, NOT rewritten normalized text
    assert "sanctu-\nary" in res.context_snippet
    assert "sanctuary" not in res.context_snippet


def test_adjacent_previous_page_match_preserves_reported_page_and_warns() -> None:
    pages = {
        4: "Nearest Railway Station: Kazipet Junction is located 7.5 km from the site.",
        5: "Environmental management plan and afforestation budget.",
        6: "Public hearing notice compliance checklist.",
    }
    res = verify_quote(
        "Kazipet Junction is located 7.5 km from the site.",
        5,
        pages,
        total_pages=6,
    )
    assert res.quote_verified is True
    assert res.gemini_reported_page == 5  # preserved unchanged
    assert res.matched_pdf_page == 4
    assert res.quote_match_method == "adjacent_page_normalized"
    assert res.page_mismatch is True
    assert res.page_mismatch_warning is not None
    assert "5" in res.page_mismatch_warning
    assert "4" in res.page_mismatch_warning
    assert res.context_snippet is not None
    assert "Kazipet Junction" in res.context_snippet


def test_adjacent_next_page_match_preserves_reported_page_and_warns() -> None:
    pages = {
        4: "Ambient noise monitoring stations.",
        5: "Table header continued on next page.",
        6: "Musi River flows approximately 3.2 km south of the project site.",
    }
    res = verify_quote(
        "Musi River flows approximately 3.2 km south of the project site.",
        5,
        pages,
        total_pages=6,
    )
    assert res.quote_verified is True
    assert res.gemini_reported_page == 5  # preserved unchanged
    assert res.matched_pdf_page == 6
    assert res.quote_match_method == "adjacent_page_normalized"
    assert res.page_mismatch is True
    assert res.page_mismatch_warning is not None
    assert "5" in res.page_mismatch_warning
    assert "6" in res.page_mismatch_warning


def test_no_match_and_non_adjacent_page_not_searched() -> None:
    pages = {
        1: "Cover page.",
        2: "Introduction.",
        3: "Quote is actually on page 3: Godavari River is 8.0 km away.",
        4: "Unrelated text.",
        5: "Reported page has unrelated text.",
        6: "Unrelated text.",
        7: "Also two pages away: Krishna River is 4.0 km away.",
    }
    # Quote on page 3 is 2 pages before reported page 5 -> must NOT match
    res_prev2 = verify_quote("Godavari River is 8.0 km away.", 5, pages, total_pages=7)
    assert res_prev2.quote_verified is False
    assert res_prev2.gemini_reported_page == 5
    assert res_prev2.matched_pdf_page is None
    assert res_prev2.page_mismatch is False
    assert res_prev2.quote_match_method == "failed"
    assert res_prev2.context_snippet is None

    # Quote on page 7 is 2 pages after reported page 5 -> must NOT match
    res_next2 = verify_quote("Krishna River is 4.0 km away.", 5, pages, total_pages=7)
    assert res_next2.quote_verified is False
    assert res_next2.matched_pdf_page is None
    assert res_next2.quote_match_method == "failed"

    # Fabricated quote not anywhere in document
    res_fake = verify_quote("Imaginary Sanctuary is 1.0 km away.", 5, pages, total_pages=7)
    assert res_fake.quote_verified is False
    assert res_fake.matched_pdf_page is None
    assert res_fake.quote_match_method == "failed"


@pytest.mark.parametrize("empty_quote", [None, "", "   ", "\n\t  ", "\u00ad\u200b"])
def test_empty_whitespace_and_none_quote_fail_safely(empty_quote: str | None) -> None:
    pages = {1: "Some valid EIA report text on page 1."}
    res = verify_quote(empty_quote, 1, pages, total_pages=1)
    assert res.quote_verified is False
    assert res.gemini_reported_page == 1
    assert res.matched_pdf_page is None
    assert res.page_mismatch is False
    assert res.quote_match_method == "failed"
    assert res.context_snippet is None


@pytest.mark.parametrize("bad_page", [None, True, False, "1", 1.0, [1]])
def test_missing_boolean_and_non_int_reported_page_fails_safely(bad_page: object) -> None:
    pages = {1: "Valid quote on page 1."}
    res = verify_quote("Valid quote on page 1.", bad_page, pages, total_pages=1)  # type: ignore[arg-type]
    assert res.quote_verified is False
    assert res.gemini_reported_page is None
    assert res.matched_pdf_page is None
    assert res.page_mismatch is False
    assert res.quote_match_method == "failed"
    assert res.context_snippet is None


@pytest.mark.parametrize("low_page", [0, -1, -5])
def test_reported_page_below_one_fails_safely_without_adjacent_search(low_page: int) -> None:
    # Even though page 1 contains the quote, reported page 0 must NOT check 0+1=1
    pages = {1: "Valid quote on page 1."}
    res = verify_quote("Valid quote on page 1.", low_page, pages, total_pages=1)
    assert res.quote_verified is False
    assert res.gemini_reported_page == low_page
    assert res.matched_pdf_page is None
    assert res.page_mismatch is False
    assert res.quote_match_method == "failed"


def test_reported_page_above_effective_total_pages_fails_safely_without_adjacent_search() -> None:
    pages = {1: "Page 1 text.", 2: "Target quote on page 2."}

    # Reported page 3 == total_pages + 1 must NOT search 3 - 1 = 2
    res_explicit = verify_quote("Target quote on page 2.", 3, pages, total_pages=2)
    assert res_explicit.quote_verified is False
    assert res_explicit.gemini_reported_page == 3
    assert res_explicit.matched_pdf_page is None
    assert res_explicit.quote_match_method == "failed"

    # Explicit page 999 out-of-range check
    res_999 = verify_quote("Target quote on page 2.", 999, pages, total_pages=2)
    assert res_999.quote_verified is False
    assert res_999.gemini_reported_page == 999
    assert res_999.matched_pdf_page is None
    assert res_999.quote_match_method == "failed"

    # Derived total_pages from max(pages, default=0) == 2
    res_derived = verify_quote("Target quote on page 2.", 3, pages)
    assert res_derived.quote_verified is False
    assert res_derived.gemini_reported_page == 3
    assert res_derived.quote_match_method == "failed"

    # Invalid total_pages (bool, str, float, 0, negative) fall back to max(pages, default=0) == 2
    for invalid_total in (True, False, "10", 10.0, 0, -5):
        res_fallback = verify_quote(
            "Target quote on page 2.",
            2,
            pages,
            total_pages=invalid_total,  # type: ignore[arg-type]
        )
        assert res_fallback.quote_verified is True
        assert res_fallback.matched_pdf_page == 2

        res_oob = verify_quote(
            "Target quote on page 2.",
            3,
            pages,
            total_pages=invalid_total,  # type: ignore[arg-type]
        )
        assert res_oob.quote_verified is False
        assert res_oob.matched_pdf_page is None


def test_missing_or_empty_page_text_handled_safely() -> None:
    # Page 2 is absent from pages dict, page 3 is empty string
    pages = {
        1: "Adjacent page 1 has the quote: Govt High School is 2.0 km away.",
        3: "",
    }
    # Reported page 2 is missing text, but 1 <= 2 <= 3 so adjacent page 1 is safely checked
    res_adj = verify_quote("Govt High School is 2.0 km away.", 2, pages, total_pages=3)
    assert res_adj.quote_verified is True
    assert res_adj.gemini_reported_page == 2
    assert res_adj.matched_pdf_page == 1
    assert res_adj.page_mismatch is True
    assert res_adj.quote_match_method == "adjacent_page_normalized"

    # Reported page 3 has empty text and page 2 is missing -> clean failure, no KeyError
    res_fail = verify_quote("Non-existent quote", 3, pages, total_pages=3)
    assert res_fail.quote_verified is False
    assert res_fail.matched_pdf_page is None
    assert res_fail.quote_match_method == "failed"

    # Empty pages dict -> clean failure
    res_empty_dict = verify_quote("Anything", 1, {})
    assert res_empty_dict.quote_verified is False
    assert res_empty_dict.matched_pdf_page is None


def test_partial_coverage_verifies_against_full_pages_without_altering_coverage() -> None:
    long_prefix = "Introductory text. " * 80
    full_page_1 = long_prefix + "Project coordinates: 17°23'06\"N, 78°29'12\"E (WGS84)."
    pages = {
        1: full_page_1,
        2: "Selected page 2 narrative.",
        3: "Unselected adjacent page 3: Nearest school is 1.8 km from the site.",
        4: "Unselected page 4.",
    }
    # Simulate partial coverage: only pages [1, 2] selected, page 1 truncated in LLM copy
    pdf_doc = _build_pdf_doc(
        pages,
        selected_pages=[1, 2],
        truncated_pages=[1],
        candidate_text_for_llm="=== PDF PAGE 1 ===\n" + full_page_1[:100],
    )
    coverage_before = copy.deepcopy(pdf_doc.coverage)

    # Quote located past the LLM truncation offset on page 1 still verifies against pdf_doc.pages[1]
    coord = GeminiCoordinateCandidate(
        raw_coordinate_text="17°23'06\"N, 78°29'12\"E",
        datum_text="WGS84",
        gemini_reported_page=1,
        exact_quote="Project coordinates: 17°23'06\"N, 78°29'12\"E (WGS84).",
    )
    coord_res = verify_coordinate_candidate(coord, pdf_doc)
    assert coord_res.verification.quote_verified is True
    assert coord_res.verification.quote_match_method == "exact"

    # Quote on unselected adjacent page 3 verifies when Gemini cited page 2
    claim = GeminiClaimCandidate(
        category=ClaimCategory.SCHOOL_INSTITUTION,
        feature_name="Nearest school",
        claimed_text_summary="1.8 km from site",
        operator=DistanceOperator.EXACT,
        claimed_distance_km=1.8,
        gemini_reported_page=2,
        exact_quote="Nearest school is 1.8 km from the site.",
    )
    claim_res = verify_claim_candidate(claim, pdf_doc)
    assert claim_res.verification.quote_verified is True
    assert claim_res.verification.gemini_reported_page == 2
    assert claim_res.verification.matched_pdf_page == 3
    assert claim_res.verification.page_mismatch is True

    # Coverage metadata must remain completely unaltered
    assert pdf_doc.coverage == coverage_before


def test_verify_claim_and_coordinate_candidates_preserve_original_values() -> None:
    pages = {
        1: "Site Coordinates (WGS84): 17°23'06\"N, 78°29'12\"E.",
        2: "Chapter 2 heading.",
        3: "Secunderabad Railway Station is 5.0 km from the project.",
    }
    pdf_doc = _build_pdf_doc(pages)

    coord = GeminiCoordinateCandidate(
        raw_coordinate_text="17°23'06\"N, 78°29'12\"E",
        datum_text="WGS84",
        gemini_reported_page=1,
        exact_quote="Site Coordinates (WGS84): 17°23'06\"N, 78°29'12\"E.",
    )
    claim = GeminiClaimCandidate(
        category=ClaimCategory.TRANSPORT_INFRA,
        feature_name="Secunderabad Railway Station",
        claimed_text_summary="5.0 km from project",
        operator=DistanceOperator.EXACT,
        claimed_distance_km=5.0,
        distance_basis=DistanceBasis.AERIAL,
        stated_measurement_reference=MeasurementReference.PROJECT_CENTROID,
        gemini_reported_page=2,  # off by 1; actual text is on page 3
        exact_quote="Secunderabad Railway Station is 5.0 km from the project.",
    )
    extraction = GeminiExtractionOutput(
        project_name="Hyderabad Quarry EIA",
        coordinate_candidates=[coord],
        claims=[claim],
    )

    gate_result = verify_extraction_quotes(extraction, pdf_doc)

    assert gate_result.project_name == "Hyderabad Quarry EIA"
    assert len(gate_result.coordinate_candidates) == 1
    assert len(gate_result.claims) == 1

    vc = gate_result.coordinate_candidates[0]
    assert vc.verification.quote_verified is True
    assert vc.verification.quote_match_method == "exact"
    assert vc.candidate.gemini_reported_page == 1
    assert vc.candidate.exact_quote == coord.exact_quote

    vcl = gate_result.claims[0]
    assert vcl.verification.quote_verified is True
    assert vcl.verification.gemini_reported_page == 2
    assert vcl.verification.matched_pdf_page == 3
    assert vcl.verification.page_mismatch is True
    # Original Gemini claim candidate is NOT mutated or overwritten
    assert vcl.candidate.gemini_reported_page == 2
    assert claim.gemini_reported_page == 2
    assert vcl.candidate.exact_quote == claim.exact_quote


def test_no_raw_pdf_text_mutated_snippet_bounded_and_metadata_only_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_quote = "CONFIDENTIAL_UNIQUE_QUOTE_TEXT_778899 is 4.2 km away."
    long_page = ("A" * 400) + " " + secret_quote + " " + ("B" * 400)
    pages = {1: long_page}
    pages_snapshot = copy.deepcopy(pages)
    pdf_doc = _build_pdf_doc(pages)

    extraction = GeminiExtractionOutput(
        project_name="Log Hygiene Test",
        coordinate_candidates=[],
        claims=[
            GeminiClaimCandidate(
                category=ClaimCategory.OTHER_GEOGRAPHIC,
                feature_name="Test Feature",
                claimed_text_summary="4.2 km away",
                operator=DistanceOperator.EXACT,
                claimed_distance_km=4.2,
                gemini_reported_page=1,
                exact_quote=secret_quote,
            )
        ],
    )

    with caplog.at_level(logging.INFO, logger="app.services.quote_verifier"):
        result = verify_extraction_quotes(extraction, pdf_doc)

    # Raw PDF pages must be completely untouched
    assert pdf_doc.pages == pages_snapshot
    assert pages == pages_snapshot

    # Snippet must be hard-capped at <= 500 characters
    snippet = result.claims[0].verification.context_snippet
    assert snippet is not None
    assert len(snippet) <= 500

    # Offset-map helper invariant check
    norm_text, offsets = _normalize_with_offset_map("  A\u00a0\ufb01le  ")
    assert norm_text == normalize_quote_text("  A\u00a0\ufb01le  ")
    assert len(norm_text) == len(offsets)

    # Structured logs must NEVER contain raw PDF text, exact_quote, or context_snippet
    assert len(caplog.records) == 1
    log_text = caplog.text + str(caplog.records[0].__dict__)
    assert secret_quote not in log_text
    assert "AAAA" not in log_text
    assert caplog.records[0].claim_quotes_verified == 1  # type: ignore[attr-defined]


def test_dehyphenation_never_merges_digits_or_non_letter_hyphens_and_handles_soft_hyphen_break() -> None:
    # "5-\n10 km" -> "5-10 km" (never "510 km")
    pages_digits = {1: "Buffer zone extends 5-\n10 km from the project lease."}
    assert normalize_quote_text("5-\n10 km") == "5-10 km"
    res_bad_digits = verify_quote("510 km", 1, pages_digits, total_pages=1)
    assert res_bad_digits.quote_verified is False
    res_good_digits = verify_quote("5-10 km", 1, pages_digits, total_pages=1)
    assert res_good_digits.quote_verified is True
    assert res_good_digits.quote_match_method == "normalized"

    # Non-letter hyphen: "NH-\n44" -> "NH-44" (never "NH44")
    pages_nh = {1: "Nearest highway is NH-\n44 at 3.0 km."}
    assert normalize_quote_text("NH-\n44") == "nh-44"
    assert verify_quote("NH-44", 1, pages_nh, total_pages=1).quote_verified is True
    assert verify_quote("NH44", 1, pages_nh, total_pages=1).quote_verified is False

    # Soft hyphen followed by line break is removed together with the break
    pages_soft = {1: "Nearest wildlife sanctu\u00ad\nary is 12 km away."}
    assert normalize_quote_text("sanctu\u00ad\nary") == "sanctuary"
    res_soft = verify_quote("wildlife sanctuary is 12 km away", 1, pages_soft, total_pages=1)
    assert res_soft.quote_verified is True
    assert res_soft.quote_match_method == "normalized"


def test_per_hyphen_letter_linebreak_accepts_joined_and_kept_independently() -> None:
    pages = {1: "Zone: eco-\nsensitive sanctu-\nary buffer."}
    # Both "eco-sensitive" and "ecosensitive" pass against "eco-\nsensitive"
    res_kept = verify_quote("eco-sensitive", 1, pages, total_pages=1)
    assert res_kept.quote_verified is True
    assert res_kept.context_snippet is not None
    assert "eco-\nsensitive" in res_kept.context_snippet

    res_joined = verify_quote("ecosensitive", 1, pages, total_pages=1)
    assert res_joined.quote_verified is True

    # Mixed decision across two hyphens on the same page
    res_mixed = verify_quote("eco-sensitive sanctuary", 1, pages, total_pages=1)
    assert res_mixed.quote_verified is True
    assert res_mixed.quote_match_method == "normalized"
    assert res_mixed.context_snippet is not None
    assert "eco-\nsensitive sanctu-\nary" in res_mixed.context_snippet


def test_canonical_match_boundaries_reject_partial_numbers_ranges_decimals_and_linebreak_fragments() -> None:
    # "5 km from the site" must fail against "15 km ..." and "2.5 km ..."
    assert verify_quote("5 km from the site", 1, {1: "River is 15 km from the site."}).quote_verified is False
    assert verify_quote("5 km from the site", 1, {1: "River is 2.5 km from the site."}).quote_verified is False

    # ".5 km" must fail against "2.5 km"
    assert verify_quote(".5 km", 1, {1: "Distance is 2.5 km from site."}).quote_verified is False

    # Thousands separator boundary
    assert verify_quote("500 m", 1, {1: "Elevation is 1,500 m above MSL."}).quote_verified is False

    # Numeric range boundaries with or without spaces, en dash, and line break (even when raw exact hits)
    for range_page in (
        "Distance is 5-10 km from the project.",
        "Distance is 5\u201310 km from the project.",
        "Distance is 5 - 10 km from the project.",
        "Distance is 5-\n10 km from the project.",
    ):
        assert verify_quote("10 km", 1, {1: range_page}).quote_verified is False

    # Line-break hyphen is never a word boundary (raw exact hit "ary exists" must fail!)
    assert verify_quote("ary exists", 1, {1: "No sanctu-\nary exists nearby."}).quote_verified is False


def test_boundary_space_trimming_dash_endpoints_and_fraction_separators() -> None:
    range_pages = {1: "Distance is 5 - 10 km from the site."}
    for bad_quote in (" 10 km", "- 10 km", "5 ", "5 -"):
        assert verify_quote(bad_quote, 1, range_pages, total_pages=1).quote_verified is False

    # Fraction separator checks ("/" and U+2044 from NFKC of "½")
    half_unicode_pages = {1: "½ km from the site."}
    half_ascii_pages = {1: "1/2 km from the site."}
    assert verify_quote("2 km from the site", 1, half_unicode_pages, total_pages=1).quote_verified is False
    assert verify_quote("2 km from the site", 1, half_ascii_pages, total_pages=1).quote_verified is False

    # Valid whole ranges, fractions, and space-padded standalone numbers must PASS
    assert verify_quote("5 - 10 km", 1, range_pages, total_pages=1).quote_verified is True
    assert verify_quote("½ km", 1, half_unicode_pages, total_pages=1).quote_verified is True
    assert verify_quote("1/2 km", 1, half_ascii_pages, total_pages=1).quote_verified is True
    assert verify_quote(" 10 km", 1, {1: "Station is 10 km away."}, total_pages=1).quote_verified is True


def test_valid_occurrence_after_invalid_boundary_occurrence_passes() -> None:
    # Exact stage: first "5 km" is inside "15 km", second "5 km" is standalone
    pages_exact = {1: "Town is 15 km away; station is 5 km from site."}
    res_exact = verify_quote("5 km", 1, pages_exact, total_pages=1)
    assert res_exact.quote_verified is True
    assert res_exact.quote_match_method == "exact"
    assert res_exact.context_snippet is not None
    assert "station is 5 km" in res_exact.context_snippet

    # Normalized stage: first match inside "2.5 km", second match standalone with extra spaces
    pages_norm = {1: "School is 2.5   km away; station is   5   km   away."}
    res_norm = verify_quote("5 km away", 1, pages_norm, total_pages=1)
    assert res_norm.quote_verified is True
    assert res_norm.quote_match_method == "normalized"
    assert res_norm.context_snippet is not None
    assert "station is   5   km   away" in res_norm.context_snippet


def test_pre_nfkc_character_mapping_preserves_degree_primes_and_dashes() -> None:
    # Masculine ordinal º (U+00BA) -> ° (not NFKC 'o'); ′ (U+2032) -> '; ″ (U+2033) -> ";
    # en dash (–), em dash (—), minus sign (−) -> -
    pages = {
        1: (
            "Coordinates: 17\u00ba23\u203206\u2033N, 78\u00ba29\u203212\u2033E; "
            "buffer 5\u201310 km \u2014 offset \u22122 m."
        )
    }
    res = verify_quote(
        'Coordinates: 17°23\'06"N, 78°29\'12"E; buffer 5-10 km - offset -2 m.',
        1,
        pages,
        total_pages=1,
    )
    assert res.quote_verified is True
    assert res.quote_match_method == "normalized"


def test_quote_gate_makes_zero_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline Quote Gate verification.")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)

    pdf_doc = _build_pdf_doc({1: "Nearest railway station is 5.0 km from the project site."})
    extraction = GeminiExtractionOutput(
        project_name="Offline Check",
        coordinate_candidates=[],
        claims=[
            GeminiClaimCandidate(
                category=ClaimCategory.TRANSPORT_INFRA,
                feature_name="Nearest railway station",
                claimed_text_summary="5.0 km from site",
                operator=DistanceOperator.EXACT,
                claimed_distance_km=5.0,
                gemini_reported_page=1,
                exact_quote="Nearest railway station is 5.0 km from the project site.",
            )
        ],
    )
    res = verify_extraction_quotes(extraction, pdf_doc)
    assert res.claims[0].verification.quote_verified is True
