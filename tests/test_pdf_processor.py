"""Unit tests for Block 2 PDF ingestion, validation, extraction, and tiered page selection."""

import pytest
import pymupdf

from app.config import Settings
from app.errors import PayloadTooLargeError, PdfValidationError, ScannedPdfError
from app.services.pdf_processor import (
    extract_pdf_document,
    sanitize_filename,
    select_candidate_pages,
)


def _make_text_pdf(page_texts: list[str], *, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((50, 72), text, fontsize=10)
    if password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password + "_owner",
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf(num_pages: int, *, text_pages: dict[int, str] | None = None) -> bytes:
    """Build a synthetic PDF with raster images on non-text pages (1-indexed text_pages)."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pix.clear_with(200)
    img_bytes = pix.tobytes("png")

    doc = pymupdf.open()
    for idx in range(num_pages):
        page_num = idx + 1
        page = doc.new_page()
        if text_pages and page_num in text_pages:
            page.insert_text((50, 72), text_pages[page_num], fontsize=10)
        else:
            page.insert_image(pymupdf.Rect(50, 50, 250, 250), stream=img_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def test_valid_multipage_text_pdf() -> None:
    pdf_bytes = _make_text_pdf(
        [
            "Executive Summary: Proposed Mining Project in Telangana. "
            "Project coordinates: 17°23'06\"N, 78°29'12\"E (WGS84).",
            "Environmental Setting: Nearest railway station is 5.2 km away. "
            "Nearest river is about 3.5 km from the site.",
            "Annexure I: Salient Features and Distance Table for nearby schools and villages.",
        ]
    )
    result = extract_pdf_document(pdf_bytes, filename="sample_eia.pdf")
    assert result.filename == "sample_eia.pdf"
    assert list(result.pages.keys()) == [1, 2, 3]
    assert "Telangana" in result.pages[1]
    assert "railway station" in result.pages[2]
    assert result.coverage.total_pages == 3
    assert result.coverage.selected_pages == [1, 2, 3]
    assert result.coverage.unselected_pages_count == 0
    assert result.coverage.is_partial_analysis is False
    assert result.coverage.coverage_ratio == 1.0
    assert "=== PDF PAGE 1 ===" in result.candidate_text_for_llm
    assert "=== PDF PAGE 3 ===" in result.candidate_text_for_llm


def test_short_valid_text_light_pdf_is_accepted() -> None:
    # 2-page short coordinate sheet (~115 alphanumeric chars) must NOT be falsely rejected as scanned
    pdf_bytes = _make_text_pdf(
        [
            "Project Site Coordinates (WGS84): Latitude 17°23'06\"N, Longitude 78°29'12\"E.",
            "Nearest School: 2.0 km.",
        ]
    )
    result = extract_pdf_document(pdf_bytes, filename="short_coords.pdf")
    assert result.coverage.total_pages == 2
    assert result.coverage.selected_pages == [1, 2]
    assert "17°23'06\"N" in result.pages[1]


def test_fully_scanned_image_only_pdf_rejected() -> None:
    pdf_bytes = _make_image_only_pdf(num_pages=6)
    with pytest.raises(ScannedPdfError) as exc_info:
        extract_pdf_document(pdf_bytes, filename="scanned.pdf")
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == "SCANNED_PDF_UNSUPPORTED"


def test_mixed_scanned_and_text_pdf_accepted_with_warnings() -> None:
    pdf_bytes = _make_image_only_pdf(
        num_pages=10,
        text_pages={
            1: "Executive Summary: Proposed industrial project in Andhra Pradesh with detailed salient features.",
            2: "Project Location: Latitude 16°30'15\"N, Longitude 80°38'20\"E (WGS84 datum).",
            3: "Distance Table: Nearest railway station is 4.5 km and river is 6.0 km away.",
            4: "Environmental Sensitivity: No wildlife sanctuary within 10 km buffer zone.",
            5: "Village settlement is located 3.2 km from the project site.",
        },
    )
    result = extract_pdf_document(pdf_bytes, filename="mixed_eia.pdf")
    assert len(result.pages) == 10
    assert result.coverage.total_pages == 10
    assert any("embedded images" in w for w in result.warnings)
    assert any("embedded images" in w for w in result.coverage.coverage_warnings)


def test_empty_bytes_rejected() -> None:
    with pytest.raises(PdfValidationError) as exc_info:
        extract_pdf_document(b"", filename="empty.pdf")
    assert exc_info.value.status_code == 400


def test_malformed_non_pdf_bytes_rejected_despite_pdf_filename() -> None:
    with pytest.raises(PdfValidationError):
        extract_pdf_document(b"This is plain text pretending to be a PDF.", filename="fake.pdf")
    with pytest.raises(PdfValidationError):
        extract_pdf_document(b"%PDF-1.7\ncorrupted_binary_stream_garbage", filename="corrupt.pdf")


def test_encrypted_pdf_rejected() -> None:
    pdf_bytes = _make_text_pdf(
        ["Confidential EIA text with coordinates 17°23'06\"N, 78°29'12\"E."],
        password="secret",
    )
    with pytest.raises(PdfValidationError) as exc_info:
        extract_pdf_document(pdf_bytes, filename="locked.pdf")
    assert exc_info.value.details.get("reason") == "encrypted_pdf"


def test_configurable_file_size_limit_and_production_30mb_default() -> None:
    assert Settings(_env_file=None).max_upload_mb == 30
    pdf_bytes = _make_text_pdf(
        ["Valid PDF content exceeding a small test byte cap for fast unit verification."]
    )
    with pytest.raises(PayloadTooLargeError) as exc_info:
        extract_pdf_document(pdf_bytes, filename="too_big.pdf", max_upload_bytes=256)
    assert exc_info.value.status_code == 413
    assert exc_info.value.error_code == "PAYLOAD_TOO_LARGE"


def test_pdf_exceeding_500_pages_rejected() -> None:
    pdf_bytes = _make_text_pdf(["Page text with sufficient characters for valid PDF."] * 501)
    with pytest.raises(PdfValidationError) as exc_info:
        extract_pdf_document(pdf_bytes, filename="huge_501.pdf")
    assert exc_info.value.details.get("total_pages") == 501


def test_tiered_selection_priority_neighbours_tie_breaking_and_40_page_limit() -> None:
    # 60 pages: 55 narrative pages with repeated general keywords,
    # while page 48 has a compact Tier 1 coordinate table and page 49 is its continuation neighbour.
    pages = []
    for p in range(1, 61):
        if p == 48:
            pages.append("Corner Coordinates (WGS84): 17°23'06\"N, 78°29'12\"E.")
        elif p == 49:
            pages.append("Continuation of site boundary details and survey pillar numbers for the lease.")
        elif p == 52:
            pages.append("Annexure XI Distance Table: Nearest railway station 8.4 km aerial distance.")
        else:
            pages.append(
                f"General narrative chapter page {p} discussing river, village, school, and reserve forest."
            )
    pdf_bytes = _make_text_pdf(pages)
    result = extract_pdf_document(pdf_bytes, filename="long_60p.pdf")

    assert len(result.pages) == 60  # All 60 pages preserved for Quote Gate
    assert result.coverage.total_pages == 60
    assert result.coverage.selected_pages_count == 40
    assert result.coverage.unselected_pages_count == 20
    assert result.coverage.is_partial_analysis is True
    assert result.coverage.selected_pages == sorted(result.coverage.selected_pages)
    assert any("Targeted scan" in w for w in result.coverage.coverage_warnings)

    # Compact Tier 1 coordinate page, its ±1 continuation neighbour, and Tier 2 distance annexure MUST be selected
    assert 48 in result.coverage.selected_pages
    assert 49 in result.coverage.selected_pages
    assert 52 in result.coverage.selected_pages


def test_reproducibility_and_filename_sanitisation() -> None:
    pages = [
        f"Chapter page {i}: river, village, school, distance 4.5 km from project."
        for i in range(1, 51)
    ]
    pdf_bytes = _make_text_pdf(pages)

    run1 = extract_pdf_document(pdf_bytes, filename="../../etc/evil_report.pdf")
    run2 = extract_pdf_document(pdf_bytes, filename=r"C:\Windows\System32\evil_report.pdf")

    assert run1.filename == "evil_report.pdf"
    assert run2.filename == "evil_report.pdf"
    assert sanitize_filename("../../../\x00") == "uploaded.pdf"
    assert run1.coverage.selected_pages == run2.coverage.selected_pages
    assert run1.candidate_text_for_llm == run2.candidate_text_for_llm


def test_candidate_text_exactly_at_char_limit() -> None:
    pages = {1: "Alpha page content about river.", 2: "Beta page content about village."}
    expected_full = "=== PDF PAGE 1 ===\nAlpha page content about river.\n\n=== PDF PAGE 2 ===\nBeta page content about village."
    exact_limit = len(expected_full)

    selected, candidate_text, truncated = select_candidate_pages(
        pages,
        max_candidate_pages=40,
        max_candidate_chars=exact_limit,
    )
    assert selected == [1, 2]
    assert truncated == []
    assert len(candidate_text) == exact_limit
    assert candidate_text == expected_full


def test_adding_another_page_would_exceed_char_limit() -> None:
    pages = {
        1: "Page 1 content with river and village details.",
        2: "Page 2 content with river and village details.",
        3: "Page 3 content with river and village details.",
    }
    first_chunk = "=== PDF PAGE 1 ===\nPage 1 content with river and village details."
    second_chunk = "=== PDF PAGE 2 ===\nPage 2 content with river and village details."
    # Budget fits pages 1 and 2, but adding page 3 would exceed the limit
    limit = len(first_chunk) + 2 + len(second_chunk) + 5

    selected, candidate_text, truncated = select_candidate_pages(
        pages,
        max_candidate_pages=40,
        max_candidate_chars=limit,
    )
    assert selected == [1, 2]
    assert truncated == []
    assert len(candidate_text) <= limit
    assert "=== PDF PAGE 3 ===" not in candidate_text


def test_single_oversized_page_truncated_to_char_limit_while_preserving_full_pages() -> None:
    # Build a single-page PDF whose extracted text is > 1,500 chars, tested against max_candidate_chars=1000
    long_body = " ".join(f"EIA_SECTION_WORD_{i}" for i in range(150))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(36, 36, 560, 800), long_body, fontsize=9)
    pdf_bytes = doc.tobytes()
    doc.close()

    cfg = Settings(_env_file=None, MAX_CANDIDATE_CHARS=1000)
    result = extract_pdf_document(pdf_bytes, filename="oversized_single_page.pdf", settings=cfg)

    assert len(result.candidate_text_for_llm) == 1000
    assert len(result.candidate_text_for_llm) <= cfg.max_candidate_chars
    assert result.coverage.selected_pages == [1]
    assert result.coverage.unselected_pages_count == 0
    assert result.coverage.truncated_pages == [1]
    assert result.coverage.is_partial_analysis is True
    # Complete unmodified page text is preserved in pages[1] for Quote Gate
    assert len(result.pages[1]) > 1000
    assert "EIA_SECTION_WORD_149" in result.pages[1]
    assert any("truncated" in w for w in result.warnings)
    assert any("truncated" in w for w in result.coverage.coverage_warnings)


def test_equal_tier_equal_score_tie_breaking_prefers_ascending_page_number() -> None:
    # Pages 6..15 all have identical text (same Tier 4, same score, none get early-page bonus 1..5)
    identical_text = "Standard narrative text mentioning river and school."
    pages = {p: identical_text for p in range(6, 16)}

    selected, candidate_text, truncated = select_candidate_pages(
        pages,
        max_candidate_pages=3,
        max_candidate_chars=120_000,
    )
    assert selected == [6, 7, 8]
    assert truncated == []
    assert len(candidate_text) <= 120_000

