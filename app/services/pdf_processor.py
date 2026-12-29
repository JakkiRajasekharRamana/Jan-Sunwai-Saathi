"""Deterministic PDF validation, 1-indexed text extraction, and partial-coverage page selection.

Implements Block 2 (P0.3) strictly using PyMuPDF. Zero Gemini API calls.
Never logs raw document contents.
"""

import logging
import re
import time
from pathlib import PurePosixPath, PureWindowsPath
from typing import Callable, Optional

import pymupdf

from app.config import Settings, get_settings
from app.errors import PayloadTooLargeError, PdfValidationError, ScannedPdfError
from app.models.contracts import ExtractedPdfDocument
from app.models.schemas import DocumentCoverage
from app.services.page_evidence import PYMUPDF_LOCK

logger = logging.getLogger(__name__)

_MAX_FILENAME_LEN = 180
_PDF_MAGIC = b"%PDF-"
_MIN_TEXT_PAGE_ALNUM = 30
_SPARSE_IMAGE_PAGE_ALNUM = 50

# Tier 1: Coordinate & Project Location signals (highest priority)
_COORD_SYMBOL_RE = re.compile(
    r"\b\d{1,2}\s*[°º]\s*\d{1,2}(?:\s*['′’]\s*\d{1,2}(?:\.\d+)?(?:\s*[\"″”])?)?"
)
_TIER1_HEADING_TERMS = (
    "corner coordinates",
    "pillar coordinates",
    "lease boundary",
    "project location",
    "salient features",
    "wgs84",
    "wgs-84",
    "datum",
)

# Tier 2: Distance tables, environmental sensitivity & annexures
_DISTANCE_NUM_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:km|kms|kilometer|kilometre|kilometers|kilometres|meter|metre|meters|metres)\b",
    re.IGNORECASE,
)
_TIER2_HEADING_TERMS = (
    "distance table",
    "environmental sensitivity",
    "environmental setting",
    "executive summary",
    "annexure",
    "aerial distance",
    "road distance",
    "within 10 km",
    "buffer zone",
)

# Tier 4: General EIA environmental & geographical feature keywords
_GENERAL_EIA_TERMS = (
    "wildlife sanctuary",
    "national park",
    "eco-sensitive",
    "esz",
    "reserve forest",
    "protected forest",
    "conservation reserve",
    "river",
    "nadi",
    "reservoir",
    "barrage",
    "lake",
    "village",
    "habitation",
    "settlement",
    "school",
    "hospital",
    "railway station",
    "national highway",
    "project description",
    "study area",
    "distance from",
)

_SELECTION_METHODOLOGY = (
    "Deterministic 4-tier EIA signal ranking: Tier 1 (coordinate syntax & project location/salient-feature tables), "
    "Tier 2 (distance tables, environmental sensitivity & annexures), Tier 3 (±1 neighbouring continuation pages), "
    "Tier 4 (general EIA feature keywords & early pages 1-5), tie-broken by ascending PDF page number."
)


def sanitize_filename(filename: Optional[str]) -> str:
    """Return a safe basename free of path traversal and control characters."""
    if not filename:
        return "uploaded.pdf"
    cleaned = filename.replace("\x00", "")
    # Strip both Windows and POSIX directory components
    base = PureWindowsPath(cleaned).name
    base = PurePosixPath(base).name
    base = "".join(ch for ch in base if ch.isprintable() and ch not in '/\\:*?"<>|').strip()
    if not base or base in {".", ".."}:
        return "uploaded.pdf"
    return base[:_MAX_FILENAME_LEN]


def validate_pdf_bytes(pdf_bytes: bytes, *, max_upload_bytes: int) -> None:
    """Validate raw uploaded bytes before passing to PyMuPDF (never trusts filename/MIME)."""
    if not pdf_bytes:
        raise PdfValidationError("Uploaded file is empty.")
    if len(pdf_bytes) > max_upload_bytes:
        raise PayloadTooLargeError(
            f"Uploaded PDF exceeds the maximum allowed size of {max_upload_bytes} bytes.",
            details={"size_bytes": len(pdf_bytes), "max_upload_bytes": max_upload_bytes},
        )
    if _PDF_MAGIC not in pdf_bytes[:1024]:
        raise PdfValidationError(
            "File content does not have a valid PDF header (%PDF-).",
            details={"reason": "missing_pdf_magic_header"},
        )


# Some reports print the degree sign as a raised zero, so "17° 24' 27.80" N" is extracted as
# "170 24' 27.80" N". Repair it ONLY when the printed number is impossible (> 90 N/S or > 180 E/W).
_RAISED_ZERO_DEGREE_RE = re.compile(
    r"(?<![\d.])(\d{1,2})0(\s*\d{1,2}\s*['’′]\s*\d{1,2}(?:\.\d+)?\s*(?:[\"”″]|''|’’|′′)\s*"
    r"((?:NORTH|SOUTH|EAST|WEST|North|South|East|West|north|south|east|west)\b|[NSEW](?![a-z])))"
)
# The same raised zero when the axis is named before the number instead ("Latitude: 170 24' 27.80\"").
_LABELLED_RAISED_ZERO_RE = re.compile(
    r"\b(lat(?:itude)?|long?(?:itude)?)(\.?\s*[:=-]?\s*)(\d{1,2})0(?=\s*\d{1,2}(?:\.\d+)?\s*['’′])",
    re.IGNORECASE,
)
# Look-alikes some PDFs use for the degree sign: superscript zero, ring above, small raised o, plain o.
_DEGREE_LOOKALIKE_RE = re.compile(r"(?<=\d)\s?[⁰˚ᵒ∘oO](?=\s*\d{1,2}(?:\.\d+)?\s*['’′])")


def repair_raised_zero_degrees(text: str) -> str:
    """Turn an impossible DMS degree value ending in a raised zero back into a degree sign."""

    def _fix(match: re.Match[str]) -> str:
        limit = 90 if match.group(3)[0].upper() in "NS" else 180
        if int(match.group(1) + "0") <= limit:
            return match.group(0)
        following = match.string[match.end() : match.end() + 1]
        return f"{match.group(1)}°{match.group(2)}" + (" " if following.isalnum() else "")

    def _fix_labelled(match: re.Match[str]) -> str:
        label, gap, degrees = match.groups()
        limit = 90 if label.lower().startswith("lat") else 180
        if int(degrees + "0") <= limit:
            return match.group(0)
        return f"{label}{gap}{degrees}°"

    text = _DEGREE_LOOKALIKE_RE.sub("°", text)
    return _LABELLED_RAISED_ZERO_RE.sub(_fix_labelled, _RAISED_ZERO_DEGREE_RE.sub(_fix, text))


def separate_glued_lines(sorted_text: str, raw_text: str) -> str:
    """Put back the space where sorted extraction joined two printed lines ("fromthe", "5.2km")."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    for first, second in zip(lines, lines[1:]):
        if first.endswith("-"):
            continue
        tail, head = first[-14:], second[:14]
        sorted_text = sorted_text.replace(tail + head, f"{tail} {head}")
    return sorted_text


def _count_alnum(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _classify_and_score_page(page_num: int, text: str) -> tuple[int, int]:
    """Return deterministic (tier, score) for a single 1-indexed page. Lower tier = higher priority."""
    low = text.lower()

    has_coord_symbol = bool(_COORD_SYMBOL_RE.search(text))
    has_lat_lon = ("latitude" in low and "longitude" in low) or (
        "lat." in low and "long." in low
    )
    t1_hits = sum(1 for term in _TIER1_HEADING_TERMS if term in low)

    has_distance_num = bool(_DISTANCE_NUM_RE.search(text))
    t2_hits = sum(1 for term in _TIER2_HEADING_TERMS if term in low)

    general_hits = sum(1 for term in _GENERAL_EIA_TERMS if term in low)
    early_bonus = 2 if (page_num <= 5 and _count_alnum(text) >= _MIN_TEXT_PAGE_ALNUM) else 0

    score = (
        (6 if has_coord_symbol else 0)
        + (6 if has_lat_lon else 0)
        + (5 * t1_hits)
        + (4 if has_distance_num else 0)
        + (4 * t2_hits)
        + (3 * general_hits)
        + early_bonus
    )

    if has_coord_symbol or has_lat_lon or t1_hits > 0:
        return (1, score)
    if (t2_hits > 0 and has_distance_num) or t2_hits >= 2:
        return (2, score)
    return (4, score)


_DISTANCE_PAIR_NUM_RE = re.compile(
    r"(?<!sq\.\s)(?<!sq\s)(?<!square\s)\b\d+(?:\.\d+)?\s*(?:kms?|kilometers?|kilometres?|meters?|metres?|m)\b(?!/\s*h|ph|[²2])",
    re.IGNORECASE,
)
_DISTANCE_PAIR_PLACE_RE = re.compile(
    r"\b(?:rivers?|nalas?|nallahs?|lakes?|cheruvus?|kuntas?|ponds?|tanks?|dams?|barrages?|"
    r"reservoirs?|forests?|sanctuar(?:y|ies)|national\s+parks?|wetlands?|canals?|"
    r"schools?|colleges?|hospitals?|temples?|villages?|habitations?|settlements?|"
    r"colon(?:y|ies)|monuments?)\b",
    re.IGNORECASE,
)
_SQ_KM_PREFIX_RE = re.compile(r"(?:sq\.?\s*|square\s+)$", re.IGNORECASE)
_DISTANCE_PAIR_WINDOW = 110


def count_distance_pairs(text: str) -> int:
    """Count numbers with km/m (ignoring km/h and sq km) within ~110 chars of nature/people place words."""
    if not text:
        return 0
    place_spans = [(m.start(), m.end()) for m in _DISTANCE_PAIR_PLACE_RE.finditer(text)]
    if not place_spans:
        return 0
    pairs = 0
    for nm in _DISTANCE_PAIR_NUM_RE.finditer(text):
        prefix = text[max(0, nm.start() - 12) : nm.start()]
        if _SQ_KM_PREFIX_RE.search(prefix):
            continue
        ns, ne = nm.start(), nm.end()
        if any(
            (ps <= ne + _DISTANCE_PAIR_WINDOW and pe >= ns - _DISTANCE_PAIR_WINDOW)
            for ps, pe in place_spans
        ):
            pairs += 1
    return pairs


def select_candidate_pages(
    pages: dict[int, str],
    *,
    max_candidate_pages: int,
    max_candidate_chars: int,
) -> tuple[list[int], str, list[int]]:
    """Deterministically select up to max_candidate_pages strictly within max_candidate_chars.

    Guarantees len(candidate_text_for_llm) <= max_candidate_chars in all cases, including
    when the top-ranked page alone exceeds max_candidate_chars (truncating only the LLM
    candidate copy while preserving complete unmodified text in `pages`).
    Returns (selected_pages, candidate_text_for_llm, truncated_page_numbers).
    """
    total_pages = len(pages)
    all_page_nums = sorted(pages.keys())

    # If the entire PDF fits within both page and character budgets, select all pages whole.
    full_chunks = [f"=== PDF PAGE {p} ===\n{pages[p]}" for p in all_page_nums]
    full_text = "\n\n".join(full_chunks)
    if total_pages <= max_candidate_pages and len(full_text) <= max_candidate_chars:
        return all_page_nums, full_text, []

    alnum_by_page = {p: _count_alnum(pages[p]) for p in all_page_nums}
    page_rank: dict[int, tuple[int, int]] = {}
    seed_pages: list[int] = []

    for p in all_page_nums:
        tier, score = _classify_and_score_page(p, pages[p])
        page_rank[p] = (tier, score)
        if tier in (1, 2):
            seed_pages.append(p)

    # Tier 3: ±1 neighbouring continuation pages of Tier 1 and Tier 2 seeds
    for seed in seed_pages:
        _, seed_score = page_rank[seed]
        for neighbour in (seed - 1, seed + 1):
            if neighbour in page_rank and alnum_by_page[neighbour] >= _MIN_TEXT_PAGE_ALNUM:
                cur_tier, cur_score = page_rank[neighbour]
                if cur_tier > 3:
                    page_rank[neighbour] = (3, max(cur_score, max(1, seed_score - 1)))

    # Strict deterministic ordering (ADR-08):
    # 1. Always include page 1 first (names the site).
    # 2. Up to 6 best coordinate / site-location pages (tier == 1, score DESC).
    # 3. Pages with nature/people distance pairs (pairs DESC, score DESC).
    # 4. Today's ranking (tier ASC, score DESC, page_num ASC) for all remaining pages.
    pairs_by_page = {p: count_distance_pairs(pages[p]) for p in all_page_nums}

    ordered: list[int] = []
    seen: set[int] = set()

    def _add_page(p: int) -> None:
        if p not in seen:
            seen.add(p)
            ordered.append(p)

    if 1 in pages:
        _add_page(1)

    coord_pages = sorted(
        (p for p in all_page_nums if page_rank[p][0] == 1 and p not in seen),
        key=lambda p: (-page_rank[p][1], p),
    )
    for p in coord_pages[:6]:
        _add_page(p)

    pair_pages = sorted(
        (p for p in all_page_nums if pairs_by_page[p] > 0 and p not in seen),
        key=lambda p: (-pairs_by_page[p], -page_rank[p][1], p),
    )
    for p in pair_pages:
        _add_page(p)

    fallback_pages = sorted(
        (p for p in all_page_nums if p not in seen),
        key=lambda p: (page_rank[p][0], -page_rank[p][1], p),
    )
    for p in fallback_pages:
        _add_page(p)

    chosen: list[int] = []
    running_chars = 0
    for p in ordered:
        if len(chosen) >= max_candidate_pages:
            break
        chunk = f"=== PDF PAGE {p} ===\n{pages[p]}"
        projected = running_chars + (2 if chosen else 0) + len(chunk)
        if projected > max_candidate_chars:
            continue
        chosen.append(p)
        running_chars = projected

    # Deterministic fallback when every individual page exceeds max_candidate_chars:
    # select top-ranked page and truncate ONLY its LLM-bound copy to max_candidate_chars.
    if not chosen and all_page_nums:
        top_page = ordered[0]
        full_chunk = f"=== PDF PAGE {top_page} ===\n{pages[top_page]}"
        truncated_text = full_chunk[:max_candidate_chars]
        return [top_page], truncated_text, [top_page]

    chosen.sort()
    candidate_text = "\n\n".join(f"=== PDF PAGE {p} ===\n{pages[p]}" for p in chosen)
    return chosen, candidate_text, []


def extract_pdf_document(
    pdf_bytes: bytes,
    filename: Optional[str] = None,
    *,
    settings: Optional[Settings] = None,
    max_upload_bytes: Optional[int] = None,
    on_page_progress: Optional[Callable[[int, int], None]] = None,
) -> ExtractedPdfDocument:
    """Validate, extract 1-indexed page text, and select high-signal candidate pages."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    safe_name = sanitize_filename(filename)
    size_limit = (
        max_upload_bytes if max_upload_bytes is not None else cfg.max_upload_mb * 1024 * 1024
    )

    validate_pdf_bytes(pdf_bytes, max_upload_bytes=size_limit)

    pages: dict[int, str] = {}
    sparse_image_pages: list[int] = []
    alnum_counts: list[int] = []

    with PYMUPDF_LOCK:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            raise PdfValidationError(
                "Unable to open PDF; file may be malformed or corrupted.",
                details={"error_type": type(exc).__name__},
            ) from exc

        try:
            if doc.is_encrypted or doc.needs_pass:
                raise PdfValidationError(
                    "Encrypted or password-protected PDFs are not supported.",
                    details={"reason": "encrypted_pdf"},
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise PdfValidationError(
                    "PDF contains zero pages.",
                    details={"reason": "zero_pages"},
                )
            if total_pages > cfg.max_pdf_pages:
                raise PdfValidationError(
                    f"PDF has {total_pages} pages, exceeding the maximum limit of {cfg.max_pdf_pages} pages.",
                    details={"total_pages": total_pages, "max_pdf_pages": cfg.max_pdf_pages},
                )

            if on_page_progress is not None:
                on_page_progress(0, total_pages)

            for idx in range(total_pages):
                page_num = idx + 1
                page = doc.load_page(idx)
                text = repair_raised_zero_degrees(
                    separate_glued_lines(
                        page.get_text("text", sort=True) or "", page.get_text("text") or ""
                    )
                )
                pages[page_num] = text
                alnum = _count_alnum(text)
                alnum_counts.append(alnum)
                if len(page.get_images()) > 0 and alnum < _SPARSE_IMAGE_PAGE_ALNUM:
                    sparse_image_pages.append(page_num)
                if on_page_progress is not None and (
                    page_num % 8 == 0 or page_num == total_pages
                ):
                    on_page_progress(page_num, total_pages)
        finally:
            doc.close()

    total_alnum = sum(alnum_counts)
    text_pages = sum(1 for count in alnum_counts if count >= _MIN_TEXT_PAGE_ALNUM)
    text_page_ratio = text_pages / total_pages

    # Distinguish fully scanned PDFs from short valid PDFs and mixed scanned/text PDFs
    is_fully_scanned = (
        total_alnum < 50
        or (total_pages >= 5 and text_pages == 0)
        or (total_pages >= 5 and text_page_ratio < 0.15 and total_alnum < 300)
    )
    if is_fully_scanned:
        raise ScannedPdfError(
            "This PDF does not contain a usable extractable text layer. Scanned or image-only PDFs are out of scope.",
            details={
                "total_pages": total_pages,
                "text_pages_found": text_pages,
                "total_alnum_chars": total_alnum,
            },
        )

    selected_pages, candidate_text, truncated_pages = select_candidate_pages(
        pages,
        max_candidate_pages=cfg.max_candidate_pages,
        max_candidate_chars=cfg.max_candidate_chars,
    )

    selected_count = len(selected_pages)
    unselected_count = total_pages - selected_count
    truncated_pages_sorted = sorted(truncated_pages)
    is_partial = (unselected_count > 0) or (len(truncated_pages_sorted) > 0)
    coverage_ratio = round(selected_count / total_pages, 6)

    coverage_warnings: list[str] = []
    warnings: list[str] = []

    if unselected_count > 0:
        partial_msg = (
            f"Targeted scan: selected {selected_count} of {total_pages} pages "
            f"({coverage_ratio * 100:.1f}%) using deterministic EIA signal ranking. "
            "Unselected pages were not sent to Gemini; this is not a complete EIA audit."
        )
        coverage_warnings.append(partial_msg)
        warnings.append(partial_msg)

    if truncated_pages_sorted:
        trunc_list = ", ".join(str(p) for p in truncated_pages_sorted)
        trunc_msg = (
            f"Candidate text for page(s) {trunc_list} exceeded the {cfg.max_candidate_chars}-character "
            "LLM budget and was truncated in candidate_text_for_llm; full page text is preserved in pages."
        )
        coverage_warnings.append(trunc_msg)
        warnings.append(trunc_msg)

    if sparse_image_pages:
        preview = ", ".join(str(p) for p in sparse_image_pages[:10])
        suffix = f" (+{len(sparse_image_pages) - 10} more)" if len(sparse_image_pages) > 10 else ""
        img_msg = (
            f"{len(sparse_image_pages)} page(s) contain embedded images with minimal extractable text "
            f"(pages: {preview}{suffix}); image-only tables or maps are not OCR'd."
        )
        coverage_warnings.append(img_msg)
        warnings.append(img_msg)

    coverage = DocumentCoverage(
        total_pages=total_pages,
        selected_pages=selected_pages,
        selected_pages_count=selected_count,
        unselected_pages_count=unselected_count,
        truncated_pages=truncated_pages_sorted,
        coverage_ratio=coverage_ratio,
        is_partial_analysis=is_partial,
        selection_methodology=_SELECTION_METHODOLOGY,
        coverage_warnings=coverage_warnings,
    )

    duration_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "PDF extracted",
        extra={
            "pdf_filename": safe_name,
            "total_pages": total_pages,
            "selected_pages_count": selected_count,
            "coverage_ratio": coverage_ratio,
            "sparse_image_pages_count": len(sparse_image_pages),
            "duration_ms": duration_ms,
        },
    )

    return ExtractedPdfDocument(
        filename=safe_name,
        pages=pages,
        coverage=coverage,
        candidate_text_for_llm=candidate_text,
        warnings=warnings,
    )
