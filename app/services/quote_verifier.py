"""Deterministic Quote Gate service (Block 4 — P0.5).

Verifies Gemini-extracted verbatim quotes against original 1-indexed PDF page text.
Purely local, deterministic, and offline: zero Gemini calls, zero network calls,
never mutates source PDF text or Gemini candidate objects, and never logs raw
document text or quotes.
"""

from bisect import bisect_left
import logging
import re
import unicodedata
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.contracts import ExtractedPdfDocument, QuoteVerificationResult
from app.models.gemini_schemas import (
    GeminiClaimCandidate,
    GeminiCoordinateCandidate,
    GeminiExtractionOutput,
    GeminiSiteLocality,
)

logger = logging.getLogger(__name__)

# Applied BEFORE NFKC so characters altered by NFKC (e.g., U+00BA -> 'o', U+2033 -> "''")
# are mapped cleanly to their intended canonical forms.
_PRE_NFKC_MAP = {
    "\u00ba": "\u00b0",  # masculine ordinal º -> degree sign °
    "\u2032": "'",       # prime ′ -> '
    "\u2033": '"',       # double prime ″ -> "
    "\u2013": "-",       # en dash – -> -
    "\u2014": "-",       # em dash — -> -
    "\u2212": "-",       # minus sign − -> -
    "\u2010": "-",       # Unicode hyphen ‐ -> -
    "\u2011": "-",       # non-breaking hyphen ‑ -> -
    "\u2018": "'",       # left single quote ‘ -> '
    "\u2019": "'",       # right single quote ’ -> '
    "\u201c": '"',       # left double quote “ -> "
    "\u201d": '"',       # right double quote ” -> "
}

_INVISIBLE_CHARS = frozenset({"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"})
_NUMERIC_SEPARATORS = frozenset({".", ",", "/", "\u2044"})

# Non-overlapping horizontal-space quantifiers around the newline (no overlapping \s*).
_SOFT_HYPHEN_LINEBREAK_RE = re.compile(r"\u00ad[ \t]*(?:\r\n|\r|\n)[ \t]*")
_ANY_LINEBREAK_HYPHEN_RE = re.compile(r"(?<=\w)-[ \t]*(?:\r\n|\r|\n)[ \t]*(?=\w)")

_DEFAULT_CONTEXT_RADIUS_CHARS = 120
_DEFAULT_MAX_SNIPPET_CHARS = 500


class VerifiedCoordinateCandidate(BaseModel):
    """Frozen pairing of an unmodified coordinate candidate and its Quote Gate result."""

    model_config = ConfigDict(frozen=True)

    candidate: GeminiCoordinateCandidate
    verification: QuoteVerificationResult


class VerifiedClaimCandidate(BaseModel):
    """Frozen pairing of an unmodified claim candidate and its Quote Gate result."""

    model_config = ConfigDict(frozen=True)

    candidate: GeminiClaimCandidate
    verification: QuoteVerificationResult


class VerifiedSiteLocality(BaseModel):
    """Frozen pairing of site_locality candidate, Quote Gate result, and name-in-quote check."""

    model_config = ConfigDict(frozen=True)

    candidate: GeminiSiteLocality
    verification: QuoteVerificationResult
    all_names_in_quote: bool = False


class QuoteGateResult(BaseModel):
    """Frozen aggregate result of verifying all coordinate and claim candidates."""

    model_config = ConfigDict(frozen=True)

    project_name: Optional[str] = None
    coordinate_candidates: list[VerifiedCoordinateCandidate] = Field(default_factory=list)
    site_locality: Optional[VerifiedSiteLocality] = None
    claims: list[VerifiedClaimCandidate] = Field(default_factory=list)


def _is_strict_int(value: Any) -> bool:
    """Return True strictly for genuine int values (rejecting bool, str, float, None)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _failed_result(reported_page: Optional[int]) -> QuoteVerificationResult:
    """Build a safe failed QuoteVerificationResult without fabricating a page number."""
    safe_page = reported_page if _is_strict_int(reported_page) else None
    return QuoteVerificationResult(
        gemini_reported_page=safe_page,
        matched_pdf_page=None,
        quote_verified=False,
        quote_match_method="failed",
        page_mismatch=False,
        page_mismatch_warning=None,
        context_snippet=None,
    )


def _resolve_effective_total_pages(
    pages: dict[int, str],
    total_pages: Optional[int],
) -> int:
    """Return strict positive total_pages if supplied, otherwise max(pages, default=0)."""
    if _is_strict_int(total_pages) and total_pages >= 1:
        return total_pages
    valid_keys = [k for k in pages if _is_strict_int(k) and k >= 1]
    return max(valid_keys, default=0)


def _build_canonical_text(text: str) -> tuple[str, list[int], list[bool]]:
    """Build canonical text, original-character offset map, and optional-hyphen flags.

    Steps (comparison-only; original text is never modified):
    1. Pre-NFKC character mapping (dashes, primes, masculine ordinal, curly quotes)
       followed by Unicode NFKC normalization on base+combining-mark clusters.
    2. Line-break resolution:
       - Soft hyphen + line break removed together (no char/offset emitted).
       - Hyphen + line break between two letters: break removed, hyphen kept with
         is_optional_hyphen=True so each letter hyphen can independently match joined
         or hyphen-kept forms.
       - Hyphen + line break where not both sides are letters (e.g., "5-\\n10",
         "NH-\\n44"): break removed, hyphen kept as non-optional.
    3. Remaining soft hyphens and zero-width invisible characters stripped.
    4. Whitespace collapsed to single space mapped to first original whitespace index,
       leading/trailing whitespace trimmed, and .casefold() applied.
    """
    stage1_chars: list[str] = []
    stage1_offsets: list[int] = []

    n = len(text)
    idx = 0
    while idx < n:
        cluster_start = idx
        idx += 1
        while idx < n and unicodedata.combining(text[idx]) != 0:
            idx += 1
        cluster = text[cluster_start:idx]
        pre_mapped = "".join(_PRE_NFKC_MAP.get(ch, ch) for ch in cluster)
        nfkc = unicodedata.normalize("NFKC", pre_mapped)
        for ch in nfkc:
            stage1_chars.append(ch)
            stage1_offsets.append(cluster_start)

    stage1_text = "".join(stage1_chars)
    removed_indices: set[int] = set()
    optional_hyphen_stage1: set[int] = set()

    # Soft hyphen followed by line break: remove both soft hyphen and line break together
    for match in _SOFT_HYPHEN_LINEBREAK_RE.finditer(stage1_text):
        removed_indices.update(range(match.start(), match.end()))

    # Line-break hyphens between word characters
    for match in _ANY_LINEBREAK_HYPHEN_RE.finditer(stage1_text):
        hyphen_idx = match.start()
        if hyphen_idx in removed_indices:
            continue
        left_ch = stage1_chars[hyphen_idx - 1]
        right_ch = stage1_chars[match.end()]
        # Always remove the line break and horizontal spacing after the hyphen
        removed_indices.update(range(hyphen_idx + 1, match.end()))
        # Only when BOTH sides are letters is the hyphen optional (joined or kept)
        if left_ch.isalpha() and right_ch.isalpha():
            optional_hyphen_stage1.add(hyphen_idx)

    norm_chars: list[str] = []
    orig_offsets: list[int] = []
    is_optional_hyphen: list[bool] = []
    pending_ws = False
    ws_first_orig = -1

    for k, ch in enumerate(stage1_chars):
        if k in removed_indices or ch in _INVISIBLE_CHARS:
            continue
        src_idx = stage1_offsets[k]
        if ch.isspace():
            if not pending_ws:
                pending_ws = True
                ws_first_orig = src_idx
            continue

        if pending_ws and norm_chars:
            norm_chars.append(" ")
            orig_offsets.append(ws_first_orig)
            is_optional_hyphen.append(False)
        pending_ws = False

        if k in optional_hyphen_stage1:
            norm_chars.append("-")
            orig_offsets.append(src_idx)
            is_optional_hyphen.append(True)
            continue

        for folded in ch.casefold():
            norm_chars.append(folded)
            orig_offsets.append(src_idx)
            is_optional_hyphen.append(False)

    return "".join(norm_chars), orig_offsets, is_optional_hyphen


def _normalize_with_offset_map(text: str) -> tuple[str, list[int]]:
    """Return joined canonical text and its original-character offset map."""
    canon_text, offsets, optional_flags = _build_canonical_text(text)
    norm_chars: list[str] = []
    norm_offsets: list[int] = []
    for ch, off, is_opt in zip(canon_text, offsets, optional_flags):
        if is_opt:
            continue
        norm_chars.append(ch)
        norm_offsets.append(off)
    return "".join(norm_chars), norm_offsets


def normalize_quote_text(text: str) -> str:
    """Return comparison-only joined normalized text using the Quote Gate pipeline."""
    norm_text, _ = _normalize_with_offset_map(text)
    return norm_text


def canonicalize_text(text: str) -> str:
    """Return Block 4 canonicalized text for downstream evidence reuse."""
    return normalize_quote_text(text)


def contains_canonical_evidence(haystack: str, needle: str) -> bool:
    """Return True iff needle matches haystack using Block 4 canonical & boundary rules."""
    if not isinstance(haystack, str) or not isinstance(needle, str):
        return False
    if not haystack or not needle.strip():
        return False
    norm_needle = normalize_quote_text(needle)
    if not norm_needle:
        return False
    canon_hay, _, opt_hyphens = _build_canonical_text(haystack)
    return _find_boundary_valid_normalized_match(canon_hay, opt_hyphens, norm_needle) is not None


def _has_valid_match_boundaries(
    canon_text: str,
    is_optional_hyphen: list[bool],
    start: int,
    end: int,
) -> bool:
    """Validate word/number/range/fraction/line-break boundaries on canonical text."""
    n = len(canon_text)
    if start < 0 or end <= start or end > n:
        return False

    # Move start and end inward past spaces before checking; reject if nothing is left
    while start < end and canon_text[start] == " ":
        start += 1
    while end > start and canon_text[end - 1] == " ":
        end -= 1
    if start >= end:
        return False

    # A line-break hyphen is never a word boundary
    if start > 0 and is_optional_hyphen[start - 1]:
        return False
    if is_optional_hyphen[start]:
        return False
    if end < n and is_optional_hyphen[end]:
        return False
    if is_optional_hyphen[end - 1]:
        return False

    # Left boundary checks
    if start > 0:
        first = canon_text[start]
        prev = canon_text[start - 1]
        if first.isalnum() and prev.isalnum():
            return False
        if first.isdigit():
            # Decimal, thousands, or fraction separator: e.g. "5 km" in "2.5 km", "2 km" in "1/2 km" / "½ km"
            if prev in _NUMERIC_SEPARATORS and start >= 2 and canon_text[start - 2].isdigit():
                return False
            # Numeric range dash with or without spaces: "5-10", "5 - 10", "5–10", "5-\n10"
            i = start - 1
            if i >= 0 and canon_text[i] == " ":
                i -= 1
            if i >= 0 and canon_text[i] == "-":
                i -= 1
                if i >= 0 and canon_text[i] == " ":
                    i -= 1
                if i >= 0 and canon_text[i].isdigit():
                    return False
        elif first in _NUMERIC_SEPARATORS:
            # ".5 km" in "2.5 km", ",500" in "1,500", "/2 km" in "1/2 km"
            if start + 1 < n and canon_text[start + 1].isdigit() and prev.isdigit():
                return False
        elif first == "-":
            # "-10 km" or "- 10 km" inside "5 - 10 km"
            j = start + 1
            if j < n and canon_text[j] == " ":
                j += 1
            if j < n and canon_text[j].isdigit():
                i = start - 1
                if i >= 0 and canon_text[i] == " ":
                    i -= 1
                if i >= 0 and canon_text[i].isdigit():
                    return False

    # Right boundary checks
    if end < n:
        last = canon_text[end - 1]
        nxt = canon_text[end]
        if last.isalnum() and nxt.isalnum():
            return False
        if last.isdigit():
            # Decimal, thousands, or fraction separator: e.g. "2" in "2.5 km", "1" in "1/2 km"
            if nxt in _NUMERIC_SEPARATORS and end + 1 < n and canon_text[end + 1].isdigit():
                return False
            # Numeric range dash with or without spaces: e.g. "5" inside "5-10 km" / "5 - 10 km"
            j = end
            if j < n and canon_text[j] == " ":
                j += 1
            if j < n and canon_text[j] == "-":
                j += 1
                if j < n and canon_text[j] == " ":
                    j += 1
                if j < n and canon_text[j].isdigit():
                    return False
        elif last in _NUMERIC_SEPARATORS:
            # "2." in "2.5 km", "1/" in "1/2 km"
            if end >= 2 and canon_text[end - 2].isdigit() and nxt.isdigit():
                return False
        elif last == "-":
            # "5-" or "5 -" inside "5 - 10 km"
            i = end - 2
            if i >= 0 and canon_text[i] == " ":
                i -= 1
            if i >= 0 and canon_text[i].isdigit():
                j = end
                if j < n and canon_text[j] == " ":
                    j += 1
                if j < n and canon_text[j].isdigit():
                    return False

    return True


def _find_boundary_valid_exact_match(
    page_text: str,
    exact_quote: str,
    canon_text: str,
    orig_offsets: list[int],
    is_optional_hyphen: list[bool],
) -> Optional[tuple[int, int]]:
    """Find first raw exact substring hit whose canonical span passes boundary checks."""
    pos = 0
    quote_len = len(exact_quote)
    while True:
        hit = page_text.find(exact_quote, pos)
        if hit == -1:
            return None
        raw_end = hit + quote_len
        c_start = bisect_left(orig_offsets, hit)
        c_end = bisect_left(orig_offsets, raw_end)
        if c_start < c_end and _has_valid_match_boundaries(
            canon_text, is_optional_hyphen, c_start, c_end
        ):
            return hit, raw_end
        pos = hit + 1


def _find_boundary_valid_normalized_match(
    canon_text: str,
    is_optional_hyphen: list[bool],
    norm_quote: str,
) -> Optional[tuple[int, int]]:
    """Find first boundary-valid match allowing each letter line-break hyphen independently."""
    if not norm_quote or not canon_text:
        return None

    first_char = norm_quote[0]
    n_page = len(canon_text)
    n_quote = len(norm_quote)
    pos = 0

    while True:
        start = canon_text.find(first_char, pos)
        if start == -1:
            return None

        if not is_optional_hyphen[start]:
            pi = start
            qi = 0
            while qi < n_quote and pi < n_page:
                if canon_text[pi] == norm_quote[qi]:
                    pi += 1
                    qi += 1
                elif is_optional_hyphen[pi]:
                    pi += 1
                else:
                    break
            if qi == n_quote and _has_valid_match_boundaries(
                canon_text, is_optional_hyphen, start, pi
            ):
                return start, pi

        pos = start + 1


def _slice_bounded_snippet(
    page_text: str,
    orig_start: int,
    orig_end: int,
    *,
    context_radius_chars: int,
    max_snippet_chars: int,
) -> Optional[str]:
    """Slice a bounded snippet from original unmodified page_text, or None if invalid."""
    if (
        not page_text
        or orig_start < 0
        or orig_end <= orig_start
        or orig_end > len(page_text)
        or max_snippet_chars <= 0
    ):
        return None

    radius = max(0, context_radius_chars)
    win_start = max(0, orig_start - radius)
    win_end = min(len(page_text), orig_end + radius)

    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(page_text) else ""
    snippet = f"{prefix}{page_text[win_start:win_end]}{suffix}"

    if len(snippet) > max_snippet_chars:
        if max_snippet_chars <= 3:
            return snippet[:max_snippet_chars]
        return snippet[: max_snippet_chars - 3] + "..."
    return snippet


def _snippet_from_normalized_span(
    page_text: str,
    orig_offsets: list[int],
    norm_start: int,
    norm_end: int,
    *,
    context_radius_chars: int,
    max_snippet_chars: int,
) -> Optional[str]:
    """Map a canonical match span back to original unmodified page_text, or None if unsafe."""
    if norm_start < 0 or norm_end <= norm_start or norm_end > len(orig_offsets):
        return None
    orig_start = orig_offsets[norm_start]
    orig_end = orig_offsets[norm_end - 1] + 1
    if orig_start < 0 or orig_end <= orig_start or orig_end > len(page_text):
        return None
    return _slice_bounded_snippet(
        page_text,
        orig_start,
        orig_end,
        context_radius_chars=context_radius_chars,
        max_snippet_chars=max_snippet_chars,
    )


def verify_quote(
    exact_quote: Optional[str],
    gemini_reported_page: Optional[int],
    pages: dict[int, str],
    *,
    total_pages: Optional[int] = None,
    context_radius_chars: int = _DEFAULT_CONTEXT_RADIUS_CHARS,
    max_snippet_chars: int = _DEFAULT_MAX_SNIPPET_CHARS,
) -> QuoteVerificationResult:
    """Deterministically verify a single quote against 1-indexed PDF page text.

    Strict matching order (with canonical boundary checks in ALL stages):
    1. Exact substring match on gemini_reported_page.
    2. Normalized match on gemini_reported_page.
    3. Adjacent-page normalized match ONLY on reported-1, then reported+1.
    4. Failed result (never searches full document, never fabricates a page).
    """
    if not _is_strict_int(gemini_reported_page):
        return _failed_result(None)

    reported = gemini_reported_page
    if reported < 1:
        return _failed_result(reported)

    if not isinstance(exact_quote, str) or not exact_quote.strip():
        return _failed_result(reported)

    if not isinstance(pages, dict):
        return _failed_result(reported)

    norm_quote = normalize_quote_text(exact_quote)
    if not norm_quote:
        return _failed_result(reported)

    effective_total = _resolve_effective_total_pages(pages, total_pages)
    if effective_total < 1 or reported > effective_total:
        return _failed_result(reported)

    reported_text = pages.get(reported)
    if isinstance(reported_text, str) and reported_text:
        canon_page, orig_offsets, opt_hyphens = _build_canonical_text(reported_text)

        # Stage 1: Exact substring match on reported page (checked on canonical boundaries)
        exact_span = _find_boundary_valid_exact_match(
            reported_text, exact_quote, canon_page, orig_offsets, opt_hyphens
        )
        if exact_span is not None:
            snippet = _slice_bounded_snippet(
                reported_text,
                exact_span[0],
                exact_span[1],
                context_radius_chars=context_radius_chars,
                max_snippet_chars=max_snippet_chars,
            )
            return QuoteVerificationResult(
                gemini_reported_page=reported,
                matched_pdf_page=reported,
                quote_verified=True,
                quote_match_method="exact",
                page_mismatch=False,
                page_mismatch_warning=None,
                context_snippet=snippet,
            )

        # Stage 2: Normalized match on reported page (per-hyphen optional & boundary-checked)
        norm_span = _find_boundary_valid_normalized_match(
            canon_page, opt_hyphens, norm_quote
        )
        if norm_span is not None:
            snippet = _snippet_from_normalized_span(
                reported_text,
                orig_offsets,
                norm_span[0],
                norm_span[1],
                context_radius_chars=context_radius_chars,
                max_snippet_chars=max_snippet_chars,
            )
            return QuoteVerificationResult(
                gemini_reported_page=reported,
                matched_pdf_page=reported,
                quote_verified=True,
                quote_match_method="normalized",
                page_mismatch=False,
                page_mismatch_warning=None,
                context_snippet=snippet,
            )

    # Stage 3: Adjacent-page normalized match ONLY (reported - 1, then reported + 1)
    adjacent_pages = [
        p for p in (reported - 1, reported + 1) if 1 <= p <= effective_total
    ]
    for adj_page in adjacent_pages:
        adj_text = pages.get(adj_page)
        if not isinstance(adj_text, str) or not adj_text:
            continue
        canon_adj, orig_offsets, opt_hyphens = _build_canonical_text(adj_text)
        norm_span = _find_boundary_valid_normalized_match(
            canon_adj, opt_hyphens, norm_quote
        )
        if norm_span is not None:
            snippet = _snippet_from_normalized_span(
                adj_text,
                orig_offsets,
                norm_span[0],
                norm_span[1],
                context_radius_chars=context_radius_chars,
                max_snippet_chars=max_snippet_chars,
            )
            return QuoteVerificationResult(
                gemini_reported_page=reported,
                matched_pdf_page=adj_page,
                quote_verified=True,
                quote_match_method="adjacent_page_normalized",
                page_mismatch=True,
                page_mismatch_warning=(
                    f"Gemini cited PDF page {reported}, but the quote was verified on "
                    f"adjacent PDF page {adj_page}."
                ),
                context_snippet=snippet,
            )

    # Stage 4: No match
    return _failed_result(reported)


def verify_coordinate_candidate(
    candidate: GeminiCoordinateCandidate,
    pdf_doc: ExtractedPdfDocument,
) -> VerifiedCoordinateCandidate:
    """Verify a single coordinate candidate against full extracted PDF pages."""
    verification = verify_quote(
        candidate.exact_quote,
        candidate.gemini_reported_page,
        pdf_doc.pages,
        total_pages=pdf_doc.coverage.total_pages,
    )
    return VerifiedCoordinateCandidate(candidate=candidate, verification=verification)


def verify_claim_candidate(
    candidate: GeminiClaimCandidate,
    pdf_doc: ExtractedPdfDocument,
) -> VerifiedClaimCandidate:
    """Verify a single claim candidate against full extracted PDF pages."""
    verification = verify_quote(
        candidate.exact_quote,
        candidate.gemini_reported_page,
        pdf_doc.pages,
        total_pages=pdf_doc.coverage.total_pages,
    )
    return VerifiedClaimCandidate(candidate=candidate, verification=verification)


def verify_site_locality(
    candidate: GeminiSiteLocality,
    pdf_doc: ExtractedPdfDocument,
) -> VerifiedSiteLocality:
    """Verify site_locality exact_quote against the PDF and ensure every name used appears in it."""
    verification = verify_quote(
        candidate.exact_quote,
        candidate.page,
        pdf_doc.pages,
        total_pages=pdf_doc.coverage.total_pages,
    )
    canon_quote = canonicalize_text(candidate.exact_quote)
    names = [
        val.strip()
        for val in (candidate.village, candidate.mandal, candidate.district, candidate.state)
        if isinstance(val, str) and val.strip()
    ]
    all_in = bool(names) and all(
        re.search(rf"\b{re.escape(canonicalize_text(n))}\b", canon_quote) is not None
        for n in names
    )
    return VerifiedSiteLocality(
        candidate=candidate,
        verification=verification,
        all_names_in_quote=all_in,
    )


def verify_extraction_quotes(
    extraction: GeminiExtractionOutput,
    pdf_doc: ExtractedPdfDocument,
) -> QuoteGateResult:
    """Verify all coordinate, locality, and claim candidates in a GeminiExtractionOutput."""
    verified_coords = [
        verify_coordinate_candidate(coord, pdf_doc)
        for coord in extraction.coordinate_candidates
    ]
    verified_locality = (
        verify_site_locality(extraction.site_locality, pdf_doc)
        if extraction.site_locality is not None
        else None
    )
    verified_claims = [
        verify_claim_candidate(claim, pdf_doc)
        for claim in extraction.claims
    ]

    coord_ok = sum(1 for item in verified_coords if item.verification.quote_verified)
    claim_ok = sum(1 for item in verified_claims if item.verification.quote_verified)
    total_checked = len(verified_coords) + len(verified_claims)
    total_failed = total_checked - (coord_ok + claim_ok)
    page_mismatches = sum(
        1
        for item in (*verified_coords, *verified_claims)
        if item.verification.page_mismatch
    )

    logger.info(
        "Quote Gate verification completed",
        extra={
            "pdf_filename": pdf_doc.filename,
            "coordinate_candidates_checked": len(verified_coords),
            "coordinate_quotes_verified": coord_ok,
            "claim_candidates_checked": len(verified_claims),
            "claim_quotes_verified": claim_ok,
            "quotes_failed": total_failed,
            "page_mismatches_count": page_mismatches,
        },
    )

    return QuoteGateResult(
        project_name=extraction.project_name,
        coordinate_candidates=verified_coords,
        site_locality=verified_locality,
        claims=verified_claims,
    )
