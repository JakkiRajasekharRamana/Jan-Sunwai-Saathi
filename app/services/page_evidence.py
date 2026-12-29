"""Thread-safe PyMuPDF page rendering and quote highlight rectangle extraction (Block 9B Part A).

Provides:
- PYMUPDF_LOCK: shared lock protecting all PyMuPDF calls in this module (never held during
  Gemini or OpenStreetMap calls; documents are always closed in finally blocks).
- render_page_thumbnails: low-DPI (~40 dpi) JPEGs for selected pages.
- build_page_evidence: ~130 dpi JPEG renders (capped at 16 pages) and fractional (0..1)
  displayed-page highlight rectangles for site coordinates, claims, and other mentions.

Evidence failures are strictly best-effort and never fail the analysis pipeline.
"""

import base64
import logging
import threading
from typing import Any, Optional

import pymupdf

from app.models.schemas import ProjectLocation, VerifiedClaim

logger = logging.getLogger(__name__)

# PyMuPDF is not thread-safe across concurrent worker threads; serialize all fitz usage here.
PYMUPDF_LOCK = threading.Lock()

DEFAULT_THUMBNAIL_DPI = 40
DEFAULT_THUMBNAIL_QUALITY = 68
DEFAULT_EVIDENCE_DPI = 130
DEFAULT_EVIDENCE_QUALITY = 78
DEFAULT_MAX_EVIDENCE_PAGES = 16


def _rect_to_display_fraction(
    rect: pymupdf.Rect,
    page: pymupdf.Page,
) -> Optional[dict[str, float]]:
    """Transform an unrotated search_for Rect into displayed-page fractional [0..1] coords."""
    disp_rect = rect * page.rotation_matrix
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    if pw <= 0.0 or ph <= 0.0:
        return None

    x0 = max(0.0, min(1.0, float(disp_rect.x0) / pw))
    y0 = max(0.0, min(1.0, float(disp_rect.y0) / ph))
    x1 = max(0.0, min(1.0, float(disp_rect.x1) / pw))
    y1 = max(0.0, min(1.0, float(disp_rect.y1) / ph))
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    if w <= 0.0 or h <= 0.0:
        return None

    return {
        "x": round(x0, 6),
        "y": round(y0, 6),
        "w": round(w, 6),
        "h": round(h, 6),
    }


def _search_quote_rects(page: pymupdf.Page, quote: Optional[str]) -> list[dict[str, float]]:
    """Return ALL fractional highlight rectangles for a quote on a page, or [] if unmatched."""
    if not quote or not quote.strip():
        return []

    raw_rects = page.search_for(quote)
    if not raw_rects:
        collapsed = " ".join(quote.split())
        if collapsed and collapsed != quote:
            raw_rects = page.search_for(collapsed)
    if not raw_rects:
        return []

    result: list[dict[str, float]] = []
    for r in raw_rects:
        frac = _rect_to_display_fraction(r, page)
        if frac is not None:
            result.append(frac)
    return result


def render_page_thumbnails(
    pdf_bytes: bytes,
    selected_pages: list[int],
    *,
    dpi: int = DEFAULT_THUMBNAIL_DPI,
    quality: int = DEFAULT_THUMBNAIL_QUALITY,
) -> list[dict[str, Any]]:
    """Render small JPEG thumbnails (~40 dpi) for the selected 1-based PDF pages."""
    if not pdf_bytes or not selected_pages:
        return []

    thumbnails: list[dict[str, Any]] = []
    try:
        with PYMUPDF_LOCK:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                page_count = doc.page_count
                for page_num in selected_pages:
                    if not (1 <= page_num <= page_count):
                        continue
                    try:
                        page = doc[page_num - 1]
                        pix = page.get_pixmap(dpi=dpi, alpha=False)
                        jpg_bytes = pix.tobytes("jpeg", jpg_quality=quality)
                        thumbnails.append(
                            {
                                "page": page_num,
                                "width": pix.width,
                                "height": pix.height,
                                "jpeg_base64": base64.b64encode(jpg_bytes).decode("ascii"),
                            }
                        )
                    except Exception as exc:
                        logger.warning(
                            "Thumbnail render skipped for page",
                            extra={"page": page_num, "error_type": type(exc).__name__},
                        )
            finally:
                doc.close()
    except Exception as exc:
        logger.warning(
            "Thumbnail rendering failed",
            extra={"error_type": type(exc).__name__},
        )
    return thumbnails


def build_page_evidence(
    pdf_bytes: bytes,
    *,
    project_location: ProjectLocation,
    claims: list[VerifiedClaim],
    other_mentions: list[dict[str, Any]],
    dpi: int = DEFAULT_EVIDENCE_DPI,
    quality: int = DEFAULT_EVIDENCE_QUALITY,
    max_pages: int = DEFAULT_MAX_EVIDENCE_PAGES,
) -> dict[str, Any]:
    """Render cited PDF pages (~130 dpi JPEG, capped at max_pages) and extract highlight rects.

    Also populates `rects` on each entry in `other_mentions` in place when its page is
    available. Never raises: on failure returns partial or empty evidence cleanly.
    """
    evidence: dict[str, Any] = {
        "pages": {},
        "project_location_rects": [],
        "claim_rects": {},
        "capped_pages_dropped": 0,
    }
    if not pdf_bytes:
        return evidence

    # Collect unique cited pages in priority order: site coordinate -> claims -> other_mentions
    ordered_pages: list[int] = []
    seen_pages: set[int] = set()

    def _add_page(p: Optional[int]) -> None:
        if isinstance(p, int) and p >= 1 and p not in seen_pages:
            seen_pages.add(p)
            ordered_pages.append(p)

    _add_page(project_location.matched_pdf_page)
    for claim in claims:
        _add_page(claim.matched_pdf_page)
    for mention in other_mentions:
        _add_page(mention.get("page"))
        for mp in mention.get("pages", []):
            _add_page(mp)

    pages_to_render = ordered_pages[:max_pages]
    evidence["capped_pages_dropped"] = max(0, len(ordered_pages) - len(pages_to_render))

    try:
        with PYMUPDF_LOCK:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                page_count = doc.page_count

                # 1. Render up to max_pages cited pages as JPEG
                for page_num in pages_to_render:
                    if not (1 <= page_num <= page_count):
                        continue
                    try:
                        page = doc[page_num - 1]
                        pix = page.get_pixmap(dpi=dpi, alpha=False)
                        jpg_bytes = pix.tobytes("jpeg", jpg_quality=quality)
                        evidence["pages"][str(page_num)] = {
                            "page": page_num,
                            "width": pix.width,
                            "height": pix.height,
                            "jpeg_base64": base64.b64encode(jpg_bytes).decode("ascii"),
                        }
                    except Exception as exc:
                        logger.warning(
                            "Evidence page render skipped",
                            extra={"page": page_num, "error_type": type(exc).__name__},
                        )

                # 2. Project location quote rectangles
                loc_page = project_location.matched_pdf_page
                if (
                    project_location.quote_verified
                    and isinstance(loc_page, int)
                    and 1 <= loc_page <= page_count
                    and project_location.source_quote
                ):
                    try:
                        evidence["project_location_rects"] = _search_quote_rects(
                            doc[loc_page - 1], project_location.source_quote
                        )
                    except Exception as exc:
                        logger.warning(
                            "Project location rect search failed",
                            extra={"error_type": type(exc).__name__},
                        )

                # 3. Claim quote rectangles
                for claim in claims:
                    cp = claim.matched_pdf_page
                    if (
                        claim.quote_verified
                        and isinstance(cp, int)
                        and 1 <= cp <= page_count
                        and claim.exact_quote
                    ):
                        try:
                            evidence["claim_rects"][claim.claim_id] = _search_quote_rects(
                                doc[cp - 1], claim.exact_quote
                            )
                        except Exception as exc:
                            evidence["claim_rects"][claim.claim_id] = []
                            logger.warning(
                                "Claim rect search failed",
                                extra={"claim_id": claim.claim_id, "error_type": type(exc).__name__},
                            )
                    else:
                        evidence["claim_rects"][claim.claim_id] = []

                # 4. Other-mentions sentence rectangles across EVERY listed page
                for mention in other_mentions:
                    sentence = mention.get("sentence")
                    raw_pages = mention.get("pages")
                    mention_pages: list[int] = (
                        [p for p in raw_pages if isinstance(p, int) and 1 <= p <= page_count]
                        if isinstance(raw_pages, list)
                        else []
                    )
                    if not mention_pages:
                        mp = mention.get("page")
                        if isinstance(mp, int) and 1 <= mp <= page_count:
                            mention_pages = [mp]

                    rects_by_page: dict[str, list[dict[str, float]]] = {}
                    if isinstance(sentence, str):
                        for mp in mention_pages:
                            try:
                                rects_by_page[str(mp)] = _search_quote_rects(
                                    doc[mp - 1], sentence
                                )
                            except Exception as exc:
                                rects_by_page[str(mp)] = []
                                logger.warning(
                                    "Other-mention rect search failed",
                                    extra={"page": mp, "error_type": type(exc).__name__},
                                )

                    mention["rects_by_page"] = rects_by_page

                    # Choose main "page" as the page with the fewest rectangles (>= 1)
                    pages_with_rects = [
                        (len(rects_by_page[str(mp)]), mp)
                        for mp in mention_pages
                        if len(rects_by_page.get(str(mp), [])) >= 1
                    ]
                    if pages_with_rects:
                        pages_with_rects.sort(key=lambda item: (item[0], item[1]))
                        best_page = pages_with_rects[0][1]
                        mention["page"] = best_page
                        mention["rects"] = rects_by_page[str(best_page)]
                    else:
                        first_p = mention.get("page")
                        mention["rects"] = (
                            rects_by_page.get(str(first_p), [])
                            if isinstance(first_p, int)
                            else []
                        )
            finally:
                doc.close()
    except Exception as exc:
        logger.warning(
            "Page evidence extraction failed",
            extra={"error_type": type(exc).__name__},
        )

    return evidence
