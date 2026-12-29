"""Offline tests for app.services.page_evidence (Block 9B Part A)."""

import base64

import pymupdf

from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceOperator,
    EvidenceConfidence,
    LatLng,
    ProjectLocation,
    Verdict,
    VerifiedClaim,
)
from app.services.page_evidence import build_page_evidence, render_page_thumbnails


def _claim(claim_id: str, page: int, quote: str, *, verified: bool = True) -> VerifiedClaim:
    return VerifiedClaim(
        claim_id=claim_id,
        category=ClaimCategory.TRANSPORT_INFRA,
        feature_name="Rampur Railway Station",
        claimed_text_summary="5 km",
        operator=DistanceOperator.EXACT,
        claimed_distance_km=5.0,
        gemini_reported_page=page,
        matched_pdf_page=page if verified else None,
        exact_quote=quote,
        quote_verified=verified,
        quote_match_method="exact" if verified else "failed",
        verdict=Verdict.CONSISTENT if verified else Verdict.CANNOT_VERIFY,
        evidence_confidence=EvidenceConfidence.OPEN_COMMUNITY_AGREEMENT,
        reason_code="MEASURED_WITHIN_TOLERANCE" if verified else "QUOTE_NOT_VERIFIED",
        rule_applied="RULE_14" if verified else "RULE_01",
        explanation="Test explanation.",
        measurement_method="Direct Karney WGS84 geodesic",
    )


def _loc(page: int, quote: str) -> ProjectLocation:
    return ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        point=LatLng(lat=23.519167, lng=87.265556),
        precision_radius_km=0.001,
        gemini_reported_page=page,
        matched_pdf_page=page,
        source_quote=quote,
        quote_verified=True,
    )


def _assert_valid_fractional_rects(rects: list[dict[str, float]]) -> None:
    assert len(rects) >= 1
    for r in rects:
        assert set(r.keys()) == {"x", "y", "w", "h"}
        assert 0.0 <= r["x"] < 1.0
        assert 0.0 <= r["y"] < 1.0
        assert 0.0 < r["w"] <= 1.0
        assert 0.0 < r["h"] <= 1.0
        assert r["x"] + r["w"] <= 1.0 + 1e-6
        assert r["y"] + r["h"] <= 1.0 + 1e-6


def test_portrait_landscape_rotated_and_multiline_highlight_rects() -> None:
    doc = pymupdf.open()

    # Page 1: Portrait (595 x 842)
    p1 = doc.new_page(width=595, height=842)
    p1_quote = "Project site: 23.519167 N, 87.265556 E (WGS84)."
    p1.insert_text((60, 120), p1_quote, fontsize=12)

    # Page 2: Landscape (842 x 595)
    p2 = doc.new_page(width=842, height=595)
    p2_quote = "Rampur Railway Station is 5 km from the project site."
    p2.insert_text((80, 140), p2_quote, fontsize=12)

    # Page 3: Rotated 90 deg (portrait mediabox rotated to landscape display)
    p3 = doc.new_page(width=595, height=842)
    p3_quote = "Waria Railway Station is 1 km from the project site."
    p3.insert_text((100, 200), p3_quote, fontsize=12)
    p3.set_rotation(90)

    # Page 4: Multi-line wrapped quote in narrow box
    p4 = doc.new_page(width=595, height=842)
    p4_quote = "Durgapur Railway Station is located at an aerial distance of about 6 km from the project site."
    p4.insert_textbox(pymupdf.Rect(60, 100, 240, 260), p4_quote, fontsize=12)

    pdf_bytes = doc.tobytes()
    doc.close()

    claims = [
        _claim("claim-1", 2, p2_quote),
        _claim("claim-2", 3, p3_quote),
        _claim("claim-3", 4, p4_quote),
        _claim("claim-4", 1, "This quote does not exist anywhere on page one."),
    ]
    other_mentions = [
        {
            "claim_id": "claim-2",
            "feature_name": "Waria Railway Station",
            "distance_km": 1.5,
            "sentence": p3_quote,
            "page": 3,
            "pages": [3],
            "rects": [],
        }
    ]

    ev = build_page_evidence(
        pdf_bytes,
        project_location=_loc(1, p1_quote),
        claims=claims,
        other_mentions=other_mentions,
    )

    assert set(ev["pages"].keys()) == {"1", "2", "3", "4"}
    # Portrait: height > width
    assert ev["pages"]["1"]["height"] > ev["pages"]["1"]["width"]
    # Landscape: width > height
    assert ev["pages"]["2"]["width"] > ev["pages"]["2"]["height"]
    # Rotated 90 deg: displayed width > height
    assert ev["pages"]["3"]["width"] > ev["pages"]["3"]["height"]
    # Valid JPEG bytes
    jpg = base64.b64decode(ev["pages"]["1"]["jpeg_base64"])
    assert jpg[:2] == b"\xff\xd8"

    _assert_valid_fractional_rects(ev["project_location_rects"])
    _assert_valid_fractional_rects(ev["claim_rects"]["claim-1"])
    _assert_valid_fractional_rects(ev["claim_rects"]["claim-2"])
    # Rotated 90 deg text inserted at x=100, y=200 on 595x842 rotates to right side (x > 0.7)
    assert ev["claim_rects"]["claim-2"][0]["x"] > 0.7

    # Multi-line quote produces multiple line rectangles
    _assert_valid_fractional_rects(ev["claim_rects"]["claim-3"])
    assert len(ev["claim_rects"]["claim-3"]) >= 2

    # Missing match returns empty list (never guesses a box)
    assert ev["claim_rects"]["claim-4"] == []

    # Other mention rects populated
    _assert_valid_fractional_rects(other_mentions[0]["rects"])


def test_evidence_image_cap_at_16_pages_and_thumbnails() -> None:
    doc = pymupdf.open()
    for p in range(1, 21):
        page = doc.new_page()
        page.insert_text((50, 72), f"Page {p}: Station {p} is {p} km away.", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    claims = [_claim(f"claim-{p}", p, f"Station {p} is {p} km away.") for p in range(1, 21)]
    ev = build_page_evidence(
        pdf_bytes,
        project_location=_loc(1, "Page 1"),
        claims=claims,
        other_mentions=[],
        max_pages=16,
    )

    assert len(ev["pages"]) == 16
    assert ev["capped_pages_dropped"] == 4

    thumbs = render_page_thumbnails(pdf_bytes, [1, 2, 3])
    assert len(thumbs) == 3
    assert [t["page"] for t in thumbs] == [1, 2, 3]
    for t in thumbs:
        assert base64.b64decode(t["jpeg_base64"])[:2] == b"\xff\xd8"


def test_evidence_failure_never_raises() -> None:
    ev = build_page_evidence(
        b"corrupt-not-a-pdf",
        project_location=_loc(1, "quote"),
        claims=[_claim("claim-1", 1, "quote")],
        other_mentions=[],
    )
    assert ev["pages"] == {}
    assert render_page_thumbnails(b"corrupt-not-a-pdf", [1]) == []


def test_other_mention_rects_by_page_picks_page_with_fewest_rects() -> None:
    doc = pymupdf.open()
    sentence = "Waria RS is located at 1.5 km from the project site."

    # Page 1 (e.g. narrow column -> wraps into >= 2 rectangles)
    p1 = doc.new_page(width=595, height=842)
    p1.insert_textbox(pymupdf.Rect(50, 80, 200, 220), sentence, fontsize=11)

    # Page 2 (wide line -> 1 single clean rectangle)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 120), sentence, fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()

    mentions = [
        {
            "claim_id": "claim-1",
            "feature_name": "Waria Railway Station",
            "distance_km": 1.5,
            "sentence": sentence,
            "page": 1,
            "pages": [1, 2],
            "rects": [],
        }
    ]
    build_page_evidence(
        pdf_bytes,
        project_location=_loc(1, sentence),
        claims=[],
        other_mentions=mentions,
    )

    m = mentions[0]
    assert set(m["rects_by_page"].keys()) == {"1", "2"}
    assert len(m["rects_by_page"]["1"]) >= 2
    assert len(m["rects_by_page"]["2"]) == 1
    # Main "page" must switch to page 2 (fewest rectangles >= 1)
    assert m["page"] == 2
    assert m["rects"] == m["rects_by_page"]["2"]
