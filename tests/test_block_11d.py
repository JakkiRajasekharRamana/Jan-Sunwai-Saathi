"""Offline tests for Block 11D (Site Location & Spelling Fix)."""

import math

from app.services.coordinate_parser import parse_project_location
from app.services.geo_resolver import _safe_spelling_equal
from app.services.pdf_processor import repair_raised_zero_degrees


def test_11d_01_raised_zero_with_north_east_and_curly_quotes() -> None:
    """'17041’02.76’’ North' and '78011’ 49.61’’ East' are repaired to 17° and 78°."""
    lat_repaired = repair_raised_zero_degrees("17041’02.76’’ North")
    lng_repaired = repair_raised_zero_degrees("78011’ 49.61’’ East")
    assert lat_repaired.startswith("17°")
    assert lng_repaired.startswith("78°")


def test_11d_02_valid_80_degrees_left_unchanged() -> None:
    """Valid '80 24' 00\" N' is left unchanged."""
    raw = '80 24\' 00" N'
    assert repair_raised_zero_degrees(raw) == raw


def test_11d_03_proposed_location_coordinates_parsed_from_page() -> None:
    """parse_project_location extracts an exact point near 17.6841, 78.1971 from the page text."""
    page_text = (
        "The co-ordinates of the proposed location are "
        "Latitude: 17°41’02.76’’ North Longitude: 78°11’ 49.61’’ East."
    )
    loc = parse_project_location([], {1: page_text})
    assert loc.status == "exact_point" and loc.point is not None
    assert math.isclose(loc.point.lat, 17.6841, abs_tol=1e-3)
    assert math.isclose(loc.point.lng, 78.1971, abs_tol=1e-3)


def test_11d_04_hatnoora_matches_hathnoora_and_khanapur_rejects_reddikhanapur() -> None:
    """'Hatnoora' matches 'Hathnoora'; 'Khanapur' does not match 'Reddikhanapur'."""
    assert _safe_spelling_equal("Hatnoora", "Hathnoora", "place") is True
    assert _safe_spelling_equal("Khanapur", "Reddikhanapur", "place") is False
