"""Local offline unit tests for Block 5 Coordinate Parsing, Datum Validation & Precision Gate."""

import copy
import math
import socket

import pytest

from app.models.contracts import QuoteVerificationResult
from app.models.gemini_schemas import GeminiCoordinateCandidate
from app.models.schemas import DatumStatus
from app.services.coordinate_parser import parse_project_location
from app.services.quote_verifier import VerifiedCoordinateCandidate


def _verified_cand(
    *,
    raw_coord: str,
    quote: str,
    datum_text: str | None = None,
    reported_page: int = 1,
    matched_page: int | None = None,
    quote_verified: bool = True,
    method: str = "exact",
) -> VerifiedCoordinateCandidate:
    m_page = (reported_page if matched_page is None else matched_page) if quote_verified else None
    mismatch = bool(quote_verified and m_page is not None and m_page != reported_page)
    return VerifiedCoordinateCandidate(
        candidate=GeminiCoordinateCandidate(
            raw_coordinate_text=raw_coord,
            datum_text=datum_text,
            gemini_reported_page=reported_page,
            exact_quote=quote,
        ),
        verification=QuoteVerificationResult(
            gemini_reported_page=reported_page,
            matched_pdf_page=m_page,
            quote_verified=quote_verified,
            quote_match_method=method if quote_verified else "failed",  # type: ignore[arg-type]
            page_mismatch=mismatch,
            page_mismatch_warning=(
                f"Gemini cited page {reported_page}, verified on page {m_page}."
                if mismatch
                else None
            ),
            context_snippet=quote if quote_verified else None,
        ),
    )


def test_parse_dms_ddm_dd_hemisphere_positions_labels_and_double_apostrophe_seconds() -> None:
    # DMS with two apostrophes ('') as seconds mark + WGS84
    q_dms = "Project site coordinates: 17°23'06''N, 78°29'12''E (WGS84)."
    loc_dms = parse_project_location(
        [_verified_cand(raw_coord="17°23'06''N, 78°29'12''E", quote=q_dms, datum_text="WGS84")],
        {1: q_dms},
    )
    assert loc_dms.status == "exact_point"
    assert loc_dms.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc_dms.point is not None
    assert loc_dms.point.lat == pytest.approx(17 + 23 / 60 + 6 / 3600, abs=1e-6)
    assert loc_dms.point.lng == pytest.approx(78 + 29 / 60 + 12 / 3600, abs=1e-6)

    # Leading hemisphere + masculine ordinal º and prime ′ / double prime ″
    q_pre = "Project location: N 17\u00ba23\u203206\u2033, E 78\u00ba29\u203212\u2033 (WGS84)."
    loc_pre = parse_project_location(
        [_verified_cand(raw_coord="N 17\u00ba23\u203206\u2033, E 78\u00ba29\u203212\u2033", quote=q_pre)],
        {1: q_pre},
    )
    assert loc_pre.status == "exact_point"
    assert loc_pre.point is not None
    assert loc_pre.point.lat == pytest.approx(17.385, abs=1e-6)

    # DDM (degrees with decimal minutes)
    q_ddm = "Site coordinates (WGS84): 17°23.10'N, 78°29.20'E."
    loc_ddm = parse_project_location(
        [_verified_cand(raw_coord="17°23.10'N, 78°29.20'E", quote=q_ddm)],
        {1: q_ddm},
    )
    assert loc_ddm.status == "exact_point"
    assert loc_ddm.point is not None
    assert loc_ddm.point.lat == pytest.approx(17 + 23.10 / 60, abs=1e-6)
    assert loc_ddm.point.lng == pytest.approx(78 + 29.20 / 60, abs=1e-6)

    # DD with Latitude / Longitude labels
    q_dd = "Project site: Latitude 17.3850, Longitude 78.4867 (WGS84)."
    loc_dd = parse_project_location(
        [_verified_cand(raw_coord="Latitude 17.3850, Longitude 78.4867", quote=q_dd)],
        {1: q_dd},
    )
    assert loc_dd.status == "exact_point"
    assert loc_dd.point is not None
    assert loc_dd.point.lat == pytest.approx(17.3850, abs=1e-6)
    assert loc_dd.point.lng == pytest.approx(78.4867, abs=1e-6)


def test_reject_invalid_minutes_seconds_ambiguous_axes_out_of_india_and_swapped_axes() -> None:
    bad_cases = [
        "Project site: 17°60'06\"N, 78°29'12\"E (WGS84).",  # minutes >= 60
        "Project site: 17°23'60\"N, 78°29'12\"E (WGS84).",  # seconds >= 60
        "Project site: 17.3850, 78.4867 (WGS84).",          # missing/ambiguous axes
        "Project site: 17°23'06\"S, 78°29'12\"E (WGS84).",  # South hemisphere (outside India)
        "Project site: 42.0000°N, 78.4867°E (WGS84).",      # North of India (> 38 N)
        "Project site: Latitude 78.4867, Longitude 17.3850 (WGS84).",  # Swapped; never silently swap
    ]
    for q in bad_cases:
        raw = q.split(": ", 1)[1].split(" (WGS84)", 1)[0]
        loc = parse_project_location([_verified_cand(raw_coord=raw, quote=q)], {1: q})
        assert loc.status == "uncertain"
        assert loc.point is None


def test_precision_radius_derivation_including_decimal_seconds_minutes_and_coarser_axis() -> None:
    lat = 17.385
    factor = 0.5 * 111.32 * math.sqrt(1.0 + math.cos(math.radians(lat)) ** 2)

    # DMS integer seconds -> step = 1/3600 (~0.021 km)
    q_dms = "Project site: 17°23'06\"N, 78°29'12\"E (WGS84)."
    loc_dms = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_dms)], {1: q_dms}
    )
    assert loc_dms.precision_radius_km == pytest.approx(factor / 3600.0, abs=1e-5)

    # DMS decimal seconds (1 decimal) -> step = 0.1/3600
    q_dms_dec = "Project site: 17°23'06.0\"N, 78°29'12.0\"E (WGS84)."
    loc_dms_dec = parse_project_location(
        [_verified_cand(raw_coord="17°23'06.0\"N, 78°29'12.0\"E", quote=q_dms_dec)], {1: q_dms_dec}
    )
    assert loc_dms_dec.precision_radius_km == pytest.approx(factor * 0.1 / 3600.0, abs=1e-5)

    # Coarser axis rule: lat has 4 decimals (1e-4), lng has 2 decimals (1e-2) -> must use 1e-2!
    q_mixed = "Project site: Latitude 17.3850, Longitude 78.49 (WGS84)."
    loc_mixed = parse_project_location(
        [_verified_cand(raw_coord="Latitude 17.3850, Longitude 78.49", quote=q_mixed)], {1: q_mixed}
    )
    assert loc_mixed.precision_radius_km == pytest.approx(factor * 1e-2, abs=1e-5)


def test_datum_invented_wgs84_everest_wgs72_post_negation_unrecognised_and_page_source() -> None:
    # Invented WGS84 beside a genuine quote whose page never mentions WGS84 -> NOT_STATED
    q_no_datum = "Project site coordinates: 17°23'06\"N, 78°29'12\"E."
    loc_inv = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_no_datum, datum_text="WGS84")],
        {1: q_no_datum},
    )
    assert loc_inv.status == "exact_point"
    assert loc_inv.datum_status == DatumStatus.NOT_STATED

    # Everest 1956, Everest spheroid, Everest ellipsoid, WGS72 -> NON_WGS84_STATED
    for datum_phrase in ("Everest 1956", "Everest spheroid", "Everest ellipsoid", "WGS72"):
        q = f"Project site coordinates ({datum_phrase}): 17°23'06\"N, 78°29'12\"E."
        loc = parse_project_location(
            [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q)], {1: q}
        )
        assert loc.datum_status == DatumStatus.NON_WGS84_STATED

    # Pre- and post-negation of WGS84 -> NON_WGS84_STATED (never WGS84_EXPLICIT)
    for neg_phrase in (
        "Coordinates are not in WGS84: 17°23'06\"N, 78°29'12\"E.",
        "Project site 17°23'06\"N, 78°29'12\"E. WGS84 was not used.",
        "Project site 17°23'06\"N, 78°29'12\"E. WGS84 not adopted.",
    ):
        loc = parse_project_location(
            [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=neg_phrase)],
            {1: neg_phrase},
        )
        assert loc.datum_status == DatumStatus.NON_WGS84_STATED

    # Grounded unrecognised datum_text -> NOT_STATED with note EVEN IF WGS84 appears on the page
    page_unrec = "Project site: 17°23'06\"N, 78°29'12\"E (Local Mine Grid 2005). General map uses WGS84."
    q_unrec = "Project site: 17°23'06\"N, 78°29'12\"E (Local Mine Grid 2005)."
    loc_unrec = parse_project_location(
        [
            _verified_cand(
                raw_coord="17°23'06\"N, 78°29'12\"E",
                quote=q_unrec,
                datum_text="Local Mine Grid 2005",
            )
        ],
        {1: page_unrec},
    )
    assert loc_unrec.datum_status == DatumStatus.NOT_STATED
    assert "not a recognised datum" in loc_unrec.notes

    # Page-sourced datum (not in quote) must say so in notes
    page_with_wgs = "All coordinates on this page are in WGS84. Project site: 17°23'06\"N, 78°29'12\"E."
    loc_page_datum = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote="Project site: 17°23'06\"N, 78°29'12\"E.")],
        {1: page_with_wgs},
    )
    assert loc_page_datum.datum_status == DatumStatus.WGS84_EXPLICIT
    assert "matched PDF page" in loc_page_datum.notes

    # Page mentioning both WGS84 and Everest 1956 outside quote -> NOT_STATED
    page_multi = "Old maps used Everest 1956; new maps use WGS84. Project site: 17°23'06\"N, 78°29'12\"E."
    loc_multi = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote="Project site: 17°23'06\"N, 78°29'12\"E.")],
        {1: page_multi},
    )
    assert loc_multi.datum_status == DatumStatus.NOT_STATED


def test_raw_coordinate_text_not_in_quote_rejected() -> None:
    q = "Project site is located near Hyderabad."
    loc = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q, datum_text="WGS84")],
        {1: q},
    )
    assert loc.status == "uncertain"
    assert loc.point is None
    assert loc.raw_coordinate_strings == []


def test_project_site_role_excludes_non_project_allows_nearby_and_marks_ambiguous_uncertain() -> None:
    # Non-project monitoring station excluded; project site kept
    q_mon = "AAQMS monitoring station A1: 17°25'00\"N, 78°31'00\"E (WGS84)."
    q_proj = "Project site coordinates: 17°23'06\"N, 78°29'12\"E (WGS84)."
    loc = parse_project_location(
        [
            _verified_cand(raw_coord="17°25'00\"N, 78°31'00\"E", quote=q_mon, reported_page=1),
            _verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_proj, reported_page=2),
        ],
        {1: q_mon, 2: q_proj},
    )
    assert loc.status == "exact_point"
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-6)
    assert "Excluded non-project" in loc.notes

    # Quote naming project site and mentioning a village nearby is allowed
    q_nearby = "Proposed plant site at 17°23'06\"N, 78°29'12\"E (WGS84), 3 km from Rampur village."
    loc_nearby = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_nearby)],
        {1: q_nearby},
    )
    assert loc_nearby.status == "exact_point"

    # Ambiguous ownership (both project site and village could own the coordinate) -> uncertain
    q_ambig = "Project site / Rampur village coordinates: 17°23'06\"N, 78°29'12\"E (WGS84)."
    loc_ambig = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_ambig)],
        {1: q_ambig},
    )
    assert loc_ambig.status == "uncertain"
    assert loc_ambig.point is None


def test_pillars_single_point_triggers_deferred_but_lease_or_boundary_alone_does_not() -> None:
    # Single point with BP-1 / pillar wording -> polygon_or_range_deferred (even though only 1 point!)
    q_pillar = "Boundary pillar BP-1: 17°23'06\"N, 78°29'12\"E (WGS84)."
    loc_pillar = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_pillar)],
        {1: q_pillar},
    )
    assert loc_pillar.status == "polygon_or_range_deferred"
    assert loc_pillar.point is None

    # Single point with "lease" or "boundary" alone does NOT trigger polygon_or_range_deferred
    q_lease = "Mining lease site location: 17°23'06\"N, 78°29'12\"E (WGS84)."
    loc_lease = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_lease)],
        {1: q_lease},
    )
    assert loc_lease.status == "exact_point"

    # Coordinate range in a single candidate -> polygon_or_range_deferred
    q_range = "Project extent: 17°23'00\"N to 17°24'30\"N, 78°29'00\"E to 78°30'30\"E (WGS84)."
    loc_range = parse_project_location(
        [
            _verified_cand(
                raw_coord="17°23'00\"N to 17°24'30\"N, 78°29'00\"E to 78°30'30\"E",
                quote=q_range,
            )
        ],
        {1: q_range},
    )
    assert loc_range.status == "polygon_or_range_deferred"
    assert loc_range.point is None


def test_duplicates_strict_overlap_no_touching_and_never_borrowing_datum() -> None:
    # Touching cells: 17°23'N and 17°24'N are NOT duplicates -> uncertain (no 0.5-deg rule!)
    q1 = "Project site: 17°23'N, 78°29'E (WGS84)."
    q2 = "Project site: 17°24'N, 78°29'E (WGS84)."
    loc_touch = parse_project_location(
        [
            _verified_cand(raw_coord="17°23'N, 78°29'E", quote=q1, reported_page=1),
            _verified_cand(raw_coord="17°24'N, 78°29'E", quote=q2, reported_page=2),
        ],
        {1: q1, 2: q2},
    )
    assert loc_touch.status == "uncertain"
    assert loc_touch.point is None

    # Overlapping duplicates: prefer most precise candidate that ITSELF states WGS84 (never borrow!)
    q_high_no_datum = "Project site: Latitude 17.38500, Longitude 78.48667."
    q_med_wgs84 = "Project site (WGS84): 17°23'06\"N, 78°29'12\"E."
    loc_dup = parse_project_location(
        [
            _verified_cand(
                raw_coord="Latitude 17.38500, Longitude 78.48667",
                quote=q_high_no_datum,
                reported_page=1,
            ),
            _verified_cand(
                raw_coord="17°23'06\"N, 78°29'12\"E",
                quote=q_med_wgs84,
                reported_page=2,
            ),
        ],
        {1: q_high_no_datum, 2: q_med_wgs84},
    )
    assert loc_dup.status == "exact_point"
    assert loc_dup.datum_status == DatumStatus.WGS84_EXPLICIT
    # Must have chosen the WGS84 candidate itself (page 2), NOT borrowed WGS84 onto page 1
    assert loc_dup.matched_pdf_page == 2

    # Conflicting datums across duplicates -> NOT_STATED
    q_everest = "Project site (Everest 1956): 17°23'06\"N, 78°29'12\"E."
    loc_conflict_datum = parse_project_location(
        [
            _verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_med_wgs84, reported_page=1),
            _verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_everest, reported_page=2),
        ],
        {1: q_med_wgs84, 2: q_everest},
    )
    assert loc_conflict_datum.status == "exact_point"
    assert loc_conflict_datum.datum_status == DatumStatus.NOT_STATED


def test_single_axis_or_unlabelled_raw_falls_back_to_verified_quote() -> None:
    q = "Project site: Latitude 17°23'06\"N, Longitude 78°29'12\"E (WGS84)."
    # raw_coordinate_text has only one axis -> fallback parses exact_quote (exactly 1 lat & 1 lng)
    loc = parse_project_location(
        [_verified_cand(raw_coord="17°23'06\"N", quote=q)],
        {1: q},
    )
    assert loc.status == "exact_point"
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-6)
    assert loc.point.lng == pytest.approx(78.486667, abs=1e-5)


def test_mixed_candidates_out_of_bounds_causes_uncertain_but_unparseable_or_failed_quote_keeps_point() -> None:
    q_good = "Project site: 17°23'06\"N, 78°29'12\"E (WGS84)."
    q_oob = "Project site: 45°00'00\"N, 78°29'12\"E (WGS84)."
    q_unparse = "Project site: near km stone 14."

    # Valid + out-of-bounds -> uncertain
    loc_oob = parse_project_location(
        [
            _verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_good, reported_page=1),
            _verified_cand(raw_coord="45°00'00\"N, 78°29'12\"E", quote=q_oob, reported_page=2),
        ],
        {1: q_good, 2: q_oob},
    )
    assert loc_oob.status == "uncertain"
    assert loc_oob.point is None

    # Valid + unparseable + failed-quote -> keeps valid point and records skipped ones in notes
    loc_keep = parse_project_location(
        [
            _verified_cand(raw_coord="17°23'06\"N, 78°29'12\"E", quote=q_good, reported_page=1),
            _verified_cand(raw_coord="km stone 14", quote=q_unparse, reported_page=2),
            _verified_cand(
                raw_coord="18°00'00\"N, 79°00'00\"E",
                quote="Fabricated quote.",
                reported_page=3,
                quote_verified=False,
            ),
        ],
        {1: q_good, 2: q_unparse},
    )
    assert loc_keep.status == "exact_point"
    assert loc_keep.point is not None
    assert "failed Quote Gate" in loc_keep.notes


def test_several_distinct_points_without_pillar_wording_return_uncertain() -> None:
    # Even 3 close points (< 0.5 deg apart) without pillar/range wording -> uncertain (Item 9)
    q1 = "Project location: 17.3850°N, 78.4867°E (WGS84)."
    q2 = "Project location: 17.4100°N, 78.5100°E (WGS84)."
    q3 = "Project location: 17.4300°N, 78.4900°E (WGS84)."
    loc = parse_project_location(
        [
            _verified_cand(raw_coord="17.3850°N, 78.4867°E", quote=q1, reported_page=1),
            _verified_cand(raw_coord="17.4100°N, 78.5100°E", quote=q2, reported_page=2),
            _verified_cand(raw_coord="17.4300°N, 78.4900°E", quote=q3, reported_page=3),
        ],
        {1: q1, 2: q2, 3: q3},
    )
    assert loc.status == "uncertain"
    assert loc.point is None


def test_no_candidates_all_failed_quotes_page_mismatch_and_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline coordinate parsing.")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)

    # Empty candidates
    loc_empty = parse_project_location([], {})
    assert loc_empty.status == "uncertain"
    assert loc_empty.quote_verified is False
    assert loc_empty.point is None

    # All quotes failed
    loc_failed = parse_project_location(
        [
            _verified_cand(
                raw_coord="17°23'06\"N, 78°29'12\"E",
                quote="Missing quote",
                quote_verified=False,
            )
        ],
        {1: "Unrelated text."},
    )
    assert loc_failed.status == "uncertain"
    assert loc_failed.quote_verified is False

    # Adjacent-page mismatch preserved without mutating pages
    pages = {2: "Project site: 17°23'06\"N, 78°29'12\"E (WGS84)."}
    pages_snap = copy.deepcopy(pages)
    loc_adj = parse_project_location(
        [
            _verified_cand(
                raw_coord="17°23'06\"N, 78°29'12\"E",
                quote="Project site: 17°23'06\"N, 78°29'12\"E (WGS84).",
                reported_page=1,
                matched_page=2,
                method="adjacent_page_normalized",
            )
        ],
        pages,
    )
    assert loc_adj.status == "exact_point"
    assert loc_adj.gemini_reported_page == 1
    assert loc_adj.matched_pdf_page == 2
    assert loc_adj.page_mismatch is True
    assert loc_adj.page_mismatch_warning is not None
    assert pages == pages_snap


# --- Block 5 Patch Regression Tests (Cases 1–26) ---

_C = '17°23\'06"N, 78°29\'12"E'


@pytest.mark.parametrize(
    ("case_id", "quote", "expected_status"),
    [
        (1, f"Government School is located 2.5 km from the project site at {_C} (WGS84).", None),
        (2, f"AAQ-1: {_C} (WGS84).", None),
        (3, f"Location of monitoring stations: {_C} (WGS84).", None),
        (4, f"Sampling site 3: {_C} (WGS84).", None),
        (5, "Project extent: 17°23' to 17°24'N, 78°29' to 78°30'E (WGS84).", "polygon_or_range_deferred"),
        (7, "Project site: Latitude 17.38 to 17.40, Longitude 78.48 (WGS84).", "polygon_or_range_deferred"),
        (8, 'Project site: 17°23.5 N, 78°29\'12"E (WGS84).', "uncertain"),
    ],
)
def test_patch_must_not_return_exact_point_single_page(
    case_id: int, quote: str, expected_status: str | None
) -> None:
    if case_id in (1, 2, 3, 4):
        raw = _C
    elif case_id == 5:
        raw = "17°23' to 17°24'N, 78°29' to 78°30'E"
    elif case_id == 7:
        raw = "Latitude 17.38 to 17.40, Longitude 78.48"
    else:
        raw = '17°23.5 N, 78°29\'12"E'
    loc = parse_project_location([_verified_cand(raw_coord=raw, quote=quote)], {1: quote})
    assert loc.status != "exact_point"
    if expected_status is not None:
        assert loc.status == expected_status


def test_patch_case_6_range_with_first_pair_raw_returns_deferred() -> None:
    quote = 'Project site: 17°23\'00"N, 78°29\'00"E to 17°24\'30"N, 78°30\'30"E (WGS84).'
    loc = parse_project_location(
        [_verified_cand(raw_coord='17°23\'00"N, 78°29\'00"E', quote=quote)],
        {1: quote},
    )
    assert loc.status == "polygon_or_range_deferred"


def test_patch_case_9_touching_minute_cells_return_uncertain() -> None:
    q1 = "Project site: 17°22'N, 78°29'E (WGS84)."
    q2 = "Project site: 17°23'N, 78°29'E (WGS84)."
    loc = parse_project_location(
        [
            _verified_cand(raw_coord="17°22'N, 78°29'E", quote=q1, reported_page=1),
            _verified_cand(raw_coord="17°23'N, 78°29'E", quote=q2, reported_page=2),
        ],
        {1: q1, 2: q2},
    )
    assert loc.status == "uncertain"


@pytest.mark.parametrize(
    ("case_id", "sentence"),
    [
        (10, "WGS84 datum was not used."),
        (11, "WGS84 has not been used."),
        (12, "Coordinates are not in the WGS84 datum."),
        (13, "Coordinates were not converted to WGS84."),
        (14, "Everest 1830 was used instead of WGS84."),
    ],
)
def test_patch_cases_10_to_14_must_not_return_wgs84_explicit(case_id: int, sentence: str) -> None:
    quote = f"Project site: {_C}. {sentence}"
    loc = parse_project_location([_verified_cand(raw_coord=_C, quote=quote)], {1: quote})
    assert loc.datum_status != DatumStatus.WGS84_EXPLICIT


@pytest.mark.parametrize("everest_form", ["Everest-1956", "Everest (1956)"])
def test_patch_case_15_everest_variants_in_quote_beat_wgs84_elsewhere_on_page(
    everest_form: str,
) -> None:
    quote = f"Project site ({everest_form}): {_C}."
    page = f"{quote} Regional overview map uses WGS84."
    loc = parse_project_location(
        [_verified_cand(raw_coord=_C, quote=quote, datum_text=None)],
        {1: page},
    )
    assert loc.datum_status != DatumStatus.WGS84_EXPLICIT
    assert loc.datum_status == DatumStatus.NON_WGS84_STATED


@pytest.mark.parametrize(
    ("case_id", "quote", "raw"),
    [
        (16, f"The proposed mine is located in Rampur village at {_C} (WGS84).", _C),
        (17, f"Project site, Sy. No. 45, Rampur Village: {_C} (WGS84).", _C),
        (18, f"Proposed plant site at {_C} (WGS84), 3 km from Rampur village.", _C),
        (19, 'Project site: N 17°23\'06" E 78°29\'12" (WGS84).', 'N 17°23\'06" E 78°29\'12"'),
        (20, f"Project site coordinates {_C} (WGS84).", '17°23\'06"N'),
        (21, 'Project site: 17°-23\'-06"N, 78°-29\'-12"E (WGS84).', '17°-23\'-06"N, 78°-29\'-12"E'),
        (22, 'Project site: 17°23\'06" North, 78°29\'12" East (WGS84).', '17°23\'06" North, 78°29\'12" East'),
        (23, f"Project site Latitude & Longitude: {_C} (WGS84).", f"Latitude & Longitude: {_C}"),
        (24, f"Project site: {_C} (17.3850°N, 78.4867°E) (WGS84).", _C),
    ],
)
def test_patch_cases_16_to_24_must_return_exact_point_wgs84(
    case_id: int, quote: str, raw: str
) -> None:
    loc = parse_project_location([_verified_cand(raw_coord=raw, quote=quote)], {1: quote})
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-3)
    assert loc.point.lng == pytest.approx(78.4867, abs=1e-3)


def test_patch_case_25_six_decimal_dd_verified_on_two_pages_is_duplicate() -> None:
    q = "Project site: 17.385000°N, 78.486667°E (WGS84)."
    raw = "17.385000°N, 78.486667°E"
    loc = parse_project_location(
        [
            _verified_cand(raw_coord=raw, quote=q, reported_page=1),
            _verified_cand(raw_coord=raw, quote=q, reported_page=2),
        ],
        {1: q, 2: q},
    )
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-3)
    assert loc.point.lng == pytest.approx(78.4867, abs=1e-3)


def test_patch_case_26_case_1_plus_project_site_returns_exact_point() -> None:
    q1 = f"Government School is located 2.5 km from the project site at {_C} (WGS84)."
    q2 = f"Project site: {_C} (WGS84)."
    loc = parse_project_location(
        [
            _verified_cand(raw_coord=_C, quote=q1, reported_page=1),
            _verified_cand(raw_coord=_C, quote=q2, reported_page=2),
        ],
        {1: q1, 2: q2},
    )
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-3)
    assert loc.point.lng == pytest.approx(78.4867, abs=1e-3)


# --- Block 5 Final Patch Regression Tests (Cases 1–23) ---


@pytest.mark.parametrize(
    ("case_id", "page", "quote", "raw", "expected_status"),
    [
        (
            1,
            f"The project site is located 2.5 km from Rampur Railway Station ({_C}) (WGS84).",
            f"The project site is located 2.5 km from Rampur Railway Station ({_C}) (WGS84).",
            _C,
            None,
        ),
        (
            2,
            f"Distance from the project site to Rampur School ({_C}) is 3 km (WGS84).",
            f"Distance from the project site to Rampur School ({_C}) is 3 km (WGS84).",
            _C,
            None,
        ),
        (
            3,
            f"For the project, the nearest village is Kothur at {_C} (WGS84).",
            f"For the project, the nearest village is Kothur at {_C} (WGS84).",
            _C,
            None,
        ),
        (
            4,
            f"Nearest thermal power plant: {_C} (WGS84).",
            f"Nearest thermal power plant: {_C} (WGS84).",
            _C,
            None,
        ),
        (
            5,
            f"The project area has several monuments. Golconda Fort: {_C} (WGS84).",
            f"Golconda Fort: {_C} (WGS84).",
            _C,
            None,
        ),
        (
            6,
            f"Corner coordinates of the mining lease: {_C} (WGS84).",
            f"{_C} (WGS84).",
            _C,
            "polygon_or_range_deferred",
        ),
        (
            7,
            "Project site: Latitude 17.23.06, Longitude 78.29.12 (WGS84).",
            "Project site: Latitude 17.23.06, Longitude 78.29.12 (WGS84).",
            "Latitude 17.23.06, Longitude 78.29.12",
            None,
        ),
        (
            8,
            "Project site: 17.38 and 17.40°N, 78.48°E (WGS84).",
            "Project site: 17.38 and 17.40°N, 78.48°E (WGS84).",
            "17.38 and 17.40°N, 78.48°E",
            "polygon_or_range_deferred",
        ),
    ],
)
def test_final_patch_cases_1_to_8_must_not_return_exact_point(
    case_id: int, page: str, quote: str, raw: str, expected_status: str | None
) -> None:
    loc = parse_project_location([_verified_cand(raw_coord=raw, quote=quote)], {1: page})
    assert loc.status != "exact_point"
    if expected_status is not None:
        assert loc.status == expected_status


@pytest.mark.parametrize(
    ("case_id", "sentence"),
    [
        (9, "A datum other than WGS84 was used."),
        (10, "No WGS84 coordinates are available."),
        (11, "WGS84 datum cannot be confirmed."),
        (12, "WGS84 reference system was not used."),
        (13, "All datums except WGS84 were considered."),
    ],
)
def test_final_patch_cases_9_to_13_must_not_return_wgs84_explicit(
    case_id: int, sentence: str
) -> None:
    quote = f"Project site: {_C}. {sentence}"
    loc = parse_project_location([_verified_cand(raw_coord=_C, quote=quote)], {1: quote})
    assert loc.datum_status != DatumStatus.WGS84_EXPLICIT


@pytest.mark.parametrize(
    ("case_id", "page", "quote", "raw"),
    [
        (
            14,
            'Project site: N17°23\'06", E78°29\'12" (WGS84).',
            'Project site: N17°23\'06", E78°29\'12" (WGS84).',
            'N17°23\'06", E78°29\'12"',
        ),
        (
            15,
            f"Project site Latitude, Longitude: {_C} (WGS84).",
            f"Project site Latitude, Longitude: {_C} (WGS84).",
            f"Latitude, Longitude: {_C}",
        ),
        (
            16,
            f"Project site Lat-Long: {_C} (WGS84).",
            f"Project site Lat-Long: {_C} (WGS84).",
            f"Lat-Long: {_C}",
        ),
        (
            17,
            f"Project site, Rampur Village ({_C}) (WGS84).",
            f"Project site, Rampur Village ({_C}) (WGS84).",
            _C,
        ),
        (
            18,
            f"Proposed plant near Rampur village at {_C} (WGS84).",
            f"Proposed plant near Rampur village at {_C} (WGS84).",
            _C,
        ),
        (
            19,
            'Project site: 17°23\'06" N and 78°29\'12" E (WGS84).',
            'Project site: 17°23\'06" N and 78°29\'12" E (WGS84).',
            '17°23\'06" N and 78°29\'12" E',
        ),
        (
            20,
            "Project site: 17.3850 N - 78.4867 E (WGS84).",
            "Project site: 17.3850 N - 78.4867 E (WGS84).",
            "17.3850 N - 78.4867 E",
        ),
        (
            21,
            f"Project site Survey No 45 (WGS84): {_C}.",
            f"Project site Survey No 45 (WGS84): {_C}.",
            _C,
        ),
        (
            22,
            'Location of the project site (WGS84). Latitude: 17°23\'06"N, Longitude: 78°29\'12"E.',
            'Latitude: 17°23\'06"N, Longitude: 78°29\'12"E.',
            'Latitude: 17°23\'06"N, Longitude: 78°29\'12"E',
        ),
    ],
)
def test_final_patch_cases_14_to_22_must_return_exact_point_wgs84(
    case_id: int, page: str, quote: str, raw: str
) -> None:
    loc = parse_project_location([_verified_cand(raw_coord=raw, quote=quote)], {1: page})
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(17.385, abs=1e-3)
    assert loc.point.lng == pytest.approx(78.4867, abs=1e-3)


def test_final_patch_case_23_trailing_distance_not_parsed_as_seconds() -> None:
    q = "Project site: N 17°23', E 78°29' 5 km from Medak (WGS84)."
    loc = parse_project_location(
        [_verified_cand(raw_coord="N 17°23', E 78°29'", quote=q)],
        {1: q},
    )
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.WGS84_EXPLICIT
    assert loc.point is not None
    assert loc.point.lng == pytest.approx(78 + 29 / 60, abs=1e-3)
    assert loc.precision_radius_km is not None
    assert loc.precision_radius_km > 1.0


def test_durgapur_split_prose_between_coords_grounds_via_readings_and_uses_quote_text() -> None:
    quote = (
        'The project site is located at Latitude of 23°31\'9"N and Longitude: 87°15\'56"E '
        "and will be developed on industrial land."
    )
    gemini_raw = '23°31\'9"N, 87°15\'56"E'
    loc = parse_project_location(
        [_verified_cand(raw_coord=gemini_raw, quote=quote)],
        {1: quote},
    )
    assert loc.status == "exact_point"
    assert loc.datum_status == DatumStatus.NOT_STATED
    assert loc.point is not None
    assert loc.point.lat == pytest.approx(23.519167, abs=1e-5)
    assert loc.point.lng == pytest.approx(87.265556, abs=1e-5)
    # raw_coordinate_strings must hold text from the verified quote, never Gemini's version
    assert len(loc.raw_coordinate_strings) == 1
    assert loc.raw_coordinate_strings[0] != gemini_raw
    assert '23°31\'9"n' in loc.raw_coordinate_strings[0].lower()
    assert '87°15\'56"e' in loc.raw_coordinate_strings[0].lower()


@pytest.mark.parametrize(
    "bad_raw",
    [
        '23°31\'8"N, 87°15\'56"E',  # changed digit
        '23°31\'9"E, 87°15\'56"N',  # swapped hemispheres/axes
        '87°15\'56"N, 23°31\'9"E',  # swapped values across axes
        'Lat: 23°31\'9"N',          # missing longitude axis (enters fallback path)
        '22°10\'05"N, 86°10\'05"E', # values not in quote
        '23°31\'N, 87°15\'E',       # different precision step
    ],
    ids=[
        "changed_digit",
        "swapped_hemispheres",
        "swapped_values",
        "missing_axis",
        "value_not_in_quote",
        "different_precision_step",
    ],
)
def test_split_prose_fallback_rejects_mismatched_raw_coordinate_text(bad_raw: str) -> None:
    quote = (
        'The project site is located at Latitude of 23°31\'9"N and Longitude: 87°15\'56"E '
        "and will be developed on industrial land."
    )
    loc = parse_project_location(
        [_verified_cand(raw_coord=bad_raw, quote=quote)],
        {1: quote},
    )
    assert loc.status == "uncertain"
    assert loc.point is None
