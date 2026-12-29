"""Deterministic coordinate parsing, datum validation & precision gate (Block 5 — P0.6).

Consumes Block 4 VerifiedCoordinateCandidate outputs and original matched-page text.
Reuses Block 4 canonical text and boundary logic (zero second normalizer).
Purely local, deterministic, and offline: zero Gemini calls, zero network calls,
no distance calculation, no OSM/geo-resolution, and no verdict assignment.
"""

from dataclasses import dataclass
import logging
import math
import re
from typing import Literal, Optional

from app.models.contracts import QuoteVerificationResult
from app.models.gemini_schemas import GeminiCoordinateCandidate
from app.models.schemas import DatumStatus, LatLng, ProjectLocation
from app.services.quote_verifier import (
    VerifiedCoordinateCandidate,
    _build_canonical_text,
    canonicalize_text,
    contains_canonical_evidence,
)

logger = logging.getLogger(__name__)

# Frozen Rev 7 India geographical bounds
_INDIA_LAT_MIN = 6.0
_INDIA_LAT_MAX = 38.0
_INDIA_LNG_MIN = 68.0
_INDIA_LNG_MAX = 98.0

# Rev 7 mean degree-to-km factor for half-diagonal precision derivation
_KM_PER_DEG = 111.32

# Ownership patterns (singular & plural, plus AAQ codes; "sampling site" is NOT "site")
_FEATURE_OWNER_RE = re.compile(
    r"\b(?:"
    r"(?:monitoring|sampling|observation|meteorological|weather|groundwater|ambient\s+air)\s+"
    r"(?:stations?|locations?|sites?|points?|wells?)|"
    r"aaq(?:ms?|m)?[\s-]?\d+|aaqms?|"
    r"piezometers?|bore[\s-]?wells?|tube[\s-]?wells?|hand[\s-]?pumps?|"
    r"effluent\s+discharges?|stack\s+locations?|chimneys?|"
    r"railway\s+stations?|bus\s+stands?|airports?|"
    r"schools?|colleges?|hospitals?|dispensar(?:y|ies)|"
    r"temples?|mosques?|churches?|"
    r"villages?|habitations?|settlements?|"
    r"sanctuar(?:y|ies)|national\s+parks?|(?:reserve|protected)\s+forests?|"
    r"rivers?|reservoirs?|dams?|barrages?|lakes?|ponds?"
    r")\b"
)

_ADDRESS_FEATURE_RE = re.compile(r"\b(?:villages?|habitations?|settlements?)\b")

_PROJECT_OWNER_RE = re.compile(
    r"\b(?:"
    r"project\s+(?:sites?|locations?|areas?|coordinates?|boundar(?:y|ies)|extents?)|"
    r"proposed\s+(?:projects?|plants?|mines?|quarr(?:y|ies)|location(?!s?\s+(?:of|for)\b))|"
    r"(?:plant|mine|factory)\s+sites?|"
    r"mining\s+leases?|lease\s+(?:areas?|boundar(?:y|ies))|"
    r"site\s+(?:coordinates?|locations?)|"
    r"(?:corner|pillar)\s+coordinates?|"
    r"unit\s+locations?|industrial\s+units?|"
    r"projects?|plants?|mines?|quarr(?:y|ies)|"
    r"(?<!sampling\s)(?<!monitoring\s)(?<!observation\s)(?<!dump\s)(?<!disposal\s)(?<!landfill\s)sites?"
    r")\b"
)

# Rule C: project word or village after nearest/nearby/neighbouring/adjoining is a feature
_NEAREST_QUALIFIER_RE = re.compile(
    r"\b(?:nearest|nearby|neighbouring|neighboring|adjoining)\b(?:\s+[\w-]+){0,3}\s*$"
)

# Reference prepositions introducing a feature/project only as a reference, not the owner
_REFERENCE_INTRO_RE = re.compile(
    r"\b(?:from|to|near|nearby|adjacent\s+to|"
    r"(?:north|south|east|west|northeast|northwest|southeast|southwest)\s+of)\b"
    r"(?:\s+(?:the|a|an|this|proposed|nearest))?[\s\w-]{0,20}$"
)

# Strong pillar/corner/vertex/BP-n markers (trigger polygon_or_range_deferred even on 1 point)
_STRONG_PILLAR_RE = re.compile(
    r"\b(?:pillar(?:s)?|corner(?:s)?|vertex|vertices|polygon|bp[\s-]?\d+|boundary\s+pillar)\b"
)

# Datum recognition patterns (evaluated on Block 4 canonical lowercase text)
_WGS84_RE = re.compile(
    r"\b(?:wgs[\s-]?84|wgs[\s-]?1984|world geodetic system[\s-]?(?:19)?84|epsg[:\s]?4326)\b"
)
_NON_WGS84_RE = re.compile(
    r"\b(?:everest|"
    r"wgs[\s-]?(?:72|1972)|"
    r"indian\s*(?:1975|1954|1960)|"
    r"kalianpur|nad[\s-]?(?:83|27)|ed[\s-]?50|grs[\s-]?80|"
    r"soi\s+datum|survey of india\s+datum|polyconic)\b"
)

# Rule F: restored no (not before a number), other than, except, excluding, plus cannot
_PRE_NEGATION_TOKENS_RE = re.compile(
    r"\b(?:not|non|never|without|cannot|instead\s+of|rather\s+than|other\s+than|except|excluding)\b"
    r"|\bno\b(?!\s*\d)"
)
_POST_NEGATION_TOKENS_RE = re.compile(r"\b(?:not|never|cannot)\b")

# Rule G: combined headings ("Latitude & Longitude", "Latitude, Longitude", "Latitude Longitude", "Lat-Long")
_COMBINED_HEADING_RE = re.compile(
    r"\blat(?:itude)?\.?(?:\s*(?:&|and|/|,|-)\s*|\s+)lon(?:g(?:itude)?)?\.?\s*[:=-]?"
)

# Neutral words permitted in a coordinate-only quote before consulting 200-char page context (Rule B)
_NEUTRAL_QUOTE_WORDS = frozenset(
    {
        "location",
        "coordinates",
        "coordinate",
        "datum",
        "is",
        "are",
        "latitude",
        "longitude",
        "lat",
        "long",
        "lon",
        "and",
        "of",
        "the",
        "in",
        "deg",
        "min",
        "sec",
    }
)

# Coordinate token regexes on canonicalized text (Rules B, C, D, G, H)
_HEMI = r"(?:north|south|east|west|[nsew])"
_LABEL_PREFIX = r"(?:\b(?P<label>lat(?:itude)?|lon(?:g(?:itude)?)?)\.?\s*[:=-]?\s*)"

# Rule H: seconds without a mark count only when followed by hemisphere, comma, closing bracket, or end of text
_DMS_BODY = (
    r"(?P<deg>\d{1,3})\s*(?:°|deg(?:ree)?s?)[\s-]*"
    r"(?P<min>\d{1,2})\s*(?:'|min(?:ute)?s?)[\s-]*"
    r"(?P<sec>\d{1,2}(?:\.\d+)?)"
    r"(?:\s*(?:\"|''|sec(?:ond)?s?)|(?=\s*(?:north\b|south\b|east\b|west\b|[nsew]\b|,|\)|\]|$)))"
)
_DMS_RE = re.compile(
    rf"{_LABEL_PREFIX}?"
    rf"(?:\b(?P<hemi_pre>{_HEMI})\s*(?=\d))?"
    rf"{_DMS_BODY}"
    rf"(?(hemi_pre)|(?:\s*(?P<hemi_post>{_HEMI})\b)?)"
)

_DDM_BODY = (
    r"(?P<deg>\d{1,3})\s*(?:°|deg(?:ree)?s?)[\s-]*"
    r"(?P<min>\d{1,2}(?:\.\d+)?)\s*(?:'|min(?:ute)?s?)"
)
_DDM_RE = re.compile(
    rf"{_LABEL_PREFIX}?"
    rf"(?:\b(?P<hemi_pre>{_HEMI})\s*(?=\d))?"
    rf"{_DDM_BODY}"
    rf"(?(hemi_pre)|(?:\s*(?P<hemi_post>{_HEMI})\b)?)"
)

_DD_BODY = r"(?P<deg>[+-]?\d{1,3}\.\d+)(?:\s*(?P<deg_sym>°|deg(?:ree)?s?))?"
_DD_RE = re.compile(
    rf"{_LABEL_PREFIX}?"
    rf"(?:\b(?P<hemi_pre>{_HEMI})\s*(?=[+-]?\d))?"
    rf"{_DD_BODY}"
    rf"(?(hemi_pre)|(?:\s*(?P<hemi_post>{_HEMI})\b)?)"
)

# Rule E: unlabelled coordinate value joined by "to", "-", "and", or "&" to an axis reading
_UNLABELLED_VALUE_CORE = (
    r"(?:"
    r"\d{1,3}\s*(?:°|deg(?:ree)?s?)[\s-]*\d{1,2}\s*(?:'|min(?:ute)?s?)[\s-]*\d{1,2}(?:\.\d+)?(?:\s*(?:\"|''|sec(?:ond)?s?))?|"
    r"\d{1,3}\s*(?:°|deg(?:ree)?s?)[\s-]*\d{1,2}(?:\.\d+)?\s*(?:'|min(?:ute)?s?)|"
    r"[+-]?\d{1,3}\.\d+(?:\s*(?:°|deg(?:ree)?s?))?"
    r")"
)
_RANGE_BEFORE_RE = re.compile(
    rf"(?:^|[\s,:(])(?P<val>{_UNLABELLED_VALUE_CORE})\s*(?:to|-|and|&)\s*$"
)
_RANGE_AFTER_RE = re.compile(
    rf"^\s*(?:to|-|and|&)\s*(?P<val>{_UNLABELLED_VALUE_CORE})(?=$|[\s,;.)])"
)

# Leftover degree value with no valid axis (e.g., "17°23.5 N")
_STRAY_DEGREE_RE = re.compile(r"\d{1,3}(?:\.\d+)?\s*°")

_MATCH_METHOD_RANK = {
    "exact": 0,
    "normalized": 1,
    "adjacent_page_normalized": 2,
    "failed": 3,
}


@dataclass(frozen=True)
class _AxisReading:
    axis: Literal["lat", "lng"]
    value_deg: float
    step_deg: float
    span_start: int
    span_end: int
    contradictory: bool = False
    invalid_dms: bool = False


@dataclass(frozen=True)
class _ParsedPoint:
    lat: float
    lng: float
    lat_step_deg: float
    lng_step_deg: float
    precision_radius_km: float


@dataclass(frozen=True)
class _DatumResolution:
    status: DatumStatus
    stated_text: Optional[str]
    from_page_only: bool
    note: Optional[str] = None
    unrecognised_grounded: bool = False


@dataclass(frozen=True)
class _EvaluatedCandidate:
    verified: VerifiedCoordinateCandidate
    outcome: Literal["valid", "range", "invalid_geo", "unparseable", "role_unclear", "role_excluded"]
    point: Optional[_ParsedPoint]
    datum: _DatumResolution
    grounded_raw: Optional[str]
    has_pillar_wording: bool
    note: Optional[str] = None


def _decimal_places(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def _compute_precision_radius_km(lat_deg: float, lat_step_deg: float, lng_step_deg: float) -> float:
    """Derive Rev 7 rounding-cell half-diagonal precision_radius_km on the coarser axis."""
    coarser_step = max(lat_step_deg, lng_step_deg)
    phi = math.radians(lat_deg)
    radius_km = 0.5 * coarser_step * _KM_PER_DEG * math.sqrt(1.0 + math.cos(phi) ** 2)
    return round(radius_km, 6)


def _axis_values_overlap(v1: float, s1: float, v2: float, s2: float) -> bool:
    """Strict overlap subtracting 0.001 * min(step1, step2)."""
    eps = 0.001 * min(s1, s2)
    return abs(v1 - v2) < (0.5 * (s1 + s2) - eps)


def _points_strictly_overlap(p1: _ParsedPoint, p2: _ParsedPoint) -> bool:
    return _axis_values_overlap(p1.lat, p1.lat_step_deg, p2.lat, p2.lat_step_deg) and _axis_values_overlap(
        p1.lng, p1.lng_step_deg, p2.lng, p2.lng_step_deg
    )


def _all_pairs_duplicates(points: list[_ParsedPoint]) -> bool:
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if not _points_strictly_overlap(points[i], points[j]):
                return False
    return True


def _is_reference_mention(canon: str, start: int) -> bool:
    """Return True if mention at `start` is introduced by from/to/near/adjacent to/north of."""
    pre = canon[max(0, start - 35) : start]
    for sep in (".", ";", "!", "?", ":"):
        idx = pre.rfind(sep)
        if idx != -1:
            pre = pre[idx + 1 :]
    return bool(_REFERENCE_INTRO_RE.search(pre))


def _is_nearest_qualified(canon: str, start: int) -> bool:
    """Rule C: project word or village after nearest/nearby/neighbouring/adjoining is a feature."""
    pre = canon[max(0, start - 45) : start]
    for sep in (".", ";", "!", "?", ":", ","):
        idx = pre.rfind(sep)
        if idx != -1:
            pre = pre[idx + 1 :]
    return bool(_NEAREST_QUALIFIER_RE.search(pre))


def _is_coordinate_only_quote(canon_quote: str, occupied_spans: list[tuple[int, int]]) -> bool:
    """Rule B: True iff quote contains nothing but coordinates, axis labels, datum, and neutral words."""
    chars = list(canon_quote)
    for s, e in occupied_spans:
        for i in range(s, min(e, len(chars))):
            chars[i] = " "
    remainder = "".join(chars)
    remainder = _COMBINED_HEADING_RE.sub(" ", remainder)
    remainder = _WGS84_RE.sub(" ", remainder)
    remainder = _NON_WGS84_RE.sub(" ", remainder)
    words = re.findall(r"[a-z0-9]+", remainder)
    return all(w in _NEUTRAL_QUOTE_WORDS for w in words)


def _classify_owners_in_text(
    canon: str, coord_start: Optional[int] = None
) -> Literal["project", "non_project", "unclear", "none"]:
    """Determine coordinate ownership in canonical text (Rules A, C, and Patch E)."""
    proj_matches: list[re.Match[str]] = []
    feat_matches: list[re.Match[str]] = []

    for m in _PROJECT_OWNER_RE.finditer(canon):
        if _is_nearest_qualified(canon, m.start()):
            # Rule C: project word after nearest/nearby/neighbouring/adjoining is a feature
            feat_matches.append(m)
            continue
        if _is_reference_mention(canon, m.start()):
            continue
        proj_matches.append(m)

    for m in _FEATURE_OWNER_RE.finditer(canon):
        is_nearest = _is_nearest_qualified(canon, m.start())
        if not is_nearest and _is_reference_mention(canon, m.start()):
            # Rule A: if coordinate directly follows a reference feature (in brackets, or after
            # "at", comma, or colon), ownership is unclear — except village/habitation/settlement + "at".
            if coord_start is not None and m.end() <= coord_start:
                gap = canon[m.end() : coord_start].strip()
                if gap in {"(", ",", ":", "at"}:
                    if not (_ADDRESS_FEATURE_RE.fullmatch(m.group(0)) and gap == "at"):
                        return "unclear"
            continue

        # Address rule: village/habitation/settlement after a project term,
        # joined by a comma, "at", or "in", is the address — unless nearest-qualified (Rule C).
        if not is_nearest and _ADDRESS_FEATURE_RE.fullmatch(m.group(0)) and proj_matches:
            earlier_proj = [pm for pm in proj_matches if pm.end() <= m.start()]
            if earlier_proj:
                between = canon[earlier_proj[-1].end() : m.start()]
                if ("," in between or re.search(r"\b(?:in|at)\b", between)) and "/" not in between:
                    continue
        feat_matches.append(m)

    if proj_matches and not feat_matches:
        return "project"
    if feat_matches and not proj_matches:
        return "non_project"
    if proj_matches and feat_matches:
        return "unclear"
    return "none"


def _classify_quote_ownership_and_context_pillar(
    exact_quote: str,
    matched_page_text: str,
    occupied_spans: list[tuple[int, int]],
) -> tuple[Literal["project", "non_project", "unclear"], bool]:
    """Rules A, B, C: classify ownership and detect pillar wording in quote or eligible page context."""
    canon_quote = canonicalize_text(exact_quote)
    has_pillar = bool(_STRONG_PILLAR_RE.search(canon_quote))
    coord_start = min((s for s, _ in occupied_spans), default=None)

    owner = _classify_owners_in_text(canon_quote, coord_start=coord_start)
    if owner != "none":
        return owner, has_pillar

    # Rule B: consult 200-char page context ONLY when quote contains nothing but
    # coordinates, axis labels, datum, and neutral words.
    if matched_page_text and _is_coordinate_only_quote(canon_quote, occupied_spans):
        canon_page = canonicalize_text(matched_page_text)
        pos = canon_page.find(canon_quote)
        if pos > 0:
            before = canon_page[max(0, pos - 200) : pos]
            # Rule B: check page context for pillar and corner wording first
            if _STRONG_PILLAR_RE.search(before):
                has_pillar = True
            page_owner = _classify_owners_in_text(before)
            if page_owner != "none":
                return page_owner, has_pillar

    return "unclear", has_pillar


def _is_negated_in_clause(canon_text: str, start: int, end: int) -> bool:
    """Rule F: detect negation within 5 words before or 5 words after datum (stopping at , ; .)."""
    pre_slice = canon_text[max(0, start - 90) : start]
    for sep in (",", ";", "."):
        idx = pre_slice.rfind(sep)
        if idx != -1:
            pre_slice = pre_slice[idx + 1 :]
    pre_words = pre_slice.strip().split()
    pre_tail = " ".join(pre_words[-5:])
    if _PRE_NEGATION_TOKENS_RE.search(pre_tail):
        return True

    post_slice = canon_text[end : min(len(canon_text), end + 90)]
    for sep in (",", ";", "."):
        idx = post_slice.find(sep)
        if idx != -1:
            post_slice = post_slice[:idx]
    post_words = post_slice.strip().split()
    post_head = " ".join(post_words[:5])
    if _POST_NEGATION_TOKENS_RE.search(post_head):
        return True

    return False


def _scan_text_for_datums(text: str) -> tuple[list[str], list[str], list[str]]:
    """Return (positive_wgs84, positive_non_wgs84, negated_wgs84) matched tokens."""
    canon = canonicalize_text(text)
    pos_wgs84: list[str] = []
    pos_non_wgs84: list[str] = []
    neg_wgs84: list[str] = []

    for m in _WGS84_RE.finditer(canon):
        token = m.group(0)
        if _is_negated_in_clause(canon, m.start(), m.end()):
            neg_wgs84.append(token)
        else:
            pos_wgs84.append(token)

    for m in _NON_WGS84_RE.finditer(canon):
        token = m.group(0)
        if not _is_negated_in_clause(canon, m.start(), m.end()):
            pos_non_wgs84.append(token)

    return pos_wgs84, pos_non_wgs84, neg_wgs84


def _resolve_candidate_datum(
    exact_quote: str,
    matched_page_text: str,
    gemini_datum_text: Optional[str],
) -> _DatumResolution:
    """Resolve datum strictly from grounded evidence in exact_quote or matched_page_text."""
    if isinstance(gemini_datum_text, str) and gemini_datum_text.strip():
        in_quote = contains_canonical_evidence(exact_quote, gemini_datum_text)
        in_page = contains_canonical_evidence(matched_page_text, gemini_datum_text)
        if in_quote or in_page:
            g_wgs, g_non, g_neg = _scan_text_for_datums(gemini_datum_text)
            if not g_wgs and not g_non and not g_neg:
                return _DatumResolution(
                    status=DatumStatus.NOT_STATED,
                    stated_text=gemini_datum_text.strip(),
                    from_page_only=(not in_quote and in_page),
                    note=(
                        f"Grounded datum_text '{gemini_datum_text.strip()}' is not a recognised "
                        "datum; treating datum as NOT_STATED."
                    ),
                    unrecognised_grounded=True,
                )

    q_wgs, q_non, q_neg = _scan_text_for_datums(exact_quote)
    if q_wgs or q_non or q_neg:
        if q_wgs and (q_non or q_neg):
            return _DatumResolution(
                status=DatumStatus.NOT_STATED,
                stated_text=None,
                from_page_only=False,
                note="Conflicting datum statements found inside the verified coordinate quote.",
            )
        if q_wgs:
            return _DatumResolution(
                status=DatumStatus.WGS84_EXPLICIT,
                stated_text=q_wgs[0].upper(),
                from_page_only=False,
            )
        stated = q_non[0] if q_non else f"not {q_neg[0]}"
        return _DatumResolution(
            status=DatumStatus.NON_WGS84_STATED,
            stated_text=stated,
            from_page_only=False,
        )

    p_wgs, p_non, p_neg = _scan_text_for_datums(matched_page_text)
    if p_wgs or p_non or p_neg:
        if p_wgs and (p_non or p_neg):
            return _DatumResolution(
                status=DatumStatus.NOT_STATED,
                stated_text=None,
                from_page_only=True,
                note=(
                    "Matched PDF page mentions multiple conflicting datums; "
                    "cannot determine which datum applies to the coordinate."
                ),
            )
        if p_wgs:
            return _DatumResolution(
                status=DatumStatus.WGS84_EXPLICIT,
                stated_text=p_wgs[0].upper(),
                from_page_only=True,
                note="Datum WGS84 was found on the matched PDF page (not inside the coordinate quote itself).",
            )
        stated = p_non[0] if p_non else f"not {p_neg[0]}"
        return _DatumResolution(
            status=DatumStatus.NON_WGS84_STATED,
            stated_text=stated,
            from_page_only=True,
            note=f"Non-WGS84 datum ('{stated}') was found on the matched PDF page (not inside the coordinate quote itself).",
        )

    return _DatumResolution(
        status=DatumStatus.NOT_STATED,
        stated_text=None,
        from_page_only=False,
    )


def _normalize_hemi(hemi: Optional[str]) -> Optional[str]:
    if not hemi:
        return None
    return hemi[0].lower()


def _extract_axis_readings(canon_text: str) -> tuple[list[_AxisReading], list[tuple[int, int]], bool]:
    """Extract all axis-identified DMS, DDM, and DD readings plus range flags."""
    masked_chars = list(canon_text)
    for hm in _COMBINED_HEADING_RE.finditer(canon_text):
        for i in range(hm.start(), hm.end()):
            masked_chars[i] = " "
    scan_text = "".join(masked_chars)

    readings: list[_AxisReading] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def _classify_axis(
        label: Optional[str], hemi_pre: Optional[str], hemi_post: Optional[str]
    ) -> tuple[Optional[Literal["lat", "lng"]], Optional[str], bool]:
        hp = _normalize_hemi(hemi_pre)
        hpost = _normalize_hemi(hemi_post)
        hemi = hp or hpost
        label_axis: Optional[Literal["lat", "lng"]] = None
        if label:
            label_axis = "lat" if label.startswith("lat") else "lng"
        hemi_axis: Optional[Literal["lat", "lng"]] = None
        if hemi in ("n", "s"):
            hemi_axis = "lat"
        elif hemi in ("e", "w"):
            hemi_axis = "lng"
        if label_axis and hemi_axis and label_axis != hemi_axis:
            return label_axis, hemi, True
        return (label_axis or hemi_axis), hemi, False

    def _has_clean_bounds(s: int, e: int) -> bool:
        if s > 0 and scan_text[s - 1].isalnum():
            return False
        if e < len(scan_text) and scan_text[e].isalnum():
            return False
        return True

    # 1. DMS
    for m in _DMS_RE.finditer(scan_text):
        s, e = m.start(), m.end()
        if _overlaps(s, e) or not _has_clean_bounds(s, e):
            continue
        axis, hemi, contradictory = _classify_axis(
            m.group("label"), m.group("hemi_pre"), m.group("hemi_post")
        )
        if axis is None and not contradictory:
            continue
        deg = int(m.group("deg"))
        mins = int(m.group("min"))
        sec_str = m.group("sec")
        secs = float(sec_str)
        invalid_dms = mins >= 60 or secs >= 60.0 or deg > 180
        val = deg + (mins / 60.0) + (secs / 3600.0)
        if hemi in ("s", "w"):
            val = -val
        step = (10.0 ** (-_decimal_places(sec_str))) / 3600.0
        readings.append(
            _AxisReading(
                axis=axis or "lat",
                value_deg=val,
                step_deg=step,
                span_start=s,
                span_end=e,
                contradictory=contradictory,
                invalid_dms=invalid_dms,
            )
        )
        occupied.append((s, e))

    # 2. DDM
    for m in _DDM_RE.finditer(scan_text):
        s, e = m.start(), m.end()
        if _overlaps(s, e) or not _has_clean_bounds(s, e):
            continue
        axis, hemi, contradictory = _classify_axis(
            m.group("label"), m.group("hemi_pre"), m.group("hemi_post")
        )
        if axis is None and not contradictory:
            continue
        deg = int(m.group("deg"))
        min_str = m.group("min")
        mins = float(min_str)
        invalid_dms = mins >= 60.0 or deg > 180
        val = deg + (mins / 60.0)
        if hemi in ("s", "w"):
            val = -val
        step = (10.0 ** (-_decimal_places(min_str))) / 60.0
        readings.append(
            _AxisReading(
                axis=axis or "lat",
                value_deg=val,
                step_deg=step,
                span_start=s,
                span_end=e,
                contradictory=contradictory,
                invalid_dms=invalid_dms,
            )
        )
        occupied.append((s, e))

    # 3. DD (Rules C & D: decimal part required; reject after digit/°/'/" or before .<digit>/'/")
    for m in _DD_RE.finditer(scan_text):
        s, e = m.start(), m.end()
        if _overlaps(s, e) or not _has_clean_bounds(s, e):
            continue
        deg_start = m.start("deg")
        prev_idx = deg_start - 1
        while prev_idx >= 0 and scan_text[prev_idx] == " ":
            prev_idx -= 1
        if prev_idx >= 0 and (scan_text[prev_idx].isdigit() or scan_text[prev_idx] in {"°", "'", '"'}):
            continue

        # Rule D: reject DD directly followed by "." + digit, or by ' or "
        deg_end = m.end("deg")
        if deg_end < len(scan_text):
            if scan_text[deg_end] == "." and deg_end + 1 < len(scan_text) and scan_text[deg_end + 1].isdigit():
                continue
            if scan_text[deg_end] in {"'", '"'}:
                continue

        label = m.group("label")
        hemi_pre = m.group("hemi_pre")
        hemi_post = m.group("hemi_post")
        if not label and not hemi_pre and not hemi_post:
            continue
        axis, hemi, contradictory = _classify_axis(label, hemi_pre, hemi_post)
        if axis is None and not contradictory:
            continue
        deg_str = m.group("deg")
        val = float(deg_str)
        if hemi in ("s", "w") and val > 0:
            val = -val
        elif hemi in ("n", "e") and val < 0:
            contradictory = True
        invalid_dms = abs(val) > 180.0
        step = 10.0 ** (-_decimal_places(deg_str.lstrip("+-")))
        readings.append(
            _AxisReading(
                axis=axis or "lat",
                value_deg=val,
                step_deg=step,
                span_start=s,
                span_end=e,
                contradictory=contradictory,
                invalid_dms=invalid_dms,
            )
        )
        occupied.append((s, e))

    readings.sort(key=lambda r: r.span_start)

    # Rule E: unlabelled value joined by "to", "-", "and", or "&" is a range,
    # UNLESS the joined value is itself an occupied labelled reading (cases 19 and 20).
    has_unlabelled_range = False
    for r in readings:
        before_offset = max(0, r.span_start - 40)
        before_text = scan_text[before_offset : r.span_start]
        mb = _RANGE_BEFORE_RE.search(before_text)
        if mb:
            vs = before_offset + mb.start("val")
            ve = before_offset + mb.end("val")
            if not _overlaps(vs, ve):
                has_unlabelled_range = True
                break

        after_offset = r.span_end
        after_text = scan_text[after_offset : min(len(scan_text), after_offset + 40)]
        ma = _RANGE_AFTER_RE.search(after_text)
        if ma:
            vs = after_offset + ma.start("val")
            ve = after_offset + ma.end("val")
            if not _overlaps(vs, ve):
                has_unlabelled_range = True
                break

    return readings, occupied, has_unlabelled_range


def _ground_raw_coordinate_via_readings(
    raw_coordinate_text: str,
    canon_quote: str,
    quote_readings: list[_AxisReading],
) -> Optional[str]:
    """Fallback grounding when Gemini omits prose between lat and lng from the verified quote.

    Accepts raw_coordinate_text ONLY if parsing it with _extract_axis_readings yields:
    - no unlabelled range, no contradictory readings, and no invalid_dms readings;
    - exactly 1 latitude reading and 1 longitude reading (2 readings total);
    - each reading matches a reading parsed from the verified quote on axis,
      value_deg, and precision step_deg.
    Returns the matched coordinate text slice from the verified quote (never Gemini's text),
    or None if rejected.
    """
    canon_raw = canonicalize_text(raw_coordinate_text)
    if not canon_raw or not quote_readings:
        return None

    raw_readings, _, raw_has_unlabelled_range = _extract_axis_readings(canon_raw)
    if raw_has_unlabelled_range or len(raw_readings) != 2:
        return None
    if any(r.contradictory or r.invalid_dms for r in raw_readings):
        return None

    raw_lats = [r for r in raw_readings if r.axis == "lat"]
    raw_lngs = [r for r in raw_readings if r.axis == "lng"]
    if len(raw_lats) != 1 or len(raw_lngs) != 1:
        return None

    matched_quote_readings: list[_AxisReading] = []
    for rr in (raw_lats[0], raw_lngs[0]):
        match = next(
            (
                qr
                for qr in quote_readings
                if not qr.contradictory
                and not qr.invalid_dms
                and qr.axis == rr.axis
                and abs(qr.value_deg - rr.value_deg) <= 1e-9
                and abs(qr.step_deg - rr.step_deg) <= 1e-12
            ),
            None,
        )
        if match is None:
            return None
        matched_quote_readings.append(match)

    matched_quote_readings.sort(key=lambda r: r.span_start)
    return canon_quote[
        matched_quote_readings[0].span_start : matched_quote_readings[-1].span_end
    ].strip()


def _parse_from_verified_quote(
    raw_coordinate_text: str,
    exact_quote: str,
    readings: list[_AxisReading],
    occupied: list[tuple[int, int]],
    has_unlabelled_range: bool,
) -> tuple[Literal["valid", "range", "invalid_geo", "unparseable"], Optional[_ParsedPoint], Optional[str]]:
    canon_quote = canonicalize_text(exact_quote)
    canon_raw = canonicalize_text(raw_coordinate_text)

    if has_unlabelled_range:
        return "range", None, "Coordinate range detected in verified quote."

    for dm in _STRAY_DEGREE_RE.finditer(canon_quote):
        ds, de = dm.start(), dm.end()
        if not any(os <= ds and de <= oe for os, oe in occupied):
            return "unparseable", None, "Unlabelled or malformed degree value found in verified quote."

    if not readings:
        return "unparseable", None, "Unable to parse unambiguous latitude and longitude from verified quote."

    if any(r.contradictory for r in readings):
        return "invalid_geo", None, "Contradictory coordinate axis label and hemisphere."

    if any(r.invalid_dms for r in readings):
        return "invalid_geo", None, "Invalid coordinate component (minutes/seconds >= 60 or degrees > 180)."

    raw_pos = canon_quote.find(canon_raw) if canon_raw else -1
    if raw_pos != -1:
        raw_end = raw_pos + len(canon_raw)
        if not any(not (raw_end <= r.span_start or raw_pos >= r.span_end) for r in readings):
            return "unparseable", None, "raw_coordinate_text does not correspond to parsed coordinates in quote."

    lats = [r for r in readings if r.axis == "lat"]
    lngs = [r for r in readings if r.axis == "lng"]

    if not lats or not lngs:
        return "unparseable", None, "Missing latitude or longitude axis in verified quote."

    if len(lats) >= 2:
        for i in range(len(lats)):
            for j in range(i + 1, len(lats)):
                if not _axis_values_overlap(lats[i].value_deg, lats[i].step_deg, lats[j].value_deg, lats[j].step_deg):
                    return "range", None, "Multiple non-duplicate latitude readings detected in verified quote."
    if len(lngs) >= 2:
        for i in range(len(lngs)):
            for j in range(i + 1, len(lngs)):
                if not _axis_values_overlap(lngs[i].value_deg, lngs[i].step_deg, lngs[j].value_deg, lngs[j].step_deg):
                    return "range", None, "Multiple non-duplicate longitude readings detected in verified quote."

    lat_r = min(lats, key=lambda r: r.step_deg)
    lng_r = min(lngs, key=lambda r: r.step_deg)

    if not (math.isfinite(lat_r.value_deg) and math.isfinite(lng_r.value_deg)):
        return "invalid_geo", None, "Non-finite coordinate value."

    if not (_INDIA_LAT_MIN <= lat_r.value_deg <= _INDIA_LAT_MAX and _INDIA_LNG_MIN <= lng_r.value_deg <= _INDIA_LNG_MAX):
        return (
            "invalid_geo",
            None,
            f"Parsed coordinate ({lat_r.value_deg:.6f}, {lng_r.value_deg:.6f}) is outside India bounds (6-38 N, 68-98 E).",
        )

    radius_km = _compute_precision_radius_km(lat_r.value_deg, lat_r.step_deg, lng_r.step_deg)
    return (
        "valid",
        _ParsedPoint(
            lat=round(lat_r.value_deg, 8),
            lng=round(lng_r.value_deg, 8),
            lat_step_deg=lat_r.step_deg,
            lng_step_deg=lng_r.step_deg,
            precision_radius_km=radius_km,
        ),
        None,
    )


def _reconcile_datums_no_borrowing(
    candidates: list[_EvaluatedCandidate],
) -> tuple[DatumStatus, Optional[str], Optional[str]]:
    has_wgs84 = any(c.datum.status == DatumStatus.WGS84_EXPLICIT for c in candidates)
    has_non_wgs84 = any(c.datum.status == DatumStatus.NON_WGS84_STATED for c in candidates)
    has_unrec = any(c.datum.unrecognised_grounded for c in candidates)

    if has_wgs84 and (has_non_wgs84 or has_unrec):
        return (
            DatumStatus.NOT_STATED,
            None,
            "Conflicting datums found across coordinate candidates; treating datum as NOT_STATED.",
        )
    if has_wgs84:
        first_wgs = next(c for c in candidates if c.datum.status == DatumStatus.WGS84_EXPLICIT)
        return DatumStatus.WGS84_EXPLICIT, first_wgs.datum.stated_text, first_wgs.datum.note
    if has_non_wgs84:
        first_non = next(c for c in candidates if c.datum.status == DatumStatus.NON_WGS84_STATED)
        return DatumStatus.NON_WGS84_STATED, first_non.datum.stated_text, first_non.datum.note
    first_note = next((c.datum.note for c in candidates if c.datum.note), None)
    return DatumStatus.NOT_STATED, None, first_note


def _provenance_fields(v: VerifiedCoordinateCandidate) -> dict[str, object]:
    ver = v.verification
    return {
        "gemini_reported_page": ver.gemini_reported_page,
        "matched_pdf_page": ver.matched_pdf_page,
        "page_mismatch": ver.page_mismatch,
        "page_mismatch_warning": ver.page_mismatch_warning,
        "source_quote": v.candidate.exact_quote,
        "quote_verified": True,
    }


def _parse_candidates(
    verified_candidates: list[VerifiedCoordinateCandidate],
    pages: dict[int, str],
) -> ProjectLocation:
    """Deterministically parse project coordinates, validate datum, and derive precision."""
    if not verified_candidates:
        return ProjectLocation(
            status="uncertain",
            datum_status=DatumStatus.NOT_STATED,
            notes="No coordinate candidates were extracted from the PDF.",
        )

    verified_only = [
        vc
        for vc in verified_candidates
        if vc.verification.quote_verified and vc.verification.matched_pdf_page is not None
    ]
    failed_quote_count = len(verified_candidates) - len(verified_only)

    if not verified_only:
        return ProjectLocation(
            status="uncertain",
            datum_status=DatumStatus.NOT_STATED,
            notes="All extracted coordinate candidates failed Quote Gate verification.",
        )

    evaluated: list[_EvaluatedCandidate] = []
    notes_list: list[str] = []
    if failed_quote_count > 0:
        notes_list.append(
            f"Ignored {failed_quote_count} coordinate candidate(s) that failed Quote Gate verification."
        )

    for vc in verified_only:
        cand = vc.candidate
        matched_page_num = vc.verification.matched_pdf_page
        matched_page_text = pages.get(matched_page_num, "") if matched_page_num is not None else ""
        canon_quote = canonicalize_text(cand.exact_quote)

        readings, occupied, has_unlabelled_range = _extract_axis_readings(canon_quote)
        datum_res = _resolve_candidate_datum(cand.exact_quote, matched_page_text, cand.datum_text)
        owner, has_pillar = _classify_quote_ownership_and_context_pillar(
            cand.exact_quote, matched_page_text, occupied
        )

        if owner == "non_project":
            notes_list.append(
                f"Excluded non-project coordinate candidate on page {matched_page_num} (describes an external or monitoring feature)."
            )
            evaluated.append(
                _EvaluatedCandidate(
                    verified=vc,
                    outcome="role_excluded",
                    point=None,
                    datum=datum_res,
                    grounded_raw=None,
                    has_pillar_wording=False,
                )
            )
            continue

        if owner == "unclear":
            notes_list.append(
                f"Coordinate candidate on page {matched_page_num} has unclear ownership."
            )
            evaluated.append(
                _EvaluatedCandidate(
                    verified=vc,
                    outcome="role_unclear",
                    point=None,
                    datum=datum_res,
                    grounded_raw=(
                        cand.raw_coordinate_text
                        if contains_canonical_evidence(cand.exact_quote, cand.raw_coordinate_text)
                        else None
                    ),
                    has_pillar_wording=has_pillar,
                )
            )
            continue

        # Evidence check: raw_coordinate_text MUST be found in verified exact_quote,
        # or match exactly one latitude + one longitude reading parsed from the verified quote.
        if contains_canonical_evidence(cand.exact_quote, cand.raw_coordinate_text):
            grounded_raw_text = cand.raw_coordinate_text
        else:
            fallback_quote_coord = _ground_raw_coordinate_via_readings(
                cand.raw_coordinate_text, canon_quote, readings
            )
            if fallback_quote_coord is None:
                notes_list.append(
                    f"Rejected ungrounded raw_coordinate_text on page {matched_page_num} (not found in verified quote)."
                )
                evaluated.append(
                    _EvaluatedCandidate(
                        verified=vc,
                        outcome="unparseable",
                        point=None,
                        datum=datum_res,
                        grounded_raw=None,
                        has_pillar_wording=has_pillar,
                    )
                )
                continue
            grounded_raw_text = fallback_quote_coord

        outcome, parsed_point, parse_note = _parse_from_verified_quote(
            grounded_raw_text, cand.exact_quote, readings, occupied, has_unlabelled_range
        )
        if parse_note:
            notes_list.append(parse_note)
        evaluated.append(
            _EvaluatedCandidate(
                verified=vc,
                outcome=outcome,
                point=parsed_point,
                datum=datum_res,
                grounded_raw=grounded_raw_text,
                has_pillar_wording=has_pillar,
                note=parse_note,
            )
        )

    non_excluded = [e for e in evaluated if e.outcome != "role_excluded"]
    if not non_excluded:
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(evaluated)
        if d_note:
            notes_list.append(d_note)
        return ProjectLocation(
            status="uncertain",
            datum_status=d_status,
            datum_stated_text=d_text,
            notes=" ".join(notes_list) or "No project-site coordinate candidates remained after filtering.",
        )

    # Check pillar wording and ranges first across all non-excluded verified candidates
    has_any_pillar_or_range = any(
        e.has_pillar_wording or e.outcome == "range" for e in non_excluded
    )
    if has_any_pillar_or_range:
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(non_excluded)
        if d_note:
            notes_list.append(d_note)
        notes_list.append(
            "Polygon, corner-pillar, or coordinate-range geometry is deferred in the frozen Rev 7 MVP."
        )
        rep = non_excluded[0]
        return ProjectLocation(
            status="polygon_or_range_deferred",
            datum_status=d_status,
            datum_stated_text=d_text,
            point=None,
            precision_radius_km=None,
            raw_coordinate_strings=[e.grounded_raw for e in non_excluded if e.grounded_raw],
            notes=" ".join(notes_list),
            **_provenance_fields(rep.verified),  # type: ignore[arg-type]
        )

    project_owned = [e for e in non_excluded if e.outcome != "role_unclear"]
    unclear_cands = [e for e in non_excluded if e.outcome == "role_unclear"]

    valid_cands = [e for e in project_owned if e.outcome == "valid" and e.point is not None]
    invalid_geo_cands = [e for e in project_owned if e.outcome == "invalid_geo"]

    if not project_owned and unclear_cands:
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(unclear_cands)
        if d_note:
            notes_list.append(d_note)
        return ProjectLocation(
            status="uncertain",
            datum_status=d_status,
            datum_stated_text=d_text,
            point=None,
            precision_radius_km=None,
            raw_coordinate_strings=[e.grounded_raw for e in unclear_cands if e.grounded_raw],
            notes=" ".join(notes_list),
            **_provenance_fields(unclear_cands[0].verified),  # type: ignore[arg-type]
        )

    if invalid_geo_cands:
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(project_owned)
        if d_note:
            notes_list.append(d_note)
        notes_list.append(
            "Project location marked uncertain due to out-of-bounds or contradictory coordinate candidate."
        )
        rep = valid_cands[0] if valid_cands else invalid_geo_cands[0]
        return ProjectLocation(
            status="uncertain",
            datum_status=d_status,
            datum_stated_text=d_text,
            point=None,
            precision_radius_km=None,
            raw_coordinate_strings=[e.grounded_raw for e in project_owned if e.grounded_raw],
            notes=" ".join(notes_list),
            **_provenance_fields(rep.verified),  # type: ignore[arg-type]
        )

    if not valid_cands:
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(non_excluded)
        if d_note:
            notes_list.append(d_note)
        return ProjectLocation(
            status="uncertain",
            datum_status=d_status,
            datum_stated_text=d_text,
            point=None,
            precision_radius_km=None,
            raw_coordinate_strings=[e.grounded_raw for e in non_excluded if e.grounded_raw],
            notes=" ".join(notes_list) or "No valid project coordinate could be parsed.",
            **_provenance_fields(non_excluded[0].verified),  # type: ignore[arg-type]
        )

    parsed_points = [e.point for e in valid_cands if e.point is not None]
    if len(parsed_points) > 1 and not _all_pairs_duplicates(parsed_points):
        d_status, d_text, d_note = _reconcile_datums_no_borrowing(valid_cands)
        if d_note:
            notes_list.append(d_note)
        notes_list.append(
            "Multiple distinct non-duplicate coordinates found without pillar or range context; "
            "refusing to average or silently select one."
        )
        return ProjectLocation(
            status="uncertain",
            datum_status=d_status,
            datum_stated_text=d_text,
            point=None,
            precision_radius_km=None,
            raw_coordinate_strings=[e.grounded_raw for e in valid_cands if e.grounded_raw],
            notes=" ".join(notes_list),
            **_provenance_fields(valid_cands[0].verified),  # type: ignore[arg-type]
        )

    has_wgs84 = any(e.datum.status == DatumStatus.WGS84_EXPLICIT for e in valid_cands)
    has_non_wgs84 = any(e.datum.status == DatumStatus.NON_WGS84_STATED for e in valid_cands)
    has_unrec = any(e.datum.unrecognised_grounded for e in valid_cands)
    datum_conflict = has_wgs84 and (has_non_wgs84 or has_unrec)

    def _sort_key(e: _EvaluatedCandidate) -> tuple[float, int, int]:
        assert e.point is not None
        return (
            e.point.precision_radius_km,
            _MATCH_METHOD_RANK[e.verified.verification.quote_match_method],
            e.verified.verification.matched_pdf_page or 0,
        )

    if not datum_conflict and has_wgs84:
        wgs_cands = [e for e in valid_cands if e.datum.status == DatumStatus.WGS84_EXPLICIT]
        chosen = min(wgs_cands, key=_sort_key)
        final_datum_status = chosen.datum.status
        final_datum_text = chosen.datum.stated_text
        if chosen.datum.note:
            notes_list.append(chosen.datum.note)
    elif datum_conflict:
        chosen = min(valid_cands, key=_sort_key)
        final_datum_status = DatumStatus.NOT_STATED
        final_datum_text = None
        notes_list.append(
            "Duplicate coordinate candidates reported conflicting datums; treating datum as NOT_STATED."
        )
    else:
        chosen = min(valid_cands, key=_sort_key)
        final_datum_status = chosen.datum.status
        final_datum_text = chosen.datum.stated_text
        if chosen.datum.note:
            notes_list.append(chosen.datum.note)

    assert chosen.point is not None
    logger.info(
        "Coordinate parsing completed",
        extra={
            "status": "exact_point",
            "datum_status": final_datum_status.value,
            "candidates_total": len(verified_candidates),
            "candidates_valid": len(valid_cands),
            "precision_radius_km": chosen.point.precision_radius_km,
        },
    )

    return ProjectLocation(
        status="exact_point",
        datum_status=final_datum_status,
        datum_stated_text=final_datum_text,
        precision_radius_km=chosen.point.precision_radius_km,
        point=LatLng(lat=chosen.point.lat, lng=chosen.point.lng),
        raw_coordinate_strings=[e.grounded_raw for e in valid_cands if e.grounded_raw],
        notes=" ".join(notes_list),
        **_provenance_fields(chosen.verified),  # type: ignore[arg-type]
    )


# ADR-11: an explicit sentence such as "The site is situated at following latitudes and longitudes"
_SITE_POSITION_SENTENCE_RE = re.compile(
    r"\b(?:project\s+|proposed\s+)?site\s+(?:is|lies)\s+(?:situated\s+|located\s+)?"
    r"(?:at|between|within|in)\b[^.]{0,60}\b(?:latitudes?|longitudes?|co-?ordinates?)\b"
)
_SITE_TABLE_WINDOW_CHARS = 420
_MAX_SITE_SPREAD_KM = 1.0


def _stated_site_corners(pages: dict[int, str]) -> tuple[Optional[int], list[_ParsedPoint]]:
    """Read (page, lat/lng pairs) printed straight after an explicit site-position sentence."""
    for page_num in sorted(pages):
        canon = canonicalize_text(pages[page_num])
        for match in _SITE_POSITION_SENTENCE_RE.finditer(canon):
            window = canon[match.end() : match.end() + _SITE_TABLE_WINDOW_CHARS]
            readings, _, has_range = _extract_axis_readings(window)
            if has_range or len(readings) < 2 or len(readings) % 2:
                continue
            corners: list[_ParsedPoint] = []
            for lat_r, lng_r in zip(readings[::2], readings[1::2]):
                if (
                    (lat_r.axis, lng_r.axis) != ("lat", "lng")
                    or any(r.contradictory or r.invalid_dms for r in (lat_r, lng_r))
                    or not _INDIA_LAT_MIN <= lat_r.value_deg <= _INDIA_LAT_MAX
                    or not _INDIA_LNG_MIN <= lng_r.value_deg <= _INDIA_LNG_MAX
                ):
                    corners = []
                    break
                corners.append(
                    _ParsedPoint(
                        lat=round(lat_r.value_deg, 8),
                        lng=round(lng_r.value_deg, 8),
                        lat_step_deg=lat_r.step_deg,
                        lng_step_deg=lng_r.step_deg,
                        precision_radius_km=_compute_precision_radius_km(
                            lat_r.value_deg, lat_r.step_deg, lng_r.step_deg
                        ),
                    )
                )
            if corners:
                return page_num, corners
    return None, []


# ADR-14: "Latitude ... Longitude ..." printed in the report, used only when no candidate gave a point
_LATITUDE_LABEL_RE = re.compile(r"\blat(?:itude)?\b")
_LABELLED_BEFORE_CHARS = 160
_LABELLED_AFTER_CHARS = 170


def _labelled_site_location(pages: dict[int, str]) -> Optional[ProjectLocation]:
    """Read a labelled project latitude/longitude from the report when every printed one agrees."""
    found: list[ProjectLocation] = []
    for page_num in sorted(pages):
        text = pages[page_num]
        canon, offsets, _ = _build_canonical_text(text)
        last_end = -1
        for match in _LATITUDE_LABEL_RE.finditer(canon):
            if match.start() < last_end:
                continue
            window = canon[match.start() : match.start() + _LABELLED_AFTER_CHARS]
            readings, _, has_range = _extract_axis_readings(window)
            if has_range or [r.axis for r in readings] != ["lat", "lng"]:
                continue
            last_end = match.start() + max(r.span_end for r in readings)
            first = max(0, match.start() - _LABELLED_BEFORE_CHARS)
            while 0 < first < match.start() and canon[first - 1] != " ":
                first += 1
            quote = text[offsets[first] : offsets[last_end - 1] + 1]
            candidate = VerifiedCoordinateCandidate(
                candidate=GeminiCoordinateCandidate(
                    raw_coordinate_text=text[offsets[match.start()] : offsets[last_end - 1] + 1],
                    gemini_reported_page=page_num,
                    exact_quote=quote,
                ),
                verification=QuoteVerificationResult(
                    gemini_reported_page=page_num,
                    matched_pdf_page=page_num,
                    quote_verified=True,
                    quote_match_method="exact",
                    page_mismatch=False,
                ),
            )
            location = _parse_candidates([candidate], pages)
            if location.status == "exact_point" and location.point is not None:
                found.append(location)

    if not found:
        return None
    best = min(found, key=lambda loc: (loc.precision_radius_km or 0.0, loc.matched_pdf_page or 0))
    assert best.point is not None
    for loc in found:
        assert loc.point is not None
        d_lat = (loc.point.lat - best.point.lat) * _KM_PER_DEG
        d_lng = (loc.point.lng - best.point.lng) * _KM_PER_DEG * math.cos(math.radians(best.point.lat))
        if math.hypot(d_lat, d_lng) > _MAX_SITE_SPREAD_KM:
            return None
    return best.model_copy(
        update={
            "gemini_reported_page": None,
            "notes": "Site position read directly from the latitude and longitude printed in the report.",
        }
    )


def _candidates_agree_with(
    location: ProjectLocation, verified_candidates: list[VerifiedCoordinateCandidate]
) -> bool:
    """True unless a verified Gemini quote gives a latitude or longitude that differs from this point."""
    assert location.point is not None
    limit_deg = _MAX_SITE_SPREAD_KM / _KM_PER_DEG
    for vc in verified_candidates:
        if not vc.verification.quote_verified:
            continue
        readings, _, _ = _extract_axis_readings(canonicalize_text(vc.candidate.exact_quote))
        for reading in readings:
            printed = location.point.lat if reading.axis == "lat" else location.point.lng
            if reading.contradictory or reading.invalid_dms:
                return False
            if abs(reading.value_deg - printed) > limit_deg:
                return False
    return True


def _spread_km(a: _ParsedPoint, b: _ParsedPoint) -> float:
    d_lat = (a.lat - b.lat) * _KM_PER_DEG
    d_lng = (a.lng - b.lng) * _KM_PER_DEG * math.cos(math.radians(a.lat))
    return math.hypot(d_lat, d_lng)


def parse_project_location(
    verified_candidates: list[VerifiedCoordinateCandidate],
    pages: dict[int, str],
) -> ProjectLocation:
    """Parse the site position; fall back to corners printed under an explicit site sentence (ADR-11)."""
    location = _parse_candidates(verified_candidates, pages)
    if location.status not in ("uncertain", "polygon_or_range_deferred"):
        return location

    corner_page, corners = _stated_site_corners(pages)
    if not corners:
        # Only when no quote was verified, or the sole problem was not knowing whose coordinates they are.
        # A verified quote that contradicts Gemini's own raw text must stay refused.
        quote_verified = any(vc.verification.quote_verified for vc in verified_candidates)
        if location.status != "uncertain" or (
            quote_verified and "unclear ownership" not in (location.notes or "")
        ):
            return location
        labelled = _labelled_site_location(pages)
        if labelled is None or not _candidates_agree_with(labelled, verified_candidates):
            return location
        return labelled
    first = corners[0]
    spread = max(_spread_km(first, c) for c in corners)
    if spread > _MAX_SITE_SPREAD_KM:
        return location

    note = (
        f"Measured from the first of {len(corners)} site corner points printed in the report, "
        f"which lie within {spread:.2f} km of each other."
        if len(corners) > 1
        else "Measured from the site position printed in the report."
    )
    radius = max(first.precision_radius_km, spread)

    # Prefer a verified Gemini quote that points at one of these same corners.
    for vc in verified_candidates:
        if not vc.verification.quote_verified or vc.verification.matched_pdf_page is None:
            continue
        readings, _, _ = _extract_axis_readings(canonicalize_text(vc.candidate.exact_quote))
        lats = [r for r in readings if r.axis == "lat"]
        lngs = [r for r in readings if r.axis == "lng"]
        if not any(
            _axis_values_overlap(c.lat, c.lat_step_deg, la.value_deg, la.step_deg)
            and _axis_values_overlap(c.lng, c.lng_step_deg, lo.value_deg, lo.step_deg)
            for c in corners
            for la in lats
            for lo in lngs
        ):
            continue
        datum = _resolve_candidate_datum(
            vc.candidate.exact_quote,
            pages.get(vc.verification.matched_pdf_page, ""),
            vc.candidate.datum_text,
        )
        return ProjectLocation(
            status="exact_point",
            datum_status=datum.status,
            datum_stated_text=datum.stated_text,
            precision_radius_km=radius,
            point=LatLng(lat=first.lat, lng=first.lng),
            raw_coordinate_strings=[vc.candidate.raw_coordinate_text],
            notes=note,
            **_provenance_fields(vc),  # type: ignore[arg-type]
        )

    # Otherwise rely on the report's own explicit sentence, read directly from the page.
    page_text = pages.get(corner_page or 0, "")
    datum = _resolve_candidate_datum("", page_text, None)
    return ProjectLocation(
        status="exact_point",
        datum_status=datum.status,
        datum_stated_text=datum.stated_text,
        precision_radius_km=radius,
        point=LatLng(lat=first.lat, lng=first.lng),
        matched_pdf_page=corner_page,
        notes=note,
    )
