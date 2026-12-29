"""Deterministic Pre-Verdict Grounding Gate & Conservative Verdict Engine (Block 7 — P0.8).

Implements frozen Rev 7 Section 9 (16 ordered verdict rules) plus the deterministic
G1–G8 claim-grounding gate. Pure, offline, deterministic, and neutral: never uses
accusatory language, never guesses missing distances, and never issues Inconsistent
without a verified OFFICIAL exact-point source.
"""

from dataclasses import dataclass
import re
from typing import Literal, Optional

from app.models.contracts import ClaimResolutionResult
from app.models.schemas import (
    DatumStatus,
    DistanceBasis,
    DistanceOperator,
    EvidenceConfidence,
    GeometryFidelity,
    MeasurementReference,
    ProjectLocation,
    SourceMeasurement,
    SourceTier,
    Verdict,
    VerifiedClaim,
)
from app.services.distance_calculator import (
    compute_kalianpur_datum_margin_km,
    is_inside_india,
)
from app.services.geo_resolver import (
    WantedType,
    infer_wanted_type,
    normalize_feature_name,
    normalize_highway_ref,
)
from app.services.quote_verifier import VerifiedClaimCandidate, canonicalize_text

_OSM_CONSISTENT_DISCLAIMER = (
    "Consistent with OpenStreetMap point coordinates (community-mapped data; "
    "positional accuracy is unverified and this is not an official government survey)."
)

# Type-word verification sets for G1 and G6(c)
_TYPE_WORDS_BY_WANTED: dict[WantedType, tuple[str, ...]] = {
    "railway": ("railway", "railways", "rly", "station", "stations", "junction", "jn", "halt", "rail", "train"),
    "metro": ("metro", "subway", "monorail", "light rail", "station", "stations"),
    "aerodrome": ("airport", "airports", "aerodrome", "aerodromes"),
    "school": ("school", "schools", "vidyalaya", "vidyalayas"),
    "college_or_university": ("college", "colleges", "university", "universities"),
    "hospital": ("hospital", "hospitals"),
    "school_institution_any": ("school", "schools", "college", "colleges", "university", "universities", "hospital", "hospitals"),
    "place": ("village", "villages", "town", "towns", "city", "cities", "hamlet", "hamlets"),
    "waterway": ("river", "rivers", "nadi", "canal", "canals", "stream", "streams"),
    "water": ("lake", "lakes", "reservoir", "reservoirs", "tank", "tanks", "cheruvu", "cheruvus"),
    "water_any": ("river", "rivers", "nadi", "canal", "canals", "stream", "streams", "lake", "lakes", "reservoir", "reservoirs", "tank", "tanks", "cheruvu", "cheruvus"),
    "protected_or_forest": ("sanctuary", "sanctuaries", "national park", "national parks", "forest", "forests"),
    "highway": ("nh", "sh", "highway", "highways", "expressway", "expressways", "road", "roads"),
    "barrage": ("barrage", "barrages", "dam", "dams", "weir", "weirs"),
    "unsupported": (),
}

_PROJECT_START_WORDS = frozenset(
    {"project", "site", "plant", "mine", "quarry", "lease", "unit", "boundary"}
)
_OUTSIDE_PLACE_WORDS = frozenset(
    {
        "village",
        "villages",
        "town",
        "towns",
        "city",
        "cities",
        "station",
        "stations",
        "school",
        "schools",
        "college",
        "colleges",
        "university",
        "universities",
        "hospital",
        "hospitals",
        "temple",
        "temples",
        "river",
        "rivers",
        "lake",
        "lakes",
        "highway",
        "highways",
        "junction",
        "junctions",
        "airport",
        "airports",
    }
)
_AIRPORT_PROJECT_RE = re.compile(r"\bairport\s+(?:site|project|boundary)\b")

_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_UNIT_KM = r"(?:km|kms|kilometer|kilometre|kilometers|kilometres)"
_UNIT_M = r"(?:m|meter|metre|meters|metres)"
_UNIT_ANY = rf"(?:{_UNIT_KM}|{_UNIT_M})"

# "A and B" is a range ONLY after "between"
_RANGE_BETWEEN_RE = re.compile(
    rf"\bbetween\s+(?P<lo>{_NUM})\s*(?P<u_lo>{_UNIT_ANY})?\s+and\s+(?P<hi>{_NUM})\s*(?P<u_hi>{_UNIT_ANY})\b"
)
_RANGE_TO_DASH_RE = re.compile(
    rf"(?P<lo>{_NUM})\s*(?P<u_lo>{_UNIT_ANY})?\s*(?:to|-)\s*(?P<hi>{_NUM})\s*(?P<u_hi>{_UNIT_ANY})\b"
)
_SINGLE_DIST_RE = re.compile(rf"(?P<val>{_NUM})\s*(?P<unit>{_UNIT_ANY})\b")
_BARE_NUM_RE = re.compile(rf"(?P<val>{_NUM})")

# G3: number before to/-/and may have a unit ("5 km to 10 km")
_CLIPPING_BEFORE_RE = re.compile(rf"(?:{_NUM})\s*(?:{_UNIT_ANY})?\s*(?:to|-|and)\s*$")

# G4: strip comparative phrases first; "No." with dot or "no" before a number is not negation
_COMPARATIVE_OP_RE = re.compile(
    r"\b(?:not\s+more\s+than|no\s+more\s+than|not\s+less\s+than|no\s+less\s+than|not\s+exceeding)\b"
)
_NEG_PRE_NAME_RE = re.compile(r"\b(?:not|without)\b|\bno\b(?!\.|\s*\d)")
_NEG_BETWEEN_RE = re.compile(r"\b(?:not|without|nil|none)\b|\bno\b(?!\.|\s*\d)")

# G7: operator wording (check BEYOND before "less than", guard "more than" against "not/no more than"; allow fillers; trailing approx)
_OP_FILLER = r"(?:\s+(?:a|an|the|aerial|distance\s+of|radius\s+of|about|approx\.?))*"
_OP_BEYOND_RE = re.compile(
    rf"(?:(?:\b(?:beyond|over|at\s+least|not\s+less\s+than|no\s+less\s+than)\b|(?<!not\s)(?<!no\s)\bmore\s+than\b)|>=|>){_OP_FILLER}\s*$"
)
_OP_WITHIN_RE = re.compile(
    rf"(?:(?:\b(?:within|less\s+than|up\s+to|upto|not\s+more\s+than|no\s+more\s+than|not\s+exceeding)\b)|<=|<){_OP_FILLER}\s*$"
)
_OP_APPROX_PRE_RE = re.compile(
    rf"(?:(?:\b(?:about|approximately|around|nearly)\b|\bapprox\.(?![a-z])|\bapprox\b)|~|≈){_OP_FILLER}\s*$"
)
_OP_APPROX_POST_RE = re.compile(
    r"^\s*(?:\(\s*approx\.?\s*\)|\bapprox\.(?![a-z])|\b(?:approx|approximately)\b)"
)

_ABBREV_DOT_WORDS = frozenset({"rly", "approx", "no", "st", "dist", "jn"})
_STOP_X_RE = re.compile(
    r"\b(?:is|are|at|in|near|towards|to|via|by|and|which)\b"
)
_OF_BRIDGE_WORDS = frozenset(
    {
        "radius",
        "distance",
        "aerial",
        "away",
        "to",
        "towards",
        "in",
        "the",
        "side",
        "direction",
        "north",
        "south",
        "east",
        "west",
        "northeast",
        "northwest",
        "southeast",
        "southwest",
        "northern",
        "southern",
        "eastern",
        "western",
        "northeastern",
        "northwestern",
        "southeastern",
        "southwestern",
        "n",
        "s",
        "e",
        "w",
        "ne",
        "nw",
        "se",
        "sw",
        "nne",
        "nnw",
        "ene",
        "ese",
        "sse",
        "ssw",
        "wsw",
        "wnw",
    }
)
_UNIT_AT_START_RE = re.compile(rf"^{_UNIT_ANY}\b")


@dataclass(frozen=True)
class _DistanceMention:
    lo_km: float
    hi_km: Optional[float]
    is_range: bool
    start: int
    end: int


@dataclass(frozen=True)
class _GroundingResult:
    ok: bool
    effective_operator: DistanceOperator
    effective_basis: DistanceBasis
    effective_reference: MeasurementReference
    failure_detail: Optional[str] = None


def _to_km(val_str: str, unit: Optional[str]) -> float:
    val = float(val_str.replace(",", ""))
    if unit and re.fullmatch(_UNIT_M, unit):
        return val / 1000.0
    return val


def _has_clean_number_bounds(
    text: str, start: int, end: int, *, allow_unit_suffix: bool = False
) -> bool:
    """Reject partial numbers inside 1,500 / .5 / 1/2 / 1⁄2; allow attached units and abbrev.num."""
    if start > 0:
        prev = text[start - 1]
        if prev.isalnum() or prev in {"/", "\u2044"}:
            return False
        if prev == ".":
            # Allow a dot before the number ONLY when a letter precedes that dot (e.g., "approx.10 km")
            if not (start >= 2 and text[start - 2].isalpha()):
                return False
        if prev == "," and start >= 2 and text[start - 2].isdigit():
            return False
    if end < len(text):
        nxt = text[end]
        if nxt.isalnum():
            if not (allow_unit_suffix and _UNIT_AT_START_RE.match(text[end:])):
                return False
        if nxt in {".", ",", "/", "\u2044"} and end + 1 < len(text) and text[end + 1].isdigit():
            return False
    return True


def _extract_distance_mentions(canon_text: str) -> list[_DistanceMention]:
    mentions: list[_DistanceMention] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    # 1. Ranges first ("between A and B", "A to B", "A-B")
    for pat in (_RANGE_BETWEEN_RE, _RANGE_TO_DASH_RE):
        for m in pat.finditer(canon_text):
            s, e = m.start(), m.end()
            if _overlaps(s, e) or not _has_clean_number_bounds(
                canon_text, m.start("lo"), m.end("hi"), allow_unit_suffix=True
            ):
                continue
            u_hi = m.group("u_hi")
            u_lo = m.group("u_lo") or u_hi
            lo_km = _to_km(m.group("lo"), u_lo)
            hi_km = _to_km(m.group("hi"), u_hi)
            mentions.append(_DistanceMention(lo_km=lo_km, hi_km=hi_km, is_range=True, start=s, end=e))
            occupied.append((s, e))

    # 2. Single distances with explicit km/m unit
    for m in _SINGLE_DIST_RE.finditer(canon_text):
        s, e = m.start(), m.end()
        if _overlaps(s, e) or not _has_clean_number_bounds(
            canon_text, m.start("val"), m.end("val"), allow_unit_suffix=True
        ):
            continue
        val_km = _to_km(m.group("val"), m.group("unit"))
        mentions.append(_DistanceMention(lo_km=val_km, hi_km=None, is_range=False, start=s, end=e))
        occupied.append((s, e))

    # 3. Unitless numbers ONLY if "(km)" or "in km" appears in quote
    if "(km)" in canon_text or re.search(r"\bin\s+km\b", canon_text):
        for m in _BARE_NUM_RE.finditer(canon_text):
            s, e = m.start(), m.end()
            if _overlaps(s, e) or not _has_clean_number_bounds(canon_text, s, e):
                continue
            mentions.append(
                _DistanceMention(
                    lo_km=float(m.group("val").replace(",", "")),
                    hi_km=None,
                    is_range=False,
                    start=s,
                    end=e,
                )
            )
            occupied.append((s, e))

    mentions.sort(key=lambda d: d.start)
    return mentions


def _approx_eq(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-4, 1e-3 * max(abs(a), abs(b)))


def _find_name_span_in_text(
    canon_text: str,
    feature_name: str,
    category_wtype: WantedType,
) -> Optional[tuple[int, int]]:
    """G1: all distinguishing words appear as whole words in order + type word if present."""
    norm_quote_for_words = re.sub(r"\bgovt\b", "government", canon_text)

    # Highway ref flexibility: NH-19 / NH 19 / NH19
    if category_wtype == "highway":
        hw_ref = normalize_highway_ref(feature_name)
        if hw_ref:
            m_ref = re.match(r"^([A-Z]+)(\d+[A-Z]?)$", hw_ref)
            if m_ref:
                prefix, num = m_ref.group(1).lower(), m_ref.group(2).lower()
                m_hw = re.search(rf"\b{re.escape(prefix)}[\s\-]*{re.escape(num)}\b", norm_quote_for_words)
                if m_hw:
                    return m_hw.start(), m_hw.end()

    distinguishing = normalize_feature_name(feature_name, category_wtype)
    if not distinguishing:
        words = [w for w in re.findall(r"[a-z0-9]+", canonicalize_text(feature_name)) if w not in ("the", "nearest")]
    else:
        words = distinguishing.split()

    if not words:
        return None

    search_pos = 0
    first_start = -1
    last_end = -1
    for w in words:
        m = re.search(rf"\b{re.escape(w)}\b", norm_quote_for_words[search_pos:])
        if not m:
            return None
        abs_start = search_pos + m.start()
        abs_end = search_pos + m.end()
        if first_start == -1:
            first_start = abs_start
        last_end = abs_end
        search_pos = abs_end

    explicit_wtype = infer_wanted_type(feature_name, None)
    if explicit_wtype != "unsupported":
        type_words = _TYPE_WORDS_BY_WANTED.get(explicit_wtype, ())
        if type_words and not any(
            re.search(rf"\b{re.escape(tw)}\b", norm_quote_for_words) for tw in type_words
        ):
            return None

    return first_start, last_end


def _find_matching_distance(
    mentions: list[_DistanceMention],
    claimed_km: float,
    claimed_max_km: Optional[float],
    is_range_claim: bool,
) -> Optional[_DistanceMention]:
    for dm in mentions:
        if is_range_claim:
            if (
                dm.is_range
                and dm.hi_km is not None
                and claimed_max_km is not None
                and _approx_eq(dm.lo_km, claimed_km)
                and _approx_eq(dm.hi_km, claimed_max_km)
            ):
                return dm
        else:
            if not dm.is_range and _approx_eq(dm.lo_km, claimed_km):
                return dm
    return None


# A compass direction in brackets after a distance, e.g. "2.9 km (ne)" (ADR-11)
_DIRECTION_BRACKET = r"\(\s*(?:[ns]?[ns][ew]|[ew][ns][ew]|[nsew])\s*\)"


def _split_quote_parts_preserving_ranges(canon_quote: str, mentions: list[_DistanceMention]) -> list[str]:
    """G5: split at commas, semicolons, sentence ends, 'and', '&' (never inside numbers/ranges/abbrevs)."""
    range_spans = [(m.start, m.end) for m in mentions if m.is_range]

    def _in_range(idx: int) -> bool:
        return any(rs <= idx < re_ for rs, re_ in range_spans)

    split_re = re.compile(
        r"(?:,|;|[.!?](?:\s+|$)|\s+and\s+|\s*&\s*|\bdistance\s+from\s+(?:the\s+)?nearest\b|(?<=\d\skm)\s*" + _DIRECTION_BRACKET + r"\s+(?=[a-z]))"
    )
    parts: list[str] = []
    last = 0
    for m in split_re.finditer(canon_quote):
        s = m.start()
        ch = canon_quote[s]
        if _in_range(s):
            continue
        # Never split inside a number (1,500 or 5.2)
        if ch in {",", "."} and s > 0 and s + 1 < len(canon_quote):
            if canon_quote[s - 1].isdigit() and canon_quote[s + 1].isdigit():
                continue
        # Never split after rly., approx., no., st., dist., jn.
        if ch == ".":
            word_before = re.search(r"([a-z]+)$", canon_quote[:s])
            if word_before and word_before.group(1) in _ABBREV_DOT_WORDS:
                continue
        seg = canon_quote[last:s].strip()
        if seg:
            parts.append(seg)
        last = m.end()
    tail = canon_quote[last:].strip()
    if tail:
        parts.append(tail)
    return parts or [canon_quote]


def _detect_text_operator(
    canon_segment: str,
    dist_mention: _DistanceMention,
    *,
    page_prefix: str = "",
    page_suffix: str = "",
) -> DistanceOperator:
    if dist_mention.is_range:
        return DistanceOperator.RANGE

    pre = canon_segment[: dist_mention.start]
    if dist_mention.start == 0 and page_prefix:
        pre = page_prefix
    # Cut only at comma/semicolon/!/? (NEVER cut at '.' so "approx. 10 km" stays intact!)
    for sep in (",", ";", "!", "?"):
        idx = pre.rfind(sep)
        if idx != -1:
            pre = pre[idx + 1 :]
    pre = pre[-60:]

    # Check BEYOND before "less than" (so "not less than" -> BEYOND, not WITHIN)
    if _OP_BEYOND_RE.search(pre):
        return DistanceOperator.BEYOND
    if _OP_WITHIN_RE.search(pre):
        return DistanceOperator.WITHIN
    if _OP_APPROX_PRE_RE.search(pre):
        return DistanceOperator.APPROXIMATE

    post = canon_segment[dist_mention.end :]
    if not post.strip() and page_suffix:
        post = page_suffix
    if _OP_APPROX_POST_RE.search(post):
        return DistanceOperator.APPROXIMATE

    return DistanceOperator.EXACT


def _tail_needs_page_suffix(tail_after_dist: str) -> bool:
    """Return True if tail after distance is empty, ends with from/of, or is only bridge words.

    Never pull page_suffix across a completed sentence ending in '.', '!', or '?'.
    """
    stripped = _OP_APPROX_POST_RE.sub("", tail_after_dist).strip()
    if not stripped:
        return True
    if stripped[-1] in (".", "!", "?"):
        return False
    tokens = re.findall(r"[a-z]+", stripped)
    if not tokens:
        return True
    if tokens[-1] in ("from", "of"):
        return True
    return all(tok in _OF_BRIDGE_WORDS for tok in tokens)


# Form-1A table labels: "Distance from Nearest Air Port <name> : 21.7 Kms" names the place, not the start
_TABLE_ROW_LABEL_RE = re.compile(r"\bdistance\s+from\s+(?:the\s+)?nearest\b")


def _extract_x_targets(
    active_segment: str,
    dist_start: int,
    dist_end: int,
    page_suffix: str,
) -> list[str]:
    """G6: collect every 'from X' in active_segment (+ suffix) and 'of X' after distance/bridge words."""
    targets: list[str] = []
    full_after = active_segment[dist_end:]
    if page_suffix and _tail_needs_page_suffix(full_after):
        full_after = full_after + page_suffix

    def _trim_x(raw_x: str) -> str:
        for sep in (",", ";", ".", "!", "?", "(", ")"):
            idx = raw_x.find(sep)
            if idx != -1:
                raw_x = raw_x[:idx]
        sm = _STOP_X_RE.search(raw_x)
        if sm:
            raw_x = raw_x[: sm.start()]
        return raw_x.strip()

    # 1. Every "from X" before the distance (ends at distance)
    before_text = _TABLE_ROW_LABEL_RE.sub(" ", active_segment[:dist_start])
    for m in re.finditer(r"\bfrom\s+", before_text):
        x = _trim_x(before_text[m.end() :])
        if x:
            targets.append(x)

    # 2. Every "from X" after the distance
    for m in re.finditer(r"\bfrom\s+", full_after):
        x = _trim_x(full_after[m.end() :])
        if x:
            targets.append(x)

    # 3. "of X" straight after the distance (or after allowed bridge/compass words only)
    after_for_of = _OP_APPROX_POST_RE.sub("", full_after)
    m_of = re.search(r"\bof\s+", after_for_of)
    if m_of:
        between_dist_and_of = after_for_of[: m_of.start()].strip()
        if not between_dist_and_of:
            is_allowed_bridge = True
        elif any(p in between_dist_and_of for p in (",", ";", ".", "!", "?", "(", ")")):
            is_allowed_bridge = False
        else:
            bridge_tokens = re.findall(r"[a-z]+", between_dist_and_of)
            is_allowed_bridge = bool(bridge_tokens) and all(
                tok in _OF_BRIDGE_WORDS for tok in bridge_tokens
            )
        if is_allowed_bridge:
            x = _trim_x(after_for_of[m_of.end() :])
            if x:
                targets.append(x)

    return targets


def _is_valid_starting_point(
    x_text: str,
    before_dist_text: str,
    feature_name: str,
    wtype: WantedType,
) -> bool:
    """G6(a), (b), (c) strict starting-point acceptance rules."""
    x_words = set(re.findall(r"[a-z0-9]+", x_text))
    if not x_words:
        return False

    # (b) Only "airport", with or without the/existing/proposed
    if "airport" in x_words and x_words <= {"the", "existing", "proposed", "airport"}:
        return True

    # (a) Has a project word and NO outside-place word (exception: airport site/project/boundary)
    has_proj = bool(x_words & _PROJECT_START_WORDS)
    outside_in_x = set(x_words & _OUTSIDE_PLACE_WORDS)
    if _AIRPORT_PROJECT_RE.search(x_text):
        outside_in_x.discard("airport")
    if has_proj and not outside_in_x:
        return True

    # (a2) ADR-09: "From this work ..." / "the work" / "proposed work" when no outside-place word precedes it
    if re.match(r"^(?:this|the|proposed|project)\s+work\b", x_text):
        return True

    # (c) Is the claimed feature (including type word if feature_name has one),
    # AND text before the distance has NO outside-place word unless it also has a project word.
    if _find_name_span_in_text(x_text, feature_name, wtype) is not None:
        pre_words = set(re.findall(r"[a-z0-9]+", before_dist_text))
        pre_has_outside = bool(pre_words & _OUTSIDE_PLACE_WORDS)
        pre_has_project = bool(pre_words & _PROJECT_START_WORDS)
        if not pre_has_outside or pre_has_project:
            return True

    return False


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    hits: list[int] = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        hits.append(idx)
        pos = idx + 1
    return hits


def _extract_page_suffix_to_punct(canon_page: str, quote_end: int) -> str:
    """Extract page text right after quote up to next punctuation (keeping leading '(approx.)')."""
    tail = canon_page[quote_end : min(len(canon_page), quote_end + 80)]
    # "... : 21.7 kms Distance from Nearest Village ..." -> the next table row is not part of this claim
    next_row = _TABLE_ROW_LABEL_RE.search(tail)
    if next_row:
        tail = tail[: next_row.start()]
    # Preserve immediate "(approx.)" before scanning for sentence punctuation
    prefix = ""
    m_app = re.match(r"^\s*\(\s*approx\.?\s*\)", tail)
    if m_app:
        prefix = m_app.group(0)
        tail = tail[m_app.end() :]
    for sep in (",", ";", ".", "!", "?"):
        idx = tail.find(sep)
        if idx != -1:
            tail = tail[:idx]
    return prefix + tail


def _match_strict_two_item_respectively(
    canon_quote: str,
    mentions: list[_DistanceMention],
    matched_dist: _DistanceMention,
    feature_name: str,
    wtype: WantedType,
) -> Optional[tuple[int, int]]:
    """ADR-06 strict 2-name + 2-distance 'respectively' grounding.

    Accepts ONLY:
      - exactly 2 non-range distances joined strictly by '&' or 'and'
      - immediately followed by 'respectively'
      - before the first distance, exactly 2 names joined by '&' or 'and'
      - 1st name takes 1st distance; 2nd name takes 2nd distance.
    Returns the matched name span in canon_quote if valid, else None.
    """
    if len(mentions) != 2:
        return None
    d0, d1 = mentions[0], mentions[1]
    if d0.is_range or d1.is_range:
        return None

    # Distances must be joined strictly by '&' or 'and'
    between_dists = canon_quote[d0.end : d1.start]
    if not re.fullmatch(rf"\s*(?:{_DIRECTION_BRACKET})?\s*(?:&|\band\b)\s*", between_dists):
        return None

    # 'respectively' must follow the second distance
    after_d1 = canon_quote[d1.end :]
    if not re.match(rf"^\s*(?:{_DIRECTION_BRACKET})?\s*,?\s*respectively\b", after_d1):
        return None

    # Before first distance: must contain exactly one '&' or 'and' joining two names (no 3+ list)
    before_d0 = canon_quote[: d0.start]
    joiners = list(re.finditer(r"(?:\s*&\s*|\s+and\s+)", before_d0))
    if len(joiners) != 1:
        return None
    j = joiners[0]
    left_raw = before_d0[: j.start()].strip()
    right_raw = before_d0[j.end() :].strip()
    if not left_raw or not right_raw:
        return None
    # Reject comma-separated 3+ name lists like "A, B and C"
    if "," in left_raw:
        return None

    # Shared type suffix (e.g. "railway station") may appear only on right_raw
    distinguishing = normalize_feature_name(feature_name, wtype)
    if not distinguishing:
        return None
    words = distinguishing.split()

    def _matches_distinguishing(seg: str) -> Optional[tuple[int, int]]:
        norm_seg = re.sub(r"\bgovt\b", "government", seg)
        pos = 0
        s0, e0 = -1, -1
        for w in words:
            m = re.search(rf"\b{re.escape(w)}\b", norm_seg[pos:])
            if not m:
                return None
            if s0 == -1:
                s0 = pos + m.start()
            e0 = pos + m.end()
            pos = e0
        return s0, e0

    m_left = _matches_distinguishing(left_raw)
    m_right = _matches_distinguishing(right_raw)
    if (m_left is not None) == (m_right is not None):
        # Either neither matched or both matched ambiguously
        return None

    expected_idx = 0 if m_left is not None else 1
    actual_idx = 0 if matched_dist == d0 else 1
    if expected_idx != actual_idx:
        return None

    if m_left is not None:
        return m_left
    assert m_right is not None
    return j.end() + m_right[0], j.end() + m_right[1]


def _quote_with_respectively(canon_page: str, occurrences: list[int], canon_quote: str) -> str:
    """Put back a "respectively" that the page prints straight after the end of the quote."""
    if re.search(r"\brespectively\b", canon_quote):
        return canon_quote
    tail_re = re.compile(rf"^\s*(?:{_DIRECTION_BRACKET})?\s*,?\s*respectively\b")
    tails = [tail_re.match(canon_page[hit + len(canon_quote) :]) for hit in occurrences]
    if not tails or not all(tails):
        return canon_quote
    first = tails[0]
    return canon_quote + first.group(0) if first is not None else canon_quote


def _match_respectively_with_page_start(
    canon_page: str,
    occurrences: list[int],
    canon_quote: str,
    matched_dist: _DistanceMention,
    feature_name: str,
    wtype: WantedType,
) -> bool:
    """The quote may start at the 2nd name ("B are located at 5.2 km & 9.2 km respectively").

    Read the rest of that sentence from the page itself and apply the same strict two-name rule.
    Every place the quote occurs must agree.
    """
    for hit in occurrences:
        lead = canon_page[max(0, hit - 160) : hit]
        cut = max(lead.rfind(". "), lead.rfind("; "), lead.rfind(": "))
        if cut == -1 and hit > 160:
            return False
        lead = lead[cut + 2 :] if cut != -1 else lead
        if not lead.strip():
            return False
        sentence = lead + canon_quote
        shifted = [
            m
            for m in _extract_distance_mentions(sentence)
            if m.start == matched_dist.start + len(lead) and m.end == matched_dist.end + len(lead)
        ]
        if len(shifted) != 1:
            return False
        if (
            _match_strict_two_item_respectively(
                sentence, _extract_distance_mentions(sentence), shifted[0], feature_name, wtype
            )
            is None
        ):
            return False
    return bool(occurrences)


def _run_grounding_gate(
    verified_claim: VerifiedClaimCandidate,
    matched_page_text: Optional[str],
) -> _GroundingResult:
    """Run deterministic G1–G8 claim-grounding checks on canonical quote & every page occurrence."""
    cand = verified_claim.candidate
    canon_quote = canonicalize_text(cand.exact_quote)
    canon_page = canonicalize_text(matched_page_text) if matched_page_text else ""

    # G8 baseline (may also see "by road" from page suffix if quote ends with distance)
    effective_basis = cand.distance_basis
    if re.search(r"\b(?:by\s+road|road\s+distance)\b", canon_quote):
        effective_basis = DistanceBasis.ROAD

    effective_ref = cand.stated_measurement_reference
    if re.search(r"\bboundary\b", canon_quote):
        effective_ref = MeasurementReference.PROJECT_BOUNDARY
    elif (
        cand.stated_measurement_reference == MeasurementReference.PROJECT_AREA
        and re.search(r"\bsite\b", canon_quote)
        and not re.search(r"\barea\b", canon_quote)
    ):
        effective_ref = MeasurementReference.UNSPECIFIED

    # G3 prerequisite: matched_page_text must be present and contain the quote
    if not canon_page:
        return _GroundingResult(
            ok=False,
            effective_operator=cand.operator,
            effective_basis=effective_basis,
            effective_reference=effective_ref,
            failure_detail="Matched PDF page text is missing; cannot verify quote context against clipping/negation (G3).",
        )
    occurrences = _find_all_occurrences(canon_page, canon_quote)
    if not occurrences:
        return _GroundingResult(
            ok=False,
            effective_operator=cand.operator,
            effective_basis=effective_basis,
            effective_reference=effective_ref,
            failure_detail="Verified quote could not be located on the matched PDF page text (G3).",
        )

    wtype = infer_wanted_type(cand.feature_name, cand.category)
    assert cand.claimed_distance_km is not None

    # G1: Name check
    name_span = _find_name_span_in_text(canon_quote, cand.feature_name, wtype)
    if name_span is None:
        return _GroundingResult(
            ok=False,
            effective_operator=cand.operator,
            effective_basis=effective_basis,
            effective_reference=effective_ref,
            failure_detail="Feature name or type word is not supported by the verified quote (G1).",
        )

    # G2: Distance check
    mentions = _extract_distance_mentions(canon_quote)
    is_range_claim = cand.operator == DistanceOperator.RANGE or cand.claimed_distance_max_km is not None
    matched_dist = _find_matching_distance(
        mentions, cand.claimed_distance_km, cand.claimed_distance_max_km, is_range_claim
    )
    if matched_dist is None:
        return _GroundingResult(
            ok=False,
            effective_operator=cand.operator,
            effective_basis=effective_basis,
            effective_reference=effective_ref,
            failure_detail="Claimed distance is not supported by a matching distance in the verified quote (G2).",
        )

    # G5: Several distances in quote
    active_segment = canon_quote
    active_dist = matched_dist
    active_name_span: Optional[tuple[int, int]] = None
    if len(mentions) > 1:
        resp_quote = _quote_with_respectively(canon_page, occurrences, canon_quote)
        if re.search(r"\brespectively\b", resp_quote):
            resp_span = _match_strict_two_item_respectively(
                resp_quote, mentions, matched_dist, cand.feature_name, wtype
            )
            if resp_span is None and _match_respectively_with_page_start(
                canon_page, occurrences, resp_quote, matched_dist, cand.feature_name, wtype
            ):
                resp_span = name_span
            if resp_span is None:
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail="Quote lists multiple distances using 'respectively' and cannot be attributed unambiguously (G5).",
                )
            active_name_span = resp_span
        else:
            parts = _split_quote_parts_preserving_ranges(canon_quote, mentions)
            found_part: Optional[tuple[str, _DistanceMention, tuple[int, int]]] = None
            for part in parts:
                part_mentions = _extract_distance_mentions(part)
                if len(part_mentions) != 1:
                    continue
                part_name = _find_name_span_in_text(part, cand.feature_name, wtype)
                part_dist = _find_matching_distance(
                    part_mentions, cand.claimed_distance_km, cand.claimed_distance_max_km, is_range_claim
                )
                if part_name is not None and part_dist is not None:
                    found_part = (part, part_dist, part_name)
                    break
            if found_part is None:
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail="Multiple distances appear in quote without a single clause isolating this feature and distance (G5).",
                )
            active_segment, active_dist, active_name_span = found_part

    quote_starts_with_dist = matched_dist.start == 0
    quote_needs_suffix = _tail_needs_page_suffix(canon_quote[matched_dist.end :])

    resolved_op: Optional[DistanceOperator] = None

    # Check EVERY occurrence of the quote on the matched page (G3, G4, G6, G7, G8)
    for hit in occurrences:
        page_prefix = canon_page[max(0, hit - 60) : hit]
        page_suffix = (
            _extract_page_suffix_to_punct(canon_page, hit + len(canon_quote))
            if quote_needs_suffix
            else ""
        )

        # G8 suffix check for "by road" / "boundary"
        if page_suffix:
            if re.search(r"\b(?:by\s+road|road\s+distance)\b", page_suffix):
                effective_basis = DistanceBasis.ROAD
            if re.search(r"\bboundary\b", page_suffix):
                effective_ref = MeasurementReference.PROJECT_BOUNDARY

        # G3: Range clipping before quote starting with a number
        if re.match(r"^\d", canon_quote) and _CLIPPING_BEFORE_RE.search(page_prefix):
            return _GroundingResult(
                ok=False,
                effective_operator=cand.operator,
                effective_basis=effective_basis,
                effective_reference=effective_ref,
                failure_detail="Verified quote appears clipped from the upper end of a numeric range on the PDF page (G3).",
            )

        # G4: Negation (strip comparative phrases first; dots do NOT switch check off)
        pre_name_raw = page_prefix + " " + canon_quote[: name_span[0]]
        pre_name_clean = _COMPARATIVE_OP_RE.sub(" ", pre_name_raw)
        pre_name_5words = " ".join(pre_name_clean.strip().split()[-5:])
        if _NEG_PRE_NAME_RE.search(pre_name_5words):
            return _GroundingResult(
                ok=False,
                effective_operator=cand.operator,
                effective_basis=effective_basis,
                effective_reference=effective_ref,
                failure_detail="Negation precedes the feature name (G4).",
            )

        # If quote starts with distance, also check page_prefix right before distance for negation
        if quote_starts_with_dist:
            pre_dist_clean = _COMPARATIVE_OP_RE.sub(" ", page_prefix)
            pre_dist_5words = " ".join(pre_dist_clean.strip().split()[-5:])
            if _NEG_PRE_NAME_RE.search(pre_dist_5words):
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail="Negation precedes the clipped distance on the PDF page (G4).",
                )

        between_lo = min(name_span[1], matched_dist.start)
        between_hi = max(name_span[1], matched_dist.start)
        between_clean = _COMPARATIVE_OP_RE.sub(" ", canon_quote[between_lo:between_hi])
        if _NEG_BETWEEN_RE.search(between_clean):
            return _GroundingResult(
                ok=False,
                effective_operator=cand.operator,
                effective_basis=effective_basis,
                effective_reference=effective_ref,
                failure_detail="Negation appears between the feature name and claimed distance (G4).",
            )

        # G4 inside the G5-chosen part when quote has several distances
        if active_name_span is not None:
            part_pre = _COMPARATIVE_OP_RE.sub(" ", active_segment[: active_name_span[0]])
            part_pre_5words = " ".join(part_pre.strip().split()[-5:])
            if _NEG_PRE_NAME_RE.search(part_pre_5words):
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail="Negation precedes the feature name in the claim clause (G4).",
                )
            p_lo = min(active_name_span[1], active_dist.start)
            p_hi = max(active_name_span[1], active_dist.start)
            part_between = _COMPARATIVE_OP_RE.sub(" ", active_segment[p_lo:p_hi])
            if _NEG_BETWEEN_RE.search(part_between):
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail="Negation appears between the feature name and distance in the claim clause (G4).",
                )

        # G6: Starting point ("from X" before/after distance, and "of X" straight after distance)
        x_targets = _extract_x_targets(active_segment, active_dist.start, active_dist.end, page_suffix)
        before_dist_text = active_segment[: active_dist.start]
        for x_text in x_targets:
            if not _is_valid_starting_point(x_text, before_dist_text, cand.feature_name, wtype):
                return _GroundingResult(
                    ok=False,
                    effective_operator=cand.operator,
                    effective_basis=effective_basis,
                    effective_reference=effective_ref,
                    failure_detail=f"Distance reference '{x_text}' is not a valid project-site or feature reference (G6).",
                )

        # G7: Operator reconciliation
        text_op = _detect_text_operator(
            active_segment,
            active_dist,
            page_prefix=page_prefix if quote_starts_with_dist else "",
            page_suffix=page_suffix if quote_needs_suffix else "",
        )
        gemini_op = cand.operator
        if gemini_op == DistanceOperator.UNSPECIFIED:
            occ_op = text_op
        elif gemini_op in (DistanceOperator.EXACT, DistanceOperator.APPROXIMATE) and text_op in (
            DistanceOperator.EXACT,
            DistanceOperator.APPROXIMATE,
        ):
            occ_op = text_op
        elif gemini_op == text_op:
            occ_op = text_op
        else:
            return _GroundingResult(
                ok=False,
                effective_operator=gemini_op,
                effective_basis=effective_basis,
                effective_reference=effective_ref,
                failure_detail=(
                    f"Extracted operator '{gemini_op.value}' does not match quote/page wording ('{text_op.value}') (G7)."
                ),
            )
        if resolved_op is None:
            resolved_op = occ_op

    return _GroundingResult(
        ok=True,
        effective_operator=resolved_op or cand.operator,
        effective_basis=effective_basis,
        effective_reference=effective_ref,
    )


def _evaluate_single_measurement(
    meas: SourceMeasurement,
    operator: DistanceOperator,
    claimed_km: float,
    claimed_max_km: Optional[float],
    basis: DistanceBasis,
) -> Literal["IN", "OUT", "UNCLEAR", "ROAD_INCOMPARABLE", "MISSING_DISTANCE"]:
    if meas.d_min_km is None or meas.d_max_km is None or meas.geodesic_km is None:
        return "MISSING_DISTANCE"

    d_min = meas.d_min_km
    d_max = meas.d_max_km

    # For area features (airport, barrage) with nearest + farthest edge:
    # IN if nearest-edge interval [d_min, d_max] is inside tolerance band;
    # OUT only if everything from nearest to farthest [d_min, far_max] is outside;
    # otherwise UNCLEAR.
    is_area = meas.measured_to == "nearest edge" and meas.farthest_edge_km is not None
    half_width = max(0.0, d_max - meas.geodesic_km)
    out_upper = (meas.farthest_edge_km + half_width) if is_area and meas.farthest_edge_km is not None else d_max

    # Rule 11: Road distance (approximate road uses max(1.0, 0.25*c))
    if basis == DistanceBasis.ROAD:
        if operator == DistanceOperator.BEYOND:
            return "ROAD_INCOMPARABLE"
        c = claimed_max_km if (operator == DistanceOperator.RANGE and claimed_max_km is not None) else claimed_km
        tol_road = max(1.0, 0.25 * c) if operator == DistanceOperator.APPROXIMATE else max(0.5, 0.10 * c)
        if c < d_min - tol_road:
            return "OUT"
        return "ROAD_INCOMPARABLE"

    # Aerial or unspecified (straight-line WGS84 geodesic)
    if operator == DistanceOperator.EXACT:
        t = max(0.5, 0.10 * claimed_km)
        lo, hi = max(0.0, claimed_km - t), claimed_km + t
        if d_min >= lo and d_max <= hi:
            return "IN"
        if out_upper < lo or d_min > hi:
            return "OUT"
        return "UNCLEAR"

    if operator == DistanceOperator.APPROXIMATE:
        t = max(1.0, 0.25 * claimed_km)
        lo, hi = max(0.0, claimed_km - t), claimed_km + t
        if d_min >= lo and d_max <= hi:
            return "IN"
        if out_upper < lo or d_min > hi:
            return "OUT"
        return "UNCLEAR"

    if operator == DistanceOperator.RANGE:
        assert claimed_max_km is not None
        lo, hi = max(0.0, claimed_km - 0.5), claimed_max_km + 0.5
        if d_min >= lo and d_max <= hi:
            return "IN"
        if out_upper < lo or d_min > hi:
            return "OUT"
        return "UNCLEAR"

    if operator == DistanceOperator.WITHIN:
        m = 0.5 if claimed_km >= 2.0 else 0.25
        if d_max <= claimed_km - m:
            return "IN"
        if d_min > claimed_km + m:
            return "OUT"
        return "UNCLEAR"

    if operator == DistanceOperator.BEYOND:
        m = 0.5 if claimed_km >= 2.0 else 0.25
        if d_min >= claimed_km + m:
            return "IN"
        if out_upper < claimed_km - m:
            return "OUT"
        return "UNCLEAR"

    return "UNCLEAR"


def _is_verdict_measurable(m: SourceMeasurement) -> bool:
    """Return True if a measurement can participate in a deterministic distance verdict."""
    if m.measured_to == "river centre line":
        return False
    if m.measured_to in ("nearest road point", "nearest edge", "middle of the grounds"):
        return True
    return m.geometry_fidelity == GeometryFidelity.EXACT_POINT_FACILITY


_EXPLICIT_AERIAL_RE = re.compile(
    r"\b(?:as\s+the\s+crow\s+flies|straight[\s-]line|crow[\s-]fly)\b"
    r"|\baerial\b(?!\s+(?:surveys?|photographs?|photos?|photography|imagery|images?|views?|maps?|mapping|ropeways?|cables?|lines?|wires?|emissions?|spraying)\b)",
    re.IGNORECASE,
)


def _sanitize_aerial_basis(
    basis: DistanceBasis,
    quote: str,
    quote_verified: bool,
) -> DistanceBasis:
    """Keep AERIAL only when the verified quote explicitly states aerial/straight-line wording."""
    if basis != DistanceBasis.AERIAL:
        return basis
    if not quote_verified:
        return DistanceBasis.UNSPECIFIED
    if _EXPLICIT_AERIAL_RE.search(canonicalize_text(quote)):
        return DistanceBasis.AERIAL
    return DistanceBasis.UNSPECIFIED


def _build_claim(
    claim_id: str,
    verified_claim: VerifiedClaimCandidate,
    *,
    operator: DistanceOperator,
    basis: DistanceBasis,
    validated_ref: MeasurementReference,
    verdict: Verdict,
    confidence: EvidenceConfidence,
    reason_code: str,
    rule_applied: str,
    explanation: str,
    measurement_method: str,
    measurements: list[SourceMeasurement],
) -> VerifiedClaim:
    cand = verified_claim.candidate
    ver = verified_claim.verification
    safe_basis = _sanitize_aerial_basis(basis, cand.exact_quote, ver.quote_verified)
    return VerifiedClaim(
        claim_id=claim_id,
        category=cand.category,
        feature_name=cand.feature_name,
        claimed_text_summary=cand.claimed_text_summary,
        operator=operator,
        claimed_distance_km=cand.claimed_distance_km,
        claimed_distance_max_km=cand.claimed_distance_max_km,
        distance_basis=safe_basis,
        stated_measurement_reference=cand.stated_measurement_reference,
        validated_measurement_reference=validated_ref,
        gemini_reported_page=ver.gemini_reported_page or cand.gemini_reported_page,
        matched_pdf_page=ver.matched_pdf_page,
        page_mismatch=ver.page_mismatch,
        page_mismatch_warning=ver.page_mismatch_warning,
        exact_quote=cand.exact_quote,
        quote_verified=ver.quote_verified,
        quote_match_method=ver.quote_match_method,
        page_context_snippet=ver.context_snippet,
        verdict=verdict,
        evidence_confidence=confidence,
        reason_code=reason_code,
        rule_applied=rule_applied,
        explanation=explanation,
        measurement_method=measurement_method,
        measurements=measurements,
    )


def evaluate_claim(
    claim_id: str,
    verified_claim: VerifiedClaimCandidate,
    project_location: ProjectLocation,
    resolution: ClaimResolutionResult,
    measurements: list[SourceMeasurement],
    matched_page_text: Optional[str] = None,
) -> VerifiedClaim:
    """Deterministically evaluate one claim through G1–G8 and Rev 7 Rules 1–16."""
    cand = verified_claim.candidate
    ver = verified_claim.verification
    op = cand.operator
    basis = _sanitize_aerial_basis(cand.distance_basis, cand.exact_quote, ver.quote_verified)
    val_ref = cand.stated_measurement_reference

    def _cannot_verify(
        reason_code: str,
        rule_applied: str,
        explanation: str,
        method: str = "Deferred — verification prerequisites not met.",
    ) -> VerifiedClaim:
        return _build_claim(
            claim_id,
            verified_claim,
            operator=op,
            basis=basis,
            validated_ref=val_ref,
            verdict=Verdict.CANNOT_VERIFY,
            confidence=EvidenceConfidence.INSUFFICIENT_OR_UNCERTAIN,
            reason_code=reason_code,
            rule_applied=rule_applied,
            explanation=explanation,
            measurement_method=method,
            measurements=measurements,
        )

    # RULE 1: Quote Gate
    if not ver.quote_verified:
        return _cannot_verify(
            "QUOTE_NOT_VERIFIED",
            "RULE_01",
            "The extracted quote could not be verified verbatim on the reported or adjacent PDF page.",
        )

    # PRE-VERDICT GROUNDING GATE (after Rule 1, before Rule 2)
    has_numeric_claim = cand.claimed_distance_km is not None and (
        cand.operator != DistanceOperator.RANGE or cand.claimed_distance_max_km is not None
    )
    if cand.operator != DistanceOperator.NONE_WITHIN and has_numeric_claim:
        g = _run_grounding_gate(verified_claim, matched_page_text)
        op = g.effective_operator
        basis = _sanitize_aerial_basis(g.effective_basis, cand.exact_quote, ver.quote_verified)
        val_ref = g.effective_reference
        if not g.ok:
            return _cannot_verify(
                "CLAIM_NOT_SUPPORTED_BY_QUOTE",
                "GROUNDING_GATE",
                g.failure_detail or "Extracted claim fields are not fully supported by the verified quote.",
            )

    # RULE 2: Project location uncertain
    if project_location.status == "uncertain":
        return _cannot_verify(
            "PROJECT_LOCATION_UNCERTAIN",
            "RULE_02",
            "Project site coordinates could not be established unambiguously from the report.",
        )

    # RULE 3: Project location polygon/range deferred
    if project_location.status == "polygon_or_range_deferred":
        return _cannot_verify(
            "POLYGON_OR_RANGE_GEOMETRY_DEFERRED",
            "RULE_03",
            "Project coordinates describe a polygon, pillar set, or coordinate range; point-to-point distance verification is deferred in this MVP.",
        )

    # RULE 4: Coordinate datum (ADR-06: unstated datum inside India uses Kalianpur datum margin)
    datum_margin_note = ""
    if project_location.datum_status == DatumStatus.NOT_STATED:
        if project_location.point is not None and is_inside_india(project_location.point):
            margin_vals = [
                m.datum_margin_km for m in measurements if m.datum_margin_km is not None
            ]
            margin_km = (
                margin_vals[0]
                if margin_vals
                else compute_kalianpur_datum_margin_km(project_location.point)
            )
            datum_margin_note = (
                f" The report does not name its map datum. We allowed {margin_km:.2f} km for that."
            )
        else:
            return _cannot_verify(
                "DATUM_NOT_STATED",
                "RULE_04",
                "The coordinate datum is not stated in the report; WGS84 is never assumed silently.",
            )
    if project_location.datum_status == DatumStatus.NON_WGS84_STATED:
        return _cannot_verify(
            "NON_WGS84_DATUM_UNSUPPORTED",
            "RULE_04",
            f"The report states a non-WGS84 datum ({project_location.datum_stated_text or 'non-WGS84'}), which is not supported for direct WGS84 geodesic comparison.",
        )

    # RULE 5: No numeric claim (also covers range with no upper value)
    if op != DistanceOperator.NONE_WITHIN and (
        cand.claimed_distance_km is None
        or (op == DistanceOperator.RANGE and cand.claimed_distance_max_km is None)
    ):
        return _cannot_verify(
            "NO_NUMERIC_CLAIM",
            "RULE_05",
            "The claim does not provide a complete numeric distance for deterministic comparison.",
        )

    # RULE 6: Negative existence claim (NONE_WITHIN) — ADR-06 reports what OSM shows
    if op == DistanceOperator.NONE_WITHIN:
        has_complete_official = any(
            m.source_tier == SourceTier.OFFICIAL and m.source_completeness == "complete_register"
            for m in measurements
        )
        if not has_complete_official:
            if resolution.status == "osm_unavailable":
                nw_msg = (
                    "OpenStreetMap lookup failed, so nearby protected areas could not be checked. "
                    "Verifying a 'none within' claim requires a complete official national register."
                )
            elif resolution.status == "found" and (measurements or resolution.candidates):
                is_approx_site = project_location.status == "approximate_locality"
                approx_margin = (
                    project_location.precision_radius_km
                    if project_location.precision_radius_km is not None
                    else 3.0
                )
                claimed_x = cand.claimed_distance_km
                area_entries: list[tuple[str, str, Optional[float], str]] = []
                if measurements:
                    for m in measurements[:3]:
                        d_val = m.geodesic_km if m.geodesic_km is not None else m.indicative_km
                        t_label = m.feature_type_label or "protected area"
                        if claimed_x is not None and d_val is not None:
                            if is_approx_site:
                                if d_val + approx_margin < claimed_x:
                                    status_tag = "inside"
                                elif d_val < claimed_x:
                                    status_tag = "close to the limit"
                                else:
                                    continue
                            else:
                                if d_val <= claimed_x:
                                    status_tag = "inside"
                                else:
                                    continue
                        else:
                            status_tag = "inside"
                        area_entries.append((m.feature_matched_name, t_label, d_val, status_tag))
                else:
                    for c_item in resolution.candidates[:3]:
                        t_label = c_item.feature_type_label or "protected area"
                        area_entries.append((c_item.feature_matched_name, t_label, None, "inside"))

                if not area_entries:
                    if claimed_x is not None:
                        nw_msg = f"OpenStreetMap shows none within {claimed_x:g} km. That is not proof."
                    else:
                        nw_msg = "OpenStreetMap shows none in the search area. That is not proof."
                else:
                    parts: list[str] = []
                    for idx_a, (a_name, a_type, a_dist, a_tag) in enumerate(area_entries):
                        dist_txt = f"about {a_dist:.1f} km away" if a_dist is not None else "nearby"
                        tag_txt = " (close to the limit)" if a_tag == "close to the limit" else ""
                        if idx_a == 0:
                            if claimed_x is not None:
                                parts.append(
                                    f"The report says there are none within {claimed_x:g} km. "
                                    f"The map shows {a_name}, a {a_type}, {dist_txt}{tag_txt}."
                                )
                            else:
                                parts.append(
                                    f"The map shows {a_name}, a {a_type}, {dist_txt}{tag_txt}."
                                )
                        else:
                            parts.append(
                                f"Also {a_name}, a {a_type}, {dist_txt}{tag_txt}."
                            )
                    parts.append("The legal category may differ. Ask the company to explain.")
                    if is_approx_site and project_location.locality_name:
                        parts.append(
                            f"Measured from the middle of {project_location.locality_name}. "
                            "The report gives no coordinates."
                        )
                    nw_msg = " ".join(parts)
            elif resolution.status == "not_found":
                if cand.claimed_distance_km is not None:
                    nw_msg = f"OpenStreetMap shows none within {cand.claimed_distance_km:g} km. That is not proof."
                else:
                    nw_msg = "OpenStreetMap shows none in the search area. That is not proof."
            else:
                nw_msg = (
                    "Verifying a 'none within' claim requires a complete official national register; "
                    "absence from community-mapped data does not prove real-world absence."
                )
            return _cannot_verify(
                "NEGATIVE_CLAIM_REQUIRES_COMPLETE_OFFICIAL_BOUNDARIES",
                "RULE_06",
                nw_msg,
            )

    # RULE 7: Feature resolution status
    if resolution.status == "osm_unavailable":
        return _cannot_verify(
            "OSM_UNAVAILABLE",
            "RULE_07",
            resolution.message or "OpenStreetMap lookup was unavailable during verification.",
        )
    if resolution.status == "skipped":
        return _cannot_verify(
            "FEATURE_TYPE_NOT_SUPPORTED",
            "RULE_07",
            resolution.message or "This feature type or generic name is not supported for automated lookup in this MVP.",
        )
    if resolution.status == "not_found" or not measurements:
        if (
            cand.claimed_distance_km is not None
            and resolution.searched_radius_km is not None
            and cand.claimed_distance_km > resolution.searched_radius_km
        ):
            msg = (
                f"The report puts this {cand.claimed_distance_km:g} km away. "
                f"We only searched {resolution.searched_radius_km:g} km around the site."
            )
        else:
            rad_str = f"{resolution.searched_radius_km:.1f} km" if resolution.searched_radius_km else "the search radius"
            msg = resolution.message or (
                f"No matching OpenStreetMap feature was found within {rad_str}; "
                "absence from OpenStreetMap does not prove real-world absence."
            )
        return _cannot_verify("FEATURE_NOT_FOUND", "RULE_07", msg)

    # ADR-08: Approximate locality mode NEVER gives Consistent or Inconsistent
    if project_location.status == "approximate_locality":
        loc_name = project_location.locality_name or "the named village"
        return _cannot_verify(
            "SITE_LOCATION_APPROXIMATE",
            "RULE_02",
            f"Measured from the middle of {loc_name}. The report gives no coordinates.",
            method="Approximate WGS84 geodesic from the centre of the named locality (±3 km margin).",
        )

    # Group measurements by source_name; run RULE 8 BEFORE RULE 9 and RULE 10 (per Rev 7)
    assert cand.claimed_distance_km is not None
    by_source: dict[str, list[SourceMeasurement]] = {}
    for m in measurements:
        by_source.setdefault(m.source_name, []).append(m)

    measurable_measurements = [m for m in measurements if _is_verdict_measurable(m)]

    source_outcomes: dict[str, str] = {}
    source_tiers: dict[str, SourceTier] = {}

    # RULE 8 (runs BEFORE Rule 9 and Rule 10)
    for src_name, src_list in by_source.items():
        src_measurable = [m for m in src_list if _is_verdict_measurable(m)]
        src_non_measurable = [m for m in src_list if not _is_verdict_measurable(m)]

        if src_measurable and src_non_measurable:
            return _cannot_verify(
                "AMBIGUOUS_FEATURE_MATCH",
                "RULE_08",
                f"Multiple features with differing geometry types matched '{cand.feature_name}' in {src_name}; refusing to pick one.",
            )

        if not src_measurable:
            continue

        outcomes = {
            _evaluate_single_measurement(
                m, op, cand.claimed_distance_km, cand.claimed_distance_max_km, basis
            )
            for m in src_measurable
        }

        if "MISSING_DISTANCE" in outcomes:
            return _cannot_verify(
                "MEASUREMENT_DISTANCE_UNAVAILABLE",
                "RULE_12",
                "A matched feature has no calculated geodesic distance; refusing to guess.",
            )

        if len(outcomes) > 1:
            return _cannot_verify(
                "AMBIGUOUS_FEATURE_MATCH",
                "RULE_08",
                f"Multiple matching features for '{cand.feature_name}' in {src_name} yield conflicting distance outcomes; refusing to pick the nearest or best match.",
            )

        source_outcomes[src_name] = next(iter(outcomes))
        source_tiers[src_name] = (
            SourceTier.OFFICIAL
            if any(m.source_tier == SourceTier.OFFICIAL for m in src_measurable)
            else SourceTier.OPEN_COMMUNITY
        )

    # RULE 9: No verdict-measurable match (rivers, deferred lines/polygons, centroids)
    if not measurable_measurements:
        if any(m.measured_to == "river centre line" for m in measurements):
            return _cannot_verify(
                "RIVER_BANK_NOT_MAPPED",
                "RULE_09",
                "Measured to the middle of the river. The bank is closer." + datum_margin_note,
                method="Direct Karney WGS84 geodesic to nearest mapped river centre-line segment.",
            )
        first_fid = measurements[0].geometry_fidelity
        if first_fid == GeometryFidelity.LINE_FEATURE:
            return _cannot_verify(
                "LINE_GEOMETRY_DEFERRED",
                "RULE_09",
                "The matched feature is a linear geometry (such as a river or road); point-to-line distance verification is deferred in this MVP.",
            )
        if first_fid in (GeometryFidelity.APPROXIMATE_POLYGON, GeometryFidelity.AUTHORITATIVE_BOUNDARY):
            return _cannot_verify(
                "POLYGON_GEOMETRY_DEFERRED",
                "RULE_09",
                "The matched feature is an area or polygon geometry; point-to-polygon distance verification is deferred in this MVP.",
            )
        return _cannot_verify(
            "CENTROID_APPROXIMATION_INSUFFICIENT",
            "RULE_09",
            "The matched feature is represented only by an approximate centre point, which is insufficient for a point-to-point distance verdict.",
        )

    # RULE 10: Measurement reference compatibility
    if val_ref == MeasurementReference.PROJECT_ENTRANCE_OR_REF_POINT:
        return _cannot_verify(
            "REFERENCE_POINT_COORDINATES_MISSING",
            "RULE_10",
            "The claim references a project entrance or specific reference point whose separate coordinates are not verified.",
        )
    if val_ref in (MeasurementReference.PROJECT_BOUNDARY, MeasurementReference.PROJECT_AREA):
        return _cannot_verify(
            "BOUNDARY_GEOMETRY_DEFERRED",
            "RULE_10",
            "The claim measures distance from the project boundary or area; boundary-based distance verification is deferred in this MVP.",
        )

    method_desc = (
        "Direct Karney WGS84 ellipsoidal geodesic (pyproj.Geod) with derived coordinate precision interval"
        + (" (measured as straight-line WGS84 geodesic)." if basis == DistanceBasis.UNSPECIFIED else ".")
    )

    unique_outcomes = set(source_outcomes.values())

    # RULE 11: Road distance not directly comparable
    if "ROAD_INCOMPARABLE" in unique_outcomes:
        return _cannot_verify(
            "ROAD_DISTANCE_NOT_DIRECTLY_COMPARABLE",
            "RULE_11",
            "The claim states a road distance that cannot be compared directly against a straight-line geodesic measurement."
            + datum_margin_note,
            method=method_desc,
        )

    # RULE 12: Precision interval straddles tolerance / threshold margin
    if "UNCLEAR" in unique_outcomes:
        code = (
            "TOO_CLOSE_TO_CALL"
            if op in (DistanceOperator.WITHIN, DistanceOperator.BEYOND)
            else "PRECISION_INTERVAL_STRADDLES_TOLERANCE"
        )
        return _cannot_verify(
            code,
            "RULE_12",
            "The coordinate precision interval straddles the acceptable tolerance band or threshold margin."
            + datum_margin_note,
            method=method_desc,
        )

    # RULE 13: Different sources disagree with each other
    if len(unique_outcomes) > 1:
        return _cannot_verify(
            "SOURCES_DISAGREE",
            "RULE_13",
            "Independent geospatial sources disagree on whether the measured distance matches the claimed distance."
            + datum_margin_note,
            method=method_desc,
        )

    only_outcome = next(iter(unique_outcomes))
    has_official = any(tier == SourceTier.OFFICIAL for tier in source_tiers.values())

    # RULE 14: Consistent
    if only_outcome == "IN":
        if has_official:
            confidence = EvidenceConfidence.OFFICIAL_VERIFIED
            explanation = (
                f"Measured WGS84 geodesic distance is within the acceptable tolerance for the claimed "
                f"{cand.claimed_distance_km:g} km, supported by an official source."
                + datum_margin_note
            )
        else:
            confidence = EvidenceConfidence.OPEN_COMMUNITY_AGREEMENT
            measured_to_label = measurable_measurements[0].measured_to or "point"
            explanation = (
                f"Agrees with OpenStreetMap, measured to the {measured_to_label}. "
                "This is community map data, not an official survey."
                + datum_margin_note
            )
        return _build_claim(
            claim_id,
            verified_claim,
            operator=op,
            basis=basis,
            validated_ref=val_ref,
            verdict=Verdict.CONSISTENT,
            confidence=confidence,
            reason_code="MEASURED_WITHIN_TOLERANCE",
            rule_applied="RULE_14",
            explanation=explanation,
            measurement_method=method_desc,
            measurements=measurements,
        )

    # RULE 15: Inconsistent (strictly requires >= 1 OFFICIAL measurable source)
    measured_vals = ", ".join(
        f"{m.geodesic_km:.2f} km" for m in measurable_measurements if m.geodesic_km is not None
    )
    claimed_desc = (
        f"{cand.claimed_distance_km:g} to {cand.claimed_distance_max_km:g} km"
        if op == DistanceOperator.RANGE and cand.claimed_distance_max_km is not None
        else f"{cand.claimed_distance_km:g} km"
    )

    if has_official:
        return _build_claim(
            claim_id,
            verified_claim,
            operator=op,
            basis=basis,
            validated_ref=val_ref,
            verdict=Verdict.INCONSISTENT,
            confidence=EvidenceConfidence.OFFICIAL_VERIFIED,
            reason_code="ALL_SOURCES_DISAGREE_WITH_OFFICIAL",
            rule_applied="RULE_15",
            explanation=(
                f"The report claims {claimed_desc}, whereas every available source (including an official source) "
                f"measures {measured_vals}, outside the acceptable tolerance band."
                + datum_margin_note
            ),
            measurement_method=method_desc,
            measurements=measurements,
        )

    # RULE 16: OSM-only disagreement -> Cannot Verify
    return _cannot_verify(
        "OPEN_SOURCE_DISAGREES_NO_OFFICIAL_SOURCE",
        "RULE_16",
        (
            f"The report claims {claimed_desc}, while OpenStreetMap measures {measured_vals} "
            "(outside the tolerance band). Because only community-mapped OpenStreetMap data is available "
            "and an official source is required for an Inconsistent verdict, this claim is marked Cannot Verify."
            + datum_margin_note
        ),
        method=method_desc,
    )
