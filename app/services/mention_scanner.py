"""Conservative plain-Python scanner for other distance mentions across all PDF pages (Block 9B Part A).

Finds cases where a claimed point place (railway station, airport, or barrage) is given a
different distance elsewhere in the report. Strictly separate informational output: never
modifies verdicts, reason codes, or explanations. Prefers missing a case over a false flag.
"""

from dataclasses import dataclass
import re
from typing import Any, Literal, Optional

from app.models.schemas import DistanceOperator, VerifiedClaim

PlaceKind = Literal["rail", "airport", "barrage"]

_MAX_SENTENCE_CHARS = 400
_BANNED_WORDS_RE = re.compile(r"\b(?:respectively|intake|within)\b", re.IGNORECASE)

# Disqualify roads, rivers, forests, parks, sanctuaries, etc.
_EXCLUDED_FEATURE_RE = re.compile(
    r"\b(?:nh[\s-]?\d+|sh[\s-]?\d+|highway|expressway|road|street|lane|"
    r"river|nadi|canal|stream|lake|reservoir|pond|"
    r"forest|park|sanctuary|wildlife|eco[\s-]?sensitive|esz|reserve)\b",
    re.IGNORECASE,
)

# Extract (kind, proper_name) from a claim's feature_name
_RAIL_TYPE_SUFFIX_RE = re.compile(
    r"\b(?:railway\s+station|railway\s+junction|rly\.?\s+station|rly\.?\s+jn\.?|"
    r"train\s+station|rail\s+station|r\.?\s*s\.?|station|junction|jn\.?|halt)\b",
    re.IGNORECASE,
)
_AIRPORT_TYPE_SUFFIX_RE = re.compile(r"\b(?:airport|aerodrome)\b", re.IGNORECASE)
_BARRAGE_TYPE_SUFFIX_RE = re.compile(r"\bbarrage\b", re.IGNORECASE)

# Type phrases that must DIRECTLY follow the proper name in a sentence
_TYPE_PHRASES_BY_KIND: dict[PlaceKind, str] = {
    "rail": r"(?:railway\s+station|railway\s+junction|r\.?s\.?|station|junction)",
    "airport": r"(?:airport|aerodrome)",
    "barrage": r"barrage",
}

# Match single numeric distances in km or m (e.g., "1.5 Km", "500 m", "6 km")
_DISTANCE_RE = re.compile(
    r"(?<!\d\.)\b(?P<val>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>kms?|kilometers?|kilometres?|meters?|metres?|m)\b",
    re.IGNORECASE,
)

# Split text on newlines or sentence-ending punctuation followed by whitespace
_SENTENCE_SPLIT_RE = re.compile(r"(?:\r?\n)+|(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class _TargetPlace:
    claim_id: str
    feature_name: str
    claimed_km: float
    kind: PlaceKind
    proper_name: str
    match_re: re.Pattern[str]


def _extract_target_place(claim: VerifiedClaim) -> Optional[_TargetPlace]:
    """Return a _TargetPlace only for verified, single-distance railway/airport/barrage claims."""
    if not claim.quote_verified:
        return None
    if claim.claimed_distance_km is None:
        return None
    if claim.operator in (DistanceOperator.RANGE, DistanceOperator.NONE_WITHIN):
        return None

    fname = claim.feature_name.strip()
    if not fname or _EXCLUDED_FEATURE_RE.search(fname):
        return None

    kind: Optional[PlaceKind] = None
    cleaned_name = ""

    if _RAIL_TYPE_SUFFIX_RE.search(fname):
        kind = "rail"
        cleaned_name = _RAIL_TYPE_SUFFIX_RE.sub("", fname)
    elif _AIRPORT_TYPE_SUFFIX_RE.search(fname):
        kind = "airport"
        cleaned_name = _AIRPORT_TYPE_SUFFIX_RE.sub("", fname)
    elif _BARRAGE_TYPE_SUFFIX_RE.search(fname):
        kind = "barrage"
        cleaned_name = _BARRAGE_TYPE_SUFFIX_RE.sub("", fname)
    else:
        return None

    # Normalize proper name (strip leftover punctuation and generic leading articles)
    proper_name = re.sub(r"[^A-Za-z0-9\s-]", " ", cleaned_name)
    proper_name = re.sub(r"\s+", " ", proper_name).strip()
    if len(proper_name) < 3:
        return None

    escaped_name = re.escape(proper_name).replace(r"\ ", r"\s+")
    type_alt = _TYPE_PHRASES_BY_KIND[kind]
    # Proper name MUST be directly followed by its type (e.g. "Waria RS", "Durgapur Railway Junction").
    # "Durgapur Railway Division" will NOT match because "Railway Division" is not in type_alt.
    match_re = re.compile(rf"\b{escaped_name}\s+{type_alt}\b", re.IGNORECASE)

    return _TargetPlace(
        claim_id=claim.claim_id,
        feature_name=claim.feature_name,
        claimed_km=claim.claimed_distance_km,
        kind=kind,
        proper_name=proper_name,
        match_re=match_re,
    )


def _split_sentences(page_text: str) -> list[str]:
    """Split a PDF page's text into trimmed candidate sentences."""
    if not page_text or not page_text.strip():
        return []
    # Rejoin single soft line wraps inside paragraphs only on double-newline / sentence boundary;
    # preserve exact text substrings by splitting cleanly on paragraph breaks and sentence ends.
    raw_chunks = re.split(r"(?:\r?\n){2,}", page_text)
    sentences: list[str] = []
    for chunk in raw_chunks:
        # Collapse single linebreaks within a paragraph to single spaces for sentence scanning
        normalized_para = re.sub(r"[ \t]*\r?\n[ \t]*", " ", chunk).strip()
        if not normalized_para:
            continue
        for part in _SENTENCE_SPLIT_RE.split(normalized_para):
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def _extract_distances_km(sentence: str) -> list[float]:
    """Extract all distances in km (converting metres -> km) from a sentence."""
    out: list[float] = []
    for m in _DISTANCE_RE.finditer(sentence):
        raw_val = m.group("val").replace(",", "")
        try:
            val = float(raw_val)
        except ValueError:
            continue
        unit = m.group("unit").lower()
        if unit in ("m", "meter", "meters", "metre", "metres"):
            out.append(val / 1000.0)
        else:
            out.append(val)
    return out


def scan_other_mentions(
    claims: list[VerifiedClaim],
    pages: dict[int, str],
) -> list[dict[str, Any]]:
    """Scan ALL pages for different distances reported for claimed point places.

    Returns one entry per (claim_id, distinct distance_km), recording every PDF page
    where that distance appears, the exact sentence, and an empty `rects` list
    (populated later by page_evidence.build_page_evidence).
    """
    targets = [t for c in claims if (t := _extract_target_place(c)) is not None]
    if not targets or not pages:
        return []

    # Group by (claim_id, rounded_distance_km) -> entry dict
    grouped: dict[tuple[str, float], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, float]] = []

    for page_num in sorted(pages.keys()):
        page_text = pages.get(page_num) or ""
        for sentence in _split_sentences(page_text):
            if len(sentence) >= _MAX_SENTENCE_CHARS:
                continue
            if _BANNED_WORDS_RE.search(sentence):
                continue

            distances = _extract_distances_km(sentence)
            if len(distances) != 1:
                continue
            found_km = distances[0]

            # Must name EXACTLY ONE claimed point place (by proper_name directly followed by type)
            matched_targets = [t for t in targets if t.match_re.search(sentence)]
            distinct_places = {(t.kind, t.proper_name.lower()) for t in matched_targets}
            if len(distinct_places) != 1:
                continue

            for target in matched_targets:
                threshold = max(0.25, 0.10 * target.claimed_km)
                if abs(found_km - target.claimed_km) <= threshold:
                    continue

                dist_key = round(found_km, 4)
                key = (target.claim_id, dist_key)
                if key not in grouped:
                    grouped[key] = {
                        "claim_id": target.claim_id,
                        "feature_name": target.feature_name,
                        "distance_km": dist_key,
                        "sentence": sentence,
                        "page": page_num,
                        "pages": [page_num],
                        "rects": [],
                    }
                    ordered_keys.append(key)
                else:
                    if page_num not in grouped[key]["pages"]:
                        grouped[key]["pages"].append(page_num)

    return [grouped[k] for k in ordered_keys]


_REF_DISPLAY = {
    "project_area": "project area",
    "project_boundary": "site boundary",
    "project_centroid": "site centre",
    "project_entrance_or_ref_point": "site entrance",
    "unspecified": "site",
}


def find_conflicting_claim_pairs(claims: list[VerifiedClaim]) -> list[dict[str, Any]]:
    """ADR-08: Group verified claims by place; flag both when two pages give clearly different distances."""
    by_place: dict[str, list[VerifiedClaim]] = {}
    for c in claims:
        if not c.quote_verified or c.claimed_distance_km is None:
            continue
        if c.operator in (DistanceOperator.RANGE, DistanceOperator.NONE_WITHIN):
            continue
        key = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", c.feature_name.lower())).strip()
        if not key:
            continue
        by_place.setdefault(key, []).append(c)

    out: list[dict[str, Any]] = []
    seen: set[tuple[str, float, int]] = set()

    for group in by_place.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                pa = a.matched_pdf_page or a.gemini_reported_page
                pb = b.matched_pdf_page or b.gemini_reported_page
                if pa == pb:
                    continue
                assert a.claimed_distance_km is not None and b.claimed_distance_km is not None
                threshold = max(0.25, 0.10 * min(a.claimed_distance_km, b.claimed_distance_km))
                if abs(a.claimed_distance_km - b.claimed_distance_km) <= threshold:
                    continue

                ref_a = _REF_DISPLAY.get(a.stated_measurement_reference.value, "site")
                ref_b = _REF_DISPLAY.get(b.stated_measurement_reference.value, "site")
                ref_note = (
                    f"Reference points: p. {pa} ({ref_a}) vs p. {pb} ({ref_b})."
                    if ref_a != ref_b
                    else ""
                )

                for primary, other, other_page, other_ref in (
                    (a, b, pb, ref_b),
                    (b, a, pa, ref_a),
                ):
                    assert other.claimed_distance_km is not None
                    dist_key = round(other.claimed_distance_km, 4)
                    dedup = (primary.claim_id, dist_key, other_page)
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    out.append(
                        {
                            "claim_id": primary.claim_id,
                            "feature_name": primary.feature_name,
                            "distance_km": dist_key,
                            "sentence": other.exact_quote,
                            "page": other_page,
                            "pages": [other_page],
                            "reference_point": other_ref,
                            "reference_note": ref_note,
                            "rects": [],
                        }
                    )
    return out
