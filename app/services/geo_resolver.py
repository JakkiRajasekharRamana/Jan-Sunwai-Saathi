"""Independent OpenStreetMap Geo-Resolver (Block 6 — P0.7).

Queries OpenStreetMap via 1–2 batched Overpass queries per PDF (primary + mirror)
with local deterministic Python type + name matching and a polite bounded Nominatim
fallback. Zero PDF text is ever interpolated into Overpass QL. All OSM results are
tagged open_community and incomplete_or_crowdsourced (never official).
"""

from datetime import datetime, timezone
import logging
import math
import re
import time
from typing import Any, Callable, Literal, Optional
import weakref

import httpx

from app.models.contracts import ClaimResolutionResult, ResolvedFeatureCandidate
from app.models.schemas import (
    ClaimCategory,
    DatumStatus,
    DistanceOperator,
    GeometryFidelity,
    LatLng,
    NearbyWaterItem,
    ProjectLocation,
    SourceTier,
)
from app.services.distance_calculator import (
    compute_point_to_polylines_km,
    compute_polygon_area_hectares,
    compute_wgs84_geodesic_km,
)
from app.services.quote_verifier import (
    VerifiedClaimCandidate,
    VerifiedSiteLocality,
    canonicalize_text,
)

logger = logging.getLogger(__name__)

PRIMARY_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
MIRROR_OVERPASS_URL = "https://overpass.private.coffee/api/interpreter"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "JanSunwaiSaathi/0.1.0 (Civic EIA Verification Prototype)"

_BASE_RADIUS_M = 25_000
_MAX_RADIUS_M = 50_000
_OVERPASS_SERVER_TIMEOUT_S = 12
_DEFAULT_CLIENT_TIMEOUT_S = 15.0
_DEFAULT_TOTAL_BUDGET_S = 45.0
_DEFAULT_MAX_NOMINATIM_FALLBACKS = 3

# ADR-09: In-memory TTL cache for successful Overpass responses (1 hour, max 64, never failures)
_OVERPASS_CACHE_TTL_S = 3600.0
_OVERPASS_CACHE_MAX_ITEMS = 64
_OVERPASS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MOCK_OVERPASS_CACHES: "weakref.WeakKeyDictionary[Any, dict[str, tuple[float, list[dict[str, Any]]]]]" = weakref.WeakKeyDictionary()


def clear_overpass_cache() -> None:
    """Clear the in-memory Overpass query cache (used by tests)."""
    _OVERPASS_CACHE.clear()
    _MOCK_OVERPASS_CACHES.clear()

WantedType = Literal[
    "railway",
    "metro",
    "aerodrome",
    "highway",
    "barrage",
    "school",
    "college_or_university",
    "hospital",
    "school_institution_any",
    "place",
    "waterway",
    "water",
    "water_any",
    "protected_or_forest",
    "unsupported",
]

# Transport phrases checked FIRST (Correction A + ADR-06 highways)
_TRANSPORT_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], WantedType], ...] = (
    (re.compile(r"\b(?:metro|subway|monorail|light\s+rail)\s+stations?\b"), "metro"),
    (
        re.compile(
            r"\b(?:railway\s+stations?|railways\s+stations?|train\s+stations?|"
            r"rail\s+stations?|junctions?|jn|halts?)\b"
        ),
        "railway",
    ),
    (re.compile(r"\b(?:airstrips?)\b"), "unsupported"),
    (re.compile(r"\b(?:airports?|aerodromes?)\b"), "aerodrome"),
    (
        re.compile(
            r"\b(?:nh[\s-]?\d+[a-z]?|sh[\s-]?\d+[a-z]?|"
            r"national\s+highways?\s*[-]?\s*\d+[a-z]?|state\s+highways?\s*[-]?\s*\d+[a-z]?)\b"
        ),
        "highway",
    ),
    (
        re.compile(
            r"\b(?:bus\s+stands?|bus\s+stops?|highways?|expressways?|"
            r"national\s+highways?|state\s+highways?)\b"
        ),
        "unsupported",
    ),
)

# Non-transport type words: LAST occurrence in feature_name wins (Correction A + ADR-06 barrages)
_OTHER_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], WantedType], ...] = (
    (re.compile(r"\b(?:intake|pump\s*house)\b"), "unsupported"),
    (re.compile(r"\b(?:schools?|vidyalayas?)\b"), "school"),
    (re.compile(r"\b(?:colleges?|universit(?:y|ies))\b"), "college_or_university"),
    (re.compile(r"\b(?:hospitals?)\b"), "hospital"),
    (re.compile(r"\b(?:villages?|towns?|cit(?:y|ies)|hamlets?)\b"), "place"),
    (re.compile(r"\b(?:barrages?)\b"), "barrage"),
    (re.compile(r"\b(?:rivers?|nadi|canals?|streams?)\b"), "waterway"),
    (re.compile(r"\b(?:lakes?|reservoirs?|tanks?|cheruvus?)\b"), "water"),
    (
        re.compile(
            r"\b(?:wildlife\s+sanctuar(?:y|ies)|sanctuar(?:y|ies)|"
            r"national\s+parks?|reserve\s+forests?|protected\s+forests?|forests?)\b"
        ),
        "protected_or_forest",
    ),
    (
        re.compile(r"\b(?:forts?|temples?|mosques?|churches?|monuments?|dams?)\b"),
        "unsupported",
    ),
)

# Generic words stripped per wanted type (Correction B).
# Distinguishing words (primary, high, higher secondary, girls, boys, junior,
# government, zp, new, road) are strictly PRESERVED.
_TYPE_GENERIC_PHRASES: dict[WantedType, tuple[str, ...]] = {
    "railway": (
        "railway stations",
        "railway station",
        "railways station",
        "train station",
        "rail station",
        "station",
        "railway",
        "junction",
        "jn",
        "halt",
    ),
    "metro": (
        "metro station",
        "subway station",
        "monorail station",
        "light rail station",
        "station",
        "metro",
        "subway",
        "monorail",
    ),
    "aerodrome": ("international airport", "domestic airport", "airport", "aerodrome"),
    "highway": (),
    "barrage": ("barrages", "barrage"),
    "school": ("schools", "school"),
    "college_or_university": ("universities", "university", "colleges", "college"),
    "hospital": ("hospitals", "hospital"),
    "school_institution_any": (
        "schools",
        "school",
        "universities",
        "university",
        "colleges",
        "college",
        "hospitals",
        "hospital",
    ),
    "place": ("villages", "village", "towns", "town", "cities", "city", "hamlets", "hamlet"),
    "waterway": ("rivers", "river", "nadi", "canals", "canal", "streams", "stream"),
    "water": ("lakes", "lake", "reservoirs", "reservoir", "tanks", "tank", "cheruvu"),
    "water_any": (
        "rivers",
        "river",
        "nadi",
        "canals",
        "canal",
        "streams",
        "stream",
        "lakes",
        "lake",
        "reservoirs",
        "reservoir",
        "tanks",
        "tank",
        "cheruvu",
    ),
    "protected_or_forest": (
        "wildlife sanctuaries",
        "wildlife sanctuary",
        "sanctuaries",
        "sanctuary",
        "national parks",
        "national park",
        "reserve forests",
        "reserve forest",
        "protected forests",
        "protected forest",
        "forests",
        "forest",
    ),
    "unsupported": (),
}

_UNDER_CONSTRUCTION_NAME_RE = re.compile(
    r"(?:\(\s*u\s*/\s*c\s*\)|\bu\s*/\s*c\b|\(\s*under\s+construction\s*\))\s*$",
    re.IGNORECASE,
)

_BATCH1_TYPES = frozenset(
    {"railway", "metro", "aerodrome", "school", "college_or_university", "hospital", "school_institution_any", "place"}
)
_BATCH2_TYPES = frozenset({"water", "water_any", "protected_or_forest"})


def infer_wanted_type(feature_name: str, category: Optional[ClaimCategory] = None) -> WantedType:
    """Infer wanted OSM feature type from feature_name (transport first, then last type word, then category)."""
    canon = canonicalize_text(feature_name)
    if not canon:
        return "unsupported"

    # 1. Check transport phrases FIRST
    for pat, wtype in _TRANSPORT_TYPE_PATTERNS:
        if pat.search(canon):
            return wtype

    # 2. Otherwise, the LAST type word in feature_name wins
    last_end = -1
    last_type: Optional[WantedType] = None
    for pat, wtype in _OTHER_TYPE_PATTERNS:
        for m in pat.finditer(canon):
            if m.end() >= last_end:
                last_end = m.end()
                last_type = wtype
    if last_type is not None:
        return last_type

    # 3. With no type word, fall back to ClaimCategory for supported categories only
    if category == ClaimCategory.SETTLEMENT:
        return "place"
    if category == ClaimCategory.WATER_BODY:
        return "water_any"
    if category in (ClaimCategory.WILDLIFE_SANCTUARY, ClaimCategory.FOREST_PROTECTED_AREA):
        return "protected_or_forest"
    if category == ClaimCategory.SCHOOL_INSTITUTION:
        return "school_institution_any"
    return "unsupported"


def normalize_feature_name(
    name: str,
    wanted_type: WantedType,
) -> Optional[str]:
    """Deterministically normalize a name, stripping only 'nearest', 'the', and wanted_type's own words.

    Preserves distinguishing tokens (primary, high, higher secondary, girls, boys,
    junior, government, zp, new, road) and normalizes govt -> government.
    Returns None if nothing remains (generic name).
    """
    canon = canonicalize_text(name)
    if not canon:
        return None
    # Replace punctuation with spaces
    cleaned = re.sub(r"[^\w\s]", " ", canon)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    # Treat govt and government as the same word
    cleaned = re.sub(r"\bgovt\b", "government", cleaned)

    # Strip "nearest" and "the"
    cleaned = re.sub(r"\b(?:nearest|the)\b", " ", cleaned)

    # Strip only the wanted type's own generic phrases (longest first)
    for phrase in _TYPE_GENERIC_PHRASES.get(wanted_type, ()):
        cleaned = re.sub(rf"\b{re.escape(phrase)}\b", " ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else None


def _drop_far_namesake_villages(
    candidates: list[ResolvedFeatureCandidate], site: LatLng
) -> list[ResolvedFeatureCandidate]:
    """Village names repeat. If exactly one village of this name is within 15 km, ignore the far ones."""
    near = [
        c for c in candidates if c.point is not None and compute_wgs84_geodesic_km(site, c.point) <= 15.0
    ]
    return near if len(near) == 1 else candidates


def _without_town_suffix(name: str) -> str:
    """'Rajiv Gandhi International Airport - Shamshabad' -> 'Rajiv Gandhi International Airport'."""
    m = re.match(r"^(.*\bair\s?port)\s*[-\u2013,(]\s*[A-Za-z ]+\)?\s*$", name.strip(), re.IGNORECASE)
    return m.group(1) if m else name


def _is_under_construction(tags: dict[str, Any], names: list[str]) -> bool:
    if any(
        tags.get(k) == "construction"
        for k in ("railway", "amenity", "building", "highway", "lifecycle", "aeroway")
    ):
        return True
    if tags.get("construction"):
        return True
    for nm in names:
        if _UNDER_CONSTRUCTION_NAME_RE.search(nm.strip()):
            return True
    return False


def _extract_osm_names(tags: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for key in ("name", "name:en", "official_name"):
        val = tags.get(key)
        if isinstance(val, str) and val.strip():
            names.append(val.strip())
    alt = tags.get("alt_name")
    if isinstance(alt, str) and alt.strip():
        for part in alt.split(";"):
            if part.strip():
                names.append(part.strip())
    return names


_HIGHWAY_REF_RE = re.compile(
    r"\b(?P<prefix>national\s+highways?|state\s+highways?|nh|sh)[\s-]*(?P<num>\d+[a-z]?)\b",
    re.IGNORECASE,
)


def normalize_highway_ref(text: str) -> Optional[str]:
    """Normalize highway reference strings ('NH-19', 'NH 19', 'NH19', 'National Highway 19') -> 'nh19'."""
    m = _HIGHWAY_REF_RE.search(canonicalize_text(text))
    if not m:
        return None
    pref = m.group("prefix").lower()
    if pref.startswith("national"):
        code = "nh"
    elif pref.startswith("state"):
        code = "sh"
    else:
        code = pref
    return f"{code}{m.group('num').lower()}"


def _phonetic_fold_tokens(norm_name: str) -> list[str]:
    """Conservative Indian transliteration folding for safe spelling fallback (ADR-06)."""
    folded: list[str] = []
    for tok in norm_name.split():
        t = (
            tok.replace("z", "j")
            .replace("sh", "s")
            .replace("aa", "a")
            .replace("ee", "i")
            .replace("oo", "u")
        )
        t = re.sub(r"yath$", "yat", t)  # Himayath / Himayat
        folded.append(t)
    return folded


def _joined_spelling_key(tokens: list[str]) -> str:
    """One key for Indian place-name variants: Hatnoora/Hathnoora, Lingampally/Lingampalli, split words."""
    folded = [
        re.sub(r"pal(?:l?[iy]|le)$", "pali", tok.replace("th", "t").replace("dh", "d")) for tok in tokens
    ]
    return "".join(folded)


def _safe_spelling_equal(claim_raw_name: str, osm_name: str, wanted_type: WantedType) -> bool:
    """Return True iff the names match after stripping post-comma text and folding known spellings."""
    c_base = claim_raw_name.split(",", 1)[0].strip()
    o_base = osm_name.split(",", 1)[0].strip()
    c_norm = normalize_feature_name(c_base, wanted_type)
    o_norm = normalize_feature_name(o_base, wanted_type)
    if not c_norm or not o_norm:
        return False
    c_toks = _phonetic_fold_tokens(c_norm)
    o_toks = _phonetic_fold_tokens(o_norm)
    if c_toks == o_toks:
        return True
    c_key = _joined_spelling_key(c_toks)
    return len(c_key) >= 6 and c_key == _joined_spelling_key(o_toks)


def _extract_element_polylines(element: dict[str, Any]) -> list[list[LatLng]]:
    """Extract coordinate polylines from an Overpass `out geom;` way or relation element."""
    polylines: list[list[LatLng]] = []
    geom = element.get("geometry")
    if isinstance(geom, list):
        pts = [
            LatLng(lat=float(p["lat"]), lng=float(p["lon"]))
            for p in geom
            if isinstance(p, dict)
            and isinstance(p.get("lat"), (int, float))
            and isinstance(p.get("lon"), (int, float))
        ]
        if pts:
            polylines.append(pts)
    members = element.get("members")
    if isinstance(members, list):
        for mem in members:
            if not isinstance(mem, dict):
                continue
            mgeom = mem.get("geometry")
            if isinstance(mgeom, list):
                pts = [
                    LatLng(lat=float(p["lat"]), lng=float(p["lon"]))
                    for p in mgeom
                    if isinstance(p, dict)
                    and isinstance(p.get("lat"), (int, float))
                    and isinstance(p.get("lon"), (int, float))
                ]
                if pts:
                    polylines.append(pts)
    return polylines


def _element_matches_wanted_type(tags: dict[str, Any], wanted_type: WantedType) -> bool:
    railway = str(tags.get("railway", "")).lower()
    station_sub = str(tags.get("station", "")).lower()
    is_metro_sub = (
        station_sub in ("subway", "light_rail", "monorail")
        or str(tags.get("subway", "")).lower() == "yes"
        or str(tags.get("light_rail", "")).lower() == "yes"
        or str(tags.get("monorail", "")).lower() == "yes"
    )
    amenity = str(tags.get("amenity", "")).lower()
    place = str(tags.get("place", "")).lower()
    waterway = str(tags.get("waterway", "")).lower()
    natural = str(tags.get("natural", "")).lower()
    water = str(tags.get("water", "")).lower()
    boundary = str(tags.get("boundary", "")).lower()
    leisure = str(tags.get("leisure", "")).lower()
    landuse = str(tags.get("landuse", "")).lower()
    aeroway = str(tags.get("aeroway", "")).lower()
    highway = str(tags.get("highway", "")).lower()
    man_made = str(tags.get("man_made", "")).lower()

    if wanted_type == "railway":
        return railway in ("station", "halt") and not is_metro_sub
    if wanted_type == "metro":
        return railway in ("station", "halt") and is_metro_sub
    if wanted_type == "aerodrome":
        return aeroway == "aerodrome"
    if wanted_type == "highway":
        return highway in ("motorway", "trunk", "primary") and bool(tags.get("ref"))
    if wanted_type == "barrage":
        return waterway in ("dam", "weir") or man_made == "dam"
    if wanted_type == "school":
        return amenity == "school"
    if wanted_type == "college_or_university":
        return amenity in ("college", "university")
    if wanted_type == "hospital":
        return amenity == "hospital"
    if wanted_type == "school_institution_any":
        return amenity in ("school", "college", "university", "hospital")
    if wanted_type == "place":
        # Villages swallowed by the city (Narsingi, Kokapet) are mapped as suburbs
        return place in ("village", "town", "city", "hamlet", "suburb")
    if wanted_type == "waterway":
        return waterway in ("river", "canal", "stream")
    if wanted_type == "water":
        return natural == "water" or water in ("lake", "reservoir")
    if wanted_type == "water_any":
        return waterway in ("river", "canal", "stream") or natural == "water" or water in ("lake", "reservoir")
    if wanted_type == "protected_or_forest":
        return (
            boundary in ("protected_area", "national_park")
            or leisure == "nature_reserve"
            or landuse == "forest"
            or natural == "wood"
        )
    return False


def _extract_element_point(element: dict[str, Any]) -> Optional[LatLng]:
    lat = element.get("lat")
    lon = element.get("lon")
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        return LatLng(lat=float(lat), lng=float(lon))
    center = element.get("center")
    if isinstance(center, dict):
        clat = center.get("lat")
        clon = center.get("lon")
        if isinstance(clat, (int, float)) and isinstance(clon, (int, float)):
            return LatLng(lat=float(clat), lng=float(clon))
    return None


def classify_osm_element(
    element: dict[str, Any],
    *,
    from_nominatim: bool = False,
) -> tuple[Literal["point", "line", "polygon"], GeometryFidelity, Optional[LatLng], str]:
    """Map OSM element type & tags to (geometry_type, GeometryFidelity, point_or_None, limitations)."""
    el_type = str(element.get("type", "")).lower()
    tags = element.get("tags") or {}
    if not isinstance(tags, dict):
        tags = {}

    railway = str(tags.get("railway", "")).lower()
    amenity = str(tags.get("amenity", "")).lower()
    place = str(tags.get("place", "")).lower()
    waterway = str(tags.get("waterway", "")).lower()
    highway = str(tags.get("highway", "")).lower()
    boundary = str(tags.get("boundary", "")).lower()
    leisure = str(tags.get("leisure", "")).lower()
    landuse = str(tags.get("landuse", "")).lower()
    natural = str(tags.get("natural", "")).lower()
    water = str(tags.get("water", "")).lower()
    aeroway = str(tags.get("aeroway", "")).lower()

    building_val = str(tags.get("building", "")).strip().lower()
    has_building = bool(building_val) and building_val != "no"

    pt = _extract_element_point(element)

    is_point_facility_tag = railway in ("station", "halt") or amenity in (
        "school",
        "college",
        "university",
        "hospital",
    )

    # 1. Exact point facilities: nodes, or closed building ways (never relations, never Nominatim ways)
    if el_type == "node" and is_point_facility_tag:
        return (
            "point",
            GeometryFidelity.EXACT_POINT_FACILITY,
            pt,
            "OpenStreetMap community-mapped point node; positional accuracy unverified.",
        )

    if el_type == "way" and is_point_facility_tag and has_building and not from_nominatim:
        return (
            "polygon",
            GeometryFidelity.EXACT_POINT_FACILITY,
            pt,
            "building centre used; OpenStreetMap community-mapped building footprint.",
        )

    if el_type in ("way", "relation") and is_point_facility_tag:
        return (
            "polygon",
            GeometryFidelity.APPROXIMATE_POLYGON,
            pt,
            "Campus/area polygon or relation without exact building point; not an exact point facility.",
        )

    # 2. Settlements (place=* nodes)
    if el_type == "node" and place in ("village", "town", "city", "hamlet", "suburb"):
        return (
            "point",
            GeometryFidelity.CENTROID_ONLY,
            pt,
            "Settlement place node represents approximate centre only.",
        )

    # 3. Linear features (rivers, canals, streams, roads, railway lines) -> point=None (Correction D)
    if waterway in ("river", "canal", "stream") or bool(highway) or railway == "rail":
        return (
            "line",
            GeometryFidelity.LINE_FEATURE,
            None,
            "Linear feature; bounding-box centre omitted and point-to-line distance deferred in MVP.",
        )

    # 4. Area features (sanctuaries, national parks, forests, lakes, reservoirs, aerodromes)
    if (
        boundary in ("protected_area", "national_park")
        or leisure == "nature_reserve"
        or landuse == "forest"
        or natural in ("wood", "water")
        or water in ("lake", "reservoir")
        or aeroway == "aerodrome"
    ):
        geom: Literal["point", "polygon"] = "point" if el_type == "node" else "polygon"
        fidelity = GeometryFidelity.CENTROID_ONLY if el_type == "node" else GeometryFidelity.APPROXIMATE_POLYGON
        return (
            geom,
            fidelity,
            pt,
            "Area/polygon feature; point-to-polygon distance deferred in MVP.",
        )

    # 5. Unknown -> never EXACT_POINT_FACILITY
    if el_type == "node":
        return (
            "point",
            GeometryFidelity.CENTROID_ONLY,
            pt,
            "Unclassified OSM node; never treated as EXACT_POINT_FACILITY.",
        )
    return (
        "polygon",
        GeometryFidelity.APPROXIMATE_POLYGON,
        pt,
        "Unclassified OSM geometry; never treated as EXACT_POINT_FACILITY.",
    )


def _compute_search_radius_m(eligible_claims: list[VerifiedClaimCandidate]) -> int:
    max_claimed_km = 0.0
    for vc in eligible_claims:
        c = vc.candidate
        for val in (c.claimed_distance_km, c.claimed_distance_max_km):
            if val is not None and val > max_claimed_km:
                max_claimed_km = val
    if max_claimed_km > 20.0:
        return min(_MAX_RADIUS_M, max(_BASE_RADIUS_M, int(math.ceil((max_claimed_km + 10.0) * 1000))))
    return _BASE_RADIUS_M


def _build_overpass_query(batch_num: int, lat: float, lng: float, radius_m: int) -> str:
    """Build static Overpass QL query (zero PDF text ever interpolated)."""
    around = f"(around:{radius_m},{lat:.6f},{lng:.6f})"
    if batch_num == 1:
        selectors = [
            f'  nwr["railway"~"^(station|halt)$"]["name"]{around};',
            f'  nwr["aeroway"="aerodrome"]["name"]{around};',
            f'  nwr["amenity"~"^(school|college|university|hospital)$"]["name"]{around};',
            f'  node["place"~"^(village|town|city|hamlet|suburb)$"]["name"]{around};',
        ]
        out_clause = "out center;"
    elif batch_num == 2:
        selectors = [
            f'  nwr["waterway"~"^(river|canal|stream)$"]["name"]{around};',
            f'  nwr["natural"="water"]["name"]{around};',
            f'  nwr["water"~"^(lake|reservoir)$"]["name"]{around};',
            f'  nwr["boundary"~"^(protected_area|national_park)$"]["name"]{around};',
            f'  nwr["leisure"="nature_reserve"]["name"]{around};',
            f'  nwr["landuse"="forest"]["name"]{around};',
            f'  nwr["natural"="wood"]["name"]{around};',
        ]
        out_clause = "out center;"
    elif batch_num == 3:
        around_15 = f"(around:15000,{lat:.6f},{lng:.6f})"
        selectors = [
            f'  way["highway"~"^(motorway|trunk|primary)$"]["ref"]{around_15};',
        ]
        out_clause = "out geom;"
    elif batch_num == 4:
        around_15 = f"(around:15000,{lat:.6f},{lng:.6f})"
        selectors = [
            f'  way["waterway"~"^(river|canal)$"]["name"]{around_15};',
        ]
        out_clause = "out geom;"
    else:
        around_25 = f"(around:25000,{lat:.6f},{lng:.6f})"
        selectors = [
            f'  way["aeroway"="aerodrome"]["name"]{around_25};',
            f'  relation["aeroway"="aerodrome"]["name"]{around_25};',
            f'  way["waterway"~"^(dam|weir)$"]["name"]{around_25};',
            f'  way["man_made"="dam"]["name"]{around_25};',
        ]
        out_clause = "out geom;"
    body = "\n".join(selectors)
    return f"[out:json][timeout:{_OVERPASS_SERVER_TIMEOUT_S}];\n(\n{body}\n);\n{out_clause}"


def _build_osm_url(el_type: Any, el_id: Any) -> Optional[str]:
    if el_type in ("node", "way", "relation") and isinstance(el_id, int):
        return f"https://www.openstreetmap.org/{el_type}/{el_id}"
    return None


def _build_none_within_protected_query(
    lat: float,
    lng: float,
    around_m: int,
    *,
    include_nearby_water: bool = False,
) -> str:
    """Static Overpass query for NONE_WITHIN protected-area outlines (optionally combined with 3 km water)."""
    around = f"(around:{around_m},{lat:.6f},{lng:.6f})"
    selectors = [
        f'  nwr["boundary"~"^(protected_area|national_park)$"]["name"]{around};',
        f'  nwr["leisure"="nature_reserve"]["name"]{around};',
    ]
    if include_nearby_water:
        around_w = f"(around:3000,{lat:.6f},{lng:.6f})"
        selectors.append(f'  way["natural"="water"]["name"]{around_w};')
        selectors.append(f'  relation["natural"="water"]["name"]{around_w};')
    body = "\n".join(selectors)
    return f"[out:json][timeout:{_OVERPASS_SERVER_TIMEOUT_S}];\n(\n{body}\n);\nout geom;"


def _is_strict_protected_area_tags(tags: dict[str, Any]) -> bool:
    """True only for protected_area, national_park, or nature_reserve (excluding water/forest/wood)."""
    if tags.get("natural") == "water" or tags.get("water"):
        return False
    return (
        tags.get("boundary") in ("protected_area", "national_park")
        or tags.get("leisure") == "nature_reserve"
    )


def _protected_area_type_label(tags: dict[str, Any]) -> str:
    if tags.get("boundary") == "national_park":
        return "national park"
    if tags.get("leisure") == "nature_reserve":
        return "nature reserve"
    return "protected area"


_LOCALITY_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z\s-]{0,59}$")
_SETTLEMENT_OSM_TYPES = frozenset({"village", "suburb", "town", "neighbourhood"})


def resolve_site_locality(
    verified_locality: Optional[VerifiedSiteLocality],
    *,
    http_client: Optional[httpx.Client] = None,
    timeout_seconds: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Optional[ProjectLocation]:
    """ADR-08/09: Resolve a verified site_locality via Nominatim ONLY when the report has no coordinates.

    Rules (ADR-09):
    - Never search without a state; state must appear in result's display_name.
    - Try full address first; if no accepted settlement, wait 1.1 s and try village + state only.
    - Merge matching settlements within 2 km of each other.
    - If more than one cluster remains (or zero), refuse (return None).
    """
    if verified_locality is None:
        return None
    if not verified_locality.verification.quote_verified or not verified_locality.all_names_in_quote:
        return None

    cand = verified_locality.candidate
    village = (cand.village or "").strip()
    state = (cand.state or "").strip()
    if not village or not _LOCALITY_FIELD_RE.fullmatch(village):
        return None
    if not state or not _LOCALITY_FIELD_RE.fullmatch(state):
        return None

    full_parts: list[str] = [village]
    for extra in (cand.mandal, cand.district):
        if isinstance(extra, str) and extra.strip():
            cleaned = extra.strip()
            if not _LOCALITY_FIELD_RE.fullmatch(cleaned):
                return None
            full_parts.append(cleaned)
    full_parts.append(state)

    queries = [", ".join(full_parts)]
    short_query = f"{village}, {state}"
    if short_query != queries[0]:
        queries.append(short_query)

    canon_state = canonicalize_text(state)

    def _filter_settlements(items: Any) -> list[LatLng]:
        if not isinstance(items, list):
            return []
        hits: list[LatLng] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            osm_type = str(item.get("type") or item.get("addresstype") or "").lower()
            if osm_type not in _SETTLEMENT_OSM_TYPES:
                continue
            disp = str(item.get("display_name") or "")
            if canon_state not in canonicalize_text(disp):
                continue
            raw_name = str(item.get("name") or "").strip() or disp.split(",")[0].strip()
            if not raw_name:
                continue
            exact_ok = canonicalize_text(raw_name) == canonicalize_text(village)
            spell_ok = _safe_spelling_equal(village, raw_name, "place")
            if not (exact_ok or spell_ok):
                continue
            try:
                hits.append(LatLng(lat=float(item["lat"]), lng=float(item["lon"])))
            except (KeyError, TypeError, ValueError):
                continue
        return hits

    def _cluster_within_2km(points: list[LatLng]) -> list[LatLng]:
        clusters: list[list[LatLng]] = []
        for pt in points:
            placed = False
            for cl in clusters:
                if any(compute_wgs84_geodesic_km(pt, existing) <= 2.0 for existing in cl):
                    cl.append(pt)
                    placed = True
                    break
            if not placed:
                clusters.append([pt])
        return [
            LatLng(
                lat=sum(p.lat for p in cl) / len(cl),
                lng=sum(p.lng for p in cl) / len(cl),
            )
            for cl in clusters
        ]

    owns_client = http_client is None
    client = http_client if http_client is not None else httpx.Client()
    chosen_point: Optional[LatLng] = None
    try:
        for q_idx, query_str in enumerate(queries):
            if q_idx > 0:
                sleep_fn(1.1)
            try:
                resp = client.get(
                    NOMINATIM_SEARCH_URL,
                    params={
                        "q": query_str,
                        "countrycodes": "in",
                        "format": "jsonv2",
                        "limit": "5",
                    },
                    headers={"User-Agent": USER_AGENT},
                    timeout=timeout_seconds,
                )
                if resp.status_code != 200:
                    continue
                raw_hits = _filter_settlements(resp.json())
            except Exception:
                continue

            if not raw_hits:
                continue
            merged = _cluster_within_2km(raw_hits)
            if len(merged) == 1:
                chosen_point = merged[0]
                break
            # Multiple distinct (> 2 km apart) settlements matched -> refuse
            return None
    finally:
        if owns_client:
            client.close()

    if chosen_point is None:
        return None

    ver = verified_locality.verification
    return ProjectLocation(
        status="approximate_locality",
        datum_status=DatumStatus.WGS84_EXPLICIT,
        datum_stated_text=None,
        precision_radius_km=3.0,
        point=chosen_point,
        locality_name=village,
        gemini_reported_page=cand.page,
        matched_pdf_page=ver.matched_pdf_page,
        page_mismatch=ver.page_mismatch,
        page_mismatch_warning=ver.page_mismatch_warning,
        source_quote=cand.exact_quote,
        quote_verified=True,
        raw_coordinate_strings=[],
        notes=f"Measured from the middle of {village}. The report gives no coordinates.",
    )


_WATER_EXCLUDED_NAME_RE = re.compile(
    r"\b(?:tank|fountain|pool|artificial|rain\s*water|local)\b", re.IGNORECASE
)


def _classify_water_kind(tags: dict[str, Any], name: str) -> Literal["lake", "reservoir", "pond", "river"]:
    water_tag = str(tags.get("water") or "").lower()
    waterway_tag = str(tags.get("waterway") or "").lower()
    low_name = name.lower()
    if water_tag == "river" or waterway_tag == "river" or re.search(r"\briver\b|\bnadi\b", low_name):
        return "river"
    if water_tag == "reservoir" or re.search(r"\breservoir\b", low_name):
        return "reservoir"
    if water_tag == "pond" or re.search(r"\bpond\b", low_name):
        return "pond"
    return "lake"
_WATER_ROAD_FOLLOW_RE = re.compile(
    r"^\s*(?:road|rd\.?|street|st\.?|colony|nagar|layout|cross|lane|avenue|marg|"
    r"highway|expressway|station|junction|circle|enclave|extension|phase|park)\b",
    re.IGNORECASE,
)
_WATER_WORD_RE = re.compile(
    r"\b(?:lake|sagar|cheruvu|kunta|talab|talao|sarovar|beel|jheel|pond|reservoir|water|tank)\b",
    re.IGNORECASE,
)
# The map says "Kokapet Lake" where a report may say "Kokapet Tank" or "Kokapet Cheruvu" (ADR-11)
_LAKE_SYNONYMS = ("lake", "tank", "cheruvu", "kunta", "talab", "pond", "reservoir")


def _water_name_mentioned_on_page(water_name: str, page_text: str) -> bool:
    """Return True if the lake is named on the page, also under another common word for a lake."""
    words = water_name.split(",", 1)[0].split()
    if len(words) >= 2 and words[-1].lower() in _LAKE_SYNONYMS:
        stem = " ".join(words[:-1])
        return any(_exact_water_name_on_page(f"{stem} {w}", page_text) for w in _LAKE_SYNONYMS)
    return _exact_water_name_on_page(water_name, page_text)


def _exact_water_name_on_page(water_name: str, page_text: str) -> bool:
    """Return True if water_name appears in page_text WITH its water word and NOT as a road/colony name."""
    if not page_text:
        return False
    base_name = water_name.split(",", 1)[0].strip()
    if not base_name or not _WATER_WORD_RE.search(base_name):
        return False

    canon_page = canonicalize_text(page_text)
    tokens = [t for t in re.findall(r"[a-z0-9]+", canonicalize_text(base_name))]
    if not tokens:
        return False
    direct_pat = re.compile(r"\b" + r"\s+".join(re.escape(t) for t in tokens) + r"\b")
    for m in direct_pat.finditer(canon_page):
        after = canon_page[m.end() : m.end() + 24]
        if not _WATER_ROAD_FOLLOW_RE.match(after):
            return True

    page_words = list(re.finditer(r"[a-z0-9]+", canon_page))
    w_len = len(tokens)
    if len(page_words) < w_len:
        return False
    target_folded = _phonetic_fold_tokens(" ".join(tokens))
    for idx in range(len(page_words) - w_len + 1):
        window_slice = canon_page[page_words[idx].start() : page_words[idx + w_len - 1].end()]
        if not _WATER_WORD_RE.search(window_slice):
            continue
        if _phonetic_fold_tokens(window_slice) == target_folded:
            after = canon_page[
                page_words[idx + w_len - 1].end() : page_words[idx + w_len - 1].end() + 24
            ]
            if not _WATER_ROAD_FOLLOW_RE.match(after):
                return True
    return False


def resolve_nearby_water(
    project_location: ProjectLocation,
    pages: dict[int, str],
    *,
    has_image_pages: bool = False,
    http_client: Optional[httpx.Client] = None,
    timeout_seconds: float = 15.0,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    prefetched_elements: Optional[list[dict[str, Any]]] = None,
    out_shapes: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[NearbyWaterItem], Optional[str]]:
    """ADR-08/09: Query named natural=water outlines within 3 km (>= 2 ha), check against ALL pages."""
    if (
        project_location.status not in ("exact_point", "approximate_locality")
        or project_location.point is None
        or project_location.datum_status == DatumStatus.NON_WGS84_STATED
    ):
        return [], None

    if prefetched_elements is not None:
        els: Optional[list[dict[str, Any]]] = prefetched_elements
        err: Optional[str] = None
    else:
        lat = project_location.point.lat
        lng = project_location.point.lng
        around = f"(around:3000,{lat:.6f},{lng:.6f})"
        query = (
            f"[out:json][timeout:{_OVERPASS_SERVER_TIMEOUT_S}];\n(\n"
            f'  way["natural"="water"]["name"]{around};\n'
            f'  relation["natural"="water"]["name"]{around};\n'
            ");\nout geom;"
        )

        owns_client = http_client is None
        client = http_client if http_client is not None else httpx.Client()
        try:
            els, err, _ = _execute_overpass_batch(
                client,
                query,
                [PRIMARY_OVERPASS_URL, MIRROR_OVERPASS_URL],
                deadline=clock_fn() + timeout_seconds,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
                max_req_timeout=timeout_seconds,
            )
        finally:
            if owns_client:
                client.close()

    if els is None:
        return [], (
            err or "OpenStreetMap lookup for nearby water bodies failed, so nearby lakes could not be checked."
        )

    best_by_name: dict[str, tuple[str, Literal["lake", "reservoir", "pond", "river"], float, Optional[str], Optional[LatLng], list[list[LatLng]]]] = {}
    for el in els:
        tags = el.get("tags")
        if not isinstance(tags, dict):
            continue
        if tags.get("natural") != "water":
            continue
        names = _extract_osm_names(tags)
        if not names:
            continue
        primary_name = names[0]
        if _WATER_EXCLUDED_NAME_RE.search(primary_name):
            continue

        polylines = _extract_element_polylines(el)
        near_pt: Optional[LatLng] = None
        if polylines:
            total_ha = sum(compute_polygon_area_hectares(ring) for ring in polylines if len(ring) >= 3)
            if total_ha < 2.0:
                continue
            dist_km, _, near_pt = compute_point_to_polylines_km(project_location.point, polylines)
        else:
            pt = _extract_element_point(el)
            if pt is None:
                continue
            near_pt = pt
            dist_km = compute_wgs84_geodesic_km(project_location.point, pt)

        if dist_km is None or dist_km > 3.0:
            continue

        w_kind = _classify_water_kind(tags, primary_name)
        url = _build_osm_url(el.get("type"), el.get("id"))
        key = canonicalize_text(primary_name)
        if key not in best_by_name or dist_km < best_by_name[key][2]:
            best_by_name[key] = (primary_name, w_kind, dist_km, url, near_pt, polylines)

    sorted_items = sorted(best_by_name.values(), key=lambda x: (x[2], x[0]))[:6]
    out: list[NearbyWaterItem] = []
    for name, w_kind, dist_km, url, near_pt, polylines in sorted_items:
        found_pages = [
            p for p in sorted(pages.keys()) if _water_name_mentioned_on_page(name, pages.get(p) or "")
        ]
        mentioned = len(found_pages) > 0
        if not mentioned:
            img_note = " Maps inside images were not read." if has_image_pages else ""
            note = (
                f"Our search did not find this {w_kind} in the report's text.{img_note} "
                "This is the mapped water edge, not the official Full Tank Level (FTL)."
            )
        else:
            p_str = ", ".join(str(p) for p in found_pages[:5])
            note = (
                f"Found in report text on page {p_str}. "
                "This is the mapped water edge, not the official Full Tank Level (FTL)."
            )
        out.append(
            NearbyWaterItem(
                name=name,
                water_kind=w_kind,
                nearest_edge_km=round(dist_km, 2),
                mentioned=mentioned,
                pages=found_pages,
                source_url=url,
                note=note,
                question=f"How far is {name} from the site boundary, and can you show the official FTL map?",
            )
        )
        if out_shapes is not None:
            out_shapes.append(
                {
                    "name": name,
                    "kind": "water",
                    "distance_km": round(dist_km, 2),
                    "nearest_point": near_pt,
                    "lines": polylines,
                }
            )

    return out, None


def _overpass_response_has_error_remark(payload: dict[str, Any]) -> bool:
    remark = payload.get("remark")
    if not isinstance(remark, str) or not remark.strip():
        return False
    low = remark.lower()
    return any(tok in low for tok in ("error", "timed out", "timeout", "memory", "runtime"))


def _get_overpass_cache(client: httpx.Client) -> dict[str, tuple[float, list[dict[str, Any]]]]:
    transport = getattr(client, "_transport", None)
    if isinstance(transport, httpx.MockTransport):
        cache = _MOCK_OVERPASS_CACHES.get(transport)
        if cache is None:
            cache = {}
            _MOCK_OVERPASS_CACHES[transport] = cache
        return cache
    return _OVERPASS_CACHE


_CONNECT_TIMEOUT_S = 2.0
_UNREACHABLE_COOLDOWN_S = 120.0
_UNREACHABLE_ENDPOINTS: weakref.WeakKeyDictionary[httpx.Client, dict[str, float]] = (
    weakref.WeakKeyDictionary()
)
_UNREACHABLE_SHARED: dict[str, float] = {}


def _unreachable_endpoints(client: httpx.Client) -> dict[str, float]:
    """Shared for real clients; private to each client that uses a mock transport."""
    if isinstance(getattr(client, "_transport", None), httpx.MockTransport):
        return _UNREACHABLE_ENDPOINTS.setdefault(client, {})
    return _UNREACHABLE_SHARED


def _execute_overpass_batch(
    client: httpx.Client,
    query: str,
    endpoints: list[str],
    *,
    deadline: float,
    clock_fn: Callable[[], float],
    max_req_timeout: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Optional[list[dict[str, Any]]], Optional[str], bool]:
    """Execute one Overpass batch across endpoints within deadline, caching successful responses for 1 hour.

    On HTTP 429 or 504, waits 3 s and retries the same endpoint once before trying the mirror.
    """
    now = clock_fn()
    cache = _get_overpass_cache(client)
    cached = cache.get(query)
    if cached is not None:
        ts, els_cached = cached
        if (now - ts) < _OVERPASS_CACHE_TTL_S:
            return els_cached, None, False
        cache.pop(query, None)

    primary_failed = False
    last_err = "Overpass request failed."
    down = _unreachable_endpoints(client)

    for idx, url in enumerate(endpoints):
        # ADR-11: do not wait again for a map server that just refused to connect
        if clock_fn() < down.get(url, 0.0) and any(
            clock_fn() >= down.get(other, 0.0) for other in endpoints if other != url
        ):
            primary_failed = primary_failed or idx == 0
            continue
        for attempt in range(2):
            remaining = deadline - clock_fn()
            if remaining <= 0:
                return None, "OSM Overpass time budget (45 s) exhausted before completing query.", primary_failed
            req_timeout = min(max_req_timeout, remaining)

            try:
                resp = client.post(
                    url,
                    data={"data": query},
                    headers={"User-Agent": USER_AGENT},
                    timeout=httpx.Timeout(req_timeout, connect=min(req_timeout, _CONNECT_TIMEOUT_S)),
                )
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                if isinstance(exc, (httpx.ConnectTimeout, httpx.ConnectError)):
                    down[url] = clock_fn() + _UNREACHABLE_COOLDOWN_S
                last_err = f"Overpass transport error ({type(exc).__name__})."
                if idx == 0:
                    primary_failed = True
                break

            if resp.status_code in (429, 504) and attempt == 0:
                last_err = f"Overpass returned HTTP {resp.status_code}."
                if deadline - clock_fn() > 3.0:
                    sleep_fn(3.0)
                    continue
                if idx == 0:
                    primary_failed = True
                break

            if resp.status_code != 200:
                last_err = f"Overpass returned HTTP {resp.status_code}."
                if idx == 0:
                    primary_failed = True
                break

            try:
                data = resp.json()
            except ValueError:
                last_err = "Overpass returned invalid JSON."
                if idx == 0:
                    primary_failed = True
                break

            if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
                last_err = "Overpass JSON response missing 'elements' list."
                if idx == 0:
                    primary_failed = True
                break

            if _overpass_response_has_error_remark(data):
                last_err = f"Overpass returned runtime-error remark: {str(data.get('remark'))[:120]}"
                if idx == 0:
                    primary_failed = True
                break

            elements_out = data["elements"]
            if len(cache) >= _OVERPASS_CACHE_MAX_ITEMS:
                oldest_key = next(iter(cache))
                cache.pop(oldest_key, None)
            cache[query] = (clock_fn(), elements_out)
            return elements_out, None, primary_failed

    return None, last_err, primary_failed


def _element_to_candidate(
    element: dict[str, Any],
    *,
    source_name: str,
    retrieved_at_utc: str,
    from_nominatim: bool = False,
) -> ResolvedFeatureCandidate:
    el_type = str(element.get("type", "node")).lower()
    el_id = element.get("id")
    tags = element.get("tags") or {}
    matched_name = str(tags.get("name") or tags.get("name:en") or tags.get("official_name") or "Unnamed")
    geom_type, fidelity, pt, limitations = classify_osm_element(
        element, from_nominatim=from_nominatim
    )
    amenity = str(tags.get("amenity", "")).lower() if isinstance(tags, dict) else ""
    feature_kind: Optional[Literal["point", "road", "area", "river", "grounds_centre"]] = None
    if (
        not from_nominatim
        and amenity in ("school", "college", "university", "hospital")
        and fidelity == GeometryFidelity.APPROXIMATE_POLYGON
        and pt is not None
    ):
        feature_kind = "grounds_centre"
        limitations = "Measured to the middle of the grounds (+0.2 km margin); OpenStreetMap campus polygon."
    source_url = (
        f"https://www.openstreetmap.org/{el_type}/{el_id}"
        if el_type in ("node", "way", "relation") and el_id is not None
        else None
    )
    return ResolvedFeatureCandidate(
        source_name=source_name,
        source_tier=SourceTier.OPEN_COMMUNITY,
        geometry_fidelity=fidelity,
        source_completeness="incomplete_or_crowdsourced",
        feature_matched_name=matched_name,
        geometry_type=geom_type,
        point=pt,
        feature_kind=feature_kind,
        source_url=source_url,
        retrieved_at_utc=retrieved_at_utc,
        limitations=limitations,
    )


def _match_elements_for_claim(
    elements: list[dict[str, Any]],
    wanted_type: WantedType,
    norm_claim_name: str,
    *,
    source_name: str,
    retrieved_at_utc: str,
    from_nominatim: bool = False,
    raw_claim_name: Optional[str] = None,
) -> list[ResolvedFeatureCandidate]:
    # Highway: exact ref match (including refs split by ';'), combined into one feature
    if wanted_type == "highway":
        target_ref = normalize_highway_ref(raw_claim_name or norm_claim_name)
        if not target_ref:
            return []
        polylines: list[list[LatLng]] = []
        first_el: Optional[dict[str, Any]] = None
        for el in elements:
            tags = el.get("tags")
            if not isinstance(tags, dict) or not _element_matches_wanted_type(tags, "highway"):
                continue
            raw_ref = str(tags.get("ref", ""))
            ref_parts = [p.strip() for p in raw_ref.split(";") if p.strip()]
            if any(normalize_highway_ref(p) == target_ref for p in ref_parts):
                el_lines = _extract_element_polylines(el)
                if el_lines:
                    polylines.extend(el_lines)
                    if first_el is None:
                        first_el = el
        if not polylines or first_el is None:
            return []
        el_type = str(first_el.get("type", "way")).lower()
        el_id = first_el.get("id")
        return [
            ResolvedFeatureCandidate(
                source_name=source_name,
                source_tier=SourceTier.OPEN_COMMUNITY,
                geometry_fidelity=GeometryFidelity.LINE_FEATURE,
                source_completeness="incomplete_or_crowdsourced",
                feature_matched_name=str(first_el.get("tags", {}).get("ref") or target_ref.upper()),
                geometry_type="line",
                point=polylines[0][0],
                geometry_coords=polylines,
                feature_kind="road",
                source_url=(
                    f"https://www.openstreetmap.org/{el_type}/{el_id}"
                    if el_id is not None
                    else None
                ),
                retrieved_at_utc=retrieved_at_utc,
                limitations="Measured to nearest point on mapped OpenStreetMap road segment.",
            )
        ]

    matched: list[ResolvedFeatureCandidate] = []
    seen_keys: set[tuple[str, Any]] = set()
    matched_elements: list[tuple[dict[str, Any], Optional[str]]] = []

    # Pass 1: Exact normalized name match
    for el in elements:
        tags = el.get("tags")
        if not isinstance(tags, dict):
            continue
        names = _extract_osm_names(tags)
        if not names or _is_under_construction(tags, names):
            continue
        if not _element_matches_wanted_type(tags, wanted_type):
            continue
        key = (str(el.get("type", "")), el.get("id"))
        if key in seen_keys:
            continue
        if any(normalize_feature_name(nm, wanted_type) == norm_claim_name for nm in names):
            seen_keys.add(key)
            matched_elements.append((el, None))

    # Pass 2: Safe spelling fallback (ONLY after exact match fails, strictly 1 unique match)
    if not matched_elements and raw_claim_name:
        spelling_hits: list[tuple[dict[str, Any], str]] = []
        distinct_osm_names: set[str] = set()
        for el in elements:
            tags = el.get("tags")
            if not isinstance(tags, dict):
                continue
            names = _extract_osm_names(tags)
            if not names or _is_under_construction(tags, names):
                continue
            if not _element_matches_wanted_type(tags, wanted_type):
                continue
            key = (str(el.get("type", "")), el.get("id"))
            if key in seen_keys:
                continue
            hit_name = next(
                (nm for nm in names if _safe_spelling_equal(raw_claim_name, nm, wanted_type)),
                None,
            )
            if hit_name is not None:
                seen_keys.add(key)
                distinct_osm_names.add(hit_name.strip().lower())
                spelling_hits.append((el, hit_name.strip()))
        if len(distinct_osm_names) == 1 and (
            len(spelling_hits) == 1 or wanted_type in ("waterway", "water_any", "water")
        ):
            matched_elements = [(el, nm) for el, nm in spelling_hits]

    if not matched_elements:
        return []

    # Combine multiple pieces of the same river into ONE feature with all polylines
    if wanted_type in ("waterway", "water_any"):
        river_lines: list[list[LatLng]] = []
        for el, _ in matched_elements:
            river_lines.extend(_extract_element_polylines(el))
        if river_lines:
            first_el, sp_name = matched_elements[0]
            cand = _element_to_candidate(
                first_el,
                source_name=source_name,
                retrieved_at_utc=retrieved_at_utc,
                from_nominatim=from_nominatim,
            )
            return [
                cand.model_copy(
                    update={
                        "geometry_type": "line",
                        "geometry_fidelity": GeometryFidelity.LINE_FEATURE,
                        "geometry_coords": river_lines,
                        "feature_kind": "river",
                        "point": river_lines[0][0],
                        "spelling_matched_name": sp_name,
                    }
                )
            ]

    for el, sp_name in matched_elements:
        cand = _element_to_candidate(
            el,
            source_name=source_name,
            retrieved_at_utc=retrieved_at_utc,
            from_nominatim=from_nominatim,
        )
        el_lines = _extract_element_polylines(el)
        area_types: tuple[str, ...] = ("aerodrome", "barrage")
        if not el_lines and el.get("area_members"):
            el_lines = _extract_element_polylines({"members": el["area_members"]})
            area_types += ("water", "water_any", "protected_or_forest")
        if el_lines and wanted_type in area_types:
            cand = cand.model_copy(
                update={
                    "geometry_type": "polygon",
                    "geometry_fidelity": GeometryFidelity.APPROXIMATE_POLYGON,
                    "geometry_coords": el_lines,
                    "feature_kind": "area",
                    "point": cand.point or el_lines[0][0],
                    "spelling_matched_name": sp_name,
                }
            )
        elif sp_name is not None:
            cand = cand.model_copy(update={"spelling_matched_name": sp_name})
        matched.append(cand)

    return matched


def _geojson_outlines(geo: Any) -> list[list[dict[str, float]]]:
    """Outer outlines of a Nominatim area. Lines are ignored: it returns only pieces of a river."""
    if not isinstance(geo, dict):
        return []
    kind, coords = geo.get("type"), geo.get("coordinates")
    if not isinstance(coords, list):
        return []
    if kind == "Polygon":
        rings = coords[:1]
    elif kind == "MultiPolygon":
        rings = [poly[0] for poly in coords if poly]
    else:
        return []
    try:
        return [[{"lat": float(p[1]), "lon": float(p[0])} for p in ring] for ring in rings]
    except (TypeError, ValueError, IndexError):
        return []


def _nominatim_item_to_element(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    osm_type = str(item.get("osm_type", "")).lower()
    if osm_type not in ("node", "way", "relation"):
        return None
    osm_id = item.get("osm_id")
    cls = str(item.get("category") or item.get("class") or "").lower()
    typ = str(item.get("type", "")).lower()
    raw_name = item.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        disp = item.get("display_name", "")
        raw_name = disp.split(",", 1)[0].strip() if isinstance(disp, str) else ""
    if not raw_name:
        return None

    tags: dict[str, str] = {"name": raw_name}
    if cls and typ:
        tags[cls] = typ
    extra = item.get("extratags")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if isinstance(k, str) and isinstance(v, str):
                tags.setdefault(k, v)

    try:
        lat = float(item["lat"])
        lon = float(item["lon"])
    except (KeyError, TypeError, ValueError):
        return None

    el: dict[str, Any] = {"type": osm_type, "id": osm_id, "tags": tags}
    if osm_type == "node":
        el["lat"] = lat
        el["lon"] = lon
    else:
        el["center"] = {"lat": lat, "lon": lon}
        outlines = _geojson_outlines(item.get("geojson"))
        if outlines:
            el["area_members"] = [{"geometry": line} for line in outlines]
    return el


def _compute_viewbox(center: LatLng, radius_m: int) -> str:
    dlat = (radius_m / 1000.0) / 111.32
    cos_lat = max(0.1, math.cos(math.radians(center.lat)))
    dlng = (radius_m / 1000.0) / (111.32 * cos_lat)
    left = max(-180.0, center.lng - dlng)
    right = min(180.0, center.lng + dlng)
    top = min(90.0, center.lat + dlat)
    bottom = max(-90.0, center.lat - dlat)
    return f"{left:.6f},{top:.6f},{right:.6f},{bottom:.6f}"


_RENUMBERED_ROAD_GAP_KM = 5.0


def _is_probably_renumbered_road(
    road: ResolvedFeatureCandidate, site: LatLng, claimed_km: Optional[float]
) -> bool:
    """ADR-14: highway numbers get reassigned, so a same-number road far beyond the claim is not a match."""
    if claimed_km is None or not road.geometry_coords:
        return False
    nearest_km, _, _ = compute_point_to_polylines_km(site, road.geometry_coords)
    return nearest_km is not None and nearest_km > claimed_km + _RENUMBERED_ROAD_GAP_KM


def _not_found_result(radius_km: float) -> ClaimResolutionResult:
    return ClaimResolutionResult(
        status="not_found",
        candidates=[],
        searched_radius_km=radius_km,
        message=(
            f"No matching OpenStreetMap feature found within {radius_km:.1f} km; "
            "absence from OpenStreetMap does not prove real-world absence."
        ),
    )


_OSM_AREA_URL_RE = re.compile(r"^https://www\.openstreetmap\.org/(way|relation)/(\d+)$")
_MAX_OUTLINE_IDS = 40
_MAX_NOMINATIM_BACKUPS = 16
_NOMINATIM_TIMEOUT_S = 6.0
_NOMINATIM_BACKUP_BUDGET_S = 25.0


def _drop_small_fragments(cands: list[ResolvedFeatureCandidate]) -> list[ResolvedFeatureCandidate]:
    """Same-name outlines: drop a scrap whose extent is under a fifth of the largest one."""
    if len(cands) < 2 or not all(c.geometry_coords for c in cands):
        return cands

    def _extent(c: ResolvedFeatureCandidate) -> float:
        pts = [p for line in c.geometry_coords or [] for p in line]
        return math.hypot(
            max(p.lat for p in pts) - min(p.lat for p in pts),
            max(p.lng for p in pts) - min(p.lng for p in pts),
        )

    largest = max(_extent(c) for c in cands)
    return [c for c in cands if _extent(c) >= largest / 5.0]


def _attach_area_outlines(
    results: list[Optional[ClaimResolutionResult]],
    area_indices: list[int],
    client: httpx.Client,
    endpoints: list[str],
    *,
    deadline: float,
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    max_req_timeout: float,
) -> None:
    """ADR-11: fetch outlines (by OSM id) of lakes and parks already matched, to measure their edge."""
    wanted: dict[tuple[str, str], None] = {}
    for i in area_indices:
        res = results[i]
        if res is None or res.status != "found":
            continue
        for cand in res.candidates:
            m = _OSM_AREA_URL_RE.match(cand.source_url or "")
            if (
                m
                and not cand.geometry_coords
                and cand.geometry_fidelity == GeometryFidelity.APPROXIMATE_POLYGON
            ):
                wanted[(m.group(1), m.group(2))] = None
    if not wanted or len(wanted) > _MAX_OUTLINE_IDS or deadline - clock_fn() <= 0:
        return

    body = "\n".join(f"  {kind}({osm_id});" for kind, osm_id in wanted)
    query = f"[out:json][timeout:{_OVERPASS_SERVER_TIMEOUT_S}];\n(\n{body}\n);\nout geom;"
    els, _, _ = _execute_overpass_batch(
        client,
        query,
        endpoints,
        deadline=deadline,
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
        max_req_timeout=max_req_timeout,
    )
    outlines = {
        (str(el.get("type", "")), str(el.get("id"))): lines
        for el in els or []
        if (lines := _extract_element_polylines(el))
    }
    if not outlines:
        return
    for i in area_indices:
        res = results[i]
        if res is None or res.status != "found":
            continue
        updated: list[ResolvedFeatureCandidate] = []
        for cand in res.candidates:
            m = _OSM_AREA_URL_RE.match(cand.source_url or "")
            lines = outlines.get((m.group(1), m.group(2))) if m else None
            if lines and not cand.geometry_coords:
                cand = cand.model_copy(
                    update={
                        "geometry_type": "polygon",
                        "geometry_coords": lines,
                        "feature_kind": "area",
                        "point": cand.point or lines[0][0],
                        "limitations": "Measured to the nearest edge of the OpenStreetMap outline.",
                    }
                )
            updated.append(cand)
        results[i] = res.model_copy(update={"candidates": _drop_small_fragments(updated)})


def resolve_claims_features(
    verified_claims: list[VerifiedClaimCandidate],
    project_location: ProjectLocation,
    *,
    http_client: Optional[httpx.Client] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    timeout_seconds: float = _DEFAULT_CLIENT_TIMEOUT_S,
    total_budget_seconds: float = _DEFAULT_TOTAL_BUDGET_S,
    max_nominatim_fallbacks: int = _DEFAULT_MAX_NOMINATIM_FALLBACKS,
    water_elements_out: Optional[list[dict[str, Any]]] = None,
) -> list[ClaimResolutionResult]:
    """Resolve independent OSM feature candidates for each claim (1-to-1 order)."""
    if not verified_claims:
        return []

    # Precondition gate: allow exact_point or approximate_locality with WGS84_EXPLICIT or NOT_STATED;
    # NON_WGS84_STATED, uncertain, and polygon/range locations make zero HTTP requests.
    project_ready = (
        project_location.status in ("exact_point", "approximate_locality")
        and project_location.datum_status
        in (DatumStatus.WGS84_EXPLICIT, DatumStatus.NOT_STATED)
        and project_location.point is not None
    )
    if not project_ready:
        reason = (
            "Skipped OSM lookup: project location must be a verified exact point "
            "with an explicit WGS84 or unstated datum (non-WGS84, uncertain, and "
            "polygon/range locations are skipped)."
        )
        return [
            ClaimResolutionResult(status="skipped", message=reason)
            for _ in verified_claims
        ]

    assert project_location.point is not None
    results: list[Optional[ClaimResolutionResult]] = [None] * len(verified_claims)
    eligible_indices: list[int] = []
    wanted_by_idx: dict[int, tuple[WantedType, str]] = {}

    for i, vc in enumerate(verified_claims):
        if not vc.verification.quote_verified:
            results[i] = ClaimResolutionResult(
                status="skipped",
                message="Skipped OSM lookup: claim quote failed Quote Gate verification.",
            )
            continue

        wtype = infer_wanted_type(vc.candidate.feature_name, vc.candidate.category)
        is_none_within_protected = (
            vc.candidate.operator == DistanceOperator.NONE_WITHIN
            and (
                wtype == "protected_or_forest"
                or vc.candidate.category
                in (ClaimCategory.WILDLIFE_SANCTUARY, ClaimCategory.FOREST_PROTECTED_AREA)
                or bool(
                    re.search(
                        r"\b(?:eco[\s-]?sensitive|esz|protected\s+area|sanctuar|national\s+park|forest)\b",
                        vc.candidate.feature_name,
                        re.IGNORECASE,
                    )
                )
            )
        )
        if is_none_within_protected:
            eligible_indices.append(i)
            wanted_by_idx[i] = ("protected_or_forest", "__none_within__")
            continue

        if wtype == "unsupported":
            results[i] = ClaimResolutionResult(
                status="skipped",
                message=(
                    f"Skipped OSM lookup: feature type for '{vc.candidate.feature_name}' "
                    "is not supported in the frozen MVP."
                ),
            )
            continue

        if wtype == "highway":
            hw_ref = normalize_highway_ref(vc.candidate.feature_name)
            if hw_ref is None:
                results[i] = ClaimResolutionResult(
                    status="skipped",
                    message=(
                        f"Skipped OSM lookup: highway '{vc.candidate.feature_name}' lacks an exact reference number."
                    ),
                )
                continue
            eligible_indices.append(i)
            wanted_by_idx[i] = ("highway", hw_ref)
            continue

        plain_name = vc.candidate.feature_name
        if wtype == "aerodrome":
            plain_name = _without_town_suffix(plain_name)
        norm_name = normalize_feature_name(plain_name, wtype)
        if norm_name is None:
            results[i] = ClaimResolutionResult(
                status="skipped",
                message=(
                    f"Skipped OSM lookup: feature name '{vc.candidate.feature_name}' "
                    "is generic and lacks a distinguishing proper name."
                ),
            )
            continue

        eligible_indices.append(i)
        wanted_by_idx[i] = (wtype, norm_name)

    if not eligible_indices:
        return [r for r in results if r is not None]

    radius_m = _compute_search_radius_m([verified_claims[i] for i in eligible_indices])
    radius_km = round(radius_m / 1000.0, 3)
    retrieved_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    deadline = clock_fn() + total_budget_seconds

    needed_batches: list[int] = []
    if any(wanted_by_idx[i][0] in _BATCH1_TYPES for i in eligible_indices):
        needed_batches.append(1)
    if any(
        wanted_by_idx[i][0] in _BATCH2_TYPES and wanted_by_idx[i][1] != "__none_within__"
        for i in eligible_indices
    ):
        needed_batches.append(2)
    if any(wanted_by_idx[i][0] == "highway" for i in eligible_indices):
        needed_batches.append(3)
    if any(wanted_by_idx[i][0] in ("waterway", "water_any") for i in eligible_indices):
        needed_batches.append(4)
    if any(wanted_by_idx[i][0] in ("aerodrome", "barrage") for i in eligible_indices):
        needed_batches.append(5)

    # Separate static queries for NONE_WITHIN protected-area claims at their exact claimed radius
    none_within_radii_m: list[int] = []
    for i in eligible_indices:
        if wanted_by_idx[i][1] == "__none_within__":
            c_km = verified_claims[i].candidate.claimed_distance_km
            a_m = max(100, min(_MAX_RADIUS_M, int(round((c_km if c_km is not None else 10.0) * 1000))))
            if a_m not in none_within_radii_m:
                none_within_radii_m.append(a_m)

    owns_client = http_client is None
    client = http_client if http_client is not None else httpx.Client()

    try:
        endpoints = [PRIMARY_OVERPASS_URL, MIRROR_OVERPASS_URL]
        batch_elements: dict[int, Optional[list[dict[str, Any]]]] = {}
        batch_errors: dict[int, Optional[str]] = {}
        nw_elements: dict[int, Optional[list[dict[str, Any]]]] = {}
        nw_errors: dict[int, Optional[str]] = {}

        failed_in_a_row = 0
        for batch_num in needed_batches:
            # ADR-11: two failures in a row means the map server is down; use Nominatim instead
            if failed_in_a_row >= 2:
                batch_elements[batch_num] = None
                batch_errors[batch_num] = "OpenStreetMap Overpass API unavailable."
                continue
            query = _build_overpass_query(
                batch_num,
                project_location.point.lat,
                project_location.point.lng,
                radius_m,
            )
            els, err, primary_failed = _execute_overpass_batch(
                client,
                query,
                endpoints,
                deadline=deadline,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
                max_req_timeout=timeout_seconds,
            )
            batch_elements[batch_num] = els
            batch_errors[batch_num] = err
            failed_in_a_row = failed_in_a_row + 1 if els is None else 0
            if primary_failed and endpoints[0] == PRIMARY_OVERPASS_URL:
                endpoints = [MIRROR_OVERPASS_URL, PRIMARY_OVERPASS_URL]

        for nw_idx, a_m in enumerate(none_within_radii_m):
            combine_water = water_elements_out is not None and nw_idx == 0
            nw_query = _build_none_within_protected_query(
                project_location.point.lat,
                project_location.point.lng,
                a_m,
                include_nearby_water=combine_water,
            )
            els, err, primary_failed = _execute_overpass_batch(
                client,
                nw_query,
                endpoints,
                deadline=deadline,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
                max_req_timeout=timeout_seconds,
            )
            nw_elements[a_m] = els
            nw_errors[a_m] = err
            if combine_water and els is not None and water_elements_out is not None:
                water_elements_out.extend(
                    el
                    for el in els
                    if isinstance(el.get("tags"), dict)
                    and el["tags"].get("natural") == "water"
                )
            if primary_failed and endpoints[0] == PRIMARY_OVERPASS_URL:
                endpoints = [MIRROR_OVERPASS_URL, PRIMARY_OVERPASS_URL]

        clean_not_found_indices: list[int] = []
        unavailable_indices: list[int] = []

        for i in eligible_indices:
            wtype, norm_name = wanted_by_idx[i]
            raw_name = verified_claims[i].candidate.feature_name

            # Special handling for NONE_WITHIN protected-area lookup (exact claimed radius outlines)
            if norm_name == "__none_within__":
                c_km = verified_claims[i].candidate.claimed_distance_km
                lim_km = c_km if c_km is not None else 10.0
                a_m = max(100, min(_MAX_RADIUS_M, int(round(lim_km * 1000))))
                els_nw = nw_elements.get(a_m)
                if els_nw is None:
                    results[i] = ClaimResolutionResult(
                        status="osm_unavailable",
                        searched_radius_km=lim_km,
                        message=nw_errors.get(a_m) or "OpenStreetMap Overpass API unavailable.",
                    )
                    continue
                scored_protected: list[tuple[float, ResolvedFeatureCandidate]] = []
                for el in els_nw:
                    tags = el.get("tags")
                    if not isinstance(tags, dict) or not _is_strict_protected_area_tags(tags):
                        continue
                    names = _extract_osm_names(tags)
                    if not names:
                        continue
                    polylines = _extract_element_polylines(el)
                    type_label = _protected_area_type_label(tags)
                    if polylines:
                        d_near, _, near_pt = compute_point_to_polylines_km(
                            project_location.point, polylines
                        )
                        if d_near is None:
                            continue
                        cand_obj = ResolvedFeatureCandidate(
                            source_name="OpenStreetMap (Overpass)",
                            source_tier=SourceTier.OPEN_COMMUNITY,
                            geometry_fidelity=GeometryFidelity.APPROXIMATE_POLYGON,
                            source_completeness="incomplete_or_crowdsourced",
                            feature_matched_name=names[0],
                            geometry_type="polygon",
                            point=near_pt,
                            geometry_coords=polylines,
                            feature_kind="area",
                            feature_type_label=type_label,
                            source_url=_build_osm_url(el.get("type"), el.get("id")),
                            retrieved_at_utc=retrieved_at_utc,
                            limitations="OpenStreetMap community-mapped protected-area outline.",
                        )
                    else:
                        pt = _extract_element_point(el)
                        if pt is None:
                            continue
                        d_near = compute_wgs84_geodesic_km(project_location.point, pt)
                        cand_obj = _element_to_candidate(
                            el,
                            source_name="OpenStreetMap (Overpass)",
                            retrieved_at_utc=retrieved_at_utc,
                        ).model_copy(
                            update={
                                "feature_type_label": type_label,
                                "feature_kind": "point",
                            }
                        )
                    scored_protected.append((d_near, cand_obj))

                scored_protected.sort(key=lambda pair: (pair[0], pair[1].feature_matched_name))
                protected_cands = [c for _, c in scored_protected[:3]]
                if protected_cands:
                    results[i] = ClaimResolutionResult(
                        status="found",
                        candidates=protected_cands,
                        searched_radius_km=lim_km,
                    )
                else:
                    results[i] = ClaimResolutionResult(
                        status="not_found",
                        candidates=[],
                        searched_radius_km=lim_km,
                        message=f"OpenStreetMap shows none within {lim_km:g} km. That is not proof.",
                    )
                continue

            # Pick primary batch, optional geometry batch, and true searched radius
            claim_radius_km = radius_km
            if wtype == "highway":
                els = batch_elements.get(3)
                err_msg = batch_errors.get(3)
                claim_radius_km = 15.0
            elif wtype == "barrage":
                els = batch_elements.get(5)
                err_msg = batch_errors.get(5)
                claim_radius_km = 25.0
            elif wtype == "aerodrome":
                # Prefer Batch 5 outline geometry; fall back to Batch 1 if Batch 5 failed or missed
                els5 = batch_elements.get(5)
                els1 = batch_elements.get(1)
                if els5 is None and els1 is None:
                    els = None
                    err_msg = batch_errors.get(5) or batch_errors.get(1)
                else:
                    els = (els5 or []) + (els1 or [])
                    err_msg = None
            elif wtype in ("waterway", "water_any"):
                els4 = batch_elements.get(4)
                els2 = batch_elements.get(2)
                if wtype == "waterway":
                    claim_radius_km = 15.0
                if els4 is None and els2 is None:
                    els = None
                    err_msg = batch_errors.get(4) or batch_errors.get(2)
                else:
                    els = (els4 or []) + (els2 or [])
                    err_msg = None
            elif wtype in _BATCH1_TYPES:
                els = batch_elements.get(1)
                err_msg = batch_errors.get(1)
            else:
                els = batch_elements.get(2)
                err_msg = batch_errors.get(2)

            if els is None:
                results[i] = ClaimResolutionResult(
                    status="osm_unavailable",
                    searched_radius_km=claim_radius_km,
                    message=err_msg or "OpenStreetMap Overpass API unavailable.",
                )
                if wtype != "highway":
                    unavailable_indices.append(i)
                continue

            matched = _match_elements_for_claim(
                els,
                wtype,
                norm_name,
                source_name="OpenStreetMap (Overpass)",
                retrieved_at_utc=retrieved_at_utc,
                from_nominatim=False,
                raw_claim_name=raw_name,
            )
            if matched and wtype == "highway" and _is_probably_renumbered_road(
                matched[0], project_location.point, verified_claims[i].candidate.claimed_distance_km
            ):
                results[i] = _not_found_result(claim_radius_km).model_copy(
                    update={
                        "message": (
                            "The road with this number on the map is much farther away. Road numbers "
                            "in India have been changed, so it may be a different road."
                        )
                    }
                )
                continue
            if matched:
                results[i] = ClaimResolutionResult(
                    status="found",
                    candidates=matched,
                    searched_radius_km=claim_radius_km,
                )
            else:
                results[i] = _not_found_result(claim_radius_km)
                if wtype not in ("highway", "barrage"):
                    clean_not_found_indices.append(i)

        # Correction E & F: Nominatim fallback ONLY for clean Overpass not_found, capped at 3
        viewbox = _compute_viewbox(project_location.point, radius_m)
        last_nom_ts: Optional[float] = None
        nom_count = 0

        # ADR-11: claims the Overpass servers could not answer are looked up by name instead
        if unavailable_indices:
            deadline = max(deadline, clock_fn() + _NOMINATIM_BACKUP_BUDGET_S)
        lookup_indices = (
            unavailable_indices[:_MAX_NOMINATIM_BACKUPS]
            + clean_not_found_indices[:max_nominatim_fallbacks]
        )
        for i in lookup_indices:
            now = clock_fn()
            if last_nom_ts is not None:
                wait = 1.0 - (now - last_nom_ts)
                if wait > 0:
                    if deadline - now <= wait:
                        break
                    sleep_fn(wait)
                    now = clock_fn()
            remaining = deadline - now
            if remaining <= 0:
                break

            req_timeout = min(timeout_seconds, remaining)
            wtype, norm_name = wanted_by_idx[i]
            feature_q = verified_claims[i].candidate.feature_name.strip()
            if wtype in ("water", "water_any"):
                # The map calls it "Kokapet Lake" where the report says "Kokapet Tank"
                feature_q = re.sub(r"\b(?:tank|cheruvu)\s*$", "Lake", feature_q, flags=re.IGNORECASE)
                feature_q = re.sub(r"yath\b", "yat", feature_q, flags=re.IGNORECASE)
            elif wtype == "place" and norm_name:
                feature_q = norm_name  # "Kokapet Village" is just "Kokapet" on the map
            elif wtype == "aerodrome":
                feature_q = _without_town_suffix(feature_q)
            last_nom_ts = clock_fn()
            nom_count += 1

            try:
                resp = client.get(
                    NOMINATIM_SEARCH_URL,
                    params={
                        "q": feature_q,
                        "format": "jsonv2",
                        "limit": 10,
                        "viewbox": viewbox,
                        "bounded": 1,
                        "extratags": 1,
                        "polygon_geojson": 1,
                        "polygon_threshold": 0.0002,
                    },
                    headers={"User-Agent": USER_AGENT},
                    timeout=min(req_timeout, _NOMINATIM_TIMEOUT_S),
                )
                if resp.status_code != 200:
                    continue
                items = resp.json()
                if not isinstance(items, list):
                    continue
            except (httpx.TimeoutException, httpx.RequestError, ValueError):
                # Correction F: if Nominatim fails after clean Overpass answer, stays not_found
                continue

            nom_elements = [
                el for item in items if isinstance(item, dict) and (el := _nominatim_item_to_element(item)) is not None
            ]
            nom_matched = _match_elements_for_claim(
                nom_elements,
                wtype,
                norm_name,
                source_name="OpenStreetMap (Nominatim)",
                retrieved_at_utc=retrieved_at_utc,
                from_nominatim=True,
                raw_claim_name=verified_claims[i].candidate.feature_name,
            )
            if nom_matched:
                results[i] = ClaimResolutionResult(
                    status="found",
                    candidates=_drop_small_fragments(nom_matched),
                    searched_radius_km=radius_km,
                )

        for i in eligible_indices:
            found = results[i]
            if wanted_by_idx[i][0] == "place" and found is not None and len(found.candidates) > 1:
                kept = _drop_far_namesake_villages(found.candidates, project_location.point)
                results[i] = found.model_copy(update={"candidates": kept})

        _attach_area_outlines(
            results,
            [
                i
                for i in eligible_indices
                if wanted_by_idx[i][0] in ("water", "water_any", "protected_or_forest")
                and wanted_by_idx[i][1] != "__none_within__"
            ],
            client,
            endpoints,
            deadline=deadline,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
            max_req_timeout=timeout_seconds,
        )

    finally:
        if owns_client:
            client.close()

    final_results = [r for r in results if r is not None]
    logger.info(
        "Geo-Resolver completed",
        extra={
            "claims_total": len(verified_claims),
            "claims_eligible": len(eligible_indices),
            "found_count": sum(1 for r in final_results if r.status == "found"),
            "not_found_count": sum(1 for r in final_results if r.status == "not_found"),
            "unavailable_count": sum(1 for r in final_results if r.status == "osm_unavailable"),
            "skipped_count": sum(1 for r in final_results if r.status == "skipped"),
            "searched_radius_km": radius_km,
        },
    )
    return final_results
