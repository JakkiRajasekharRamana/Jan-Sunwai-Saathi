"""Direct Karney WGS84 ellipsoidal geodesic distance calculator (Block 6 + Block 9C ADR-06).

Supports:
- Point-to-point measurements (EXACT_POINT_FACILITY)
- Point-to-segment measurements on roads ("nearest road point"), area outlines
  ("nearest edge" + farthest_edge_km), and river/canal centre lines ("river centre line")
- Unstated datum inside India (6..38 N, 68..98 E): computes Kalianpur 1975 (EPSG:4146)
  to WGS84 (EPSG:4326) shift with pyproj (always_xy=True) and widens intervals by
  datum_margin_km = max(0.30, 1.1 * shift_km). Outside India or stated non-WGS84 keeps
  the previous conservative behaviour.
"""

import math
from typing import Literal, Optional

from pyproj import Geod, Transformer

from app.models.contracts import ResolvedFeatureCandidate
from app.models.schemas import (
    DatumStatus,
    GeometryFidelity,
    LatLng,
    ProjectLocation,
    SourceMeasurement,
)

_WGS84_GEOD = Geod(ellps="WGS84")
_KALIANPUR_TO_WGS84 = Transformer.from_crs("EPSG:4146", "EPSG:4326", always_xy=True)

_INDIA_LAT_MIN = 6.0
_INDIA_LAT_MAX = 38.0
_INDIA_LNG_MIN = 68.0
_INDIA_LNG_MAX = 98.0

_INDICATIVE_LIMITATION = (
    "Indicative only: the report does not state its coordinate datum. "
    "This distance treats the coordinates as WGS84 and is not used for the verdict."
)


def is_inside_india(point: LatLng) -> bool:
    """Return True iff point lies within frozen Rev 7 India bounds (6-38 N, 68-98 E)."""
    return (
        _INDIA_LAT_MIN <= point.lat <= _INDIA_LAT_MAX
        and _INDIA_LNG_MIN <= point.lng <= _INDIA_LNG_MAX
    )


def compute_wgs84_geodesic_km(point_a: LatLng, point_b: LatLng) -> float:
    """Return exact Karney WGS84 ellipsoidal geodesic distance in km.

    Passes coordinates strictly in (lon, lat) order to pyproj.Geod.inv.
    """
    _, _, dist_meters = _WGS84_GEOD.inv(
        point_a.lng,
        point_a.lat,
        point_b.lng,
        point_b.lat,
    )
    return float(dist_meters) / 1000.0


def compute_kalianpur_datum_margin_km(point: LatLng) -> Optional[float]:
    """Return datum_margin_km = max(0.30, 1.1 * shift) for points inside India, else None.

    shift is the WGS84 geodesic distance between `point` read as EPSG:4326 and the same
    numbers transformed from Kalianpur 1975 (EPSG:4146) to EPSG:4326 (always_xy=True).
    """
    if not is_inside_india(point):
        return None
    lng_4326, lat_4326 = _KALIANPUR_TO_WGS84.transform(point.lng, point.lat)
    shift_km = compute_wgs84_geodesic_km(point, LatLng(lat=float(lat_4326), lng=float(lng_4326)))
    return round(max(0.30, 1.1 * shift_km), 6)


def compute_point_to_segment_distance_km(
    point: LatLng,
    seg_a: LatLng,
    seg_b: LatLng,
) -> tuple[float, LatLng]:
    """Return (nearest_distance_km, nearest_point) from point to segment [seg_a, seg_b]."""
    cos_lat = math.cos(math.radians(point.lat))
    ax = (seg_a.lng - point.lng) * cos_lat
    ay = seg_a.lat - point.lat
    bx = (seg_b.lng - point.lng) * cos_lat
    by = seg_b.lat - point.lat

    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-18:
        return compute_wgs84_geodesic_km(point, seg_a), seg_a

    # Project origin (point) onto segment [A, B]
    t = -(ax * dx + ay * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    nearest = LatLng(
        lat=seg_a.lat + t * (seg_b.lat - seg_a.lat),
        lng=seg_a.lng + t * (seg_b.lng - seg_a.lng),
    )
    return compute_wgs84_geodesic_km(point, nearest), nearest


def compute_point_to_polylines_km(
    point: LatLng,
    polylines: list[list[LatLng]],
) -> tuple[Optional[float], Optional[float], Optional[LatLng]]:
    """Return (nearest_km, farthest_km, nearest_point) across all segments of all polylines."""
    best_near: Optional[float] = None
    best_far: Optional[float] = None
    best_pt: Optional[LatLng] = None

    for line in polylines:
        if not line:
            continue
        if len(line) == 1:
            d = compute_wgs84_geodesic_km(point, line[0])
            if best_near is None or d < best_near:
                best_near = d
                best_pt = line[0]
            if best_far is None or d > best_far:
                best_far = d
            continue

        for v in line:
            dv = compute_wgs84_geodesic_km(point, v)
            if best_far is None or dv > best_far:
                best_far = dv

        for idx in range(len(line) - 1):
            d_seg, pt_seg = compute_point_to_segment_distance_km(point, line[idx], line[idx + 1])
            if best_near is None or d_seg < best_near:
                best_near = d_seg
                best_pt = pt_seg

    return best_near, best_far, best_pt


def compute_polygon_area_hectares(ring: list[LatLng]) -> float:
    """Compute exact WGS84 ellipsoidal polygon area in hectares via pyproj.Geod."""
    if len(ring) < 3:
        return 0.0
    lons = [pt.lng for pt in ring]
    lats = [pt.lat for pt in ring]
    area_m2, _ = _WGS84_GEOD.polygon_area_perimeter(lons, lats)
    return abs(float(area_m2)) / 10000.0


def build_source_measurement(
    project_location: ProjectLocation,
    feature: ResolvedFeatureCandidate,
) -> SourceMeasurement:
    """Build SourceMeasurement with exact Karney WGS84 geodesic and ADR-06 datum/segment support."""
    geodesic_km: Optional[float] = None
    indicative_km: Optional[float] = None
    datum_margin_km: Optional[float] = None
    farthest_edge_km: Optional[float] = None
    measured_to: Optional[
        Literal[
            "point",
            "nearest road point",
            "nearest edge",
            "river centre line",
            "middle of the grounds",
        ]
    ] = None
    d_min_km: Optional[float] = None
    d_max_km: Optional[float] = None
    feature_point: Optional[LatLng] = feature.point
    limitations = feature.limitations

    has_site = (
        project_location.status in ("exact_point", "approximate_locality")
        and project_location.point is not None
    )
    is_approx_locality = project_location.status == "approximate_locality"
    r_prec = (
        project_location.precision_radius_km
        if project_location.precision_radius_km is not None
        else (3.0 if is_approx_locality else 0.0)
    )

    # Datum check: approximate_locality -> 3 km margin; WGS84_EXPLICIT -> 0 datum margin;
    # NOT_STATED inside India -> Kalianpur margin; outside India -> indicative_km only.
    can_measure_with_interval = False
    use_outside_india_indicative = False

    if has_site:
        assert project_location.point is not None
        if is_approx_locality:
            can_measure_with_interval = True
        elif project_location.datum_status == DatumStatus.WGS84_EXPLICIT:
            if project_location.precision_radius_km is not None:
                can_measure_with_interval = True
        elif project_location.datum_status == DatumStatus.NOT_STATED:
            margin = compute_kalianpur_datum_margin_km(project_location.point)
            if margin is not None:
                datum_margin_km = margin
                can_measure_with_interval = True
            else:
                use_outside_india_indicative = True

    margin_add = datum_margin_km or 0.0

    if can_measure_with_interval and has_site:
        assert project_location.point is not None
        if feature.geometry_coords and feature.feature_kind in ("road", "area", "river"):
            d_near, d_far, near_pt = compute_point_to_polylines_km(
                project_location.point, feature.geometry_coords
            )
            if d_near is not None:
                geodesic_km = d_near
                d_min_km = max(0.0, d_near - r_prec - margin_add)
                d_max_km = d_near + r_prec + margin_add
                if near_pt is not None:
                    feature_point = near_pt
                if feature.feature_kind == "road":
                    measured_to = "nearest road point"
                elif feature.feature_kind == "area":
                    measured_to = "nearest edge"
                    farthest_edge_km = d_far
                elif feature.feature_kind == "river":
                    measured_to = "river centre line"
        elif (
            feature.feature_kind == "grounds_centre"
            and feature.point is not None
        ):
            geodesic_km = compute_wgs84_geodesic_km(project_location.point, feature.point)
            grounds_margin = 0.2
            d_min_km = max(0.0, geodesic_km - r_prec - margin_add - grounds_margin)
            d_max_km = geodesic_km + r_prec + margin_add + grounds_margin
            measured_to = "middle of the grounds"
        elif (
            feature.geometry_fidelity == GeometryFidelity.EXACT_POINT_FACILITY
            and feature.point is not None
        ):
            geodesic_km = compute_wgs84_geodesic_km(project_location.point, feature.point)
            d_min_km = max(0.0, geodesic_km - r_prec - margin_add)
            d_max_km = geodesic_km + r_prec + margin_add
            measured_to = "point"
    elif (
        use_outside_india_indicative
        and has_site
        and feature.geometry_fidelity == GeometryFidelity.EXACT_POINT_FACILITY
        and feature.point is not None
    ):
        assert project_location.point is not None
        indicative_km = compute_wgs84_geodesic_km(project_location.point, feature.point)
        limitations = (
            f"{feature.limitations} {_INDICATIVE_LIMITATION}".strip()
            if feature.limitations
            else _INDICATIVE_LIMITATION
        )

    # A village is mapped as one centre point: show the distance to it, but never use it for a verdict
    if (
        geodesic_km is None
        and indicative_km is None
        and project_location.status == "exact_point"
        and project_location.point is not None
        and feature.geometry_fidelity == GeometryFidelity.CENTROID_ONLY
        and feature.geometry_type == "point"
        and feature.point is not None
        and "Settlement place node" in (feature.limitations or "")
    ):
        indicative_km = compute_wgs84_geodesic_km(project_location.point, feature.point)

    return SourceMeasurement(
        source_name=feature.source_name,
        source_tier=feature.source_tier,
        geometry_fidelity=feature.geometry_fidelity,
        source_completeness=feature.source_completeness,
        source_url=feature.source_url,
        feature_matched_name=feature.feature_matched_name,
        geometry_type=feature.geometry_type,
        geodesic_km=geodesic_km,
        indicative_km=indicative_km,
        datum_margin_km=datum_margin_km,
        farthest_edge_km=farthest_edge_km,
        measured_to=measured_to,
        map_spelling=feature.spelling_matched_name,
        feature_type_label=feature.feature_type_label,
        d_min_km=d_min_km,
        d_max_km=d_max_km,
        project_point=project_location.point,
        feature_point=feature_point,
        retrieved_at_utc=feature.retrieved_at_utc,
        limitations=limitations,
    )


def build_source_measurements(
    project_location: ProjectLocation,
    features: list[ResolvedFeatureCandidate],
) -> list[SourceMeasurement]:
    """Map every resolved feature candidate for a claim to a SourceMeasurement."""
    measurements = [build_source_measurement(project_location, feat) for feat in features]
    centres = [m for m in measurements if m.geometry_fidelity == GeometryFidelity.CENTROID_ONLY]
    if len(centres) > 1:
        # Two villages share this name: do not guess which one the report means
        return [
            m.model_copy(update={"indicative_km": None})
            if m.geometry_fidelity == GeometryFidelity.CENTROID_ONLY
            else m
            for m in measurements
        ]
    return measurements
