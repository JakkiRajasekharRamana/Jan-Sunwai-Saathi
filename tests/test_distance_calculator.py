"""Offline unit tests for Block 6 direct Karney WGS84 distance calculator (pyproj==3.8.0)."""

import pytest

from app.models.contracts import ResolvedFeatureCandidate
from app.models.schemas import (
    DatumStatus,
    GeometryFidelity,
    LatLng,
    ProjectLocation,
    SourceTier,
)
from app.services.distance_calculator import (
    build_source_measurement,
    build_source_measurements,
    compute_wgs84_geodesic_km,
)


def _exact_project(
    *,
    lat: float = 17.3850,
    lng: float = 78.4867,
    r_prec: float = 0.021,
    datum: DatumStatus = DatumStatus.WGS84_EXPLICIT,
    status: str = "exact_point",
) -> ProjectLocation:
    return ProjectLocation(
        status=status,  # type: ignore[arg-type]
        datum_status=datum,
        precision_radius_km=r_prec,
        point=LatLng(lat=lat, lng=lng),
        quote_verified=True,
    )


def _feature(
    *,
    fidelity: GeometryFidelity = GeometryFidelity.EXACT_POINT_FACILITY,
    geom_type: str = "point",
    point: LatLng | None = LatLng(lat=17.4344, lng=78.5013),
    limitations: str = "",
) -> ResolvedFeatureCandidate:
    return ResolvedFeatureCandidate(
        source_name="OpenStreetMap (Overpass)",
        source_tier=SourceTier.OPEN_COMMUNITY,
        geometry_fidelity=fidelity,
        source_completeness="incomplete_or_crowdsourced",
        feature_matched_name="Test Feature",
        geometry_type=geom_type,  # type: ignore[arg-type]
        point=point,
        retrieved_at_utc="2026-12-28T12:00:00Z",
        limitations=limitations,
    )


def test_wgs84_known_reference_benchmarks_and_swapped_lat_lng_catch() -> None:
    origin = LatLng(lat=0.0, lng=0.0)
    east_1deg = LatLng(lat=0.0, lng=1.0)
    north_1deg = LatLng(lat=1.0, lng=0.0)
    north_pole = LatLng(lat=90.0, lng=0.0)

    eq_deg_km = compute_wgs84_geodesic_km(origin, east_1deg)
    merid_deg_km = compute_wgs84_geodesic_km(origin, north_1deg)
    quadrant_km = compute_wgs84_geodesic_km(origin, north_pole)

    assert eq_deg_km == pytest.approx(111.3195, abs=1e-3)
    assert quadrant_km == pytest.approx(10001.9657, abs=1e-3)
    # Proves Geod.inv receives (lon, lat), not swapped (lat, lon):
    # 1 deg along equator (111.3195 km) != 1 deg along meridian (110.5743 km)
    assert merid_deg_km == pytest.approx(110.5743, abs=1e-3)
    assert abs(eq_deg_km - merid_deg_km) > 0.7


def test_geodesic_symmetry_zero_self_distance_and_d_min_floor() -> None:
    a = LatLng(lat=17.3850, lng=78.4867)
    b = LatLng(lat=17.4344, lng=78.5013)

    assert compute_wgs84_geodesic_km(a, a) == 0.0
    assert compute_wgs84_geodesic_km(a, b) == pytest.approx(
        compute_wgs84_geodesic_km(b, a), abs=1e-9
    )

    # d_min_km must never go below 0.0
    proj = _exact_project(lat=17.3850, lng=78.4867, r_prec=0.50)
    very_close_feat = _feature(point=LatLng(lat=17.38505, lng=78.48675))
    meas = build_source_measurement(proj, very_close_feat)
    assert meas.geodesic_km is not None
    assert meas.geodesic_km < 0.05
    assert meas.d_min_km == 0.0
    assert meas.d_max_km == pytest.approx(meas.geodesic_km + 0.50, abs=1e-9)


def test_village_node_river_line_and_campus_area_never_get_calculated_distance() -> None:
    proj = _exact_project()

    village = _feature(
        fidelity=GeometryFidelity.CENTROID_ONLY,
        geom_type="point",
        point=LatLng(lat=17.40, lng=78.50),
    )
    river = _feature(
        fidelity=GeometryFidelity.LINE_FEATURE,
        geom_type="line",
        point=None,
    )
    campus = _feature(
        fidelity=GeometryFidelity.APPROXIMATE_POLYGON,
        geom_type="polygon",
        point=LatLng(lat=17.41, lng=78.51),
    )

    measurements = build_source_measurements(proj, [village, river, campus])
    for m in measurements:
        assert m.geodesic_km is None
        assert m.d_min_km is None
        assert m.d_max_km is None

    # Display coordinates preserved for village/campus, None for river line
    assert measurements[0].feature_point is not None
    assert measurements[1].feature_point is None
    assert measurements[2].feature_point is not None


def test_building_way_exact_point_computes_distance_and_unstated_datum_defers() -> None:
    bldg = _feature(
        fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        geom_type="polygon",
        limitations="building centre used; OpenStreetMap community-mapped building footprint.",
    )
    m_ok = build_source_measurement(_exact_project(), bldg)
    assert m_ok.geodesic_km is not None and m_ok.geodesic_km > 0.0
    assert m_ok.d_min_km is not None and m_ok.d_max_km is not None
    assert "building centre used" in m_ok.limitations

    # ADR-06: Unstated datum inside India -> Kalianpur datum margin populates geodesic_km + interval
    m_no_datum_india = build_source_measurement(
        _exact_project(datum=DatumStatus.NOT_STATED), bldg
    )
    assert m_no_datum_india.geodesic_km is not None and m_no_datum_india.geodesic_km > 0.0
    assert m_no_datum_india.datum_margin_km is not None and m_no_datum_india.datum_margin_km >= 0.30
    assert m_no_datum_india.d_min_km is not None and m_no_datum_india.d_max_km is not None
    assert m_no_datum_india.indicative_km is None

    # Unstated datum outside India -> legacy indicative_km fallback, no geodesic_km
    outside_proj = ProjectLocation(
        status="exact_point",
        datum_status=DatumStatus.NOT_STATED,
        point=LatLng(lat=51.5000, lng=-0.1200),
        coordinate_precision_radius_km=0.01,
        quote_verified=True,
    )
    outside_bldg = _feature(
        point=LatLng(lat=51.5500, lng=-0.1200),
        fidelity=GeometryFidelity.EXACT_POINT_FACILITY,
        geom_type="polygon",
    )
    m_no_datum_outside = build_source_measurement(outside_proj, outside_bldg)
    assert m_no_datum_outside.geodesic_km is None
    assert m_no_datum_outside.d_min_km is None
    assert m_no_datum_outside.d_max_km is None
    assert m_no_datum_outside.indicative_km is not None and m_no_datum_outside.indicative_km > 0.0
    assert (
        "Indicative only: the report does not state its coordinate datum. "
        "This distance treats the coordinates as WGS84 and is not used for the verdict."
    ) in m_no_datum_outside.limitations

    # WGS84_EXPLICIT keeps indicative_km as None
    assert m_ok.indicative_km is None

    # NON_WGS84_STATED leaves all distances None (including indicative_km)
    m_non_wgs84 = build_source_measurement(
        _exact_project(datum=DatumStatus.NON_WGS84_STATED), bldg
    )
    assert m_non_wgs84.geodesic_km is None
    assert m_non_wgs84.indicative_km is None
    assert m_non_wgs84.d_min_km is None
    assert m_non_wgs84.d_max_km is None


def test_geodesic_triangle_inequality_across_indian_points() -> None:
    """Category 1: d(A, C) <= d(A, B) + d(B, C) on WGS84 ellipsoid."""
    charminar = LatLng(lat=17.3615636, lng=78.4746645)
    golconda = LatLng(lat=17.3833090, lng=78.4010528)
    secunderabad = LatLng(lat=17.4344000, lng=78.5013000)

    d_ac = compute_wgs84_geodesic_km(charminar, secunderabad)
    d_ab = compute_wgs84_geodesic_km(charminar, golconda)
    d_bc = compute_wgs84_geodesic_km(golconda, secunderabad)

    assert d_ac <= d_ab + d_bc + 1e-12
    assert d_ab <= d_ac + d_bc + 1e-12
    assert d_bc <= d_ab + d_ac + 1e-12


def test_indian_reference_benchmark_charminar_to_golconda_within_1_metre() -> None:
    """Category 2: Independent WGS84 benchmark (Charminar to Golconda Fort, Hyderabad).

    Reference value (8.184774 km) computed independently via T. Vincenty (1975)
    ellipsoidal inverse formula using WGS84 parameters a = 6378137.0 m,
    f = 1 / 298.257223563 (NIMA TR8350.2), NOT via pyproj.Geod.
    """
    charminar = LatLng(lat=17.3615636, lng=78.4746645)
    golconda = LatLng(lat=17.3833090, lng=78.4010528)
    independent_vincenty_km = 8.184774

    measured_km = compute_wgs84_geodesic_km(charminar, golconda)
    assert abs(measured_km - independent_vincenty_km) < 0.001  # strictly within 1 metre
