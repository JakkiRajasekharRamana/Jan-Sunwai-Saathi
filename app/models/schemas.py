"""Core Rev 7 Pydantic v2 domain and API response schemas with structural validators."""

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ClaimCategory(str, Enum):
    WILDLIFE_SANCTUARY = "wildlife_sanctuary"
    FOREST_PROTECTED_AREA = "forest_protected_area"
    WATER_BODY = "water_body"
    SETTLEMENT = "settlement"
    SCHOOL_INSTITUTION = "school_institution"
    TRANSPORT_INFRA = "transport_infra"
    OTHER_GEOGRAPHIC = "other_geographic"


class DistanceOperator(str, Enum):
    EXACT = "exact"
    APPROXIMATE = "approximate"
    WITHIN = "within"
    BEYOND = "beyond"
    NONE_WITHIN = "none_within"
    RANGE = "range"
    UNSPECIFIED = "unspecified"


class DistanceBasis(str, Enum):
    AERIAL = "aerial"
    ROAD = "road"
    UNSPECIFIED = "unspecified"


class MeasurementReference(str, Enum):
    PROJECT_AREA = "project_area"
    PROJECT_BOUNDARY = "project_boundary"
    PROJECT_CENTROID = "project_centroid"
    PROJECT_ENTRANCE_OR_REF_POINT = "project_entrance_or_ref_point"
    UNSPECIFIED = "unspecified"


class DatumStatus(str, Enum):
    WGS84_EXPLICIT = "wgs84_explicit"
    NON_WGS84_STATED = "non_wgs84_stated"
    NOT_STATED = "not_stated"


class GeometryFidelity(str, Enum):
    EXACT_POINT_FACILITY = "exact_point_facility"
    AUTHORITATIVE_BOUNDARY = "authoritative_boundary"
    LINE_FEATURE = "line_feature"
    APPROXIMATE_POLYGON = "approximate_polygon"
    CENTROID_ONLY = "centroid_only"


class SourceTier(str, Enum):
    OFFICIAL = "official"
    OPEN_COMMUNITY = "open_community"


class EvidenceConfidence(str, Enum):
    OFFICIAL_VERIFIED = "official_verified"
    OPEN_COMMUNITY_AGREEMENT = "open_community_agreement"
    INSUFFICIENT_OR_UNCERTAIN = "insufficient_or_uncertain"


class Verdict(str, Enum):
    CONSISTENT = "Consistent"
    INCONSISTENT = "Inconsistent"
    CANNOT_VERIFY = "Cannot Verify"


class LatLng(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: float = Field(..., ge=-180.0, le=180.0)


class DocumentCoverage(BaseModel):
    total_pages: int = Field(..., ge=1)
    selected_pages: list[int]
    selected_pages_count: int = Field(..., ge=0)
    unselected_pages_count: int = Field(..., ge=0)
    truncated_pages: list[int] = Field(default_factory=list)
    coverage_ratio: float = Field(..., ge=0.0, le=1.0)
    is_partial_analysis: bool
    selection_methodology: str
    coverage_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_coverage_invariants(self) -> "DocumentCoverage":
        if self.selected_pages_count != len(self.selected_pages):
            raise ValueError("selected_pages_count must equal len(selected_pages).")
        if self.selected_pages_count + self.unselected_pages_count != self.total_pages:
            raise ValueError(
                "selected_pages_count + unselected_pages_count must equal total_pages."
            )
        if any(p < 1 or p > self.total_pages for p in self.selected_pages):
            raise ValueError("Every page in selected_pages must satisfy 1 <= p <= total_pages.")
        if len(set(self.selected_pages)) != len(self.selected_pages):
            raise ValueError("selected_pages must not contain duplicate page numbers.")
        if self.selected_pages != sorted(self.selected_pages):
            raise ValueError("selected_pages must be sorted in ascending order.")
        if len(set(self.truncated_pages)) != len(self.truncated_pages):
            raise ValueError("truncated_pages must not contain duplicate page numbers.")
        if self.truncated_pages != sorted(self.truncated_pages):
            raise ValueError("truncated_pages must be sorted in ascending order.")
        selected_set = set(self.selected_pages)
        if any(p not in selected_set for p in self.truncated_pages):
            raise ValueError("Every page in truncated_pages must belong to selected_pages.")
        expected_partial = self.unselected_pages_count > 0 or len(self.truncated_pages) > 0
        if self.is_partial_analysis != expected_partial:
            raise ValueError(
                "is_partial_analysis must match (unselected_pages_count > 0 or len(truncated_pages) > 0)."
            )
        expected_ratio = self.selected_pages_count / self.total_pages
        if abs(self.coverage_ratio - expected_ratio) > 1e-4:
            raise ValueError(
                "coverage_ratio must equal selected_pages_count / total_pages within 1e-4."
            )
        return self


class ProjectLocation(BaseModel):
    status: Literal[
        "exact_point",
        "approximate_locality",
        "polygon_or_range_deferred",
        "uncertain",
    ]
    datum_status: DatumStatus = DatumStatus.NOT_STATED
    datum_stated_text: Optional[str] = None
    precision_radius_km: Optional[float] = Field(default=None, ge=0.0)
    point: Optional[LatLng] = None
    locality_name: Optional[str] = None
    gemini_reported_page: Optional[int] = Field(default=None, ge=1)
    matched_pdf_page: Optional[int] = Field(default=None, ge=1)
    page_mismatch: bool = False
    page_mismatch_warning: Optional[str] = None
    source_quote: Optional[str] = None
    quote_verified: bool = False
    raw_coordinate_strings: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def validate_page_mismatch_consistency(self) -> "ProjectLocation":
        expected_mismatch = (
            self.gemini_reported_page is not None
            and self.matched_pdf_page is not None
            and self.gemini_reported_page != self.matched_pdf_page
        )
        if self.page_mismatch != expected_mismatch:
            raise ValueError(
                "page_mismatch must match whether gemini_reported_page differs from matched_pdf_page."
            )
        return self


class SourceMeasurement(BaseModel):
    source_name: str
    source_tier: SourceTier
    geometry_fidelity: GeometryFidelity
    source_completeness: Literal["complete_register", "incomplete_or_crowdsourced"]
    source_url: Optional[str] = None
    feature_matched_name: str
    geometry_type: Literal["point", "line", "polygon"]
    geodesic_km: Optional[float] = Field(default=None, ge=0.0)
    indicative_km: Optional[float] = Field(default=None, ge=0.0)
    datum_margin_km: Optional[float] = Field(default=None, ge=0.0)
    farthest_edge_km: Optional[float] = Field(default=None, ge=0.0)
    measured_to: Optional[
        Literal[
            "point",
            "nearest road point",
            "nearest edge",
            "river centre line",
            "middle of the grounds",
        ]
    ] = None
    map_spelling: Optional[str] = None
    feature_type_label: Optional[str] = None
    d_min_km: Optional[float] = Field(default=None, ge=0.0)
    d_max_km: Optional[float] = Field(default=None, ge=0.0)
    project_point: Optional[LatLng] = None
    feature_point: Optional[LatLng] = None
    retrieved_at_utc: str
    limitations: str = ""

    @model_validator(mode="after")
    def validate_distance_bounds(self) -> "SourceMeasurement":
        if self.d_min_km is not None and self.d_max_km is not None:
            if self.d_min_km > self.d_max_km:
                raise ValueError("d_min_km must be less than or equal to d_max_km.")
        return self


class VerifiedClaim(BaseModel):
    claim_id: str
    category: ClaimCategory
    feature_name: str
    claimed_text_summary: str
    operator: DistanceOperator
    claimed_distance_km: Optional[float] = Field(default=None, ge=0.0)
    claimed_distance_max_km: Optional[float] = Field(default=None, ge=0.0)
    distance_basis: DistanceBasis = DistanceBasis.UNSPECIFIED
    stated_measurement_reference: MeasurementReference = MeasurementReference.UNSPECIFIED
    validated_measurement_reference: MeasurementReference = MeasurementReference.UNSPECIFIED
    gemini_reported_page: int = Field(..., ge=1)
    matched_pdf_page: Optional[int] = Field(default=None, ge=1)
    page_mismatch: bool = False
    page_mismatch_warning: Optional[str] = None
    exact_quote: str
    quote_verified: bool
    quote_match_method: Literal["exact", "normalized", "adjacent_page_normalized", "failed"]
    page_context_snippet: Optional[str] = None
    verdict: Verdict
    evidence_confidence: EvidenceConfidence
    reason_code: str
    rule_applied: str
    explanation: str
    measurement_method: str
    measurements: list[SourceMeasurement] = Field(default_factory=list)
    also_pages: list[int] = Field(default_factory=list)
    other_distance_km: Optional[float] = Field(default=None, ge=0.0)
    other_distance_page: Optional[int] = Field(default=None, ge=1)
    other_distance_quote: Optional[str] = None
    other_distance_reference: Optional[str] = None
    none_within_area_mentioned_in_report: Optional[bool] = None

    @model_validator(mode="after")
    def validate_claim_invariants(self) -> "VerifiedClaim":
        if not self.quote_verified and self.matched_pdf_page is not None:
            raise ValueError("matched_pdf_page must be None when quote_verified is False.")
        expected_mismatch = (
            self.matched_pdf_page is not None
            and self.matched_pdf_page != self.gemini_reported_page
        )
        if self.page_mismatch != expected_mismatch:
            raise ValueError(
                "page_mismatch must match whether matched_pdf_page differs from gemini_reported_page."
            )
        if (
            self.claimed_distance_km is not None
            and self.claimed_distance_max_km is not None
            and self.claimed_distance_max_km < self.claimed_distance_km
        ):
            raise ValueError("claimed_distance_max_km must be >= claimed_distance_km.")
        return self


class GeminiCallTelemetry(BaseModel):
    client_request_id: str
    call_name: str
    model: str
    store_enabled: Literal[False] = False
    interaction_id: Optional[str] = None
    api_status: Optional[str] = None
    total_input_tokens: Optional[int] = Field(default=None, ge=0)
    total_output_tokens: Optional[int] = Field(default=None, ge=0)
    total_thought_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    latency_ms: int = Field(..., ge=0)
    status: Literal["success", "fallback_success", "error"]
    error_message: Optional[str] = None

    @field_validator("interaction_id", mode="before")
    @classmethod
    def normalize_empty_interaction_id(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class AnalysisSummary(BaseModel):
    filename: str
    claims_extracted: int = Field(..., ge=0)
    quotes_verified: int = Field(..., ge=0)
    quotes_dropped: int = Field(..., ge=0)
    page_mismatches_count: int = Field(..., ge=0)
    consistent_count: int = Field(..., ge=0)
    inconsistent_count: int = Field(..., ge=0)
    cannot_verify_count: int = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_summary_counts(self) -> "AnalysisSummary":
        if self.quotes_verified + self.quotes_dropped != self.claims_extracted:
            raise ValueError("quotes_verified + quotes_dropped must equal claims_extracted.")
        verdict_total = (
            self.consistent_count + self.inconsistent_count + self.cannot_verify_count
        )
        if verdict_total != self.claims_extracted:
            raise ValueError(
                "consistent_count + inconsistent_count + cannot_verify_count must equal claims_extracted."
            )
        return self


class NearbyWaterItem(BaseModel):
    name: str
    water_kind: Literal["lake", "reservoir", "pond", "river"] = "lake"
    nearest_edge_km: float = Field(..., ge=0.0)
    mentioned: bool
    pages: list[int] = Field(default_factory=list)
    source_url: Optional[str] = None
    note: str = ""
    question: str = ""


class MapShapeItem(BaseModel):
    name: str
    kind: Literal["place", "road", "river", "protected_area", "water", "barrage", "airport"]
    distance_km: Optional[float] = Field(default=None, ge=0.0)
    nearest_point: Optional[LatLng] = None
    lines: list[list[LatLng]] = Field(default_factory=list)
    claim_id: Optional[str] = None


class MapShapes(BaseModel):
    site_point: Optional[LatLng] = None
    site_margin_km: Optional[float] = Field(default=None, ge=0.0)
    site_label: str = ""
    is_approximate_site: bool = False
    none_within_radius_km: Optional[float] = Field(default=None, ge=0.0)
    omitted_beyond_15km_count: int = Field(default=0, ge=0)
    shapes: list[MapShapeItem] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    request_id: str
    coverage: DocumentCoverage
    summary: AnalysisSummary
    project_location: ProjectLocation
    claims: list[VerifiedClaim]
    gemini_calls: list[GeminiCallTelemetry]
    warnings: list[str] = Field(default_factory=list)
    nearby_water: list[NearbyWaterItem] = Field(default_factory=list)
    nearby_water_error: Optional[str] = None
    map_shapes: Optional[MapShapes] = None


class PublicConfigResponse(BaseModel):
    app_name: str
    version: str
    max_upload_mb: int = Field(..., ge=1)
    max_pages: int = Field(..., ge=1)
    maps_js_configured: bool
    maps_js_api_key: Optional[str] = None
    available_samples: list[dict[str, str]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
