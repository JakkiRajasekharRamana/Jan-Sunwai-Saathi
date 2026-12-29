"""Strict Pydantic v2 schemas for Gemini structured JSON extraction output.

Gemini interprets documents and extracts verbatim claims/coordinates only;
these schemas deliberately exclude verdicts and distance calculations.
"""

from typing import Optional

from pydantic import BaseModel, Field, model_validator

from app.models.schemas import (
    ClaimCategory,
    DistanceBasis,
    DistanceOperator,
    MeasurementReference,
)


class GeminiCoordinateCandidate(BaseModel):
    raw_coordinate_text: str = Field(..., min_length=1)
    datum_text: Optional[str] = None
    gemini_reported_page: int = Field(..., ge=1)
    exact_quote: str = Field(..., min_length=1)


class GeminiClaimCandidate(BaseModel):
    category: ClaimCategory
    feature_name: str = Field(..., min_length=1)
    claimed_text_summary: str = Field(..., min_length=1)
    operator: DistanceOperator
    claimed_distance_km: Optional[float] = Field(default=None, ge=0.0)
    claimed_distance_max_km: Optional[float] = Field(default=None, ge=0.0)
    distance_basis: DistanceBasis = DistanceBasis.UNSPECIFIED
    stated_measurement_reference: MeasurementReference = MeasurementReference.UNSPECIFIED
    gemini_reported_page: int = Field(..., ge=1)
    exact_quote: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_distance_range(self) -> "GeminiClaimCandidate":
        if (
            self.claimed_distance_km is not None
            and self.claimed_distance_max_km is not None
            and self.claimed_distance_max_km < self.claimed_distance_km
        ):
            raise ValueError("claimed_distance_max_km must be >= claimed_distance_km.")
        return self


class GeminiSiteLocality(BaseModel):
    village: Optional[str] = None
    mandal: Optional[str] = None
    district: Optional[str] = None
    state: Optional[str] = None
    page: int = Field(..., ge=1)
    exact_quote: str = Field(..., min_length=1)


class GeminiExtractionOutput(BaseModel):
    project_name: Optional[str] = None
    coordinate_candidates: list[GeminiCoordinateCandidate] = Field(default_factory=list)
    site_locality: Optional[GeminiSiteLocality] = None
    claims: list[GeminiClaimCandidate] = Field(default_factory=list, max_length=25)
