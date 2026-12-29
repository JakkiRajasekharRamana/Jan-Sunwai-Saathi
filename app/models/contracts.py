"""Typed internal data contracts between future processing pipeline stages."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from app.models.gemini_schemas import GeminiExtractionOutput
from app.models.schemas import (
    DocumentCoverage,
    GeminiCallTelemetry,
    GeometryFidelity,
    LatLng,
    SourceTier,
)


class ExtractedPdfDocument(BaseModel):
    """Contract emitted by PDF ingestion (Block 2) to Gemini extractor & Quote Gate."""

    filename: str
    pages: dict[int, str]
    coverage: DocumentCoverage
    candidate_text_for_llm: str
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_page_keys(self) -> "ExtractedPdfDocument":
        if any(page_num < 1 for page_num in self.pages):
            raise ValueError("pages keys must be 1-indexed positive integers.")
        return self


class GeminiExtractionResult(BaseModel):
    """Contract emitted by Gemini extraction (Block 3) to Quote Gate."""

    output: GeminiExtractionOutput
    telemetry: list[GeminiCallTelemetry] = Field(default_factory=list)


class QuoteVerificationResult(BaseModel):
    """Frozen contract emitted by deterministic Quote Gate (Block 4) preserving page mismatches."""

    model_config = ConfigDict(frozen=True)

    gemini_reported_page: Optional[StrictInt] = None
    matched_pdf_page: Optional[StrictInt] = Field(default=None, ge=1)
    quote_verified: StrictBool
    quote_match_method: Literal["exact", "normalized", "adjacent_page_normalized", "failed"]
    page_mismatch: bool = False
    page_mismatch_warning: Optional[str] = None
    context_snippet: Optional[str] = None

    @model_validator(mode="after")
    def validate_quote_result(self) -> "QuoteVerificationResult":
        is_valid_reported_page = (
            self.gemini_reported_page is not None
            and isinstance(self.gemini_reported_page, int)
            and not isinstance(self.gemini_reported_page, bool)
            and self.gemini_reported_page >= 1
        )

        # Validate gemini_reported_page first before any page arithmetic
        if self.quote_verified and not is_valid_reported_page:
            raise ValueError(
                "gemini_reported_page must be a strict integer >= 1 when quote_verified is True."
            )

        if not is_valid_reported_page:
            if (
                self.quote_verified
                or self.matched_pdf_page is not None
                or self.page_mismatch
                or self.quote_match_method != "failed"
                or self.page_mismatch_warning is not None
                or self.context_snippet is not None
            ):
                raise ValueError(
                    "Missing or invalid gemini_reported_page is only allowed on failed results."
                )
            return self

        if not self.quote_verified:
            if self.matched_pdf_page is not None:
                raise ValueError(
                    "matched_pdf_page must be None when quote_verified is False."
                )
            if self.quote_match_method != "failed":
                raise ValueError(
                    "quote_match_method must be 'failed' when quote_verified is False."
                )
            if self.page_mismatch:
                raise ValueError(
                    "page_mismatch must be False when quote_verified is False."
                )
            if self.page_mismatch_warning is not None:
                raise ValueError(
                    "page_mismatch_warning must be None when quote_verified is False."
                )
            if self.context_snippet is not None:
                raise ValueError(
                    "context_snippet must be None when quote_verified is False."
                )
            return self

        if self.matched_pdf_page is None:
            raise ValueError(
                "matched_pdf_page must be provided when quote_verified is True."
            )
        if self.quote_match_method == "failed":
            raise ValueError(
                "quote_match_method cannot be 'failed' when quote_verified is True."
            )
        if self.quote_match_method in ("exact", "normalized"):
            if self.matched_pdf_page != self.gemini_reported_page:
                raise ValueError(
                    "matched_pdf_page must equal gemini_reported_page for exact/normalized matches."
                )
        elif self.quote_match_method == "adjacent_page_normalized":
            if abs(self.matched_pdf_page - self.gemini_reported_page) != 1:
                raise ValueError(
                    "adjacent_page_normalized requires abs(matched_pdf_page - gemini_reported_page) == 1."
                )

        expected_mismatch = self.matched_pdf_page != self.gemini_reported_page
        if self.page_mismatch != expected_mismatch:
            raise ValueError(
                "page_mismatch must match whether matched_pdf_page differs from gemini_reported_page."
            )

        if self.page_mismatch:
            if not self.page_mismatch_warning or not self.page_mismatch_warning.strip():
                raise ValueError(
                    "page_mismatch_warning is required when page_mismatch is True."
                )
        else:
            if self.page_mismatch_warning is not None:
                raise ValueError(
                    "page_mismatch_warning must be None when page_mismatch is False."
                )

        return self


class ResolvedFeatureCandidate(BaseModel):
    """Contract emitted by Geo-Resolver (Block 6) to direct Karney distance calculator."""

    source_name: str
    source_tier: SourceTier
    geometry_fidelity: GeometryFidelity
    source_completeness: Literal["complete_register", "incomplete_or_crowdsourced"]
    feature_matched_name: str
    geometry_type: Literal["point", "line", "polygon"]
    point: Optional[LatLng] = None
    geometry_coords: list[list[LatLng]] = Field(default_factory=list)
    feature_kind: Optional[Literal["point", "road", "area", "river", "grounds_centre"]] = None
    spelling_matched_name: Optional[str] = None
    feature_type_label: Optional[str] = None
    source_url: Optional[str] = None
    retrieved_at_utc: str
    limitations: str = ""


class ClaimResolutionResult(BaseModel):
    """Frozen per-claim Geo-Resolver output contract (Block 6)."""

    model_config = ConfigDict(frozen=True)

    status: Literal["found", "not_found", "osm_unavailable", "skipped"]
    candidates: list[ResolvedFeatureCandidate] = Field(default_factory=list)
    searched_radius_km: Optional[float] = Field(default=None, gt=0.0)
    message: Optional[str] = None

    @model_validator(mode="after")
    def validate_resolution_invariants(self) -> "ClaimResolutionResult":
        if self.status == "found":
            if len(self.candidates) < 1:
                raise ValueError("status='found' requires at least one candidate.")
        else:
            if len(self.candidates) != 0:
                raise ValueError(f"status={self.status!r} requires zero candidates.")

        if self.status in ("osm_unavailable", "skipped", "not_found"):
            if not self.message or not self.message.strip():
                raise ValueError(f"status={self.status!r} requires a non-empty message.")

        if self.status == "not_found":
            if self.searched_radius_km is None:
                raise ValueError("status='not_found' requires searched_radius_km.")

        return self
