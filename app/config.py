"""Application configuration and non-configurable privacy invariants."""

from functools import lru_cache
from typing import Final, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import APP_NAME, APP_VERSION

# Hard privacy invariant: store=False is enforced on every Gemini Interactions API call
# and MUST NOT be made user-configurable.
GEMINI_STORE_ENABLED: Final[bool] = False


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = APP_NAME
    app_version: str = APP_VERSION

    # Secret API key — wrapped in SecretStr so it is masked in repr/str/logs.
    gemini_api_key: Optional[SecretStr] = Field(default=None, alias="GEMINI_API_KEY")

    # Verified Gemini models (Block 0B live verification)
    primary_gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="PRIMARY_GEMINI_MODEL",
        min_length=1,
    )
    fallback_gemini_model: str = Field(
        default="gemini-3.1-flash-lite",
        alias="FALLBACK_GEMINI_MODEL",
        min_length=1,
    )
    gemini_timeout_seconds: int = Field(
        default=30,
        alias="GEMINI_TIMEOUT_SECONDS",
        ge=5,
        le=120,
    )
    gemini_max_retries: int = Field(
        default=2,
        alias="GEMINI_MAX_RETRIES",
        ge=0,
        le=5,
    )

    # PDF & candidate-selection limits (under Cloud Run's 32 MiB HTTP/1 limit)
    max_upload_mb: int = Field(default=30, alias="MAX_UPLOAD_MB", ge=1, le=30)
    max_pdf_pages: int = Field(default=500, alias="MAX_PDF_PAGES", ge=1, le=1000)
    max_candidate_pages: int = Field(default=40, alias="MAX_CANDIDATE_PAGES", ge=1, le=100)
    max_candidate_chars: int = Field(default=120_000, alias="MAX_CANDIDATE_CHARS", ge=1_000)
    max_claims_per_report: int = Field(default=25, alias="MAX_CLAIMS_PER_REPORT", ge=1, le=50)

    # Browser-only Maps JavaScript API key (HTTP-referrer restricted; P1)
    google_maps_js_api_key: Optional[str] = Field(
        default=None,
        alias="GOOGLE_MAPS_JS_API_KEY",
    )

    # Operational settings
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    rate_limit_per_hour: int = Field(default=10, alias="RATE_LIMIT_PER_HOUR", ge=1)

    @property
    def gemini_store_enabled(self) -> bool:
        """Always False; server-side Gemini storage is permanently disabled."""
        return GEMINI_STORE_ENABLED

    @property
    def maps_js_configured(self) -> bool:
        """Return True when a non-empty Maps JavaScript API key is configured."""
        return bool(self.google_maps_js_api_key and self.google_maps_js_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
