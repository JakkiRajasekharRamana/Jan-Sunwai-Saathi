"""Tests for configuration defaults, SecretStr redaction, and non-configurable store=False."""

import json
import logging

import pytest

from app.config import GEMINI_STORE_ENABLED, Settings
from app.logging_config import JsonLogFormatter, configure_logging


def test_default_verified_models_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRIMARY_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("FALLBACK_GEMINI_MODEL", raising=False)
    cfg = Settings(_env_file=None)
    assert cfg.primary_gemini_model == "gemini-3.5-flash-lite"
    assert cfg.fallback_gemini_model == "gemini-3.1-flash-lite"
    assert cfg.max_upload_mb == 30
    assert cfg.max_pdf_pages == 500
    assert cfg.max_candidate_pages == 40
    assert cfg.max_claims_per_report == 25


def test_store_enabled_is_non_configurable_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_STORE_ENABLED", "true")
    cfg = Settings(_env_file=None)
    assert GEMINI_STORE_ENABLED is False
    assert cfg.gemini_store_enabled is False


def test_gemini_api_key_is_masked_by_secret_str(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_secret = "AIzaSy_FAKE_TEST_SECRET_VALUE_DO_NOT_LEAK"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    cfg = Settings(_env_file=None)
    assert cfg.gemini_api_key is not None
    assert fake_secret not in repr(cfg)
    assert fake_secret not in str(cfg.gemini_api_key)
    assert "**********" in str(cfg.gemini_api_key)


def test_json_log_formatter_redacts_sensitive_fields() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Testing redaction",
        args=(),
        exc_info=None,
    )
    record.gemini_api_key = "SHOULD_NEVER_APPEAR"
    record.request_id = "req-123"
    rendered = formatter.format(record)
    parsed = json.loads(rendered)
    assert parsed["severity"] == "INFO"
    assert parsed["request_id"] == "req-123"
    assert parsed["gemini_api_key"] == "[REDACTED]"
    assert "SHOULD_NEVER_APPEAR" not in rendered


def test_configure_logging_silences_httpx_info_logs_even_at_debug() -> None:
    for level in ("INFO", "DEBUG"):
        configure_logging(level)
        for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
            assert not logging.getLogger(name).isEnabledFor(logging.INFO)
