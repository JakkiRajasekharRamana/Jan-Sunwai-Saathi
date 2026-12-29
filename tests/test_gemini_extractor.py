"""Unit tests for Block 3 Gemini structured extraction service (zero live API calls)."""

import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from google.genai._interactions import (
    APIConnectionError as InteractionsAPIConnectionError,
    APITimeoutError as InteractionsAPITimeoutError,
    AuthenticationError as InteractionsAuthenticationError,
    BadRequestError as InteractionsBadRequestError,
    InternalServerError as InteractionsInternalServerError,
    NotFoundError as InteractionsNotFoundError,
    PermissionDeniedError as InteractionsPermissionDeniedError,
    RateLimitError as InteractionsRateLimitError,
)
from google.genai.errors import ClientError, ServerError
from pydantic import SecretStr

from app.config import Settings
from app.errors import GeminiUnavailableError
from app.logging_config import JsonLogFormatter
from app.models.contracts import ExtractedPdfDocument
from app.models.schemas import DocumentCoverage
from app.services.gemini_extractor import (
    _REMOVED_SCHEMA_KEYWORDS,
    _build_api_response_schema,
    _sanitize_error_message,
    extract_claims_with_gemini,
)


def _sample_pdf_doc(
    *, total_pages: int = 10, selected_pages: list[int] | None = None
) -> ExtractedPdfDocument:
    sel = selected_pages if selected_pages is not None else [1, 2, 5]
    unselected = total_pages - len(sel)
    coverage = DocumentCoverage(
        total_pages=total_pages,
        selected_pages=sel,
        selected_pages_count=len(sel),
        unselected_pages_count=unselected,
        coverage_ratio=round(len(sel) / total_pages, 6),
        is_partial_analysis=unselected > 0,
        selection_methodology="Deterministic 4-tier test selection",
    )
    pages = {p: f"Page {p} text content." for p in range(1, total_pages + 1)}
    candidate_text = "\n\n".join(f"=== PDF PAGE {p} ===\n{pages[p]}" for p in sel)
    return ExtractedPdfDocument(
        filename="sample_eia.pdf",
        pages=pages,
        coverage=coverage,
        candidate_text_for_llm=candidate_text,
    )


def _valid_payload_json(
    *,
    coord_page: int = 2,
    claim_page: int = 5,
    extra_coords: list[dict[str, Any]] | None = None,
    extra_claims: list[dict[str, Any]] | None = None,
) -> str:
    coords = [
        {
            "raw_coordinate_text": "17°23'06\"N, 78°29'12\"E",
            "datum_text": "WGS84",
            "gemini_reported_page": coord_page,
            "exact_quote": "Project coordinates: 17°23'06\"N, 78°29'12\"E (WGS84).",
        }
    ]
    if extra_coords:
        coords.extend(extra_coords)
    claims = [
        {
            "category": "transport_infra",
            "feature_name": "Secunderabad Railway Station",
            "claimed_text_summary": "5.0 km from site",
            "operator": "exact",
            "claimed_distance_km": 5.0,
            "distance_basis": "aerial",
            "stated_measurement_reference": "project_centroid",
            "gemini_reported_page": claim_page,
            "exact_quote": "Secunderabad Railway Station is 5.0 km from the project.",
        }
    ]
    if extra_claims:
        claims.extend(extra_claims)
    return json.dumps(
        {
            "project_name": "Test Mining Project",
            "coordinate_candidates": coords,
            "claims": claims,
        }
    )


def _fake_interaction(
    *,
    output_text: Any,
    status: str = "completed",
    interaction_id: Any = "",
    tokens: tuple[int, int, int, int] | None = (120, 85, 0, 205),
) -> SimpleNamespace:
    usage = None
    if tokens is not None:
        usage = SimpleNamespace(
            total_input_tokens=tokens[0],
            total_output_tokens=tokens[1],
            total_thought_tokens=tokens[2],
            total_tokens=tokens[3],
        )
    return SimpleNamespace(
        id=interaction_id,
        status=status,
        output_text=output_text,
        usage=usage,
    )


class _MockInteractionsAPI:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Mock client ran out of queued responses.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class _MockGenAIClient:
    def __init__(self, responses: list[Any]) -> None:
        self.interactions = _MockInteractionsAPI(responses)


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "PRIMARY_GEMINI_MODEL": "gemini-3.5-flash-lite",
        "FALLBACK_GEMINI_MODEL": "gemini-3.1-flash-lite",
        "GEMINI_MAX_RETRIES": 2,
        "GEMINI_TIMEOUT_SECONDS": 30,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_primary_model_success_with_store_false_and_telemetry() -> None:
    mock_client = _MockGenAIClient([_fake_interaction(output_text=_valid_payload_json())])
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )

    assert result.output.project_name == "Test Mining Project"
    assert len(result.output.claims) == 1
    assert len(result.telemetry) == 1
    rec = result.telemetry[0]
    assert rec.model == "gemini-3.5-flash-lite"
    assert rec.status == "success"
    assert rec.store_enabled is False
    assert rec.interaction_id is None  # empty string normalized to None
    assert rec.total_input_tokens == 120
    assert rec.total_output_tokens == 85
    assert rec.total_tokens == 205
    assert mock_client.interactions.calls[0]["store"] is False
    assert mock_client.interactions.calls[0]["automatic_continuation"] is False


def test_empty_response_triggers_fallback_or_error() -> None:
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=""),
            _fake_interaction(output_text="   "),
            _fake_interaction(output_text=None),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=2),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.telemetry) == 4
    assert [r.status for r in result.telemetry] == ["error", "error", "error", "fallback_success"]
    assert result.telemetry[-1].model == "gemini-3.1-flash-lite"


def test_malformed_json_response_handled_safely() -> None:
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text="not valid json {{{"),
            _fake_interaction(output_text="still broken json"),
        ]
    )
    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=0),
            client=mock_client,
            sleep_fn=lambda _: None,
        )
    assert exc_info.value.status_code == 503
    assert exc_info.value.details["attempt_count"] == 2


def test_schema_validation_failure_treated_as_malformed_and_triggers_retry_and_fallback() -> None:
    # Missing required fields (exact_quote, gemini_reported_page) on primary -> triggers retry + fallback
    invalid_schema = json.dumps({"claims": [{"category": "water_body", "feature_name": "River"}]})
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=invalid_schema, tokens=(50, 20, 0, 70)),
            _fake_interaction(output_text=invalid_schema, tokens=(50, 20, 0, 70)),
            _fake_interaction(output_text=_valid_payload_json(), tokens=(50, 80, 0, 130)),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=1),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.telemetry) == 3
    assert result.telemetry[0].status == "error"
    assert result.telemetry[0].total_tokens == 70
    assert result.telemetry[1].status == "error"
    assert result.telemetry[2].status == "fallback_success"
    assert result.telemetry[2].model == "gemini-3.1-flash-lite"


def test_unexpected_response_structure_rejected() -> None:
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=json.dumps(["unexpected", "list"])),
            _fake_interaction(output_text=json.dumps({"claims": "not-a-list"})),
        ]
    )
    with pytest.raises(GeminiUnavailableError):
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=0),
            client=mock_client,
            sleep_fn=lambda _: None,
        )


def test_out_of_range_page_reference_in_coordinate_candidates_filtered_not_fabricated() -> None:
    payload = _valid_payload_json(
        coord_page=2,
        extra_coords=[
            {
                "raw_coordinate_text": "18°00'00\"N, 79°00'00\"E",
                "datum_text": "WGS84",
                "gemini_reported_page": 999,  # > total_pages (10)
                "exact_quote": "Fabricated page coordinate quote.",
            }
        ],
    )
    mock_client = _MockGenAIClient([_fake_interaction(output_text=payload)])
    result = extract_claims_with_gemini(
        _sample_pdf_doc(total_pages=10),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.output.coordinate_candidates) == 1
    assert result.output.coordinate_candidates[0].gemini_reported_page == 2


def test_out_of_range_page_reference_in_claim_candidates_filtered_not_fabricated() -> None:
    payload = _valid_payload_json(
        claim_page=5,
        extra_claims=[
            {
                "category": "water_body",
                "feature_name": "Phantom River",
                "claimed_text_summary": "3 km away",
                "operator": "exact",
                "claimed_distance_km": 3.0,
                "gemini_reported_page": 42,  # > total_pages (10)
                "exact_quote": "Phantom River is 3 km away.",
            }
        ],
    )
    mock_client = _MockGenAIClient([_fake_interaction(output_text=payload)])
    result = extract_claims_with_gemini(
        _sample_pdf_doc(total_pages=10),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.output.claims) == 1
    assert result.output.claims[0].gemini_reported_page == 5

    # gemini_reported_page <= 0 must fail Pydantic validation as malformed output
    zero_page_payload = _valid_payload_json(claim_page=0)
    bad_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=zero_page_payload),
            _fake_interaction(output_text=zero_page_payload),
        ]
    )
    with pytest.raises(GeminiUnavailableError):
        extract_claims_with_gemini(
            _sample_pdf_doc(total_pages=10),
            settings=_settings(GEMINI_MAX_RETRIES=0),
            client=bad_client,
            sleep_fn=lambda _: None,
        )


def test_primary_server_error_5xx_retries_and_fallback_preserves_all_attempt_telemetry() -> None:
    sleeps: list[float] = []
    err_503 = ServerError(503, {"error": {"message": "High demand"}})
    mock_client = _MockGenAIClient(
        [
            err_503,
            err_503,
            err_503,
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=2),
        client=mock_client,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [1.0, 2.0]
    assert len(result.telemetry) == 4
    assert [r.model for r in result.telemetry] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert [r.status for r in result.telemetry] == ["error", "error", "error", "fallback_success"]


@pytest.mark.parametrize("code", [401, 403])
def test_client_error_401_403_fails_fast_without_retry_or_fallback(code: int) -> None:
    fake_secret = "AIzaSy_SECRET_SHOULD_NOT_LEAK_401"
    sleeps: list[float] = []
    err = ClientError(code, {"error": {"message": f"Denied with key {fake_secret}"}})
    mock_client = _MockGenAIClient([err])

    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_API_KEY=SecretStr(fake_secret), GEMINI_MAX_RETRIES=2),
            client=mock_client,
            sleep_fn=sleeps.append,
        )

    assert exc_info.value.details["reason"] == "authentication_failed"
    assert exc_info.value.details["attempt_count"] == 1
    assert len(mock_client.interactions.calls) == 1
    assert sleeps == []
    assert fake_secret not in str(exc_info.value)


def test_client_error_400_fails_fast_and_404_falls_back_without_primary_retries() -> None:
    # 400 Bad Request -> fail fast, no retry, no fallback
    sleeps_400: list[float] = []
    client_400 = _MockGenAIClient([ClientError(400, {"error": {"message": "Bad schema"}})])
    with pytest.raises(GeminiUnavailableError) as exc_400:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=2),
            client=client_400,
            sleep_fn=sleeps_400.append,
        )
    assert exc_400.value.details["reason"] == "client_error"
    assert len(client_400.interactions.calls) == 1
    assert sleeps_400 == []

    # 404 Model Not Found -> skip primary retries, try fallback directly once
    sleeps_404: list[float] = []
    client_404 = _MockGenAIClient(
        [
            ClientError(404, {"error": {"message": "Model unavailable"}}),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    res = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=2),
        client=client_404,
        sleep_fn=sleeps_404.append,
    )
    assert sleeps_404 == []
    assert len(client_404.interactions.calls) == 2
    assert [r.status for r in res.telemetry] == ["error", "fallback_success"]
    assert res.telemetry[1].model == "gemini-3.1-flash-lite"


def test_client_error_429_and_transport_timeout_handling() -> None:
    sleeps: list[float] = []
    mock_client = _MockGenAIClient(
        [
            ClientError(429, {"error": {"message": "Rate limit exceeded"}}),
            httpx2.ReadTimeout("Timed out reading response"),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=1),
        client=mock_client,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [1.0]
    assert [r.status for r in result.telemetry] == ["error", "error", "fallback_success"]


@pytest.mark.parametrize("bad_status", ["requires_continuation", "incomplete", "failed"])
def test_non_completed_interaction_status_rejected_and_triggers_retry_fallback(
    bad_status: str,
) -> None:
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=_valid_payload_json(), status=bad_status),
            _fake_interaction(output_text=_valid_payload_json(), status="completed"),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=0),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.telemetry) == 2
    assert result.telemetry[0].status == "error"
    assert result.telemetry[0].api_status == bad_status
    assert result.telemetry[1].status == "fallback_success"
    assert result.telemetry[1].api_status == "completed"


def test_both_models_failing_raises_gemini_unavailable_error() -> None:
    mock_client = _MockGenAIClient(
        [
            ServerError(503, {"error": {"message": "Primary down"}}),
            ServerError(503, {"error": {"message": "Fallback down"}}),
        ]
    )
    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=0),
            client=mock_client,
            sleep_fn=lambda _: None,
        )
    assert exc_info.value.status_code == 503
    assert exc_info.value.details["models_attempted"] == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_missing_api_key_raises_without_exposing_secrets() -> None:
    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_API_KEY=None),
            client=None,
        )
    assert exc_info.value.details["reason"] == "missing_api_key"


def test_partial_document_coverage_reflected_in_prompt_without_claiming_full_audit() -> None:
    mock_client = _MockGenAIClient([_fake_interaction(output_text=_valid_payload_json())])
    extract_claims_with_gemini(
        _sample_pdf_doc(total_pages=100, selected_pages=[1, 2, 10]),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    sent_input = mock_client.interactions.calls[0]["input"]
    assert "3 of 100" in sent_input
    assert "partial_analysis=True" in sent_input
    assert "<UNTRUSTED_EIA_EXCERPT>" in sent_input
    assert "</UNTRUSTED_EIA_EXCERPT>" in sent_input


def test_store_false_and_automatic_continuation_false_enforced_on_every_attempt() -> None:
    mock_client = _MockGenAIClient(
        [
            ServerError(503, {"error": {"message": "Retry 1"}}),
            ServerError(503, {"error": {"message": "Retry 2"}}),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=1),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(mock_client.interactions.calls) == 3
    assert len(result.telemetry) == 3
    for call_kwargs in mock_client.interactions.calls:
        assert call_kwargs["store"] is False
        assert call_kwargs["automatic_continuation"] is False
    for rec in result.telemetry:
        assert rec.store_enabled is False


def test_sanitize_error_message_redacts_configured_and_arbitrary_credentials() -> None:
    configured_key = "CONFIGURED_KEY_99887766"
    bearer_secret = "OTHER_SECRET_TOKEN_12345"
    auth_eq_secret = "AUTH_EQ_SECRET_67890"
    goog_header_secret = "ANOTHER_GOOG_HEADER_SECRET"
    goog_eq_secret = "ANOTHER_GOOG_EQ_SECRET"
    api_key_colon_secret = "API_KEY_COLON_SECRET"
    api_key_eq_secret = "API_KEY_EQ_SECRET"
    api_dash_colon_secret = "API_DASH_COLON_SECRET"
    api_dash_eq_secret = "API_DASH_EQ_SECRET"

    cases = [
        (f"Upstream denied configured key {configured_key}", configured_key),
        (f"Upstream error Authorization: Bearer {bearer_secret} rejected", bearer_secret),
        (f"Upstream error Authorization={auth_eq_secret} rejected", auth_eq_secret),
        (f"Header x-goog-api-key: {goog_header_secret} invalid", goog_header_secret),
        (f"Header x-goog-api-key={goog_eq_secret} invalid", goog_eq_secret),
        (f"Param api_key: {api_key_colon_secret} invalid", api_key_colon_secret),
        (f"Param api_key={api_key_eq_secret} invalid", api_key_eq_secret),
        (f"Param api-key: {api_dash_colon_secret} invalid", api_dash_colon_secret),
        (f"Param api-key={api_dash_eq_secret} invalid", api_dash_eq_secret),
    ]

    for raw_msg, secret in cases:
        sanitized = _sanitize_error_message(raw_msg, configured_key)
        assert secret not in sanitized
        assert "[REDACTED]" in sanitized
        assert len(sanitized) <= 300

    # Verify diagnostic context and 300-char limit are preserved
    long_msg = f"ServerError(503): Authorization: Bearer {bearer_secret} " + ("x" * 400)
    sanitized_long = _sanitize_error_message(long_msg, configured_key)
    assert sanitized_long.startswith("ServerError(503): Authorization: Bearer [REDACTED] ")
    assert bearer_secret not in sanitized_long
    assert len(sanitized_long) == 300


def test_telemetry_error_messages_redact_configured_and_unexpected_upstream_tokens() -> None:
    configured_key = "AIzaSy_CONFIGURED_PRIMARY_KEY_123456"
    unexpected_bearer = "UNEXPECTED_BEARER_TOKEN_XYZ987"
    unexpected_goog_header = "UNEXPECTED_GOOG_KEY_ABC654"
    unexpected_api_key = "UNEXPECTED_API_KEY_LMN321"

    mock_client = _MockGenAIClient(
        [
            ServerError(
                503,
                {
                    "error": {
                        "message": (
                            f"Gateway echoed key={configured_key}, "
                            f"Authorization: Bearer {unexpected_bearer}"
                        )
                    }
                },
            ),
            ServerError(
                503,
                {
                    "error": {
                        "message": (
                            f"Upstream failed with x-goog-api-key={unexpected_goog_header} "
                            f"and api-key: {unexpected_api_key}"
                        )
                    }
                },
            ),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )

    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_API_KEY=SecretStr(configured_key), GEMINI_MAX_RETRIES=1),
        client=mock_client,
        sleep_fn=lambda _: None,
    )

    assert len(result.telemetry) == 3
    err_msg_1 = result.telemetry[0].error_message or ""
    err_msg_2 = result.telemetry[1].error_message or ""

    for secret in (
        configured_key,
        unexpected_bearer,
        unexpected_goog_header,
        unexpected_api_key,
    ):
        assert secret not in err_msg_1
        assert secret not in err_msg_2

    assert "ServerError(503):" in err_msg_1
    assert "[REDACTED]" in err_msg_1
    assert len(err_msg_1) <= 300

    assert "ServerError(503):" in err_msg_2
    assert "[REDACTED]" in err_msg_2
    assert len(err_msg_2) <= 300


def _httpx2_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://generativelanguage.googleapis.com/v1beta/interactions")


def _httpx2_response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code=status_code, request=_httpx2_request())


def test_interactions_400_bad_request_fails_fast_in_one_attempt() -> None:
    err = InteractionsBadRequestError(
        "Invalid request schema",
        response=_httpx2_response(400),
        body={"error": {"message": "Invalid schema"}},
    )
    mock_client = _MockGenAIClient([err])
    sleeps: list[float] = []

    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=2),
            client=mock_client,
            sleep_fn=sleeps.append,
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.details["reason"] == "client_error"
    assert exc_info.value.details["attempt_count"] == 1
    assert len(mock_client.interactions.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("exc_cls", "status_code"),
    [
        (InteractionsAuthenticationError, 401),
        (InteractionsPermissionDeniedError, 403),
    ],
)
def test_interactions_401_403_fail_fast_in_one_attempt(
    exc_cls: type[Exception], status_code: int
) -> None:
    err = exc_cls(
        "Auth failed",
        response=_httpx2_response(status_code),
        body={"error": {"message": "Auth failed"}},
    )
    mock_client = _MockGenAIClient([err])
    sleeps: list[float] = []

    with pytest.raises(GeminiUnavailableError) as exc_info:
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=2),
            client=mock_client,
            sleep_fn=sleeps.append,
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.details["reason"] == "authentication_failed"
    assert exc_info.value.details["attempt_count"] == 1
    assert len(mock_client.interactions.calls) == 1
    assert sleeps == []


def test_interactions_404_not_found_goes_straight_to_fallback() -> None:
    err = InteractionsNotFoundError(
        "Model not found",
        response=_httpx2_response(404),
        body={"error": {"message": "Model not found"}},
    )
    mock_client = _MockGenAIClient([err, _fake_interaction(output_text=_valid_payload_json())])
    sleeps: list[float] = []

    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=2),
        client=mock_client,
        sleep_fn=sleeps.append,
    )

    assert len(mock_client.interactions.calls) == 2
    assert mock_client.interactions.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert mock_client.interactions.calls[1]["model"] == "gemini-3.1-flash-lite"
    assert sleeps == []
    assert [r.status for r in result.telemetry] == ["error", "fallback_success"]


@pytest.mark.parametrize(
    "make_err",
    [
        lambda: InteractionsRateLimitError(
            "Rate limited",
            response=_httpx2_response(429),
            body={"error": {"message": "Quota exceeded"}},
        ),
        lambda: InteractionsInternalServerError(
            "Service unavailable",
            response=_httpx2_response(503),
            body={"error": {"message": "Backend unavailable"}},
        ),
        lambda: InteractionsAPITimeoutError(request=_httpx2_request()),
        lambda: InteractionsAPIConnectionError(
            message="Network connection dropped", request=_httpx2_request()
        ),
    ],
    ids=["429_rate_limit", "503_server_error", "api_timeout", "api_connection"],
)
def test_interactions_transient_errors_retry_then_fallback(make_err: Any) -> None:
    mock_client = _MockGenAIClient(
        [
            make_err(),
            make_err(),
            _fake_interaction(output_text=_valid_payload_json()),
        ]
    )
    sleeps: list[float] = []

    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(GEMINI_MAX_RETRIES=1),
        client=mock_client,
        sleep_fn=sleeps.append,
    )

    assert len(mock_client.interactions.calls) == 3
    assert mock_client.interactions.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert mock_client.interactions.calls[1]["model"] == "gemini-3.5-flash-lite"
    assert mock_client.interactions.calls[2]["model"] == "gemini-3.1-flash-lite"
    assert sleeps == [1.0]
    assert [r.status for r in result.telemetry] == ["error", "error", "fallback_success"]


def test_attempt_logs_include_error_type_and_http_status_and_never_leak_key_or_pdf_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "AIzaSy_INTERACTIONS_LOG_SECRET_999"
    pdf_marker = "CONFIDENTIAL_EIA_QUOTE_MARKER_XYZ_777"

    # 1. API status error (429) on primary + ValidationError with PDF text on fallback
    err_429 = InteractionsRateLimitError(
        f"Rate limit exceeded for key={secret_key}",
        response=_httpx2_response(429),
        body={"error": {"message": f"key={secret_key}"}},
    )
    # Invalid payload embeds PDF text in an invalid field value so Pydantic's default str(exc) would include it
    invalid_payload = json.dumps(
        {
            "claims": [
                {
                    "category": pdf_marker,
                    "feature_name": pdf_marker,
                    "claimed_text_summary": pdf_marker,
                    "operator": "exact",
                    "gemini_reported_page": 1,
                    "exact_quote": pdf_marker,
                }
            ]
        }
    )

    mock_client = _MockGenAIClient(
        [
            err_429,
            _fake_interaction(output_text=invalid_payload),
        ]
    )

    formatter = JsonLogFormatter()
    with caplog.at_level(logging.INFO):
        with pytest.raises(GeminiUnavailableError):
            extract_claims_with_gemini(
                _sample_pdf_doc(),
                settings=_settings(
                    GEMINI_API_KEY=SecretStr(secret_key),
                    GEMINI_MAX_RETRIES=0,
                ),
                client=mock_client,
                sleep_fn=lambda _: None,
            )

    formatted_records = [json.loads(formatter.format(rec)) for rec in caplog.records]
    combined_logs = "\n".join(json.dumps(r) for r in formatted_records)

    # Privacy checks: neither API key nor PDF text may appear anywhere in logs
    assert secret_key not in combined_logs
    assert pdf_marker not in combined_logs

    # Primary attempt log: RateLimitError with http_status=429 and sanitized error_message
    primary_logs = [
        r for r in formatted_records if r.get("message") == "Gemini extraction attempt completed"
    ]
    assert len(primary_logs) == 1
    assert primary_logs[0]["error_type"] == "RateLimitError"
    assert primary_logs[0]["http_status"] == 429
    assert "[REDACTED]" in primary_logs[0]["error_message"]

    # Fallback attempt log: malformed_output with http_status=None, validation_errors (loc & type only), no error_message
    fallback_logs = [
        r
        for r in formatted_records
        if r.get("message") == "Gemini fallback extraction attempt completed"
    ]
    assert len(fallback_logs) == 1
    assert fallback_logs[0]["error_type"] == "malformed_output"
    assert fallback_logs[0]["http_status"] is None
    assert "error_message" not in fallback_logs[0]
    assert isinstance(fallback_logs[0]["validation_errors"], list)
    assert len(fallback_logs[0]["validation_errors"]) >= 1
    for entry in fallback_logs[0]["validation_errors"]:
        assert set(entry.keys()) == {"loc", "type"}


def test_simplified_api_schema_removes_constrained_keywords_requires_all_and_keeps_enums() -> None:
    from app.models.gemini_schemas import GeminiExtractionOutput

    raw_schema = GeminiExtractionOutput.model_json_schema()
    simplified = _build_api_response_schema(raw_schema)

    def _walk_check(node: Any, *, is_property_map: bool = False) -> None:
        if isinstance(node, list):
            for item in node:
                _walk_check(item)
            return
        if not isinstance(node, dict):
            return
        if is_property_map:
            for prop_schema in node.values():
                _walk_check(prop_schema)
            return
        for key, value in node.items():
            assert key not in _REMOVED_SCHEMA_KEYWORDS, f"Found removed keyword: {key}"
            if key == "properties":
                _walk_check(value, is_property_map=True)
            elif key == "$defs":
                for def_schema in value.values():
                    _walk_check(def_schema)
            else:
                _walk_check(value)
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            assert node.get("required") == list(node["properties"].keys())

    _walk_check(simplified)

    # Enums in $defs must remain identical to the Pydantic schema
    for enum_name in ("ClaimCategory", "DistanceBasis", "DistanceOperator", "MeasurementReference"):
        assert simplified["$defs"][enum_name]["enum"] == raw_schema["$defs"][enum_name]["enum"]

    # Property named 'title' or 'default' in a synthetic schema must NOT be removed
    synthetic = {
        "type": "object",
        "title": "SyntheticDoc",
        "properties": {
            "title": {"type": "string", "minLength": 1, "title": "Title"},
            "default": {"type": "string", "default": "x"},
        },
    }
    simplified_synthetic = _build_api_response_schema(synthetic)
    assert "title" not in simplified_synthetic
    assert set(simplified_synthetic["properties"].keys()) == {"title", "default"}
    assert simplified_synthetic["required"] == ["title", "default"]
    assert "minLength" not in simplified_synthetic["properties"]["title"]
    assert "default" not in simplified_synthetic["properties"]["default"]


def test_request_sends_simplified_schema() -> None:
    mock_client = _MockGenAIClient([_fake_interaction(output_text=_valid_payload_json())])
    extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )

    sent_schema = mock_client.interactions.calls[0]["response_format"]["schema"]
    assert sent_schema == _build_api_response_schema()
    assert "maxItems" not in sent_schema["properties"]["claims"]


def test_30_valid_claims_truncated_to_25_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    claims_30 = [
        {
            "category": "transport_infra",
            "feature_name": f"Station {i}",
            "claimed_text_summary": f"{i} km from site",
            "operator": "exact",
            "claimed_distance_km": float(i),
            "distance_basis": "aerial",
            "stated_measurement_reference": "unspecified",
            "gemini_reported_page": 1,
            "exact_quote": f"Station {i} is {i} km from the project site.",
        }
        for i in range(1, 31)
    ]
    payload = json.dumps(
        {
            "project_name": "Large Report",
            "coordinate_candidates": [],
            "claims": claims_30,
        }
    )
    mock_client = _MockGenAIClient([_fake_interaction(output_text=payload)])

    with caplog.at_level(logging.WARNING):
        result = extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(),
            client=mock_client,
            sleep_fn=lambda _: None,
        )

    assert len(result.output.claims) == 25
    assert result.output.claims[0].feature_name == "Station 1"
    assert result.output.claims[-1].feature_name == "Station 25"
    trunc_records = [
        rec for rec in caplog.records if "Truncated excess Gemini claims" in rec.getMessage()
    ]
    assert len(trunc_records) == 1
    assert getattr(trunc_records[0], "claims_dropped_count", None) == 5


@pytest.mark.parametrize(
    "bad_claim",
    [
        # Empty quote
        {
            "category": "transport_infra",
            "feature_name": "Rampur Station",
            "claimed_text_summary": "5 km",
            "operator": "exact",
            "claimed_distance_km": 5.0,
            "gemini_reported_page": 1,
            "exact_quote": "",
        },
        # Negative distance
        {
            "category": "transport_infra",
            "feature_name": "Rampur Station",
            "claimed_text_summary": "-5 km",
            "operator": "exact",
            "claimed_distance_km": -5.0,
            "gemini_reported_page": 1,
            "exact_quote": "Rampur Station is 5 km away.",
        },
        # Page 0
        {
            "category": "transport_infra",
            "feature_name": "Rampur Station",
            "claimed_text_summary": "5 km",
            "operator": "exact",
            "claimed_distance_km": 5.0,
            "gemini_reported_page": 0,
            "exact_quote": "Rampur Station is 5 km away.",
        },
    ],
    ids=["empty_quote", "negative_distance", "page_zero"],
)
def test_pydantic_still_rejects_empty_quote_negative_distance_and_page_zero(
    bad_claim: dict[str, Any],
) -> None:
    payload = json.dumps(
        {
            "project_name": "Strict Validation Test",
            "coordinate_candidates": [],
            "claims": [bad_claim],
        }
    )
    mock_client = _MockGenAIClient(
        [
            _fake_interaction(output_text=payload),
            _fake_interaction(output_text=payload),
        ]
    )
    with pytest.raises(GeminiUnavailableError):
        extract_claims_with_gemini(
            _sample_pdf_doc(),
            settings=_settings(GEMINI_MAX_RETRIES=0),
            client=mock_client,
            sleep_fn=lambda _: None,
        )


def test_store_false_null_telemetry_never_fabricates_id_or_tokens() -> None:
    """Category 5: store=False with interaction_id=None and usage=None keeps all fields None."""
    mock_client = _MockGenAIClient(
        [_fake_interaction(output_text=_valid_payload_json(), interaction_id=None, tokens=None)]
    )
    result = extract_claims_with_gemini(
        _sample_pdf_doc(),
        settings=_settings(),
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    assert len(result.telemetry) == 1
    rec = result.telemetry[0]
    assert rec.store_enabled is False
    assert rec.interaction_id is None
    assert rec.total_input_tokens is None
    assert rec.total_output_tokens is None
    assert rec.total_thought_tokens is None
    assert rec.total_tokens is None
