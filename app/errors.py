"""Typed application exceptions and uniform FastAPI JSON error handlers."""

import logging
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.models.schemas import ErrorResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base structured application error mapped directly to ErrorResponse."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details or {}


class PdfValidationError(AppError):
    """Raised when an uploaded file is malformed, encrypted, or not a valid PDF."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(
            status_code=400,
            error_code="INVALID_PDF",
            message=message,
            details=details,
        )


class PayloadTooLargeError(AppError):
    """Raised when an uploaded PDF exceeds the configured maximum upload size."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(
            status_code=413,
            error_code="PAYLOAD_TOO_LARGE",
            message=message,
            details=details,
        )


class ScannedPdfError(AppError):
    """Raised when an uploaded PDF lacks an extractable text layer."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(
            status_code=422,
            error_code="SCANNED_PDF_UNSUPPORTED",
            message=message,
            details=details,
        )


class RateLimitExceededError(AppError):
    """Raised when a client exceeds the configured request rate limit."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(
            status_code=429,
            error_code="RATE_LIMIT_EXCEEDED",
            message=message,
            details=details,
        )


class GeminiUnavailableError(AppError):
    """Raised when all configured Gemini API extraction calls fail."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(
            status_code=503,
            error_code="GEMINI_API_UNAVAILABLE",
            message=message,
            details=details,
        )


def _get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    return str(req_id) if req_id else str(uuid.uuid4())


def register_exception_handlers(app: FastAPI) -> None:
    """Attach uniform JSON error handlers without leaking secrets or stack traces."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.warning(
            "Application error",
            extra={
                "request_id": request_id,
                "error_code": exc.error_code,
                "status_code": exc.status_code,
            },
        )
        body = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            request_id=request_id,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = _get_request_id(request)
        raw_errors = exc.errors()
        sanitized_errors = [
            {
                "loc": [
                    item if isinstance(item, (str, int)) else str(item)
                    for item in err.get("loc", ())
                ],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in raw_errors
        ]
        logger.warning(
            "Request validation error",
            extra={"request_id": request_id, "error_count": len(sanitized_errors)},
        )
        body = ErrorResponse(
            error_code="REQUEST_VALIDATION_ERROR",
            message="Request validation failed.",
            request_id=request_id,
            details={"errors": sanitized_errors},
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.error(
            "Unhandled server error",
            extra={"request_id": request_id, "error_type": type(exc).__name__},
        )
        body = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
            details={},
        )
        return JSONResponse(status_code=500, content=body.model_dump())
