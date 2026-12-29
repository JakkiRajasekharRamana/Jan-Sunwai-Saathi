"""FastAPI application wiring, static UI serving, /api/analyze, and /api/analyze/stream."""

from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid
from typing import Any, Callable, Iterator, Optional

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.errors import (
    AppError,
    PayloadTooLargeError,
    PdfValidationError,
    register_exception_handlers,
)
from app.logging_config import configure_logging
from app.models.schemas import AnalysisResponse, ErrorResponse, PublicConfigResponse
from app.services.pdf_processor import validate_pdf_bytes
from app.services.pipeline import analyze_pdf

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_STATIC_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' blob: https://tile.openstreetmap.org; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
_READ_CHUNK_BYTES = 1024 * 1024
_ANALYZE_PATHS = frozenset({"/api/analyze", "/api/analyze/stream"})
_STREAM_PING_INTERVAL_SECONDS = 10.0
_RATE_LIMIT_WINDOW_SECONDS = 3600.0
_RATE_LIMIT_MESSAGE = (
    "Too many reports checked from this connection. "
    "Please try again later, or watch a recorded check."
)


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory 1-hour sliding-window rate limiter that forgets old clients."""

    def __init__(
        self,
        max_requests: int,
        *,
        window_seconds: float = _RATE_LIMIT_WINDOW_SECONDS,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max(1, max_requests)
        self._window_seconds = window_seconds
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check_and_record(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = self._clock_fn()
        cutoff = now - self._window_seconds
        with self._lock:
            # Prune expired timestamps and forget stale clients
            stale_keys: list[str] = []
            for key, dq in self._buckets.items():
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if not dq:
                    stale_keys.append(key)
            for key in stale_keys:
                self._buckets.pop(key, None)

            dq = self._buckets.get(client_key)
            if dq is None:
                dq = deque()
                self._buckets[client_key] = dq

            if len(dq) >= self._max_requests:
                retry_after = max(1, int(math.ceil(dq[0] + self._window_seconds - now)))
                return False, retry_after

            dq.append(now)
            return True, 0


def _resolve_client_ip(request: Request) -> str:
    """Use the LAST X-Forwarded-For entry ONLY when Cloud Run's K_SERVICE is set; else request.client.host."""
    if os.environ.get("K_SERVICE"):
        xff = request.headers.get("x-forwarded-for")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _read_and_validate_upload(
    file: UploadFile,
    *,
    max_upload_mb: int,
    max_upload_bytes: int,
    check_pdf_header: bool = False,
) -> tuple[bytes, Optional[str]]:
    """Read upload with a strict bounded size limit and always close the underlying file."""
    chunks: list[bytes] = []
    total_read = 0
    read_limit = max_upload_bytes + 1
    try:
        while total_read < read_limit:
            to_read = min(_READ_CHUNK_BYTES, read_limit - total_read)
            chunk = file.file.read(to_read)
            if not chunk:
                break
            chunks.append(chunk)
            total_read += len(chunk)
    finally:
        file.file.close()

    if total_read == 0:
        raise PdfValidationError("Uploaded file is empty.")

    if total_read > max_upload_bytes:
        raise PayloadTooLargeError(
            f"Uploaded PDF exceeds the maximum allowed size of {max_upload_mb} MB.",
            details={
                "max_upload_mb": max_upload_mb,
                "max_upload_bytes": max_upload_bytes,
            },
        )

    pdf_bytes = b"".join(chunks)
    if check_pdf_header:
        validate_pdf_bytes(pdf_bytes, max_upload_bytes=max_upload_bytes)
    return pdf_bytes, file.filename


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    max_upload_bytes = cfg.max_upload_mb * 1024 * 1024
    # Allow 1 MB overhead for multipart headers/boundaries before form parsing.
    max_content_length_bytes = (cfg.max_upload_mb + 1) * 1024 * 1024
    rate_limiter = _SlidingWindowRateLimiter(cfg.rate_limit_per_hour)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url="/docs",
        redoc_url=None,
    )

    register_exception_handlers(app)

    @app.middleware("http")
    async def request_context_and_security_headers(
        request: Request, call_next: Callable
    ) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        path = request.url.path

        # Rate limit & size limit checks BEFORE multipart parsing / reading the upload.
        if path in _ANALYZE_PATHS and request.method.upper() == "POST":
            client_ip = _resolve_client_ip(request)
            allowed, retry_after = rate_limiter.check_and_record(client_ip)
            if not allowed:
                body = ErrorResponse(
                    error_code="RATE_LIMITED",
                    message=_RATE_LIMIT_MESSAGE,
                    request_id=request_id,
                    details={"retry_after_seconds": retry_after},
                )
                return JSONResponse(
                    status_code=429,
                    content=body.model_dump(),
                    headers={
                        "X-Request-ID": request_id,
                        "Cache-Control": "no-store",
                        "Retry-After": str(retry_after),
                    },
                )

            raw_content_length = request.headers.get("content-length")
            if raw_content_length is not None:
                try:
                    content_length = int(raw_content_length.strip())
                except ValueError:
                    content_length = -1
                if content_length > max_content_length_bytes:
                    body = ErrorResponse(
                        error_code="PAYLOAD_TOO_LARGE",
                        message=(
                            f"Uploaded file exceeds the maximum allowed size of "
                            f"{cfg.max_upload_mb} MB."
                        ),
                        request_id=request_id,
                        details={
                            "content_length": content_length,
                            "max_upload_mb": cfg.max_upload_mb,
                        },
                    )
                    return JSONResponse(
                        status_code=413,
                        content=body.model_dump(),
                        headers={
                            "X-Request-ID": request_id,
                            "Cache-Control": "no-store",
                        },
                    )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        if path in _ANALYZE_PATHS:
            response.headers["Cache-Control"] = "no-store"
        elif path == "/" or path == "/static" or path.startswith("/static/"):
            response.headers["Content-Security-Policy"] = _STATIC_CSP
            response.headers["X-Content-Type-Options"] = "nosniff"

        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": cfg.app_version}

    @app.get("/api/health")
    async def api_health() -> dict[str, str]:
        return {"status": "ok", "version": cfg.app_version}

    @app.get("/api/config", response_model=PublicConfigResponse)
    async def public_config() -> PublicConfigResponse:
        # Expose strictly public browser-safe configuration; NEVER expose GEMINI_API_KEY.
        return PublicConfigResponse(
            app_name=cfg.app_name,
            version=cfg.app_version,
            max_upload_mb=cfg.max_upload_mb,
            max_pages=cfg.max_pdf_pages,
            maps_js_configured=cfg.maps_js_configured,
            maps_js_api_key=cfg.google_maps_js_api_key if cfg.maps_js_configured else None,
            available_samples=[],
        )

    @app.post("/api/analyze", response_model=AnalysisResponse)
    def analyze_endpoint(
        request: Request,
        file: UploadFile = File(...),
    ) -> AnalysisResponse:
        pdf_bytes, filename = _read_and_validate_upload(
            file,
            max_upload_mb=cfg.max_upload_mb,
            max_upload_bytes=max_upload_bytes,
            check_pdf_header=False,
        )
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return analyze_pdf(pdf_bytes, filename, request_id, settings=cfg)

    @app.post("/api/analyze/stream")
    def analyze_stream_endpoint(
        request: Request,
        file: UploadFile = File(...),
    ) -> StreamingResponse:
        # Validate empty, oversized, and non-PDF uploads BEFORE starting the stream
        # so bad uploads return the normal HTTP JSON error and status code.
        pdf_bytes, filename = _read_and_validate_upload(
            file,
            max_upload_mb=cfg.max_upload_mb,
            max_upload_bytes=max_upload_bytes,
            check_pdf_header=True,
        )
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        event_queue: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()

        def _worker() -> None:
            try:
                analyze_pdf(
                    pdf_bytes,
                    filename,
                    request_id,
                    settings=cfg,
                    on_event=event_queue.put,
                )
            except AppError as exc:
                logger.warning(
                    "Streaming application error",
                    extra={
                        "request_id": request_id,
                        "error_code": exc.error_code,
                        "status_code": exc.status_code,
                    },
                )
                event_queue.put(
                    {
                        "event": "error",
                        "error_code": exc.error_code,
                        "message": exc.message,
                        "request_id": request_id,
                        "details": exc.details,
                    }
                )
            except Exception as exc:
                logger.error(
                    "Unhandled streaming server error",
                    extra={"request_id": request_id, "error_type": type(exc).__name__},
                )
                event_queue.put(
                    {
                        "event": "error",
                        "error_code": "INTERNAL_SERVER_ERROR",
                        "message": "An unexpected internal error occurred.",
                        "request_id": request_id,
                        "details": {},
                    }
                )
            finally:
                event_queue.put(None)

        thread = threading.Thread(target=_worker, name=f"analyze-{request_id[:8]}", daemon=True)
        thread.start()

        def _event_generator() -> Iterator[str]:
            while True:
                try:
                    item = event_queue.get(timeout=_STREAM_PING_INTERVAL_SECONDS)
                except queue.Empty:
                    yield json.dumps({"event": "ping"}, ensure_ascii=False) + "\n"
                    continue

                if item is None:
                    break

                yield json.dumps(item, ensure_ascii=False) + "\n"
                if item.get("event") in ("result", "error"):
                    break

        return StreamingResponse(
            _event_generator(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
