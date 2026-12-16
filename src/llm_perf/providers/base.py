"""Base streaming provider interface and shared timing/error/sanitization helpers."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from llm_perf.config import TargetConfig

_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"'<>]+", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(https?://)[^/@\s]+:[^/@\s]+@")
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret|password)=)[^&\s\"'<>]+",
    re.IGNORECASE,
)


class StreamParseError(Exception):
    """Raised when an inference stream emits an in-band error payload."""


def sanitize_error_text(text: str, max_len: int = 500) -> str:
    """Redact bearer tokens, URL userinfo, and secret query parameters from error text."""
    cleaned = _BEARER_RE.sub(r"\1***REDACTED***", text)
    cleaned = _URL_USERINFO_RE.sub(r"\1***:***@", cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1***REDACTED***", cleaned)
    return cleaned[:max_len]


def has_header(headers: dict[str, str], name: str) -> bool:
    """Case-insensitive check for an HTTP header key."""
    target = name.lower()
    return any(k.lower() == target for k in headers)


@dataclass
class StreamResult:
    """Raw output and timing measurements from a single streaming inference call."""

    success: bool
    response_text: str = ""
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    token_count_source: Literal["provider", "estimated", "none"] = "none"
    status_code: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    server_metrics: dict[str, Any] = field(default_factory=dict)


def classify_http_error(status_code: int) -> str:
    """Map an HTTP status code to a normalized error category."""
    if status_code == 429:
        return "rate_limit"
    if 500 <= status_code < 600:
        return "server_error"
    if 400 <= status_code < 500:
        return "client_error"
    return "http_error"


def classify_exception(exc: Exception) -> str:
    """Map an exception to a normalized error category."""
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.HTTPError):
        return "network_error"
    return "unknown_error"


def estimate_tokens(text: str) -> int:
    """Estimate token count when a provider does not report usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def finalize_stream_metrics(
    *,
    t_start: float,
    t_end: float,
    chunk_times: list[float],
    text_parts: list[str],
    input_tokens: int | None,
    output_tokens: int | None,
    reasoning_tokens: int | None = None,
    status_code: int = 200,
    server_metrics: dict[str, Any] | None = None,
    prompt_text: str = "",
) -> StreamResult:
    """Compute TTFT, TPOT, ITL, and fallback token estimates from stream timestamps."""
    response_text = "".join(text_parts)
    e2e_ms = max(0.0, (t_end - t_start) * 1000.0)

    ttft_ms: float | None = None
    itl_ms: list[float] = []
    if chunk_times:
        ttft_ms = max(0.0, (chunk_times[0] - t_start) * 1000.0)
        for prev_t, cur_t in zip(chunk_times, chunk_times[1:], strict=False):
            itl_ms.append(max(0.0, (cur_t - prev_t) * 1000.0))

    token_source: Literal["provider", "estimated", "none"]
    if output_tokens is not None:
        token_source = "provider"
    elif response_text:
        output_tokens = estimate_tokens(response_text)
        if input_tokens is None and prompt_text:
            input_tokens = estimate_tokens(prompt_text)
        token_source = "estimated"
    else:
        token_source = "none"

    tpot_ms: float | None = None
    if chunk_times and output_tokens is not None and output_tokens > 1:
        decode_ms = max(0.0, (t_end - chunk_times[0]) * 1000.0)
        tpot_ms = decode_ms / (output_tokens - 1)
    elif len(chunk_times) > 1:
        decode_ms = max(0.0, (t_end - chunk_times[0]) * 1000.0)
        tpot_ms = decode_ms / (len(chunk_times) - 1)

    return StreamResult(
        success=True,
        response_text=response_text,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        itl_ms=itl_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        token_count_source=token_source,
        status_code=status_code,
        server_metrics=server_metrics or {},
    )


class BaseProvider(ABC):
    """Abstract streaming LLM provider."""

    def __init__(
        self,
        target: TargetConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.target = target
        self._external_client = client is not None
        self._client = client

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.target.timeout_s)
        return self._client

    async def aclose(self) -> None:
        """Close the HTTP client if owned by this provider."""
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _execute_stream(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        parse_response: Callable[[httpx.Response, float], Awaitable[StreamResult]],
    ) -> StreamResult:
        """Execute a POST stream request with uniform error classification and secret sanitization."""
        client = await self._get_client()
        t_start = time.perf_counter()
        try:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=self.target.timeout_s,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    e2e_ms = (time.perf_counter() - t_start) * 1000.0
                    return StreamResult(
                        success=False,
                        e2e_ms=e2e_ms,
                        status_code=resp.status_code,
                        error_type=classify_http_error(resp.status_code),
                        error_message=sanitize_error_text(body),
                    )
                return await parse_response(resp, t_start)
        except StreamParseError as exc:
            e2e_ms = (time.perf_counter() - t_start) * 1000.0
            return StreamResult(
                success=False,
                e2e_ms=e2e_ms,
                status_code=200,
                error_type="stream_error",
                error_message=sanitize_error_text(str(exc)),
            )
        except Exception as exc:
            e2e_ms = (time.perf_counter() - t_start) * 1000.0
            return StreamResult(
                success=False,
                e2e_ms=e2e_ms,
                error_type=classify_exception(exc),
                error_message=sanitize_error_text(str(exc)),
            )

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        """Execute a streaming inference request and return measured timings."""
