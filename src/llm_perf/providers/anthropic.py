"""Anthropic Messages API streaming adapter."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from llm_perf.providers.base import (
    BaseProvider,
    StreamParseError,
    StreamResult,
    finalize_stream_metrics,
    has_header,
)


class AnthropicProvider(BaseProvider):
    """Adapter for Anthropic `/v1/messages` SSE streaming."""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        base_url = (self.target.base_url or "https://api.anthropic.com").rstrip("/")
        url = f"{base_url}/v1/messages"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            **self.target.headers,
        }
        api_key = self.target.resolve_api_key()
        if api_key and not has_header(headers, "x-api-key"):
            headers["x-api-key"] = api_key

        payload: dict[str, Any] = {
            "model": self.target.model,
            "max_tokens": max_tokens if max_tokens is not None else self.target.max_tokens,
            "temperature": temperature if temperature is not None else self.target.temperature,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        if self.target.extra_body:
            payload.update(self.target.extra_body)

        async def _parse(resp: httpx.Response, t_start: float) -> StreamResult:
            chunk_times: list[float] = []
            text_parts: list[str] = []
            input_tokens: int | None = None
            output_tokens: int | None = None

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                if etype == "error" or event.get("error"):
                    raise StreamParseError(str(event.get("error") or event))

                if etype == "message_start":
                    usage = (event.get("message") or {}).get("usage") or {}
                    token_keys = (
                        "input_tokens",
                        "cache_creation_input_tokens",
                        "cache_read_input_tokens",
                    )
                    if any(usage.get(k) is not None for k in token_keys):
                        input_tokens = sum(int(usage.get(k) or 0) for k in token_keys)
                elif etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("text"):
                        chunk_times.append(time.perf_counter())
                        text_parts.append(delta["text"])
                    elif delta.get("thinking"):
                        chunk_times.append(time.perf_counter())
                elif etype == "message_delta":
                    usage = event.get("usage") or {}
                    if usage.get("output_tokens") is not None:
                        output_tokens = int(usage["output_tokens"])
                elif etype == "message_stop":
                    break

            t_end = time.perf_counter()
            return finalize_stream_metrics(
                t_start=t_start,
                t_end=t_end,
                chunk_times=chunk_times,
                text_parts=text_parts,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                status_code=200,
                prompt_text=f"{system or ''}\n{prompt}",
            )

        return await self._execute_stream(
            url=url,
            headers=headers,
            payload=payload,
            parse_response=_parse,
        )
