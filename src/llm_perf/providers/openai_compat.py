"""OpenAI-compatible streaming adapter (OpenAI, vLLM, OpenRouter, Groq, Together)."""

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


class OpenAICompatProvider(BaseProvider):
    """Adapter for `/chat/completions` SSE endpoints."""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        base_url = (self.target.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json", **self.target.headers}
        api_key = self.target.resolve_api_key()
        if api_key and not has_header(headers, "Authorization"):
            headers["Authorization"] = f"Bearer {api_key}"

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.target.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens if max_tokens is not None else self.target.max_tokens,
            "temperature": temperature if temperature is not None else self.target.temperature,
        }
        if self.target.include_usage:
            payload["stream_options"] = {"include_usage": True}
        if self.target.extra_body:
            payload.update(self.target.extra_body)

        async def _parse(resp: httpx.Response, t_start: float) -> StreamResult:
            chunk_times: list[float] = []
            text_parts: list[str] = []
            input_tokens: int | None = None
            output_tokens: int | None = None
            reasoning_tokens: int | None = None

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

                if event.get("error"):
                    raise StreamParseError(str(event["error"]))

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        input_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        output_tokens = int(usage["completion_tokens"])
                    details = usage.get("completion_tokens_details")
                    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                        reasoning_tokens = int(details["reasoning_tokens"])

                choices = event.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if content:
                        chunk_times.append(time.perf_counter())
                        text_parts.append(content)
                    elif reasoning:
                        chunk_times.append(time.perf_counter())

            t_end = time.perf_counter()
            return finalize_stream_metrics(
                t_start=t_start,
                t_end=t_end,
                chunk_times=chunk_times,
                text_parts=text_parts,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                status_code=200,
                prompt_text=f"{system or ''}\n{prompt}",
            )

        return await self._execute_stream(
            url=url,
            headers=headers,
            payload=payload,
            parse_response=_parse,
        )
