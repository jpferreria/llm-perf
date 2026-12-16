"""Google Gemini streaming API adapter (`streamGenerateContent?alt=sse`)."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import quote

import httpx

from llm_perf.providers.base import (
    BaseProvider,
    StreamParseError,
    StreamResult,
    finalize_stream_metrics,
    has_header,
)


class GeminiProvider(BaseProvider):
    """Adapter for Gemini REST SSE streaming."""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        base_url = (self.target.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        encoded_model = quote(self.target.model, safe="")
        url = f"{base_url}/v1beta/models/{encoded_model}:streamGenerateContent?alt=sse"

        headers: dict[str, str] = {"Content-Type": "application/json", **self.target.headers}
        api_key = self.target.resolve_api_key()
        if api_key and not has_header(headers, "x-goog-api-key"):
            headers["x-goog-api-key"] = api_key

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature if temperature is not None else self.target.temperature,
                "maxOutputTokens": max_tokens if max_tokens is not None else self.target.max_tokens,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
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

                candidates = event.get("candidates")
                if isinstance(candidates, list) and candidates:
                    content = candidates[0].get("content") or {}
                    parts = content.get("parts") or []
                    output_chunks: list[str] = []
                    saw_thought = False
                    for p in parts:
                        if not isinstance(p, dict):
                            continue
                        part_text = p.get("text")
                        if not part_text:
                            continue
                        if p.get("thought") is True:
                            saw_thought = True
                        else:
                            output_chunks.append(part_text)
                    if output_chunks:
                        chunk_times.append(time.perf_counter())
                        text_parts.extend(output_chunks)
                    elif saw_thought:
                        chunk_times.append(time.perf_counter())

                usage = event.get("usageMetadata")
                if isinstance(usage, dict):
                    if usage.get("promptTokenCount") is not None:
                        input_tokens = int(usage["promptTokenCount"])
                    if usage.get("candidatesTokenCount") is not None:
                        output_tokens = int(usage["candidatesTokenCount"])
                    if usage.get("thoughtsTokenCount") is not None:
                        reasoning_tokens = int(usage["thoughtsTokenCount"])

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
