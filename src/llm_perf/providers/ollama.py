"""Ollama native `/api/chat` NDJSON streaming adapter."""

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
)


class OllamaProvider(BaseProvider):
    """Adapter for Ollama `/api/chat` streaming responses with hardware timing metrics."""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        base_url = (self.target.base_url or "http://localhost:11434").rstrip("/")
        url = f"{base_url}/api/chat"

        headers: dict[str, str] = {"Content-Type": "application/json", **self.target.headers}

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "num_predict": max_tokens if max_tokens is not None else self.target.max_tokens,
            "temperature": temperature if temperature is not None else self.target.temperature,
        }
        extra = dict(self.target.extra_body)
        if "options" in extra and isinstance(extra["options"], dict):
            options.update(extra.pop("options"))
        else:
            options.update(extra)
            extra = {}

        payload: dict[str, Any] = {
            "model": self.target.model,
            "messages": messages,
            "stream": True,
            "options": options,
            **extra,
        }

        async def _parse(resp: httpx.Response, t_start: float) -> StreamResult:
            chunk_times: list[float] = []
            text_parts: list[str] = []
            input_tokens: int | None = None
            output_tokens: int | None = None
            server_metrics: dict[str, Any] = {}

            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if event.get("error"):
                    raise StreamParseError(str(event["error"]))

                msg = event.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    thinking = msg.get("thinking")
                    if content:
                        chunk_times.append(time.perf_counter())
                        text_parts.append(content)
                    elif thinking:
                        chunk_times.append(time.perf_counter())

                if event.get("done") is True:
                    if event.get("prompt_eval_count") is not None:
                        input_tokens = int(event["prompt_eval_count"])
                    if event.get("eval_count") is not None:
                        output_tokens = int(event["eval_count"])

                    for key, metric_name in (
                        ("load_duration", "load_duration_ms"),
                        ("prompt_eval_duration", "prompt_eval_duration_ms"),
                        ("eval_duration", "eval_duration_ms"),
                        ("total_duration", "total_duration_ms"),
                    ):
                        val = event.get(key)
                        if isinstance(val, (int, float)):
                            server_metrics[metric_name] = round(float(val) / 1_000_000.0, 3)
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
                server_metrics=server_metrics,
                prompt_text=f"{system or ''}\n{prompt}",
            )

        return await self._execute_stream(
            url=url,
            headers=headers,
            payload=payload,
            parse_response=_parse,
        )
