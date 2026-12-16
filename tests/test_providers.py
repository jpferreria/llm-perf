"""Tests for streaming provider adapters using mocked HTTP transports."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from llm_perf.config import TargetConfig
from llm_perf.providers import create_provider


class _ChunkedByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield c


def _sse_lines(*events: dict | str) -> list[bytes]:
    out: list[bytes] = []
    for ev in events:
        if isinstance(ev, str):
            out.append(f"data: {ev}\n\n".encode())
        else:
            out.append(f"data: {json.dumps(ev)}\n\n".encode())
    return out


@pytest.mark.asyncio
async def test_openai_compat_and_vllm_streaming() -> None:
    chunks = _sse_lines(
        {"choices": [{"delta": {"reasoning_content": "think"}}]},
        {"choices": [{"delta": {"content": "Hello "}}]},
        {"choices": [{"delta": {"content": "world!"}}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5}},
        "[DONE]",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        return httpx.Response(200, stream=_ChunkedByteStream(chunks))

    target = TargetConfig(name="vllm-local", provider="vllm", model="qwen-7b")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = create_provider(target, client=client)
        res = await provider.generate_stream("Hi", system="Be brief")

    assert res.success is True
    assert res.response_text == "Hello world!"
    assert res.input_tokens == 12
    assert res.output_tokens == 5
    assert res.token_count_source == "provider"
    assert res.ttft_ms is not None and res.ttft_ms >= 0.0
    assert res.tpot_ms is not None and res.tpot_ms >= 0.0
    assert len(res.itl_ms) == 2


@pytest.mark.asyncio
async def test_openai_compat_missing_usage_fallback_and_429() -> None:
    chunks = _sse_lines(
        {"choices": [{"delta": {"content": "Estimated tokens response"}}]},
        "[DONE]",
    )

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkedByteStream(chunks))

    target = TargetConfig(name="oai", provider="openai_compat", model="m1", include_usage=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        res = await create_provider(target, client=client).generate_stream("hello")

    assert res.success is True
    assert res.token_count_source == "estimated"
    assert res.output_tokens is not None and res.output_tokens >= 1

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit exceeded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as client:
        err_res = await create_provider(target, client=client).generate_stream("hello")

    assert err_res.success is False
    assert err_res.status_code == 429
    assert err_res.error_type == "rate_limit"


@pytest.mark.asyncio
async def test_ollama_ndjson_streaming_and_server_metrics() -> None:
    lines = [
        (json.dumps({"message": {"role": "assistant", "content": "Local "}, "done": False}) + "\n").encode(),
        (json.dumps({"message": {"role": "assistant", "content": "LLM"}, "done": False}) + "\n").encode(),
        (
            json.dumps(
                {
                    "done": True,
                    "prompt_eval_count": 15,
                    "eval_count": 8,
                    "load_duration": 12_000_000,
                    "prompt_eval_duration": 25_000_000,
                    "eval_duration": 80_000_000,
                    "total_duration": 117_000_000,
                }
            )
            + "\n"
        ).encode(),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(200, stream=_ChunkedByteStream(lines))

    target = TargetConfig(name="ollama-test", provider="ollama", model="llama3.2")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await create_provider(target, client=client).generate_stream("test")

    assert res.success is True
    assert res.response_text == "Local LLM"
    assert res.input_tokens == 15
    assert res.output_tokens == 8
    assert res.server_metrics["load_duration_ms"] == 12.0
    assert res.server_metrics["prompt_eval_duration_ms"] == 25.0
    assert res.server_metrics["eval_duration_ms"] == 80.0


@pytest.mark.asyncio
async def test_anthropic_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-secret")
    chunks = _sse_lines(
        {"type": "message_start", "message": {"usage": {"input_tokens": 21}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Claude "}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "message_delta", "usage": {"output_tokens": 6}},
        {"type": "message_stop"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "sk-ant-secret"
        return httpx.Response(200, stream=_ChunkedByteStream(chunks))

    target = TargetConfig(
        name="claude",
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        api_key_env="TEST_ANTHROPIC_KEY",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await create_provider(target, client=client).generate_stream("hi", system="sys")

    assert res.success is True
    assert res.response_text == "Claude ok"
    assert res.input_tokens == 21
    assert res.output_tokens == 6


@pytest.mark.asyncio
async def test_gemini_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_GEMINI_KEY", "gem-secret")
    chunks = _sse_lines(
        {"candidates": [{"content": {"parts": [{"text": "Gemini "}]}}]},
        {
            "candidates": [{"content": {"parts": [{"text": "streams"}]}}],
            "usageMetadata": {
                "promptTokenCount": 14,
                "candidatesTokenCount": 9,
                "thoughtsTokenCount": 3,
            },
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert "streamGenerateContent" in request.url.path
        assert request.headers["x-goog-api-key"] == "gem-secret"
        return httpx.Response(200, stream=_ChunkedByteStream(chunks))

    target = TargetConfig(
        name="gem",
        provider="gemini",
        model="gemini-2.5-flash",
        api_key_env="TEST_GEMINI_KEY",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await create_provider(target, client=client).generate_stream("hi", system="sys")

    assert res.success is True
    assert res.response_text == "Gemini streams"
    assert res.input_tokens == 14
    assert res.output_tokens == 9
    assert res.reasoning_tokens == 3


@pytest.mark.asyncio
async def test_gemini_thought_parts_excluded_from_response_text() -> None:
    chunks = _sse_lines(
        {"candidates": [{"content": {"parts": [{"text": "internal reasoning", "thought": True}]}}]},
        {
            "candidates": [{"content": {"parts": [{"text": "42"}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "thoughtsTokenCount": 7},
        },
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkedByteStream(chunks))

    target = TargetConfig(name="gem-think", provider="gemini", model="gemini-2.5-pro")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await create_provider(target, client=client).generate_stream("21+21?")

    assert res.success is True
    assert res.response_text == "42"
    assert res.reasoning_tokens == 7
    assert res.ttft_ms is not None
    assert len(res.itl_ms) == 1


@pytest.mark.asyncio
async def test_anthropic_cached_input_tokens_and_case_insensitive_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_ANT_KEY", "sk-ant-env")
    monkeypatch.setenv("TEST_OAI_KEY", "sk-oai-env")

    ant_chunks = _sse_lines(
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 10,
                    "cache_creation_input_tokens": 20,
                    "cache_read_input_tokens": 30,
                }
            },
        },
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "message_delta", "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )
    ant_target = TargetConfig(
        name="ant-cached",
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        api_key_env="TEST_ANT_KEY",
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_ChunkedByteStream(ant_chunks)))
    ) as client:
        ant_res = await create_provider(ant_target, client=client).generate_stream("hi")
    assert ant_res.success is True
    assert ant_res.input_tokens == 60

    # Mixed-case Authorization header should not be overwritten by api_key_env
    seen_headers: list[httpx.Headers] = []

    def oai_handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(req.headers)
        return httpx.Response(
            200,
            stream=_ChunkedByteStream(_sse_lines({"choices": [{"delta": {"content": "hi"}}]}, "[DONE]")),
        )

    oai_target = TargetConfig(
        name="oai-hdr",
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="TEST_OAI_KEY",
        headers={"AUTHORIZATION": "Bearer custom-override"},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(oai_handler)) as client:
        oai_res = await create_provider(oai_target, client=client).generate_stream("hi")
    assert oai_res.success is True
    assert seen_headers[0]["authorization"] == "Bearer custom-override"
