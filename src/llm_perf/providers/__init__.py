"""Provider factory."""

from __future__ import annotations

import httpx

from llm_perf.config import TargetConfig
from llm_perf.providers.anthropic import AnthropicProvider
from llm_perf.providers.base import BaseProvider, StreamResult
from llm_perf.providers.gemini import GeminiProvider
from llm_perf.providers.mock import MockProvider
from llm_perf.providers.ollama import OllamaProvider
from llm_perf.providers.openai_compat import OpenAICompatProvider

_OPENAI_COMPAT_PROVIDERS = {
    "openai_compat",
    "openai",
    "vllm",
    "openrouter",
    "groq",
    "together",
}


def create_provider(
    target: TargetConfig,
    client: httpx.AsyncClient | None = None,
) -> BaseProvider:
    """Instantiate the appropriate streaming adapter for a TargetConfig."""
    if target.provider in _OPENAI_COMPAT_PROVIDERS:
        return OpenAICompatProvider(target, client=client)
    if target.provider == "ollama":
        return OllamaProvider(target, client=client)
    if target.provider == "anthropic":
        return AnthropicProvider(target, client=client)
    if target.provider == "gemini":
        return GeminiProvider(target, client=client)
    if target.provider == "mock":
        return MockProvider(target, client=client)
    raise ValueError(f"Unsupported provider: {target.provider}")


__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "GeminiProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatProvider",
    "StreamResult",
    "create_provider",
]
