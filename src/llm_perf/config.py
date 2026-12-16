"""Configuration schema and loader for llm-perf benchmarks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, Field, model_validator

ProviderType = Literal[
    "openai_compat",
    "openai",
    "vllm",
    "openrouter",
    "groq",
    "together",
    "ollama",
    "anthropic",
    "gemini",
    "mock",
]

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openai_compat": "http://localhost:8000/v1",
    "vllm": "http://localhost:8000/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "ollama": "http://localhost:11434",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "mock": "mock://local",
}

SENSITIVE_KEY_TOKENS = ("auth", "key", "token", "secret", "cookie", "password")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


def is_sensitive_key(name: str) -> bool:
    """Return True if a header or config key name may contain credentials."""
    lower = name.lower()
    return any(tok in lower for tok in SENSITIVE_KEY_TOKENS)


def sanitize_url(url: str | None) -> str | None:
    """Redact userinfo credentials and query parameter values from a URL."""
    if not url:
        return url
    parts = urlsplit(url)
    netloc = parts.netloc
    if parts.username is not None or parts.password is not None:
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port is not None else ""
        netloc = f"***:***@{host}{port}"
    query = ""
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        query = urlencode([(k, "***REDACTED***") for k, _v in pairs]) if pairs else "***REDACTED***"
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def _redact_mapping(obj: Any) -> Any:
    """Recursively redact values under sensitive keys inside dicts/lists."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and is_sensitive_key(k):
                out[k] = "***REDACTED***"
            else:
                out[k] = _redact_mapping(v)
        return out
    if isinstance(obj, list):
        return [_redact_mapping(item) for item in obj]
    return obj


class PricingConfig(BaseModel):
    """Token pricing in USD per 1M tokens."""

    input_per_1m: float = Field(default=0.0, ge=0.0)
    output_per_1m: float = Field(default=0.0, ge=0.0)


class TargetConfig(BaseModel):
    """Configuration for a single local or cloud LLM target."""

    name: str = Field(..., min_length=1)
    provider: ProviderType
    model: str = Field(..., min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    is_local: bool | None = None
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: float = Field(default=120.0, gt=0.0)
    include_usage: bool = True
    extra_body: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _populate_defaults(self) -> TargetConfig:
        if self.model != self.model.strip() or any(ord(c) < 32 for c in self.model):
            raise ValueError("Model name must not contain control characters or leading/trailing whitespace")

        if not self.base_url:
            self.base_url = DEFAULT_BASE_URLS[self.provider]

        parsed = urlsplit(self.base_url)
        if self.provider == "mock":
            if parsed.scheme != "mock":
                raise ValueError("Mock provider requires mock:// base_url scheme")
        else:
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError(
                    f"Invalid base_url {self.base_url!r}: must use http or https with a valid host"
                )

        if self.is_local is None:
            if self.provider == "mock":
                self.is_local = True
            else:
                host = (parsed.hostname or "").lower()
                self.is_local = host in _LOCAL_HOSTS
        return self

    def resolve_api_key(self) -> str | None:
        """Resolve the API key from the configured environment variable."""
        if not self.api_key_env:
            return None
        value = os.environ.get(self.api_key_env)
        return value if value else None

    def redacted_dict(self) -> dict[str, Any]:
        """Return a dictionary safe to serialize without secrets."""
        data = self.model_dump(mode="json")
        data["base_url"] = sanitize_url(data.get("base_url"))
        data["headers"] = _redact_mapping(self.headers)
        data["extra_body"] = _redact_mapping(self.extra_body)
        return data


class WorkloadConfig(BaseModel):
    """Workload specification defining dataset, concurrency sweep, and grading."""

    name: str = Field(..., min_length=1)
    dataset: str = Field(..., min_length=1)
    concurrency: list[int] = Field(default_factory=lambda: [1], min_length=1)
    warmup_requests: int = Field(default=1, ge=0)
    repeat: int = Field(default=1, ge=1)
    max_prompts: int | None = Field(default=None, ge=1)
    cache_bust: bool = False
    run_quality: bool = True

    @model_validator(mode="after")
    def _validate_concurrency(self) -> WorkloadConfig:
        if any(c < 1 for c in self.concurrency):
            raise ValueError("All concurrency values must be >= 1")
        return self


class BenchmarkConfig(BaseModel):
    """Top-level benchmark manifest."""

    name: str = "llm-perf-benchmark"
    output_dir: str = "results"
    targets: list[TargetConfig] = Field(..., min_length=1)
    workloads: list[WorkloadConfig] = Field(..., min_length=1)
    judge: TargetConfig | None = None
    telemetry_interval_s: float = Field(default=0.5, gt=0.05)
    allow_code_exec: bool = False

    @model_validator(mode="after")
    def _validate_unique_names(self) -> BenchmarkConfig:
        target_names = [t.name for t in self.targets]
        if len(target_names) != len(set(target_names)):
            raise ValueError("Target names must be unique")
        workload_names = [w.name for w in self.workloads]
        if len(workload_names) != len(set(workload_names)):
            raise ValueError("Workload names must be unique")
        return self

    def redacted_dict(self) -> dict[str, Any]:
        """Return a serialized config with sensitive target fields redacted."""
        data = self.model_dump(mode="json")
        data["targets"] = [t.redacted_dict() for t in self.targets]
        if self.judge is not None:
            data["judge"] = self.judge.redacted_dict()
        return data


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level in {cfg_path}")
    return BenchmarkConfig.model_validate(raw)
