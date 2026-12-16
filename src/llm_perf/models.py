"""Runtime data models for prompts, traces, telemetry, and aggregated summaries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

EvalType = Literal[
    "exact_match",
    "contains",
    "regex",
    "numeric",
    "json_schema",
    "python_assert",
    "llm_judge",
]


class EvalSpec(BaseModel):
    """Evaluation specification for grading a model response."""

    type: EvalType
    expected: str | float | int | list[str] | None = None
    pattern: str | None = None
    tolerance: float = 1e-6
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    test_code: str | None = None
    rubric: str | None = None
    reference: str | None = None
    case_sensitive: bool = False
    strip_code_fences: bool = True

    model_config = {"populate_by_name": True}


class PromptCase(BaseModel):
    """Single prompt test case in a dataset."""

    id: str
    category: str = "general"
    system: str | None = None
    prompt: str
    max_tokens: int | None = None
    eval: EvalSpec | None = None
    tags: list[str] = Field(default_factory=list)


class QualityResult(BaseModel):
    """Output of a quality grader for a single response."""

    grader: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class RequestTrace(BaseModel):
    """Full trace of an individual streaming inference request."""

    run_id: str
    target_name: str
    provider: str
    model: str
    workload_name: str
    concurrency: int
    prompt_id: str
    category: str
    iteration: int
    is_warmup: bool = False
    started_at: str
    success: bool
    status_code: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float
    itl_ms: list[float] = Field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    token_count_source: Literal["provider", "estimated", "none"] = "none"
    output_tps: float | None = None
    e2e_tps: float | None = None
    chars_per_sec: float | None = None
    output_chars: int = 0
    cost_usd: float = 0.0
    server_metrics: dict[str, Any] = Field(default_factory=dict)
    response_text: str = ""
    quality: QualityResult | None = None


class TelemetrySample(BaseModel):
    """Periodic host/GPU resource sample during a local target run."""

    timestamp: str
    target_name: str
    cpu_percent: float
    ram_used_gb: float
    ram_total_gb: float
    gpu_util_percent: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    gpu_power_w: float | None = None


class GroupSummary(BaseModel):
    """Aggregated performance, cost, quality, and telemetry summary for a sweep point."""

    run_id: str
    target_name: str
    provider: str
    model: str
    workload_name: str
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    rate_limited_requests: int
    error_rate: float
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p95_ms: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    mean_output_tps: float | None = None
    p50_output_tps: float | None = None
    aggregate_output_tps: float | None = None
    requests_per_sec: float | None = None
    mean_chars_per_sec: float | None = None
    wall_time_s: float
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cost_per_1k_requests_usd: float | None = None
    evaluated_count: int = 0
    passed_count: int = 0
    quality_pass_rate: float | None = None
    mean_quality_score: float | None = None
    cost_per_passed_task_usd: float | None = None
    category_scores: dict[str, float] = Field(default_factory=dict)
    peak_ram_gb: float | None = None
    peak_vram_gb: float | None = None
    mean_cpu_percent: float | None = None
    mean_gpu_util_percent: float | None = None
    mean_gpu_power_w: float | None = None


class RunMetadata(BaseModel):
    """Metadata saved for each benchmark run."""

    run_id: str
    benchmark_name: str
    created_at: str
    host_info: dict[str, Any] = Field(default_factory=dict)
    dataset_hashes: dict[str, str] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
