"""Metric calculations, percentiles, cost estimation, and group aggregations."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from llm_perf.config import PricingConfig, TargetConfig
from llm_perf.models import GroupSummary, RequestTrace, TelemetrySample


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile (0 <= p <= 100), matching quantile_cont."""
    if not values:
        return None
    if p <= 0:
        return min(values)
    if p >= 100:
        return max(values)
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (n - 1)
    low = int(rank)
    high = min(low + 1, n - 1)
    frac = rank - low
    return sorted_vals[low] + frac * (sorted_vals[high] - sorted_vals[low])


def compute_request_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    pricing: PricingConfig,
) -> float:
    """Compute USD cost for a single request."""
    in_cost = ((input_tokens or 0) / 1_000_000.0) * pricing.input_per_1m
    out_cost = ((output_tokens or 0) / 1_000_000.0) * pricing.output_per_1m
    return in_cost + out_cost


def compute_request_derived_metrics(
    *,
    success: bool,
    ttft_ms: float | None,
    e2e_ms: float,
    input_tokens: int | None,
    output_tokens: int | None,
    output_chars: int,
    pricing: PricingConfig,
) -> tuple[float | None, float | None, float | None, float]:
    """Return (output_tps, e2e_tps, chars_per_sec, cost_usd) for a single request."""
    cost_usd = compute_request_cost(input_tokens, output_tokens, pricing)
    if not success or e2e_ms <= 0:
        return None, None, None, cost_usd

    e2e_s = e2e_ms / 1000.0
    chars_per_sec = output_chars / e2e_s if e2e_s > 0 else None

    e2e_tps: float | None = None
    output_tps: float | None = None
    if output_tokens is not None and output_tokens > 0:
        e2e_tps = output_tokens / e2e_s
        if output_tokens > 1:
            if ttft_ms is not None and e2e_ms > ttft_ms:
                decode_s = (e2e_ms - ttft_ms) / 1000.0
                output_tps = (output_tokens - 1) / decode_s if decode_s > 0 else e2e_tps
            else:
                output_tps = e2e_tps

    return output_tps, e2e_tps, chars_per_sec, cost_usd


def aggregate_group_summary(
    *,
    run_id: str,
    target: TargetConfig,
    workload_name: str,
    concurrency: int,
    traces: list[RequestTrace],
    wall_time_s: float,
    telemetry_samples: list[TelemetrySample] | None = None,
) -> GroupSummary:
    """Aggregate non-warmup RequestTraces into a GroupSummary."""
    valid_traces = [t for t in traces if not t.is_warmup]
    total_requests = len(valid_traces)
    ok_traces = [t for t in valid_traces if t.success]
    failed_traces = [t for t in valid_traces if not t.success]
    successful_requests = len(ok_traces)
    failed_requests = len(failed_traces)
    rate_limited_requests = sum(
        1 for t in failed_traces if t.error_type == "rate_limit" or t.status_code == 429
    )
    error_rate = (failed_requests / total_requests) if total_requests > 0 else 0.0

    ttfts = [t.ttft_ms for t in ok_traces if t.ttft_ms is not None]
    tpots = [t.tpot_ms for t in ok_traces if t.tpot_ms is not None]
    itls = [val for t in ok_traces for val in t.itl_ms]
    e2es = [t.e2e_ms for t in ok_traces]
    out_tps_list = [t.output_tps for t in ok_traces if t.output_tps is not None]
    chars_ps_list = [t.chars_per_sec for t in ok_traces if t.chars_per_sec is not None]

    total_input_tokens = sum(t.input_tokens or 0 for t in valid_traces)
    total_output_tokens = sum(t.output_tokens or 0 for t in valid_traces)
    total_cost_usd = sum(t.cost_usd for t in valid_traces)

    safe_wall = max(wall_time_s, 1e-9)
    aggregate_output_tps = (
        total_output_tokens / safe_wall if wall_time_s > 0 and total_output_tokens > 0 else None
    )
    requests_per_sec = (
        successful_requests / safe_wall if wall_time_s > 0 and successful_requests > 0 else None
    )
    cost_per_1k = (
        (total_cost_usd / successful_requests) * 1000.0 if successful_requests > 0 else None
    )

    # Quality metrics across evaluated traces (failures on evaluated prompts count as failed quality)
    evaluated_traces = [t for t in valid_traces if t.quality is not None]
    evaluated_count = len(evaluated_traces)
    passed_count = sum(1 for t in evaluated_traces if t.quality and t.quality.passed)
    quality_pass_rate = (passed_count / evaluated_count) if evaluated_count > 0 else None
    mean_quality_score = (
        mean(t.quality.score for t in evaluated_traces if t.quality is not None)
        if evaluated_count > 0
        else None
    )
    cost_per_passed_task = (
        total_cost_usd / passed_count if passed_count > 0 and total_cost_usd > 0 else None
    )

    cat_map: dict[str, list[float]] = defaultdict(list)
    for t in evaluated_traces:
        if t.quality is not None:
            cat_map[t.category].append(t.quality.score)
    category_scores = {cat: round(mean(scores), 4) for cat, scores in sorted(cat_map.items())}

    # Local telemetry metrics
    samples = [s for s in (telemetry_samples or []) if s.target_name == target.name]
    peak_ram = max((s.ram_used_gb for s in samples), default=None)
    vrams = [s.vram_used_gb for s in samples if s.vram_used_gb is not None]
    peak_vram = max(vrams, default=None)
    cpus = [s.cpu_percent for s in samples]
    mean_cpu = mean(cpus) if cpus else None
    gpu_utils = [s.gpu_util_percent for s in samples if s.gpu_util_percent is not None]
    mean_gpu_util = mean(gpu_utils) if gpu_utils else None
    gpu_powers = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]
    mean_gpu_power = mean(gpu_powers) if gpu_powers else None

    return GroupSummary(
        run_id=run_id,
        target_name=target.name,
        provider=target.provider,
        model=target.model,
        workload_name=workload_name,
        concurrency=concurrency,
        total_requests=total_requests,
        successful_requests=successful_requests,
        failed_requests=failed_requests,
        rate_limited_requests=rate_limited_requests,
        error_rate=error_rate,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        tpot_p50_ms=percentile(tpots, 50),
        tpot_p95_ms=percentile(tpots, 95),
        itl_p50_ms=percentile(itls, 50),
        itl_p95_ms=percentile(itls, 95),
        itl_p99_ms=percentile(itls, 99),
        e2e_p50_ms=percentile(e2es, 50),
        e2e_p95_ms=percentile(e2es, 95),
        e2e_p99_ms=percentile(e2es, 99),
        mean_output_tps=mean(out_tps_list) if out_tps_list else None,
        p50_output_tps=percentile(out_tps_list, 50),
        aggregate_output_tps=aggregate_output_tps,
        requests_per_sec=requests_per_sec,
        mean_chars_per_sec=mean(chars_ps_list) if chars_ps_list else None,
        wall_time_s=wall_time_s,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cost_usd=total_cost_usd,
        cost_per_1k_requests_usd=cost_per_1k,
        evaluated_count=evaluated_count,
        passed_count=passed_count,
        quality_pass_rate=quality_pass_rate,
        mean_quality_score=mean_quality_score,
        cost_per_passed_task_usd=cost_per_passed_task,
        category_scores=category_scores,
        peak_ram_gb=peak_ram,
        peak_vram_gb=peak_vram,
        mean_cpu_percent=mean_cpu,
        mean_gpu_util_percent=mean_gpu_util,
        mean_gpu_power_w=mean_gpu_power,
    )
