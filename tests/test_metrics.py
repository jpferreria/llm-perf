"""Tests for percentile math, request derived metrics, and group summaries."""

from __future__ import annotations

import pytest

from llm_perf.config import PricingConfig, TargetConfig
from llm_perf.metrics import aggregate_group_summary, compute_request_derived_metrics, percentile
from llm_perf.models import QualityResult, RequestTrace, TelemetrySample


def test_percentile_interpolation_and_edges() -> None:
    assert percentile([], 50) is None
    assert percentile([42.0], 95) == 42.0
    vals = [10.0, 20.0, 30.0, 40.0]
    assert percentile(vals, 0) == 10.0
    assert percentile(vals, 50) == 25.0
    assert percentile(vals, 100) == 40.0
    assert percentile(vals, 75) == pytest.approx(32.5)


def test_compute_request_derived_metrics() -> None:
    pricing = PricingConfig(input_per_1m=1.0, output_per_1m=2.0)
    out_tps, e2e_tps, cps, cost = compute_request_derived_metrics(
        success=True,
        ttft_ms=100.0,
        e2e_ms=1100.0,
        input_tokens=1000,
        output_tokens=101,
        output_chars=440,
        pricing=pricing,
    )
    assert out_tps == pytest.approx(100.0)
    assert e2e_tps == pytest.approx(101 / 1.1)
    assert cps == pytest.approx(400.0)
    assert cost == pytest.approx((1000 / 1e6) * 1.0 + (101 / 1e6) * 2.0)

    # Single-token completion has undefined TPOT and decode output_tps, while e2e_tps is set
    out_tps_1, e2e_tps_1, cps_1, _ = compute_request_derived_metrics(
        success=True,
        ttft_ms=50.0,
        e2e_ms=100.0,
        input_tokens=10,
        output_tokens=1,
        output_chars=4,
        pricing=pricing,
    )
    assert out_tps_1 is None
    assert e2e_tps_1 == pytest.approx(10.0)
    assert cps_1 == pytest.approx(40.0)

    # Failed request yields None rates but still computes any token cost
    out_tps_f, e2e_tps_f, cps_f, cost_f = compute_request_derived_metrics(
        success=False,
        ttft_ms=None,
        e2e_ms=50.0,
        input_tokens=0,
        output_tokens=0,
        output_chars=0,
        pricing=pricing,
    )
    assert out_tps_f is None
    assert e2e_tps_f is None
    assert cps_f is None
    assert cost_f == 0.0


def test_aggregate_group_summary_excludes_warmup_and_handles_failures() -> None:
    target = TargetConfig(
        name="cloud-test",
        provider="openai",
        model="gpt-4o-mini",
        pricing=PricingConfig(input_per_1m=1.0, output_per_1m=2.0),
    )

    traces = [
        # Warmup trace must be ignored
        RequestTrace(
            run_id="r1",
            target_name="cloud-test",
            provider="openai",
            model="gpt-4o-mini",
            workload_name="w1",
            concurrency=2,
            prompt_id="p0",
            category="reasoning",
            iteration=0,
            is_warmup=True,
            started_at="2026-01-01T00:00:00Z",
            success=True,
            ttft_ms=9999.0,
            tpot_ms=999.0,
            e2e_ms=12000.0,
            itl_ms=[500.0],
            input_tokens=500,
            output_tokens=500,
            output_tps=1.0,
            cost_usd=10.0,
            quality=QualityResult(grader="numeric", passed=False, score=0.0),
        ),
        RequestTrace(
            run_id="r1",
            target_name="cloud-test",
            provider="openai",
            model="gpt-4o-mini",
            workload_name="w1",
            concurrency=2,
            prompt_id="p1",
            category="reasoning",
            iteration=1,
            is_warmup=False,
            started_at="2026-01-01T00:00:01Z",
            success=True,
            ttft_ms=100.0,
            tpot_ms=10.0,
            e2e_ms=300.0,
            itl_ms=[10.0, 12.0],
            input_tokens=100,
            output_tokens=20,
            output_tps=100.0,
            chars_per_sec=200.0,
            cost_usd=0.002,
            quality=QualityResult(grader="numeric", passed=True, score=1.0),
        ),
        RequestTrace(
            run_id="r1",
            target_name="cloud-test",
            provider="openai",
            model="gpt-4o-mini",
            workload_name="w1",
            concurrency=2,
            prompt_id="p2",
            category="coding",
            iteration=1,
            is_warmup=False,
            started_at="2026-01-01T00:00:01Z",
            success=True,
            ttft_ms=200.0,
            tpot_ms=20.0,
            e2e_ms=600.0,
            itl_ms=[18.0, 22.0],
            input_tokens=150,
            output_tokens=40,
            output_tps=50.0,
            chars_per_sec=150.0,
            cost_usd=0.004,
            quality=QualityResult(grader="python_assert", passed=False, score=0.0),
        ),
        RequestTrace(
            run_id="r1",
            target_name="cloud-test",
            provider="openai",
            model="gpt-4o-mini",
            workload_name="w1",
            concurrency=2,
            prompt_id="p3",
            category="coding",
            iteration=1,
            is_warmup=False,
            started_at="2026-01-01T00:00:01Z",
            success=False,
            status_code=429,
            error_type="rate_limit",
            e2e_ms=50.0,
            cost_usd=0.0,
            quality=QualityResult(grader="python_assert", passed=False, score=0.0),
        ),
    ]

    samples = [
        TelemetrySample(
            timestamp="2026-01-01T00:00:01Z",
            target_name="cloud-test",
            cpu_percent=40.0,
            ram_used_gb=8.0,
            ram_total_gb=16.0,
            vram_used_gb=4.5,
        ),
        TelemetrySample(
            timestamp="2026-01-01T00:00:02Z",
            target_name="cloud-test",
            cpu_percent=60.0,
            ram_used_gb=9.5,
            ram_total_gb=16.0,
            vram_used_gb=6.0,
        ),
    ]

    summary = aggregate_group_summary(
        run_id="r1",
        target=target,
        workload_name="w1",
        concurrency=2,
        traces=traces,
        wall_time_s=2.0,
        telemetry_samples=samples,
    )

    assert summary.total_requests == 3
    assert summary.successful_requests == 2
    assert summary.failed_requests == 1
    assert summary.rate_limited_requests == 1
    assert summary.error_rate == pytest.approx(1 / 3)
    assert summary.ttft_p50_ms == pytest.approx(150.0)
    assert summary.tpot_p50_ms == pytest.approx(15.0)
    assert summary.aggregate_output_tps == pytest.approx(60 / 2.0)
    assert summary.requests_per_sec == pytest.approx(2 / 2.0)
    assert summary.total_cost_usd == pytest.approx(0.006)
    assert summary.cost_per_1k_requests_usd == pytest.approx(3.0)
    assert summary.evaluated_count == 3
    assert summary.passed_count == 1
    assert summary.quality_pass_rate == pytest.approx(1 / 3)
    assert summary.cost_per_passed_task_usd == pytest.approx(0.006)
    assert summary.category_scores == {"coding": 0.0, "reasoning": 1.0}
    assert summary.peak_ram_gb == 9.5
    assert summary.peak_vram_gb == 6.0
    assert summary.mean_cpu_percent == 50.0
