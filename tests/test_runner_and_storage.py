"""Integration tests for BenchmarkRunner, StorageManager, and HTML reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_perf.config import BenchmarkConfig, PricingConfig, TargetConfig, WorkloadConfig
from llm_perf.reporting import generate_html_report
from llm_perf.runner import BenchmarkRunner
from llm_perf.storage import StorageManager


@pytest.mark.asyncio
async def test_end_to_end_runner_storage_redaction_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLOUD_KEY", "super-secret-value-12345")
    out_dir = tmp_path / "results"

    cfg = BenchmarkConfig(
        name="integration-suite",
        output_dir=str(out_dir),
        telemetry_interval_s=0.1,
        allow_code_exec=True,
        targets=[
            TargetConfig(
                name="local-mock",
                provider="mock",
                model="llama-mock",
                is_local=True,
                extra_body={"ttft_ms": 5, "tpot_ms": 1, "tokens": 12, "accuracy": 1.0},
            ),
            TargetConfig(
                name="cloud-mock",
                provider="mock",
                model="gpt-mock",
                is_local=False,
                api_key_env="FAKE_CLOUD_KEY",
                headers={"Authorization": "Bearer leak-check"},
                pricing=PricingConfig(input_per_1m=0.5, output_per_1m=1.5),
                extra_body={"ttft_ms": 8, "tpot_ms": 1, "tokens": 16, "accuracy": 0.8},
            ),
        ],
        workloads=[
            WorkloadConfig(
                name="qual",
                dataset="builtin:quality",
                concurrency=[1, 3],
                warmup_requests=1,
                max_prompts=4,
                cache_bust=True,
                run_quality=True,
            )
        ],
    )

    runner = BenchmarkRunner(cfg)
    metadata, summaries, traces, telemetry = await runner.run()

    assert len(summaries) == 4  # 2 targets * 2 concurrency levels
    # 2 targets * (1 warmup + 2 concurrency * 4 prompts) = 18 traces
    assert len(traces) == 18
    assert len(telemetry) >= 1  # local target sampled

    run_dir = out_dir / "runs" / metadata.run_id
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "traces.jsonl").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "telemetry.jsonl").exists()
    assert (out_dir / "llm_perf.duckdb").exists()

    # Verify secret redaction
    meta_raw = (run_dir / "metadata.json").read_text(encoding="utf-8")
    assert "super-secret-value-12345" not in meta_raw
    assert "leak-check" not in meta_raw
    meta_obj = json.loads(meta_raw)
    assert meta_obj["config"]["targets"][1]["headers"]["Authorization"] == "***REDACTED***"

    # Verify StorageManager round-trip
    storage = StorageManager(out_dir)
    runs = storage.list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == metadata.run_id
    loaded_sums = storage.load_run_summaries(metadata.run_id)
    assert len(loaded_sums) == 4

    # Verify DuckDB fallback when JSON artifact files are deleted
    (run_dir / "metadata.json").unlink()
    (run_dir / "summary.json").unlink()
    db_meta = storage.load_run_metadata(metadata.run_id)
    db_sums = storage.load_run_summaries(metadata.run_id)
    assert db_meta.run_id == metadata.run_id
    assert len(db_sums) == 4

    # Verify HTML report creation
    html_path = tmp_path / "report.html"
    generate_html_report(
        run_metas=[metadata],
        summaries=loaded_sums,
        telemetry=telemetry,
        output_path=html_path,
        offline=False,
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html_text
    assert "Pareto Frontier" in html_text
