"""Tests for CLI automation scripts in scripts/."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from llm_perf.models import GroupSummary, RunMetadata
from llm_perf.storage import StorageManager

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_summary(
    run_id: str,
    *,
    ttft_p50_ms: float = 50.0,
    mean_output_tps: float = 100.0,
    quality_pass_rate: float = 0.90,
    error_rate: float = 0.0,
) -> GroupSummary:
    return GroupSummary(
        run_id=run_id,
        target_name="t1",
        provider="mock",
        model="m1",
        workload_name="w1",
        concurrency=1,
        total_requests=10,
        successful_requests=int(10 * (1.0 - error_rate)),
        failed_requests=int(10 * error_rate),
        rate_limited_requests=0,
        error_rate=error_rate,
        ttft_p50_ms=ttft_p50_ms,
        mean_output_tps=mean_output_tps,
        quality_pass_rate=quality_pass_rate,
        wall_time_s=1.0,
    )


def test_ci_regression_gate_pass_fail_and_errors(tmp_path: Path) -> None:
    storage = StorageManager(tmp_path)
    storage.save_run(
        metadata=RunMetadata(
            run_id="run_base",
            benchmark_name="ci",
            created_at="2026-12-16T01:00:00Z",
        ),
        summaries=[_make_summary("run_base")],
        traces=[],
        telemetry=[],
    )
    storage.save_run(
        metadata=RunMetadata(
            run_id="run_good",
            benchmark_name="ci",
            created_at="2026-12-16T02:00:00Z",
        ),
        summaries=[_make_summary("run_good", ttft_p50_ms=52.0, mean_output_tps=98.0, quality_pass_rate=0.90)],
        traces=[],
        telemetry=[],
    )

    gate_script = ROOT_DIR / "scripts" / "ci_regression_gate.py"

    # Passing case with --latest + --json
    res_ok = subprocess.run(
        [sys.executable, str(gate_script), "--output-dir", str(tmp_path), "--latest", "--json"],
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0
    ok_payload = json.loads(res_ok.stdout)
    assert ok_payload["passed"] is True
    assert ok_payload["baseline_run_id"] == "run_base"
    assert ok_payload["candidate_run_id"] == "run_good"
    assert ok_payload["violations"] == []

    # Failing regression case across all 4 thresholds
    storage.save_run(
        metadata=RunMetadata(
            run_id="run_bad",
            benchmark_name="ci",
            created_at="2026-12-16T03:00:00Z",
        ),
        summaries=[
            _make_summary(
                "run_bad",
                ttft_p50_ms=100.0,
                mean_output_tps=50.0,
                quality_pass_rate=0.70,
                error_rate=0.20,
            )
        ],
        traces=[],
        telemetry=[],
    )
    res_bad = subprocess.run(
        [
            sys.executable,
            str(gate_script),
            "--output-dir",
            str(tmp_path),
            "--baseline",
            "run_base",
            "--candidate",
            "run_bad",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode == 2
    bad_payload = json.loads(res_bad.stdout)
    assert bad_payload["passed"] is False
    metrics = {v["metric"] for v in bad_payload["violations"]}
    assert metrics == {"error_rate", "ttft_p50_ms", "mean_output_tps", "quality_pass_rate"}

    # Invalid / path-traversal run_id exits 1 cleanly
    res_err = subprocess.run(
        [
            sys.executable,
            str(gate_script),
            "--output-dir",
            str(tmp_path),
            "--baseline",
            "../escape",
            "--candidate",
            "run_bad",
        ],
        capture_output=True,
        text=True,
    )
    assert res_err.returncode == 1
    assert "Error:" in res_err.stderr


def test_run_benchmark_and_ollama_sweep_scripts(tmp_path: Path) -> None:
    run_script = ROOT_DIR / "scripts" / "run_benchmark.sh"
    sweep_script = ROOT_DIR / "scripts" / "run_ollama_sweep.sh"

    res_help = subprocess.run([str(run_script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "Usage:" in res_help.stdout

    # Run 1
    res_r1 = subprocess.run(
        [
            str(run_script),
            "-c",
            "configs/mock_demo.yaml",
            "-o",
            str(tmp_path),
            "-t",
            "fast-local-mock",
            "-w",
            "serving-suite",
        ],
        capture_output=True,
        text=True,
    )
    assert res_r1.returncode == 0, res_r1.stderr
    assert (tmp_path / "latest_report.html").exists()
    assert (tmp_path / "latest_summary.md").exists()

    # Run 2 with --compare-latest
    res_r2 = subprocess.run(
        [
            str(run_script),
            "-c",
            "configs/mock_demo.yaml",
            "-o",
            str(tmp_path),
            "-t",
            "fast-local-mock",
            "-w",
            "serving-suite",
            "--compare-latest",
        ],
        capture_output=True,
        text=True,
    )
    assert res_r2.returncode == 0, res_r2.stderr
    assert (tmp_path / "latest_compare.html").exists()

    # Ollama sweep dry-run
    res_sweep = subprocess.run(
        [
            str(sweep_script),
            "--dry-run",
            "--concurrency",
            "1,4",
            "llama3.2",
            "qwen2.5:7b",
        ],
        capture_output=True,
        text=True,
    )
    assert res_sweep.returncode == 0, res_sweep.stderr
    assert "Valid config: ollama-sweep" in res_sweep.stdout
    assert "qwen2.5:7b" in res_sweep.stdout
