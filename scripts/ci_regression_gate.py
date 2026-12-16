#!/usr/bin/env python3
"""CI/CLI regression gate comparing a baseline and candidate llm-perf run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from llm_perf.models import GroupSummary  # noqa: E402
from llm_perf.storage import StorageManager  # noqa: E402


def evaluate_regression(
    baseline: list[GroupSummary],
    candidate: list[GroupSummary],
    *,
    max_ttft_regression_pct: float,
    max_tps_regression_pct: float,
    max_quality_drop_pp: float,
    max_error_rate: float,
) -> tuple[bool, list[dict[str, Any]], int]:
    """Compare matched summary groups and return (passed, violations, compared_count)."""
    base_map = {(s.target_name, s.workload_name, s.concurrency): s for s in baseline}
    cand_map = {(s.target_name, s.workload_name, s.concurrency): s for s in candidate}

    violations: list[dict[str, Any]] = []
    compared = 0

    for key in sorted(cand_map):
        c = cand_map[key]
        target, workload, conc = key
        if c.error_rate > max_error_rate:
            violations.append(
                {
                    "target": target,
                    "workload": workload,
                    "concurrency": conc,
                    "metric": "error_rate",
                    "baseline": None,
                    "candidate": round(c.error_rate, 4),
                    "threshold": max_error_rate,
                    "message": f"error_rate {c.error_rate:.2%} exceeds max {max_error_rate:.2%}",
                }
            )

        b = base_map.get(key)
        if b is None:
            continue
        compared += 1

        if b.ttft_p50_ms and c.ttft_p50_ms is not None:
            ttft_inc_pct = ((c.ttft_p50_ms - b.ttft_p50_ms) / b.ttft_p50_ms) * 100.0
            if ttft_inc_pct > max_ttft_regression_pct:
                violations.append(
                    {
                        "target": target,
                        "workload": workload,
                        "concurrency": conc,
                        "metric": "ttft_p50_ms",
                        "baseline": round(b.ttft_p50_ms, 2),
                        "candidate": round(c.ttft_p50_ms, 2),
                        "delta_pct": round(ttft_inc_pct, 2),
                        "threshold": max_ttft_regression_pct,
                        "message": (
                            f"TTFT p50 regressed by +{ttft_inc_pct:.1f}% "
                            f"({b.ttft_p50_ms:.1f}ms -> {c.ttft_p50_ms:.1f}ms, "
                            f"max +{max_ttft_regression_pct:.1f}%)"
                        ),
                    }
                )

        if b.mean_output_tps and c.mean_output_tps is not None:
            tps_drop_pct = ((b.mean_output_tps - c.mean_output_tps) / b.mean_output_tps) * 100.0
            if tps_drop_pct > max_tps_regression_pct:
                violations.append(
                    {
                        "target": target,
                        "workload": workload,
                        "concurrency": conc,
                        "metric": "mean_output_tps",
                        "baseline": round(b.mean_output_tps, 2),
                        "candidate": round(c.mean_output_tps, 2),
                        "delta_pct": round(-tps_drop_pct, 2),
                        "threshold": max_tps_regression_pct,
                        "message": (
                            f"Output tok/s dropped by {tps_drop_pct:.1f}% "
                            f"({b.mean_output_tps:.1f} -> {c.mean_output_tps:.1f}, "
                            f"max -{max_tps_regression_pct:.1f}%)"
                        ),
                    }
                )

        if b.quality_pass_rate is not None and c.quality_pass_rate is not None:
            drop_pp = (b.quality_pass_rate - c.quality_pass_rate) * 100.0
            if drop_pp > max_quality_drop_pp:
                violations.append(
                    {
                        "target": target,
                        "workload": workload,
                        "concurrency": conc,
                        "metric": "quality_pass_rate",
                        "baseline": round(b.quality_pass_rate * 100.0, 2),
                        "candidate": round(c.quality_pass_rate * 100.0, 2),
                        "delta_pp": round(-drop_pp, 2),
                        "threshold": max_quality_drop_pp,
                        "message": (
                            f"Quality dropped by {drop_pp:.1f}pp "
                            f"({b.quality_pass_rate:.1%} -> {c.quality_pass_rate:.1%}, "
                            f"max -{max_quality_drop_pp:.1f}pp)"
                        ),
                    }
                )

    return len(violations) == 0, violations, compared


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check llm-perf baseline vs candidate runs for regressions."
    )
    parser.add_argument("--output-dir", default="results", help="Results directory (default: results)")
    parser.add_argument("--baseline", help="Baseline run ID")
    parser.add_argument("--candidate", help="Candidate run ID")
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Automatically compare the two most recent runs in --output-dir",
    )
    parser.add_argument(
        "--max-ttft-regression-pct",
        type=float,
        default=15.0,
        help="Maximum allowed TTFT p50 increase percent (default: 15.0)",
    )
    parser.add_argument(
        "--max-tps-regression-pct",
        type=float,
        default=15.0,
        help="Maximum allowed output tok/s decrease percent (default: 15.0)",
    )
    parser.add_argument(
        "--max-quality-drop-pp",
        type=float,
        default=2.0,
        help="Maximum allowed quality pass-rate drop in percentage points (default: 2.0)",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=0.05,
        help="Maximum allowed candidate error rate fraction (default: 0.05)",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args(argv)

    storage = StorageManager(Path(args.output_dir))

    try:
        if args.latest:
            runs = storage.list_runs(limit=2)
            if len(runs) < 2:
                raise ValueError(
                    f"Need at least 2 runs in {args.output_dir} for --latest (found {len(runs)})"
                )
            candidate_id = runs[0]["run_id"]
            baseline_id = runs[1]["run_id"]
        else:
            if not args.baseline or not args.candidate:
                raise ValueError("Provide --latest OR both --baseline and --candidate")
            baseline_id = args.baseline
            candidate_id = args.candidate

        baseline = storage.load_run_summaries(baseline_id)
        candidate = storage.load_run_summaries(candidate_id)
    except (FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc), "passed": False}))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    passed, violations, compared = evaluate_regression(
        baseline,
        candidate,
        max_ttft_regression_pct=args.max_ttft_regression_pct,
        max_tps_regression_pct=args.max_tps_regression_pct,
        max_quality_drop_pp=args.max_quality_drop_pp,
        max_error_rate=args.max_error_rate,
    )

    report = {
        "passed": passed,
        "baseline_run_id": baseline_id,
        "candidate_run_id": candidate_id,
        "compared_groups": compared,
        "violations": violations,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASSED" if passed else "FAILED"
        print(f"Regression Gate {status}: {baseline_id} -> {candidate_id} ({compared} matched groups)")
        for v in violations:
            print(
                f"  - [{v['target']} | {v['workload']} | c={v['concurrency']}] {v['message']}"
            )

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
