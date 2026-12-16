"""CLI tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from llm_perf.cli import app

runner = CliRunner()


def test_cli_init_validate_run_list_compare_report(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bench.yaml"
    out_dir = tmp_path / "results"
    html_path = tmp_path / "report.html"
    md_path = tmp_path / "summary.md"

    # 1. init-config
    res_init = runner.invoke(app, ["init-config", "--preset", "mock", "--output", str(cfg_path)])
    assert res_init.exit_code == 0
    assert cfg_path.exists()

    # 2. validate
    res_val = runner.invoke(app, ["validate", str(cfg_path)])
    assert res_val.exit_code == 0
    assert "Valid config" in res_val.stdout

    # 3. run (filtered to 2 targets and 1 workload for fast CLI test)
    res_run = runner.invoke(
        app,
        [
            "run",
            str(cfg_path),
            "--target",
            "fast-local-mock",
            "--target",
            "balanced-cloud-mock",
            "--workload",
            "serving-suite",
            "--output-dir",
            str(out_dir),
            "--html",
            str(html_path),
            "--markdown",
            str(md_path),
        ],
    )
    assert res_run.exit_code == 0
    assert "Completed run:" in res_run.stdout
    assert html_path.exists()
    assert md_path.exists()

    # Extract run_id from output
    run_id = ""
    for line in res_run.stdout.splitlines():
        if "Completed run:" in line:
            run_id = line.split("Completed run:")[-1].strip()
            break
    assert run_id

    # 4. list
    res_list = runner.invoke(app, ["list", "--output-dir", str(out_dir)])
    assert res_list.exit_code == 0
    assert run_id in res_list.stdout

    # 5. compare two targets within the same run
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            run_id,
            "--targets",
            "fast-local-mock,balanced-cloud-mock",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_cmp.exit_code == 0
    assert "Comparison:" in res_cmp.stdout

    # 6. report
    rep_html = tmp_path / "rebuilt.html"
    res_rep = runner.invoke(
        app,
        ["report", run_id, "--output-dir", str(out_dir), "--html", str(rep_html)],
    )
    assert res_rep.exit_code == 0
    assert rep_html.exists()

    # 7. second run & compare across two distinct runs
    res_run_b = runner.invoke(
        app,
        [
            "run",
            str(cfg_path),
            "--target",
            "fast-local-mock",
            "--target",
            "balanced-cloud-mock",
            "--workload",
            "serving-suite",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_run_b.exit_code == 0
    run_b_id = ""
    for line in res_run_b.stdout.splitlines():
        if "Completed run:" in line:
            run_b_id = line.split("Completed run:")[-1].strip()
            break
    assert run_b_id and run_b_id != run_id

    res_cmp_runs = runner.invoke(
        app,
        ["compare", run_id, run_b_id, "--output-dir", str(out_dir)],
    )
    assert res_cmp_runs.exit_code == 0
    assert "Comparison:" in res_cmp_runs.stdout

    # 8. graceful CLI error handling on invalid run_id or missing config
    res_bad_run = runner.invoke(app, ["compare", "../escape", run_b_id, "--output-dir", str(out_dir)])
    assert res_bad_run.exit_code == 1
    assert "Error:" in res_bad_run.stdout

    res_missing_cfg = runner.invoke(app, ["validate", str(tmp_path / "does_not_exist.yaml")])
    assert res_missing_cfg.exit_code == 1
    assert "Error:" in res_missing_cfg.stdout
