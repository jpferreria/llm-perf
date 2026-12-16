"""Typer CLI for llm-perf."""

from __future__ import annotations

import asyncio
import os
from importlib import resources
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from llm_perf.config import load_config
from llm_perf.datasets import load_dataset
from llm_perf.reporting import (
    export_markdown,
    generate_html_report,
    render_comparison_table,
    render_summary_table,
)
from llm_perf.runner import BenchmarkRunner
from llm_perf.storage import StorageManager

app = typer.Typer(
    name="llm-perf",
    help="Benchmark local (Ollama, vLLM) and cloud LLMs on latency, throughput, cost, and quality.",
    no_args_is_help=True,
)
console = Console()


def _fail(exc: Exception) -> None:
    console.print(f"[bold red]Error:[/bold red] {exc}")
    raise typer.Exit(code=1) from exc


@app.command()
def run(
    config_path: Path = typer.Argument(..., help="Path to benchmark YAML config"),
    target: list[str] | None = typer.Option(None, "--target", help="Filter specific target name(s)"),
    workload: list[str] | None = typer.Option(
        None, "--workload", help="Filter specific workload name(s)"
    ),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Override output directory"),
    html: Path | None = typer.Option(None, "--html", help="Write interactive Plotly HTML report"),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write Markdown summary table"),
    offline: bool = typer.Option(False, "--offline", help="Embed plotly.js in HTML report"),
    allow_code_exec: bool = typer.Option(
        False,
        "--allow-code-exec",
        help="Allow python_assert grader to execute model-generated Python in an isolated temp dir",
    ),
) -> None:
    """Execute a benchmark suite and store results."""
    try:
        cfg = load_config(config_path)
        if output_dir is not None:
            cfg.output_dir = str(output_dir)
        if allow_code_exec:
            cfg.allow_code_exec = True

        runner = BenchmarkRunner(
            cfg,
            target_filter=set(target) if target else None,
            workload_filter=set(workload) if workload else None,
        )
        metadata, summaries, _traces, telemetry = asyncio.run(runner.run())
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(exc)
        return

    console.print(f"[bold green]Completed run:[/bold green] {metadata.run_id}")
    render_summary_table(summaries, console)

    if html is not None:
        out_html = generate_html_report(
            run_metas=[metadata],
            summaries=summaries,
            telemetry=telemetry,
            output_path=html,
            offline=offline,
        )
        console.print(f"HTML report written to [cyan]{out_html}[/cyan]")

    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(export_markdown(summaries), encoding="utf-8")
        console.print(f"Markdown summary written to [cyan]{markdown}[/cyan]")


@app.command("list")
def list_runs(
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Results directory"),
    limit: int = typer.Option(20, "--limit", help="Maximum runs to display"),
) -> None:
    """List recorded benchmark runs from DuckDB."""
    storage = StorageManager(output_dir)
    runs = storage.list_runs(limit=limit)
    if not runs:
        console.print(f"[yellow]No runs found in {output_dir}[/yellow]")
        return

    table = Table(title=f"Stored Runs ({output_dir})")
    table.add_column("Run ID", style="bold cyan", no_wrap=True)
    table.add_column("Benchmark")
    table.add_column("Created At")
    table.add_column("Targets", justify="right")
    table.add_column("Workloads", justify="right")
    table.add_column("Requests", justify="right")
    table.add_column("Total Cost", justify="right")

    for r in runs:
        table.add_row(
            r["run_id"],
            r["benchmark_name"],
            r["created_at"],
            str(r["targets"]),
            str(r["workloads"]),
            str(r["total_requests"]),
            f"${r['total_cost_usd']:.4f}",
        )
    console.print(table)


@app.command()
def compare(
    run_a: str = typer.Argument(..., help="Baseline run ID"),
    run_b: str | None = typer.Argument(
        None, help="Candidate run ID (omit if comparing two targets within run_a via --targets)"
    ),
    targets: str | None = typer.Option(
        None, "--targets", help="Comma-separated pair `baseline,candidate` within a single run"
    ),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Results directory"),
    html: Path | None = typer.Option(None, "--html", help="Optional combined HTML report"),
    offline: bool = typer.Option(False, "--offline", help="Embed plotly.js in HTML report"),
) -> None:
    """Compare two runs side-by-side or two targets inside a single run."""
    storage = StorageManager(output_dir)

    try:
        if targets and run_b is None:
            parts = [p.strip() for p in targets.split(",") if p.strip()]
            if len(parts) != 2:
                raise typer.BadParameter("--targets must be two comma-separated target names")
            base_target, cand_target = parts
            all_sums = storage.load_run_summaries(run_a)
            base_sums = [s for s in all_sums if s.target_name == base_target]
            cand_sums = [s for s in all_sums if s.target_name == cand_target]
            render_comparison_table(
                base_sums,
                cand_sums,
                console,
                baseline_label=base_target,
                candidate_label=cand_target,
                match_by_target=False,
            )
            metas = [storage.load_run_metadata(run_a)]
            combined_sums = base_sums + cand_sums
            telemetry = storage.load_run_telemetry(run_a)
        else:
            if run_b is None:
                raise typer.BadParameter("Provide either `run_b` or `--targets A,B`")
            base_sums = storage.load_run_summaries(run_a)
            cand_sums = storage.load_run_summaries(run_b)
            render_comparison_table(
                base_sums,
                cand_sums,
                console,
                baseline_label=run_a,
                candidate_label=run_b,
                match_by_target=True,
            )
            metas = [storage.load_run_metadata(run_a), storage.load_run_metadata(run_b)]
            combined_sums = base_sums + cand_sums
            telemetry = storage.load_run_telemetry(run_a) + storage.load_run_telemetry(run_b)
    except (FileNotFoundError, ValueError) as exc:
        _fail(exc)
        return

    if html is not None:
        out_html = generate_html_report(
            run_metas=metas,
            summaries=combined_sums,
            telemetry=telemetry,
            output_path=html,
            offline=offline,
        )
        console.print(f"HTML report written to [cyan]{out_html}[/cyan]")


@app.command()
def report(
    run_ids: list[str] = typer.Argument(..., help="One or more run IDs"),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Results directory"),
    html: Path = typer.Option(Path("results/report.html"), "--html", help="Output HTML path"),
    markdown: Path | None = typer.Option(None, "--markdown", help="Optional Markdown path"),
    offline: bool = typer.Option(False, "--offline", help="Embed plotly.js in HTML report"),
) -> None:
    """Generate an HTML and/or Markdown report across one or more stored runs."""
    storage = StorageManager(output_dir)
    try:
        metas = [storage.load_run_metadata(rid) for rid in run_ids]
        summaries = [s for rid in run_ids for s in storage.load_run_summaries(rid)]
        telemetry = [t for rid in run_ids for t in storage.load_run_telemetry(rid)]
    except (FileNotFoundError, ValueError) as exc:
        _fail(exc)
        return

    out_html = generate_html_report(
        run_metas=metas,
        summaries=summaries,
        telemetry=telemetry,
        output_path=html,
        offline=offline,
    )
    console.print(f"HTML report written to [cyan]{out_html}[/cyan]")
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(export_markdown(summaries), encoding="utf-8")
        console.print(f"Markdown summary written to [cyan]{markdown}[/cyan]")


@app.command()
def validate(
    config_path: Path = typer.Argument(..., help="Path to benchmark YAML config"),
) -> None:
    """Validate config schema, datasets, and environment credential presence."""
    try:
        cfg = load_config(config_path)
        console.print(f"[bold green]Valid config:[/bold green] {cfg.name}")

        for w in cfg.workloads:
            cases, digest = load_dataset(w.dataset, max_prompts=w.max_prompts)
            console.print(
                f"  Workload [cyan]{w.name}[/cyan]: {len(cases)} prompts "
                f"(hash={digest}, concurrency={w.concurrency})"
            )
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(exc)
        return

    for t in cfg.targets:
        if t.api_key_env:
            is_set = bool(os.environ.get(t.api_key_env))
            status = "[green]SET[/green]" if is_set else "[yellow]MISSING[/yellow]"
            console.print(
                f"  Target [cyan]{t.name}[/cyan] ({t.provider}:{t.model}) "
                f"env {t.api_key_env}: {status}"
            )
        else:
            console.print(
                f"  Target [cyan]{t.name}[/cyan] ({t.provider}:{t.model}) "
                f"local={t.is_local} base_url={t.base_url}"
            )


@app.command("init-config")
def init_config(
    preset: str = typer.Option("mock", "--preset", help="Preset: mock, ollama, or example"),
    output: Path = typer.Option(Path("benchmark.yaml"), "--output", help="Destination YAML file"),
) -> None:
    """Scaffold a starter benchmark YAML configuration file."""
    valid_presets = ("mock", "ollama", "example")
    if preset not in valid_presets:
        raise typer.BadParameter(
            f"Unknown preset '{preset}'. Choose from: {', '.join(valid_presets)}"
        )
    preset_text = resources.files("llm_perf.data.presets").joinpath(f"{preset}.yaml").read_text(
        encoding="utf-8"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(preset_text, encoding="utf-8")
    console.print(f"Wrote {preset} config to [cyan]{output}[/cyan]")
