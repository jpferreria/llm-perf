"""Terminal tables, run comparisons, Markdown export, and interactive Plotly HTML reports."""

from __future__ import annotations

import html
from collections import defaultdict
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from rich.console import Console
from rich.table import Table

from llm_perf.models import GroupSummary, RunMetadata, TelemetrySample


def _fmt(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_usd(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "—"
    return f"${val:.{decimals}f}"


def render_summary_table(summaries: list[GroupSummary], console: Console) -> None:
    """Print a Rich summary table across targets, workloads, and concurrency levels."""
    table = Table(title="llm-perf Benchmark Summary", show_lines=False)
    table.add_column("Target", style="bold cyan")
    table.add_column("Provider/Model")
    table.add_column("Workload")
    table.add_column("Conc", justify="right")
    table.add_column("TTFT p50/p95 (ms)", justify="right")
    table.add_column("TPOT p50 (ms)", justify="right")
    table.add_column("Out tok/s", justify="right")
    table.add_column("Agg tok/s", justify="right")
    table.add_column("Err %", justify="right")
    table.add_column("Cost/1k", justify="right")
    table.add_column("Quality %", justify="right")
    table.add_column("$/Pass", justify="right")

    for s in summaries:
        ttft_str = f"{_fmt(s.ttft_p50_ms, 0)} / {_fmt(s.ttft_p95_ms, 0)}"
        err_style = "red" if s.error_rate > 0 else "green"
        qual_style = (
            "green"
            if (s.quality_pass_rate or 0) >= 0.8
            else ("yellow" if (s.quality_pass_rate or 0) >= 0.5 else "red")
        )
        table.add_row(
            s.target_name,
            f"{s.provider}:{s.model}",
            s.workload_name,
            str(s.concurrency),
            ttft_str,
            _fmt(s.tpot_p50_ms, 1),
            _fmt(s.mean_output_tps, 1),
            _fmt(s.aggregate_output_tps, 1),
            f"[{err_style}]{_fmt_pct(s.error_rate)}[/{err_style}]",
            _fmt_usd(s.cost_per_1k_requests_usd, 3),
            (
                f"[{qual_style}]{_fmt_pct(s.quality_pass_rate)}[/{qual_style}]"
                if s.quality_pass_rate is not None
                else "—"
            ),
            _fmt_usd(s.cost_per_passed_task_usd, 5),
        )

    console.print(table)


def _delta_pct(base: float | None, cand: float | None, lower_is_better: bool = True) -> str:
    if base is None or cand is None or base == 0:
        return "—"
    pct = ((cand - base) / abs(base)) * 100.0
    sign = "+" if pct > 0 else ""
    good = (pct <= 0) if lower_is_better else (pct >= 0)
    color = "green" if good else "red"
    return f"[{color}]{sign}{pct:.1f}%[/{color}]"


def _delta_pp(base: float | None, cand: float | None) -> str:
    if base is None or cand is None:
        return "—"
    pp = (cand - base) * 100.0
    sign = "+" if pp > 0 else ""
    color = "green" if pp >= 0 else "red"
    return f"[{color}]{sign}{pp:.1f}pp[/{color}]"


def render_comparison_table(
    baseline_summaries: list[GroupSummary],
    candidate_summaries: list[GroupSummary],
    console: Console,
    *,
    baseline_label: str = "Baseline",
    candidate_label: str = "Candidate",
    match_by_target: bool = True,
) -> None:
    """Render side-by-side comparison deltas between two sets of summaries."""
    table = Table(title=f"Comparison: {baseline_label} vs {candidate_label}")
    if match_by_target:
        table.add_column("Target", style="bold cyan")
    else:
        table.add_column("Targets", style="bold cyan")
    table.add_column("Workload")
    table.add_column("Conc", justify="right")
    table.add_column("TTFT p50 (ms)", justify="right")
    table.add_column("Δ TTFT", justify="right")
    table.add_column("Out tok/s", justify="right")
    table.add_column("Δ tok/s", justify="right")
    table.add_column("Quality %", justify="right")
    table.add_column("Δ Quality", justify="right")
    table.add_column("Cost/1k", justify="right")

    if match_by_target:
        base_map = {(s.target_name, s.workload_name, s.concurrency): s for s in baseline_summaries}
        cand_map = {(s.target_name, s.workload_name, s.concurrency): s for s in candidate_summaries}
        keys = sorted(set(base_map) | set(cand_map))
        pairs = [
            (k[0], k[1], k[2], base_map.get(k), cand_map.get(k))
            for k in keys
        ]
    else:
        base_map = {(s.workload_name, s.concurrency): s for s in baseline_summaries}
        cand_map = {(s.workload_name, s.concurrency): s for s in candidate_summaries}
        keys = sorted(set(base_map) | set(cand_map))
        pairs = [
            (f"{baseline_label} → {candidate_label}", k[0], k[1], base_map.get(k), cand_map.get(k))
            for k in keys
        ]

    for label, workload_name, conc, b, c in pairs:
        ttft_cell = f"{_fmt(b.ttft_p50_ms if b else None, 0)} → {_fmt(c.ttft_p50_ms if c else None, 0)}"
        tps_cell = f"{_fmt(b.mean_output_tps if b else None, 1)} → {_fmt(c.mean_output_tps if c else None, 1)}"
        qual_cell = f"{_fmt_pct(b.quality_pass_rate if b else None)} → {_fmt_pct(c.quality_pass_rate if c else None)}"
        cost_cell = f"{_fmt_usd(b.cost_per_1k_requests_usd if b else None, 3)} → {_fmt_usd(c.cost_per_1k_requests_usd if c else None, 3)}"
        table.add_row(
            label,
            workload_name,
            str(conc),
            ttft_cell,
            _delta_pct(b.ttft_p50_ms if b else None, c.ttft_p50_ms if c else None, lower_is_better=True),
            tps_cell,
            _delta_pct(b.mean_output_tps if b else None, c.mean_output_tps if c else None, lower_is_better=False),
            qual_cell,
            _delta_pp(b.quality_pass_rate if b else None, c.quality_pass_rate if c else None),
            cost_cell,
        )

    console.print(table)


def _md_escape(val: str) -> str:
    """Escape pipes and newlines so Markdown table structure stays intact."""
    return val.replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def export_markdown(summaries: list[GroupSummary]) -> str:
    """Format summaries as a GitHub-flavored Markdown table."""
    lines = [
        "| Target | Model | Workload | Conc | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Out tok/s | Agg tok/s | Err % | Cost / 1k | Quality % | $/Pass |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {_md_escape(s.target_name)} | `{_md_escape(s.provider)}:{_md_escape(s.model)}` | {_md_escape(s.workload_name)} | {s.concurrency} "
            f"| {_fmt(s.ttft_p50_ms, 1)} | {_fmt(s.ttft_p95_ms, 1)} | {_fmt(s.tpot_p50_ms, 1)} "
            f"| {_fmt(s.mean_output_tps, 1)} | {_fmt(s.aggregate_output_tps, 1)} "
            f"| {_fmt_pct(s.error_rate)} | {_fmt_usd(s.cost_per_1k_requests_usd, 3)} "
            f"| {_fmt_pct(s.quality_pass_rate)} | {_fmt_usd(s.cost_per_passed_task_usd, 5)} |"
        )
    return "\n".join(lines) + "\n"


def _figure_html(fig: go.Figure, include_js: bool | str) -> str:
    fig.update_layout(
        template="plotly_white",
        margin={"l": 55, "r": 25, "t": 55, "b": 50},
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return pio.to_html(fig, full_html=False, include_plotlyjs=include_js)


def generate_html_report(
    *,
    run_metas: list[RunMetadata],
    summaries: list[GroupSummary],
    telemetry: list[TelemetrySample],
    output_path: str | Path,
    offline: bool = False,
) -> Path:
    """Generate a self-contained or CDN-linked interactive Plotly HTML comparison report."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    include_js: bool | str = True if offline else "cdn"
    chart_divs: list[str] = []
    first_chart = True

    def add_chart(fig: go.Figure) -> None:
        nonlocal first_chart
        js_mode = include_js if first_chart else False
        first_chart = False
        chart_divs.append(f'<div class="card">{_figure_html(fig, js_mode)}</div>')

    # 1. Pareto Frontier: Quality Pass Rate (%) vs E2E Latency p50 (ms)
    qual_summaries = [
        s for s in summaries if s.quality_pass_rate is not None and s.e2e_p50_ms is not None
    ]
    if qual_summaries:
        fig_pareto_lat = go.Figure()
        by_target: dict[str, list[GroupSummary]] = defaultdict(list)
        for s in qual_summaries:
            by_target[s.target_name].append(s)
        for target_name, items in by_target.items():
            safe_target = html.escape(target_name)
            fig_pareto_lat.add_trace(
                go.Scatter(
                    x=[s.e2e_p50_ms for s in items],
                    y=[(s.quality_pass_rate or 0.0) * 100.0 for s in items],
                    mode="markers+text",
                    name=safe_target,
                    text=[f"{html.escape(s.target_name)} (c={s.concurrency})" for s in items],
                    textposition="top center",
                    marker={
                        "size": [max(12, min(42, (s.mean_output_tps or 20) * 0.4)) for s in items],
                        "opacity": 0.85,
                    },
                    hovertemplate=(
                        "<b>%{text}</b><br>E2E p50: %{x:.1f} ms<br>"
                        "Quality: %{y:.1f}%<extra></extra>"
                    ),
                )
            )
        fig_pareto_lat.update_layout(
            title="Pareto Frontier: Quality Pass Rate (%) vs. E2E Latency p50 (ms)",
            xaxis_title="E2E Latency p50 (ms) — lower is better",
            yaxis_title="Quality Pass Rate (%) — higher is better",
            yaxis_range=[-5, 108],
        )
        add_chart(fig_pareto_lat)

    # 2. Pareto Frontier: Quality Pass Rate (%) vs Cost ($ / 1k requests)
    cost_qual = [
        s
        for s in summaries
        if s.quality_pass_rate is not None
        and s.cost_per_1k_requests_usd is not None
        and s.cost_per_1k_requests_usd > 0
    ]
    if cost_qual:
        fig_pareto_cost = go.Figure()
        by_target = defaultdict(list)
        for s in cost_qual:
            by_target[s.target_name].append(s)
        for target_name, items in by_target.items():
            safe_target = html.escape(target_name)
            fig_pareto_cost.add_trace(
                go.Scatter(
                    x=[s.cost_per_1k_requests_usd for s in items],
                    y=[(s.quality_pass_rate or 0.0) * 100.0 for s in items],
                    mode="markers+text",
                    name=safe_target,
                    text=[
                        f"{html.escape(s.target_name)} ({html.escape(s.workload_name)})"
                        for s in items
                    ],
                    textposition="top center",
                    marker={"size": 16, "opacity": 0.85},
                )
            )
        fig_pareto_cost.update_layout(
            title="Pareto Frontier: Quality Pass Rate (%) vs. Cost ($ per 1k Requests)",
            xaxis_title="Cost per 1k Requests (USD) — lower is better",
            yaxis_title="Quality Pass Rate (%) — higher is better",
            yaxis_range=[-5, 108],
        )
        add_chart(fig_pareto_cost)

    # 3. Latency Comparison: TTFT p50 / p95 and TPOT p50
    if summaries:
        labels = [
            f"{html.escape(s.target_name)} | {html.escape(s.workload_name)} (c={s.concurrency})"
            for s in summaries
        ]
        fig_lat = go.Figure(
            data=[
                go.Bar(name="TTFT p50 (ms)", x=labels, y=[s.ttft_p50_ms or 0 for s in summaries]),
                go.Bar(name="TTFT p95 (ms)", x=labels, y=[s.ttft_p95_ms or 0 for s in summaries]),
                go.Bar(name="TPOT p50 (ms)", x=labels, y=[s.tpot_p50_ms or 0 for s in summaries]),
            ]
        )
        fig_lat.update_layout(
            title="Latency Breakdown (TTFT p50/p95 & TPOT p50)",
            barmode="group",
            yaxis_title="Milliseconds (ms)",
        )
        add_chart(fig_lat)

    # 4. Throughput & Concurrency Scaling
    multi_conc = any(len({s.concurrency for s in summaries if s.target_name == t}) > 1 for t in {s.target_name for s in summaries})
    if multi_conc:
        fig_scale = go.Figure()
        grouped: dict[tuple[str, str], list[GroupSummary]] = defaultdict(list)
        for s in summaries:
            grouped[(s.target_name, s.workload_name)].append(s)
        for (t_name, w_name), items in grouped.items():
            ordered = sorted(items, key=lambda x: x.concurrency)
            fig_scale.add_trace(
                go.Scatter(
                    x=[x.concurrency for x in ordered],
                    y=[x.aggregate_output_tps or 0 for x in ordered],
                    mode="lines+markers",
                    name=f"{html.escape(t_name)} ({html.escape(w_name)})",
                )
            )
        fig_scale.update_layout(
            title="Concurrency Scaling: Aggregate Throughput (tok/s)",
            xaxis_title="Concurrency",
            yaxis_title="Aggregate Output Tokens / sec",
        )
        add_chart(fig_scale)

    # 5. Quality Score Breakdown by Category
    cat_entries = [s for s in summaries if s.category_scores]
    if cat_entries:
        all_cats = sorted({cat for s in cat_entries for cat in s.category_scores})
        safe_cats = [html.escape(c) for c in all_cats]
        fig_cat = go.Figure()
        # Group by target (averaging across concurrency/workloads if multiple)
        target_cats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for s in cat_entries:
            for cat, sc in s.category_scores.items():
                target_cats[s.target_name][cat].append(sc * 100.0)
        for target_name, cats in target_cats.items():
            fig_cat.add_trace(
                go.Bar(
                    name=html.escape(target_name),
                    x=safe_cats,
                    y=[
                        (sum(cats[c]) / len(cats[c])) if cats.get(c) else 0.0
                        for c in all_cats
                    ],
                )
            )
        fig_cat.update_layout(
            title="Quality Score by Category (%)",
            barmode="group",
            yaxis_title="Mean Score (%)",
            yaxis_range=[0, 105],
        )
        add_chart(fig_cat)

    # 6. Local Resource Telemetry
    if telemetry:
        fig_tel = go.Figure()
        tel_by_target: dict[str, list[TelemetrySample]] = defaultdict(list)
        for sample in telemetry:
            tel_by_target[sample.target_name].append(sample)
        for target_name, samples in tel_by_target.items():
            safe_target = html.escape(target_name)
            fig_tel.add_trace(
                go.Scatter(
                    x=list(range(len(samples))),
                    y=[s.ram_used_gb for s in samples],
                    mode="lines",
                    name=f"{safe_target} RAM (GB)",
                )
            )
            if any(s.vram_used_gb is not None for s in samples):
                fig_tel.add_trace(
                    go.Scatter(
                        x=list(range(len(samples))),
                        y=[s.vram_used_gb for s in samples],
                        mode="lines",
                        name=f"{safe_target} VRAM (GB)",
                    )
                )
        fig_tel.update_layout(
            title="Local Memory Telemetry Over Run Samples",
            xaxis_title="Sample Index",
            yaxis_title="Memory Used (GB)",
        )
        add_chart(fig_tel)

    rows_html = []
    for s in summaries:
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(s.run_id)}</td>"
            f"<td><strong>{html.escape(s.target_name)}</strong></td>"
            f"<td><code>{html.escape(s.provider)}:{html.escape(s.model)}</code></td>"
            f"<td>{html.escape(s.workload_name)}</td>"
            f"<td>{s.concurrency}</td>"
            f"<td>{_fmt(s.ttft_p50_ms, 1)}</td>"
            f"<td>{_fmt(s.ttft_p95_ms, 1)}</td>"
            f"<td>{_fmt(s.tpot_p50_ms, 1)}</td>"
            f"<td>{_fmt(s.mean_output_tps, 1)}</td>"
            f"<td>{_fmt(s.aggregate_output_tps, 1)}</td>"
            f"<td>{_fmt_pct(s.error_rate)}</td>"
            f"<td>{_fmt_usd(s.cost_per_1k_requests_usd, 3)}</td>"
            f"<td>{_fmt_pct(s.quality_pass_rate)}</td>"
            f"<td>{_fmt_usd(s.cost_per_passed_task_usd, 5)}</td>"
            "</tr>"
        )

    run_badges = " ".join(
        f'<span class="badge">{html.escape(m.run_id)} ({html.escape(m.benchmark_name)})</span>'
        for m in run_metas
    )
    csp_script_src = "'unsafe-inline' 'unsafe-eval'" if offline else "https://cdn.plot.ly 'unsafe-inline' 'unsafe-eval'"
    csp_content = (
        f"default-src 'none'; script-src {csp_script_src}; "
        "style-src 'unsafe-inline'; img-src data: blob:;"
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta http-equiv="Content-Security-Policy" content="{csp_content}" />
  <title>llm-perf Benchmark Report</title>
  <style>
    body {{
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 0; padding: 24px; background: #f8fafc; color: #0f172a;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    h1 {{ margin-bottom: 6px; }}
    .meta {{ margin-bottom: 20px; color: #475569; }}
    .badge {{
      display: inline-block; background: #e2e8f0; color: #1e293b;
      padding: 4px 10px; border-radius: 999px; font-size: 12px; margin-right: 6px;
    }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
    .card {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
      padding: 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    tr:hover {{ background: #f8fafc; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>llm-perf Benchmark Report</h1>
    <div class="meta">Runs: {run_badges}</div>
    <div class="grid">
      {''.join(chart_divs)}
      <div class="card">
        <h2>Summary Table</h2>
        <table>
          <thead>
            <tr>
              <th>Run ID</th><th>Target</th><th>Model</th><th>Workload</th><th>Conc</th>
              <th>TTFT p50</th><th>TTFT p95</th><th>TPOT p50</th><th>Out tok/s</th>
              <th>Agg tok/s</th><th>Err %</th><th>Cost / 1k</th><th>Quality %</th><th>$/Pass</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
    </div>
  </div>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
