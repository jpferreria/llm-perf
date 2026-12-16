"""Persistence layer: immutable JSON/JSONL run artifacts and DuckDB analytics store."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb

from llm_perf.models import GroupSummary, RequestTrace, RunMetadata, TelemetrySample

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class StorageManager:
    """Stores per-run JSON/JSONL artifacts and indexes summaries/traces into DuckDB."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.runs_dir = self.output_dir / "runs"
        self.db_path = self.output_dir / "llm_perf.duckdb"

    def _safe_run_dir(self, run_id: str) -> Path:
        """Validate run_id and ensure the resolved directory stays inside runs_dir."""
        if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        base = self.runs_dir.resolve()
        candidate = (self.runs_dir / run_id).resolve()
        if not candidate.is_relative_to(base) or candidate == base:
            raise ValueError(f"Invalid run_id path: {run_id!r}")
        return self.runs_dir / run_id

    def _connect(self) -> duckdb.DuckDBPyConnection:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(self.db_path))
        self._ensure_schema(conn)
        return conn

    def _ensure_schema(self, conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id VARCHAR PRIMARY KEY,
                benchmark_name VARCHAR,
                created_at VARCHAR,
                host_json VARCHAR,
                config_json VARCHAR
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                run_id VARCHAR,
                target_name VARCHAR,
                provider VARCHAR,
                model VARCHAR,
                workload_name VARCHAR,
                concurrency INTEGER,
                total_requests INTEGER,
                successful_requests INTEGER,
                error_rate DOUBLE,
                ttft_p50_ms DOUBLE,
                ttft_p95_ms DOUBLE,
                ttft_p99_ms DOUBLE,
                tpot_p50_ms DOUBLE,
                tpot_p95_ms DOUBLE,
                itl_p95_ms DOUBLE,
                e2e_p50_ms DOUBLE,
                e2e_p95_ms DOUBLE,
                mean_output_tps DOUBLE,
                aggregate_output_tps DOUBLE,
                requests_per_sec DOUBLE,
                mean_chars_per_sec DOUBLE,
                total_input_tokens INTEGER,
                total_output_tokens INTEGER,
                total_cost_usd DOUBLE,
                cost_per_1k_requests_usd DOUBLE,
                evaluated_count INTEGER,
                passed_count INTEGER,
                quality_pass_rate DOUBLE,
                mean_quality_score DOUBLE,
                cost_per_passed_task_usd DOUBLE,
                peak_ram_gb DOUBLE,
                peak_vram_gb DOUBLE,
                summary_json VARCHAR
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                run_id VARCHAR,
                target_name VARCHAR,
                workload_name VARCHAR,
                concurrency INTEGER,
                prompt_id VARCHAR,
                category VARCHAR,
                is_warmup BOOLEAN,
                success BOOLEAN,
                ttft_ms DOUBLE,
                tpot_ms DOUBLE,
                e2e_ms DOUBLE,
                input_tokens INTEGER,
                output_tokens INTEGER,
                output_tps DOUBLE,
                cost_usd DOUBLE,
                quality_passed BOOLEAN,
                quality_score DOUBLE,
                error_type VARCHAR
            )
            """
        )

    def save_run(
        self,
        *,
        metadata: RunMetadata,
        summaries: list[GroupSummary],
        traces: list[RequestTrace],
        telemetry: list[TelemetrySample],
    ) -> Path:
        """Persist raw JSON/JSONL artifacts and transactionally upsert into DuckDB."""
        run_dir = self._safe_run_dir(metadata.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "metadata.json").write_text(
            metadata.model_dump_json(indent=2), encoding="utf-8"
        )
        (run_dir / "summary.json").write_text(
            json.dumps([s.model_dump(mode="json") for s in summaries], indent=2),
            encoding="utf-8",
        )
        with (run_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
            for trace in traces:
                f.write(trace.model_dump_json() + "\n")
        with (run_dir / "telemetry.jsonl").open("w", encoding="utf-8") as f:
            for sample in telemetry:
                f.write(sample.model_dump_json() + "\n")

        with self._connect() as conn:
            conn.begin()
            try:
                conn.execute("DELETE FROM summaries WHERE run_id = ?", [metadata.run_id])
                conn.execute("DELETE FROM traces WHERE run_id = ?", [metadata.run_id])
                conn.execute("DELETE FROM runs WHERE run_id = ?", [metadata.run_id])

                conn.execute(
                    "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                    [
                        metadata.run_id,
                        metadata.benchmark_name,
                        metadata.created_at,
                        json.dumps(metadata.host_info),
                        json.dumps(metadata.config),
                    ],
                )

                for s in summaries:
                    conn.execute(
                        """
                        INSERT INTO summaries VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?
                        )
                        """,
                        [
                            s.run_id,
                            s.target_name,
                            s.provider,
                            s.model,
                            s.workload_name,
                            s.concurrency,
                            s.total_requests,
                            s.successful_requests,
                            s.error_rate,
                            s.ttft_p50_ms,
                            s.ttft_p95_ms,
                            s.ttft_p99_ms,
                            s.tpot_p50_ms,
                            s.tpot_p95_ms,
                            s.itl_p95_ms,
                            s.e2e_p50_ms,
                            s.e2e_p95_ms,
                            s.mean_output_tps,
                            s.aggregate_output_tps,
                            s.requests_per_sec,
                            s.mean_chars_per_sec,
                            s.total_input_tokens,
                            s.total_output_tokens,
                            s.total_cost_usd,
                            s.cost_per_1k_requests_usd,
                            s.evaluated_count,
                            s.passed_count,
                            s.quality_pass_rate,
                            s.mean_quality_score,
                            s.cost_per_passed_task_usd,
                            s.peak_ram_gb,
                            s.peak_vram_gb,
                            s.model_dump_json(),
                        ],
                    )

                if traces:
                    conn.executemany(
                        """
                        INSERT INTO traces VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        [
                            [
                                t.run_id,
                                t.target_name,
                                t.workload_name,
                                t.concurrency,
                                t.prompt_id,
                                t.category,
                                t.is_warmup,
                                t.success,
                                t.ttft_ms,
                                t.tpot_ms,
                                t.e2e_ms,
                                t.input_tokens,
                                t.output_tokens,
                                t.output_tps,
                                t.cost_usd,
                                t.quality.passed if t.quality else None,
                                t.quality.score if t.quality else None,
                                t.error_type,
                            ]
                            for t in traces
                        ],
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        return run_dir

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List stored runs ordered newest-first."""
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.run_id,
                    r.benchmark_name,
                    r.created_at,
                    COUNT(DISTINCT s.target_name) AS targets,
                    COUNT(DISTINCT s.workload_name) AS workloads,
                    COALESCE(SUM(s.total_requests), 0) AS total_requests,
                    COALESCE(SUM(s.total_cost_usd), 0.0) AS total_cost_usd
                FROM runs r
                LEFT JOIN summaries s ON r.run_id = s.run_id
                GROUP BY r.run_id, r.benchmark_name, r.created_at
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                [limit],
            ).fetchall()

        return [
            {
                "run_id": row[0],
                "benchmark_name": row[1],
                "created_at": row[2],
                "targets": row[3],
                "workloads": row[4],
                "total_requests": row[5],
                "total_cost_usd": float(row[6]),
            }
            for row in rows
        ]

    def load_run_metadata(self, run_id: str) -> RunMetadata:
        """Load RunMetadata from artifact file or DuckDB."""
        run_dir = self._safe_run_dir(run_id)
        meta_path = run_dir / "metadata.json"
        if meta_path.exists():
            return RunMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if self.db_path.exists():
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT run_id, benchmark_name, created_at, host_json, config_json FROM runs WHERE run_id = ?",
                    [run_id],
                ).fetchone()
            if row is not None:
                return RunMetadata(
                    run_id=row[0],
                    benchmark_name=row[1],
                    created_at=row[2],
                    host_info=json.loads(row[3]),
                    config=json.loads(row[4]),
                )
        raise FileNotFoundError(f"Run metadata not found for run_id={run_id}")

    def load_run_summaries(self, run_id: str) -> list[GroupSummary]:
        """Load GroupSummary list for a run_id."""
        run_dir = self._safe_run_dir(run_id)
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
            return [GroupSummary.model_validate(item) for item in raw]
        if self.db_path.exists():
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT summary_json FROM summaries WHERE run_id = ?",
                    [run_id],
                ).fetchall()
            if rows:
                return [GroupSummary.model_validate_json(r[0]) for r in rows]
        raise FileNotFoundError(f"Run summaries not found for run_id={run_id}")

    def load_run_traces(self, run_id: str) -> list[RequestTrace]:
        """Load raw RequestTrace records for a run_id."""
        run_dir = self._safe_run_dir(run_id)
        traces_path = run_dir / "traces.jsonl"
        if not traces_path.exists():
            raise FileNotFoundError(f"Run traces not found for run_id={run_id}")
        traces: list[RequestTrace] = []
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                traces.append(RequestTrace.model_validate_json(line))
        return traces

    def load_run_telemetry(self, run_id: str) -> list[TelemetrySample]:
        """Load TelemetrySample records for a run_id (returns [] if absent)."""
        run_dir = self._safe_run_dir(run_id)
        telemetry_path = run_dir / "telemetry.jsonl"
        if not telemetry_path.exists():
            return []
        samples: list[TelemetrySample] = []
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(TelemetrySample.model_validate_json(line))
        return samples
