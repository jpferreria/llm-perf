"""Async benchmark orchestrator with warmup, concurrency sweeps, telemetry, and grading."""

from __future__ import annotations

import asyncio
import platform
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psutil

from llm_perf.config import BenchmarkConfig, TargetConfig, WorkloadConfig
from llm_perf.datasets import apply_cache_bust, load_dataset
from llm_perf.metrics import aggregate_group_summary, compute_request_derived_metrics
from llm_perf.models import (
    GroupSummary,
    PromptCase,
    QualityResult,
    RequestTrace,
    RunMetadata,
    TelemetrySample,
)
from llm_perf.providers import BaseProvider, create_provider
from llm_perf.quality import evaluate_response
from llm_perf.storage import StorageManager
from llm_perf.telemetry import LocalTelemetrySampler


def _generate_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{uuid.uuid4().hex[:6]}"


def _collect_host_info() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / (1024**3), 2),
    }


class BenchmarkRunner:
    """Executes configured targets and workloads and persists traces and summaries."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        target_filter: set[str] | None = None,
        workload_filter: set[str] | None = None,
        save_results: bool = True,
    ) -> None:
        self.config = config
        self.target_filter = target_filter
        self.workload_filter = workload_filter
        self.save_results = save_results

    def _selected_targets(self) -> list[TargetConfig]:
        if not self.target_filter:
            return list(self.config.targets)
        selected = [t for t in self.config.targets if t.name in self.target_filter]
        if not selected:
            raise ValueError(f"No matching targets for filter: {sorted(self.target_filter)}")
        return selected

    def _selected_workloads(self) -> list[WorkloadConfig]:
        if not self.workload_filter:
            return list(self.config.workloads)
        selected = [w for w in self.config.workloads if w.name in self.workload_filter]
        if not selected:
            raise ValueError(f"No matching workloads for filter: {sorted(self.workload_filter)}")
        return selected

    async def _run_single(
        self,
        *,
        run_id: str,
        target: TargetConfig,
        provider: BaseProvider,
        workload: WorkloadConfig,
        concurrency: int,
        case: PromptCase,
        iteration: int,
        is_warmup: bool,
        prompt_text: str,
        semaphore: asyncio.Semaphore | None = None,
    ) -> tuple[RequestTrace, PromptCase]:
        started_at = datetime.now(UTC).isoformat()
        max_tokens = case.max_tokens if case.max_tokens is not None else target.max_tokens

        if semaphore is not None:
            async with semaphore:
                res = await provider.generate_stream(
                    prompt=prompt_text,
                    system=case.system,
                    max_tokens=max_tokens,
                    temperature=target.temperature,
                )
        else:
            res = await provider.generate_stream(
                prompt=prompt_text,
                system=case.system,
                max_tokens=max_tokens,
                temperature=target.temperature,
            )

        output_chars = len(res.response_text)
        output_tps, e2e_tps, chars_per_sec, cost_usd = compute_request_derived_metrics(
            success=res.success,
            ttft_ms=res.ttft_ms,
            e2e_ms=res.e2e_ms,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            output_chars=output_chars,
            pricing=target.pricing,
        )

        trace = RequestTrace(
            run_id=run_id,
            target_name=target.name,
            provider=target.provider,
            model=target.model,
            workload_name=workload.name,
            concurrency=concurrency,
            prompt_id=case.id,
            category=case.category,
            iteration=iteration,
            is_warmup=is_warmup,
            started_at=started_at,
            success=res.success,
            status_code=res.status_code,
            error_type=res.error_type,
            error_message=res.error_message,
            ttft_ms=res.ttft_ms,
            tpot_ms=res.tpot_ms,
            e2e_ms=res.e2e_ms,
            itl_ms=res.itl_ms,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            reasoning_tokens=res.reasoning_tokens,
            token_count_source=res.token_count_source,
            output_tps=output_tps,
            e2e_tps=e2e_tps,
            chars_per_sec=chars_per_sec,
            output_chars=output_chars,
            cost_usd=cost_usd,
            server_metrics=res.server_metrics,
            response_text=res.response_text,
        )
        return trace, case

    async def run(
        self,
    ) -> tuple[RunMetadata, list[GroupSummary], list[RequestTrace], list[TelemetrySample]]:
        """Execute the full benchmark plan and return metadata, summaries, traces, and telemetry."""
        run_id = _generate_run_id()
        targets = self._selected_targets()
        workloads = self._selected_workloads()

        # Preload all datasets and capture SHA-256 hashes
        loaded_datasets: dict[str, list[PromptCase]] = {}
        dataset_hashes: dict[str, str] = {}
        for w in workloads:
            cases, digest = load_dataset(w.dataset, max_prompts=w.max_prompts)
            loaded_datasets[w.name] = cases
            dataset_hashes[w.name] = digest

        max_c = max(c for w in workloads for c in w.concurrency)
        limits = httpx.Limits(
            max_connections=max_c + 16,
            max_keepalive_connections=max_c + 16,
        )
        max_timeout = max(t.timeout_s for t in targets)

        all_traces: list[RequestTrace] = []
        all_summaries: list[GroupSummary] = []
        all_telemetry: list[TelemetrySample] = []

        async with httpx.AsyncClient(limits=limits, timeout=max_timeout) as shared_client:
            judge_provider: BaseProvider | None = (
                create_provider(self.config.judge, client=shared_client)
                if self.config.judge is not None
                else None
            )

            for target in targets:
                provider = create_provider(target, client=shared_client)
                sampler = LocalTelemetrySampler(
                    target_name=target.name,
                    interval_s=self.config.telemetry_interval_s,
                    enabled=bool(target.is_local),
                )

                async with sampler:
                    for workload in workloads:
                        cases = loaded_datasets[workload.name]

                        # 1. Warmup phase (sequential, excluded from aggregates)
                        for w_idx in range(workload.warmup_requests):
                            case = cases[w_idx % len(cases)]
                            prompt_text = (
                                apply_cache_bust(case.prompt, run_id, -(w_idx + 1))
                                if workload.cache_bust
                                else case.prompt
                            )
                            warmup_trace, _ = await self._run_single(
                                run_id=run_id,
                                target=target,
                                provider=provider,
                                workload=workload,
                                concurrency=1,
                                case=case,
                                iteration=0,
                                is_warmup=True,
                                prompt_text=prompt_text,
                            )
                            all_traces.append(warmup_trace)

                        # 2. Concurrency sweep
                        req_counter = 0
                        for conc in workload.concurrency:
                            semaphore = asyncio.Semaphore(conc)
                            tasks = []
                            for rep in range(workload.repeat):
                                for case in cases:
                                    req_counter += 1
                                    prompt_text = (
                                        apply_cache_bust(case.prompt, run_id, req_counter)
                                        if workload.cache_bust
                                        else case.prompt
                                    )
                                    tasks.append(
                                        self._run_single(
                                            run_id=run_id,
                                            target=target,
                                            provider=provider,
                                            workload=workload,
                                            concurrency=conc,
                                            case=case,
                                            iteration=rep + 1,
                                            is_warmup=False,
                                            prompt_text=prompt_text,
                                            semaphore=semaphore,
                                        )
                                    )

                            tel_start = len(sampler.samples)
                            sweep_start = time.perf_counter()
                            pairs = await asyncio.gather(*tasks)
                            wall_time_s = max(0.0, time.perf_counter() - sweep_start)
                            tel_end = len(sampler.samples)

                            sweep_traces: list[RequestTrace] = []
                            # Grade responses after timing finishes so grading never skews latency.
                            for trace, case in pairs:
                                if workload.run_quality and case.eval is not None:
                                    if trace.success:
                                        trace.quality = await evaluate_response(
                                            case,
                                            trace.response_text,
                                            judge_provider=judge_provider,
                                            allow_code_exec=self.config.allow_code_exec,
                                        )
                                    else:
                                        trace.quality = QualityResult(
                                            grader=case.eval.type,
                                            passed=False,
                                            score=0.0,
                                            reason=f"Request failed: {trace.error_type or 'error'}",
                                        )
                                sweep_traces.append(trace)
                                all_traces.append(trace)

                            summary = aggregate_group_summary(
                                run_id=run_id,
                                target=target,
                                workload_name=workload.name,
                                concurrency=conc,
                                traces=sweep_traces,
                                wall_time_s=wall_time_s,
                                telemetry_samples=sampler.samples[tel_start:tel_end],
                            )
                            all_summaries.append(summary)

                all_telemetry.extend(sampler.samples)

        metadata = RunMetadata(
            run_id=run_id,
            benchmark_name=self.config.name,
            created_at=datetime.now(UTC).isoformat(),
            host_info=_collect_host_info(),
            dataset_hashes=dataset_hashes,
            config=self.config.redacted_dict(),
        )

        if self.save_results:
            storage = StorageManager(Path(self.config.output_dir))
            storage.save_run(
                metadata=metadata,
                summaries=all_summaries,
                traces=all_traces,
                telemetry=all_telemetry,
            )

        return metadata, all_summaries, all_traces, all_telemetry
