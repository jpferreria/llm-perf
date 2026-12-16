"""Local hardware telemetry collector (CPU, RAM, and optional NVIDIA GPU via NVML)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime
from typing import Any

import psutil

from llm_perf.models import TelemetrySample

_BYTES_PER_GB = 1024**3


class LocalTelemetrySampler:
    """Async context manager that periodically samples local CPU, RAM, and GPU metrics."""

    def __init__(self, target_name: str, interval_s: float = 0.5, enabled: bool = True) -> None:
        self.target_name = target_name
        self.interval_s = max(0.1, interval_s)
        self.enabled = enabled
        self.samples: list[TelemetrySample] = []
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._nvml: Any = None
        self._nvml_handle: Any = None

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount() > 0:
                self._nvml = pynvml
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None
            self._nvml_handle = None

    def _shutdown_nvml(self) -> None:
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
            self._nvml = None
            self._nvml_handle = None

    def _capture_once(self) -> TelemetrySample:
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        gpu_util: float | None = None
        vram_used: float | None = None
        vram_total: float | None = None
        gpu_power: float | None = None

        if self._nvml is not None and self._nvml_handle is not None:
            with contextlib.suppress(Exception):
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                gpu_util = float(util.gpu)
            with contextlib.suppress(Exception):
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                vram_used = round(mem.used / _BYTES_PER_GB, 3)
                vram_total = round(mem.total / _BYTES_PER_GB, 3)
            with contextlib.suppress(Exception):
                mw = self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                gpu_power = round(mw / 1000.0, 2)

        return TelemetrySample(
            timestamp=datetime.now(UTC).isoformat(),
            target_name=self.target_name,
            cpu_percent=float(cpu_pct),
            ram_used_gb=round(vm.used / _BYTES_PER_GB, 3),
            ram_total_gb=round(vm.total / _BYTES_PER_GB, 3),
            gpu_util_percent=gpu_util,
            vram_used_gb=vram_used,
            vram_total_gb=vram_total,
            gpu_power_w=gpu_power,
        )

    async def _loop(self) -> None:
        # Prime psutil cpu_percent baseline
        psutil.cpu_percent(interval=None)
        self.samples.append(self._capture_once())
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
            except TimeoutError:
                self.samples.append(self._capture_once())

    async def __aenter__(self) -> LocalTelemetrySampler:
        if self.enabled:
            self._init_nvml()
            self._stop_event.clear()
            self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._task is not None:
            self._stop_event.set()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._shutdown_nvml()
