"""
Prediction Service — Health Monitor.

Publishes periodic heartbeat and tracks request counters.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Callable


class HealthMonitor:
    def __init__(self) -> None:
        self._start_time = time.monotonic()
        self._total = 0
        self._success = 0
        self._errors = 0
        self._warnings = 0
        self._latencies: list[float] = []
        self._lock = asyncio.Lock()

    async def record_success(self, latency_ms: float, has_warnings: bool) -> None:
        async with self._lock:
            self._total += 1
            self._success += 1
            if has_warnings:
                self._warnings += 1
            self._latencies.append(latency_ms)
            if len(self._latencies) > 10000:
                self._latencies = self._latencies[-10000:]

    async def record_error(self, latency_ms: float) -> None:
        async with self._lock:
            self._total += 1
            self._errors += 1
            self._latencies.append(latency_ms)

    def uptime_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def avg_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return round(sum(self._latencies) / len(self._latencies), 1)

    def request_snapshot(self) -> dict:
        return {
            "total": self._total,
            "success": self._success,
            "errors": self._errors,
            "warnings": self._warnings,
            "avg_latency_ms": self.avg_latency_ms(),
        }

    def build_heartbeat(
        self,
        model_cache,
        registry,
        baseline_cache,
        executor_manager,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        return {
            "status": "healthy",
            "timestamp": now,
            "uptime_seconds": round(self.uptime_seconds(), 1),
            "models": model_cache.get_status_snapshot(registry),
            "baselines_loaded": baseline_cache.available(),
            "executor": executor_manager.status(),
            "requests": self.request_snapshot(),
        }

    async def heartbeat_loop(
        self,
        interval_seconds: int,
        publish_fn: Callable,
        model_cache,
        registry,
        baseline_cache,
        executor_manager,
    ) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            payload = self.build_heartbeat(model_cache, registry, baseline_cache, executor_manager)
            await publish_fn("service/status", payload, qos=0)
