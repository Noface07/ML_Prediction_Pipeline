"""
Prediction Service — Executor Pool Manager.

Manages ThreadPoolExecutor, ProcessPoolExecutor, and async semaphore.
Every computation that can block must go through this module.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import time
from typing import Any, Callable

from prediction_service.config import settings
from prediction_service.logger import get_logger, log
from prediction_service.validator import ValidationError

logger = get_logger(__name__)


class ExecutorManager:
    def __init__(self) -> None:
        self._thread_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._process_pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._async_semaphore: asyncio.Semaphore | None = None
        self._thread_queue_depth = 0
        self._process_queue_depth = 0
        self._async_active = 0

    def init(self) -> None:
        self._thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=settings.thread_pool_size,
            thread_name_prefix="pred-thread",
        )
        self._process_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=settings.process_pool_size,
        )
        self._async_semaphore = asyncio.Semaphore(settings.MAX_ASYNC_TASKS)
        log(logger, "info",
            f"Executors initialized: thread_pool={settings.thread_pool_size}, "
            f"process_pool={settings.process_pool_size}, async_tasks={settings.MAX_ASYNC_TASKS}")

    def shutdown(self) -> None:
        if self._thread_pool:
            self._thread_pool.shutdown(wait=True, cancel_futures=True)
        if self._process_pool:
            self._process_pool.shutdown(wait=True, cancel_futures=True)
        log(logger, "info", "Executors shut down")

    # ── Thread executor (ML model inference) ────────────────────────────

    async def run_in_thread(
        self,
        fn: Callable,
        *args: Any,
        timeout_seconds: float = 3.0,
        request_id: str | None = None,
        model_id: str | None = None,
    ) -> Any:
        if self._thread_queue_depth >= settings.THREAD_QUEUE_DEPTH_CAP:
            raise ValidationError(
                "EXECUTOR_UNAVAILABLE",
                "Thread pool queue is full.",
                queue_depth=self._thread_queue_depth,
                recoverable=True,
            )
        loop = asyncio.get_event_loop()
        self._thread_queue_depth += 1
        try:
            coro = loop.run_in_executor(self._thread_pool, fn, *args)
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            raise ValidationError(
                "TIMEOUT",
                f"Computation exceeded timeout of {timeout_seconds * 1000:.0f}ms.",
                recoverable=True,
            )
        except ValidationError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Thread executor error: {exc}") from exc
        finally:
            self._thread_queue_depth -= 1

    # ── Process executor (drift detection) ──────────────────────────────

    async def run_in_process(
        self,
        fn: Callable,
        *args: Any,
        timeout_seconds: float = 30.0,
        request_id: str | None = None,
        model_id: str | None = None,
    ) -> Any:
        loop = asyncio.get_event_loop()
        self._process_queue_depth += 1
        try:
            coro = loop.run_in_executor(self._process_pool, fn, *args)
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            raise ValidationError("TIMEOUT", f"Drift detection exceeded timeout {timeout_seconds}s.", recoverable=True)
        except (concurrent.futures.process.BrokenProcessPool, Exception) as exc:
            # Fallback: run in thread pool
            log(logger, "warning", f"Process pool unavailable ({exc}), falling back to thread pool")
            coro = loop.run_in_executor(self._thread_pool, fn, *args)
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        finally:
            self._process_queue_depth -= 1

    # ── Async semaphore (statistical methods) ───────────────────────────

    async def run_async(
        self,
        coro,
        timeout_seconds: float | None = None,
        request_id: str | None = None,
        model_id: str | None = None,
    ) -> Any:
        if timeout_seconds is None:
            timeout_seconds = settings.ASYNC_HARD_TIMEOUT_SECONDS
        sem = self._async_semaphore
        if sem.locked() and sem._value == 0:  # type: ignore[attr-defined]
            raise ValidationError(
                "EXECUTOR_UNAVAILABLE",
                f"Async task limit ({settings.MAX_ASYNC_TASKS}) reached.",
                recoverable=True,
            )
        async with sem:
            self._async_active += 1
            try:
                return await asyncio.wait_for(coro, timeout=timeout_seconds)
            except asyncio.TimeoutError:
                raise ValidationError("TIMEOUT", f"Async computation exceeded {timeout_seconds}s.", recoverable=True)
            finally:
                self._async_active -= 1

    # ── Status ───────────────────────────────────────────────────────────

    def status(self) -> dict:
        return {
            "thread_pool": {
                "active_workers": self._thread_queue_depth,
                "queue_depth": self._thread_queue_depth,
            },
            "process_pool": {
                "active_workers": self._process_queue_depth,
                "queue_depth": self._process_queue_depth,
            },
            "async_tasks": {
                "active": self._async_active,
            },
        }
