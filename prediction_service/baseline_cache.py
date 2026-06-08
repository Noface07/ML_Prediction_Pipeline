"""
Prediction Service — Baseline Cache.

Loads .parquet baseline files for drift detection.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import numpy as np

from prediction_service.config import settings
from prediction_service.logger import get_logger, log

logger = get_logger(__name__)


class BaselineCache:
    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}
        self._lock = asyncio.Lock()

    def _load_all_sync(self, baselines_dir: str) -> tuple[dict[str, np.ndarray], list[str]]:
        """Synchronous baseline loading (runs in executor)."""
        import pandas as pd
        cache: dict[str, np.ndarray] = {}
        failed: list[str] = []
        max_bytes = settings.MAX_BASELINE_MEMORY_MB * 1024 * 1024
        used_bytes = 0

        parquet_files = sorted(
            Path(baselines_dir).glob("*.parquet"),
            key=lambda p: p.stat().st_size,
        )

        for pfile in parquet_files:
            name = pfile.stem
            try:
                df = pd.read_parquet(str(pfile))
                arr = df.to_numpy(dtype=float)
                arr_bytes = arr.nbytes
                if used_bytes + arr_bytes > max_bytes:
                    log(logger, "warning", f"Skipping baseline '{name}' — memory budget exceeded")
                    continue
                cache[name] = arr
                used_bytes += arr_bytes
                log(logger, "info", f"Baseline loaded: '{name}' shape={arr.shape}")
            except Exception as exc:
                log(logger, "error", f"Baseline load failed for '{name}': {exc}", exc_info=True)
                failed.append(name)

        return cache, failed

    async def load_all(self, baselines_dir: str) -> list[str]:
        """
        Load all .parquet baselines at startup.
        Returns list of failed file names.
        """
        if not os.path.isdir(baselines_dir):
            log(logger, "info", f"Baselines dir '{baselines_dir}' not found — skipping")
            return []

        loop = asyncio.get_event_loop()
        cache, failed = await loop.run_in_executor(None, self._load_all_sync, baselines_dir)

        async with self._lock:
            self._cache = cache

        return failed

    async def reload(self, baselines_dir: str) -> list[str]:
        """Re-scan and atomically swap the baseline cache."""
        loop = asyncio.get_event_loop()
        cache, failed = await loop.run_in_executor(None, self._load_all_sync, baselines_dir)
        async with self._lock:
            self._cache = cache
        log(logger, "info", f"Baselines reloaded: {len(cache)} loaded, {len(failed)} failed")
        return failed

    def get(self, baseline_ref: str) -> np.ndarray | None:
        return self._cache.get(baseline_ref)

    def available(self) -> list[str]:
        return list(self._cache.keys())
