"""
Prediction Service — Model Cache.

Handles always / lazy / none load policies with TTL eviction.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib

from prediction_service.config import settings
from prediction_service.logger import get_logger, log
from prediction_service.registry_loader import RegistryEntry
from prediction_service.training_api import TrainingAPIError, fetch_model

logger = get_logger(__name__)

# Published by the health module; populated here
_status_publish_fn: Callable | None = None


def set_status_publish_fn(fn: Callable) -> None:
    global _status_publish_fn
    _status_publish_fn = fn


@dataclass
class CachedModel:
    model_id: str
    model_object: Any
    meta: dict[str, Any]
    pkl_path: str
    last_used: float = field(default_factory=time.monotonic)
    fit_timestamp: str | None = None   # for isolation forest online fit
    pkl_mtime: float = 0.0


class ModelCache:
    """
    Thread-safe in-memory model cache with async locks.
    """

    def __init__(self) -> None:
        self._cache: dict[str, CachedModel] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()

    def _get_lock(self, model_id: str) -> asyncio.Lock:
        if model_id not in self._locks:
            self._locks[model_id] = asyncio.Lock()
        return self._locks[model_id]

    # ── Public API ──────────────────────────────────────────────────────

    def get(self, model_id: str) -> CachedModel | None:
        entry = self._cache.get(model_id)
        if entry:
            entry.last_used = time.monotonic()
        return entry

    def put(self, model_id: str, entry: CachedModel) -> None:
        self._cache[model_id] = entry

    def evict(self, model_id: str, reason: str = "manual") -> bool:
        if model_id in self._cache:
            del self._cache[model_id]
            log(logger, "info", f"Model evicted: {model_id}", model_id=model_id)
            self._publish_model_status(model_id, "evicted", reason=reason)
            return True
        return False

    def evict_all_lazy(self, registry) -> list[str]:
        evicted = []
        for model_id, entry in list(self._cache.items()):
            reg_entry = registry.get_entry(model_id)
            if reg_entry and reg_entry.load_policy == "lazy":
                self.evict(model_id, reason="manual_evict_all")
                evicted.append(model_id)
        return evicted

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._cache

    def all_loaded(self) -> dict[str, CachedModel]:
        return dict(self._cache)

    # ── Load / fetch ────────────────────────────────────────────────────

    async def load_model(self, entry: RegistryEntry) -> CachedModel:
        """
        Load a model with per-model lock (prevents concurrent double-loads).
        Fetches from Training API if not cached on disk.
        Raises TrainingAPIError or RuntimeError on failure.
        """
        lock = self._get_lock(entry.model_id)
        async with lock:
            # Check cache again under lock
            cached = self._cache.get(entry.model_id)
            if cached:
                return cached

            training_model_id = entry.training_model_id
            if not training_model_id:
                raise RuntimeError(
                    f"Model '{entry.model_id}' has no training_model_id in registry"
                )

            models_dir = settings.MODELS_DIR
            pkl_path = os.path.join(models_dir, f"{training_model_id}.pkl")

            # Fetch (or use disk cache)
            meta = await fetch_model(training_model_id, models_dir)

            # Deserialize
            loop = asyncio.get_event_loop()
            model_obj = await loop.run_in_executor(None, joblib.load, pkl_path)

            pkl_mtime = Path(pkl_path).stat().st_mtime
            cached_entry = CachedModel(
                model_id=entry.model_id,
                model_object=model_obj,
                meta=meta,
                pkl_path=pkl_path,
                pkl_mtime=pkl_mtime,
            )
            self._cache[entry.model_id] = cached_entry
            log(
                logger, "info",
                f"Model loaded: {entry.model_id}",
                model_id=entry.model_id,
            )
            self._publish_model_status(entry.model_id, "loaded", training_model_id=training_model_id)
            return cached_entry

    async def ensure_loaded(self, entry: RegistryEntry) -> CachedModel:
        """Return from cache or trigger load (used by lazy policy on first request)."""
        cached = self.get(entry.model_id)
        if cached:
            return cached
        return await self.load_model(entry)

    # ── TTL eviction background task ────────────────────────────────────

    async def ttl_eviction_loop(self, interval_seconds: int, registry) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            now = time.monotonic()
            for model_id, entry in list(self._cache.items()):
                reg_entry = registry.get_entry(model_id)
                if not reg_entry or reg_entry.load_policy != "lazy":
                    continue
                ttl = reg_entry.ttl_seconds
                if ttl is None:
                    continue
                if (now - entry.last_used) > ttl:
                    log(logger, "info", f"TTL expired for {model_id}, evicting", model_id=model_id)
                    self.evict(model_id, reason="ttl")

    # ── Pkl mtime watcher for 'always' models ───────────────────────────

    async def pkl_mtime_watcher(self, interval_seconds: int) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            for model_id, entry in list(self._cache.items()):
                pkl = Path(entry.pkl_path)
                if not pkl.exists():
                    continue
                try:
                    mtime = pkl.stat().st_mtime
                    if mtime != entry.pkl_mtime:
                        log(logger, "info", f"PKL changed for {model_id}, hot-reloading", model_id=model_id)
                        loop = asyncio.get_event_loop()
                        new_obj = await loop.run_in_executor(None, joblib.load, str(pkl))
                        entry.model_object = new_obj
                        entry.pkl_mtime = mtime
                        log(logger, "info", f"Hot-reload complete for {model_id}", model_id=model_id)
                except Exception as exc:
                    log(logger, "error", f"PKL hot-reload failed for {model_id}: {exc}", model_id=model_id, exc_info=True)

    # ── Helpers ─────────────────────────────────────────────────────────

    def _publish_model_status(self, model_id: str, status: str, **kwargs) -> None:
        if _status_publish_fn:
            try:
                import asyncio as _asyncio
                payload = {"model_id": model_id, "status": status, **kwargs}
                loop = _asyncio.get_event_loop()
                if loop.is_running():
                    _asyncio.ensure_future(
                        _status_publish_fn("service/model_status", payload, qos=0)
                    )
            except Exception:
                pass

    def get_status_snapshot(self, registry) -> dict:
        snapshot = {}
        for model_id, entry in self._cache.items():
            reg = registry.get_entry(model_id)
            info: dict = {
                "loaded": True,
                "policy": reg.load_policy if reg else "unknown",
                "training_model_id": entry.meta.get("model_id"),
                "last_used": _monotonic_to_iso(entry.last_used),
            }
            if entry.fit_timestamp:
                info["fit_timestamp"] = entry.fit_timestamp
            snapshot[model_id] = info
        # Add not-loaded entries
        for model_id, reg in registry.all_entries().items():
            if model_id not in snapshot:
                snapshot[model_id] = {
                    "loaded": False,
                    "policy": reg.load_policy,
                    "last_used": None,
                }
        return snapshot


_start_time = time.monotonic()


def _monotonic_to_iso(mono: float) -> str:
    """Convert a monotonic timestamp to approximate ISO 8601 UTC string."""
    import datetime
    delta = mono - _start_time
    now = datetime.datetime.now(datetime.timezone.utc)
    approx = now - datetime.timedelta(seconds=(time.monotonic() - mono))
    return approx.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
