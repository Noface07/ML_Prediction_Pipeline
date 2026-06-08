"""
Prediction Service — Registry Loader.

Loads and hot-reloads the registry.yaml file.
"""

from __future__ import annotations

import asyncio
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from prediction_service.logger import get_logger, log

logger = get_logger(__name__)


class RegistryEntry:
    """Parsed registry entry for one model_id."""

    def __init__(self, model_id: str, data: dict[str, Any]) -> None:
        self.model_id = model_id
        self.training_model_id: str | None = data.get("training_model_id") or None
        self.loader: str = data["loader"]  # joblib | builtin_statistical
        self.input_type: str = data["input_type"]  # single_row | window | ref_window
        self.executor: str = data["executor"]  # async_coro | thread | process
        self.load_policy: str = data["load_policy"]  # always | lazy | none
        self.ttl_seconds: float | None = data.get("ttl_seconds")
        self.min_window: int = data.get("min_window", 1)
        self.preferred_window: int = data.get("preferred_window", self.min_window)
        self.output_tag: str = data["output_tag"]
        self.output_type: str = data["output_type"]
        self.confidence_threshold: float | None = data.get("confidence_threshold")
        self.online_fit: bool = data.get("online_fit", False)
        self.online_fit_min_rows: int = data.get("online_fit_min_rows", 200)
        self.sigma_levels: list[float] = data.get("sigma_levels", [1.5, 2.0, 3.0])
        self.baselines_dir: str = data.get("baselines_dir", "baselines/")
        self.allow_imputation: bool = data.get("allow_imputation", False)
        self.raw: dict[str, Any] = data

    def is_statistical(self) -> bool:
        return self.loader == "builtin_statistical"

    def is_ml(self) -> bool:
        return self.loader == "joblib"


class RegistryLoader:
    """Loads registry.yaml and watches it for hot-reload."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._entries: dict[str, RegistryEntry] = {}
        self._mtime: float = 0.0
        self._lock = asyncio.Lock()

    def load(self) -> None:
        """Load (or reload) the registry. Raises on malformed YAML."""
        raw = self._path.read_text(encoding="utf-8")
        data: dict = yaml.safe_load(raw)
        if not data or "models" not in data:
            raise ValueError("registry.yaml must contain a top-level 'models' key")
        entries: dict[str, RegistryEntry] = {}
        for model_id, cfg in data["models"].items():
            try:
                entries[model_id] = RegistryEntry(model_id, cfg)
            except KeyError as exc:
                raise ValueError(
                    f"Registry entry '{model_id}' missing required field: {exc}"
                ) from exc
        self._entries = entries
        self._mtime = self._path.stat().st_mtime
        log(logger, "info", f"Registry loaded: {len(entries)} models")

    async def hot_reload(self, interval_seconds: int) -> None:
        """Background task: check mtime every interval_seconds, reload on change."""
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                mtime = self._path.stat().st_mtime
                if mtime != self._mtime:
                    log(logger, "info", "Registry file changed — reloading")
                    async with self._lock:
                        self.load()
            except Exception as exc:
                log(logger, "error", f"Registry hot-reload failed: {exc}", exc_info=True)

    def get_entry(self, model_id: str) -> RegistryEntry | None:
        return self._entries.get(model_id)

    def all_entries(self) -> dict[str, RegistryEntry]:
        return dict(self._entries)

    def always_models(self) -> list[RegistryEntry]:
        return [e for e in self._entries.values() if e.load_policy == "always"]

    def reload(self) -> None:
        """Explicit reload (from control message)."""
        self.load()
