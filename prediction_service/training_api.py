"""
Prediction Service — Training API HTTP Client.

Fetches .pkl and _meta.json from the Training API.
All I/O runs through loop.run_in_executor() — never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx

from prediction_service.config import settings
from prediction_service.logger import get_logger, log

logger = get_logger(__name__)


class TrainingAPIError(Exception):
    """Raised when the Training API is unreachable or returns an error."""
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _build_headers() -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if settings.TRAINING_API_TOKEN:
        headers["Authorization"] = f"Bearer {settings.TRAINING_API_TOKEN}"
    return headers


def _fetch_meta_sync(training_model_id: str) -> dict[str, Any]:
    """Synchronous: fetch metadata JSON from Training API."""
    url = f"{settings.TRAINING_API_BASE_URL}/v1/models/{training_model_id}"
    try:
        with httpx.Client(timeout=settings.TRAINING_API_TIMEOUT_SECONDS) as client:
            resp = client.get(url, headers=_build_headers())
        if resp.status_code == 404:
            raise TrainingAPIError("MODEL_FILE_NOT_FOUND", f"Training API 404 for model {training_model_id}")
        resp.raise_for_status()
        return resp.json()
    except TrainingAPIError:
        raise
    except Exception as exc:
        raise TrainingAPIError(
            "TRAINING_API_UNREACHABLE",
            f"HTTP request to Training API failed: {exc}",
        ) from exc


def _download_pkl_sync(training_model_id: str, dest_path: str) -> None:
    """Synchronous: download .pkl binary to dest_path."""
    url = f"{settings.TRAINING_API_BASE_URL}/v1/models/{training_model_id}/download"
    try:
        with httpx.Client(timeout=settings.TRAINING_API_TIMEOUT_SECONDS) as client:
            with client.stream("GET", url, headers=_build_headers()) as resp:
                if resp.status_code == 404:
                    raise TrainingAPIError("MODEL_FILE_NOT_FOUND", f"Training API 404 download for model {training_model_id}")
                resp.raise_for_status()
                Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        f.write(chunk)
    except TrainingAPIError:
        raise
    except Exception as exc:
        raise TrainingAPIError(
            "TRAINING_API_UNREACHABLE",
            f"HTTP download from Training API failed: {exc}",
        ) from exc


async def fetch_model(
    training_model_id: str,
    models_dir: str,
) -> dict[str, Any]:
    """
    Fetch model from Training API (or use cached files on disk).

    Returns the metadata dict. Also ensures the .pkl file is on disk.
    Raises TrainingAPIError on any failure.
    """
    pkl_path = os.path.join(models_dir, f"{training_model_id}.pkl")
    meta_path = os.path.join(models_dir, f"{training_model_id}_meta.json")

    loop = asyncio.get_event_loop()

    # 1. Use cached files if both exist
    if os.path.exists(pkl_path) and os.path.exists(meta_path):
        log(logger, "info", f"Using cached model files for {training_model_id}")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 2. Fetch metadata from API
    log(logger, "info", f"Fetching metadata from Training API for {training_model_id}")
    meta: dict[str, Any] = await loop.run_in_executor(
        None, _fetch_meta_sync, training_model_id
    )

    # 3. Download pkl file
    log(logger, "info", f"Downloading .pkl for {training_model_id}")
    await loop.run_in_executor(None, _download_pkl_sync, training_model_id, pkl_path)

    # 4. Save meta JSON
    os.makedirs(models_dir, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    log(logger, "info", f"Model {training_model_id} fetched and cached", model_id=training_model_id)
    return meta


async def refresh_meta(training_model_id: str, models_dir: str) -> dict[str, Any]:
    """
    Re-fetch only the metadata JSON, overwriting local _meta.json.
    Used by refresh_model_meta control action.
    """
    meta_path = os.path.join(models_dir, f"{training_model_id}_meta.json")
    loop = asyncio.get_event_loop()
    meta: dict[str, Any] = await loop.run_in_executor(
        None, _fetch_meta_sync, training_model_id
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    log(logger, "info", f"Meta refreshed for {training_model_id}", model_id=training_model_id)
    return meta
