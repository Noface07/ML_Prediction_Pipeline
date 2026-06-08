"""
Prediction Service — Configuration.

All settings loaded from environment variables / .env file.
"""

from __future__ import annotations

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for the Prediction Service."""

    # ── MQTT ──────────────────────────────────────────────────────────
    MQTT_BROKER: str = "tcp://216.48.184.131:15579"
    MQTT_CLIENT_ID: str = "prediction-svc"
    MQTT_USERNAME: str = "portal"
    MQTT_PASSWORD: str = "dt0Unw7QRh"
    MQTT_KEEPALIVE: int = 60

    # ── Training API ──────────────────────────────────────────────────
    TRAINING_API_BASE_URL: str = "http://localhost:8000"
    TRAINING_API_TOKEN: str = ""
    TRAINING_API_TIMEOUT_SECONDS: float = 30.0

    # ── Paths ─────────────────────────────────────────────────────────
    REGISTRY_PATH: str = "registry.yaml"
    MODELS_DIR: str = "models"
    BASELINES_DIR: str = "baselines"
    PATTERNS_DIR: str = "patterns"

    # ── Executor tuning ───────────────────────────────────────────────
    THREAD_POOL_SIZE: int | None = None   # None → min(32, cpu_count+4)
    PROCESS_POOL_SIZE: int | None = None  # None → max(2, cpu_count-1)
    MAX_ASYNC_TASKS: int = 200
    THREAD_QUEUE_DEPTH_CAP: int = 100

    # ── Background task intervals ─────────────────────────────────────
    HEALTH_INTERVAL_SECONDS: int = 30
    EVICTION_INTERVAL_SECONDS: int = 60
    REGISTRY_WATCH_INTERVAL_SECONDS: int = 10
    PKL_WATCH_INTERVAL_SECONDS: int = 10

    # ── Baseline memory ───────────────────────────────────────────────
    MAX_BASELINE_MEMORY_MB: int = 512

    # ── Timeouts ──────────────────────────────────────────────────────
    DEFAULT_TIMEOUT_MS: int = 3000
    MAX_TIMEOUT_MS: int = 30000
    ASYNC_HARD_TIMEOUT_SECONDS: float = 5.0

    # ── Shutdown ──────────────────────────────────────────────────────
    SHUTDOWN_GRACE_SECONDS: int = 2

    model_config = {"env_file": ".env", "extra": "ignore"}

    # ── Derived helpers ───────────────────────────────────────────────
    @property
    def mqtt_host(self) -> str:
        """Parse host from tcp://host:port broker string."""
        url = self.MQTT_BROKER.replace("tcp://", "").replace("mqtt://", "")
        return url.split(":")[0]

    @property
    def mqtt_port(self) -> int:
        """Parse port from broker string."""
        url = self.MQTT_BROKER.replace("tcp://", "").replace("mqtt://", "")
        parts = url.split(":")
        return int(parts[1]) if len(parts) > 1 else 1883

    @property
    def thread_pool_size(self) -> int:
        if self.THREAD_POOL_SIZE:
            return self.THREAD_POOL_SIZE
        return min(32, (os.cpu_count() or 4) + 4)

    @property
    def process_pool_size(self) -> int:
        if self.PROCESS_POOL_SIZE:
            return self.PROCESS_POOL_SIZE
        return max(2, (os.cpu_count() or 2) - 1)


settings = Settings()
