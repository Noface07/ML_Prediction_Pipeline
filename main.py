"""
Prediction Service — Entry Point.

Startup sequence (exact order per spec):
  1. Load and validate registry.yaml
  2. Load 'always' policy models from Training API
  3. Load all baseline parquets
  4. Initialize executor pools
  5. Start background tasks
  6. Connect to MQTT broker (with exponential backoff)
  7. Subscribe to predict/req/# and service/control
  8. Publish service/status ready
  9. Begin processing messages
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys

# ── Windows: aiomqtt/paho-mqtt require SelectorEventLoop (not Proactor) ─
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from prediction_service.baseline_cache import BaselineCache
from prediction_service.config import settings
from prediction_service.control import ControlHandler
from prediction_service.executor import ExecutorManager
from prediction_service.health import HealthMonitor
from prediction_service.logger import get_logger, log
from prediction_service.model_cache import ModelCache, set_status_publish_fn
from prediction_service.mqtt_client import MQTTClient
from prediction_service.registry_loader import RegistryLoader
from prediction_service.router import Router

logger = get_logger("main")


async def main() -> None:
    log(logger, "info", "=== Prediction Service starting ===")

    # ── Ensure runtime directories exist ─────────────────────────────────
    for d in [settings.MODELS_DIR, settings.BASELINES_DIR, settings.PATTERNS_DIR]:
        os.makedirs(d, exist_ok=True)

    # ── Shared state ──────────────────────────────────────────────────────
    shutdown_event = asyncio.Event()
    mqtt_client = MQTTClient()
    health = HealthMonitor()
    executor = ExecutorManager()
    baseline_cache = BaselineCache()
    model_cache = ModelCache()
    registry = RegistryLoader(settings.REGISTRY_PATH)

    # Wire up model_cache status publish
    set_status_publish_fn(mqtt_client.publish)

    # ── STEP 1: Load registry ─────────────────────────────────────────────
    log(logger, "info", "Step 1: Loading registry.yaml")
    try:
        registry.load()
    except Exception as exc:
        log(logger, "error", f"FATAL: registry.yaml failed to load: {exc}", exc_info=True)
        sys.exit(1)

    # ── STEP 2: Load 'always' models ──────────────────────────────────────
    log(logger, "info", "Step 2: Loading 'always' policy models")
    models_loaded: list[str] = []
    for entry in registry.always_models():
        if not entry.training_model_id:
            log(logger, "warning", f"Model '{entry.model_id}' has no training_model_id — skipping", model_id=entry.model_id)
            continue
        try:
            await model_cache.load_model(entry)
            models_loaded.append(entry.model_id)
        except Exception as exc:
            log(logger, "error", f"Failed to load model '{entry.model_id}': {exc}", model_id=entry.model_id, exc_info=True)
            await mqtt_client.publish("service/model_status", {
                "model_id": entry.model_id,
                "status": "load_failed",
                "error": str(exc),
            }, qos=0)

    # ── STEP 3: Load baselines ────────────────────────────────────────────
    log(logger, "info", "Step 3: Loading baseline parquets")
    baseline_failed = await baseline_cache.load_all(settings.BASELINES_DIR)
    if baseline_failed:
        for ref in baseline_failed:
            await mqtt_client.publish("service/model_status", {
                "baseline_ref": ref,
                "status": "BASELINE_LOAD_FAILED",
            }, qos=0)

    # ── STEP 4: Initialize executor pools ─────────────────────────────────
    log(logger, "info", "Step 4: Initializing executor pools")
    executor.init()

    # ── Build component graph ─────────────────────────────────────────────
    router = Router(
        registry=registry,
        model_cache=model_cache,
        baseline_cache=baseline_cache,
        executor=executor,
        health=health,
        publish_fn=mqtt_client.publish,
    )

    control = ControlHandler(
        registry=registry,
        model_cache=model_cache,
        baseline_cache=baseline_cache,
        health_monitor=health,
        executor_manager=executor,
        publish_fn=mqtt_client.publish,
        shutdown_event=shutdown_event,
        config=settings,
    )

    # ── STEP 5: Start background tasks ────────────────────────────────────
    log(logger, "info", "Step 5: Starting background tasks")
    tasks: list[asyncio.Task] = [
        asyncio.create_task(
            model_cache.ttl_eviction_loop(settings.EVICTION_INTERVAL_SECONDS, registry),
            name="ttl-eviction",
        ),
        asyncio.create_task(
            health.heartbeat_loop(
                settings.HEALTH_INTERVAL_SECONDS,
                mqtt_client.publish,
                model_cache,
                registry,
                baseline_cache,
                executor,
            ),
            name="heartbeat",
        ),
        asyncio.create_task(
            registry.hot_reload(settings.REGISTRY_WATCH_INTERVAL_SECONDS),
            name="registry-watcher",
        ),
        asyncio.create_task(
            model_cache.pkl_mtime_watcher(settings.PKL_WATCH_INTERVAL_SECONDS),
            name="pkl-watcher",
        ),
    ]

    # OS signal handlers
    def _signal_handler() -> None:
        log(logger, "info", "OS signal received — initiating shutdown")
        shutdown_event.set()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass  # Windows doesn't support all signals in asyncio

    # ── STEPS 6-9: MQTT connect + message loop ────────────────────────────
    log(logger, "info", "Step 6-9: Connecting to MQTT and starting message loop")

    async def on_ready() -> None:
        """Called once MQTT is connected (after subscribe)."""
        baselines_loaded = baseline_cache.available()
        ready_payload = {
            "status": "ready",
            "models_loaded": models_loaded,
            "baselines_loaded": baselines_loaded,
        }
        await mqtt_client.publish("service/status", ready_payload, qos=0)
        log(logger, "info", f"Service ready. Models loaded: {models_loaded}")

    # Patch the MQTT client to call on_ready after subscribe
    # We inject it as a startup hook inside the client
    _original_run = mqtt_client.run

    async def _run_with_ready(msg_handler, ctrl_handler, shutdown_ev) -> None:
        # Schedule on_ready after a brief pause for subscription to complete
        async def _delayed_ready() -> None:
            await asyncio.sleep(0.5)
            await on_ready()

        asyncio.create_task(_delayed_ready(), name="on-ready")
        await _original_run(msg_handler, ctrl_handler, shutdown_ev)

    # Run MQTT loop (blocks until shutdown)
    try:
        await _run_with_ready(
            router.handle_message,
            control.handle,
            shutdown_event,
        )
    finally:
        # ── Graceful shutdown ───────────────────────────────────────────
        log(logger, "info", f"Shutdown: waiting up to {settings.SHUTDOWN_GRACE_SECONDS}s for in-flight requests")
        await asyncio.sleep(min(2, settings.SHUTDOWN_GRACE_SECONDS))

        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        executor.shutdown()
        log(logger, "info", "=== Prediction Service stopped ===")


if __name__ == "__main__":
    asyncio.run(main())
