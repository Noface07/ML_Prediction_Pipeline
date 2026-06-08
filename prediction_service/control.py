"""
Prediction Service — Service Control Handler.

Processes messages from the service/control MQTT topic.
"""

from __future__ import annotations

from typing import Any, Callable

from prediction_service.logger import get_logger, log
from prediction_service.training_api import refresh_meta

logger = get_logger(__name__)


class ControlHandler:
    def __init__(
        self,
        registry,
        model_cache,
        baseline_cache,
        health_monitor,
        executor_manager,
        publish_fn: Callable,
        shutdown_event,
        config,
    ) -> None:
        self._registry = registry
        self._model_cache = model_cache
        self._baseline_cache = baseline_cache
        self._health = health_monitor
        self._executor = executor_manager
        self._publish = publish_fn
        self._shutdown_event = shutdown_event
        self._config = config

    async def handle(self, msg: dict[str, Any]) -> None:
        action = msg.get("action")
        log(logger, "info", f"Control message: {action}", action=action)

        if action == "reload_registry":
            await self._reload_registry()

        elif action == "reload_baselines":
            await self._reload_baselines()

        elif action == "refresh_model_meta":
            await self._refresh_model_meta()

        elif action == "evict_model":
            model_id = msg.get("model_id")
            if not model_id:
                log(logger, "warning", "evict_model: no model_id provided")
                return
            evicted = self._model_cache.evict(model_id, reason="manual")
            await self._publish(
                "service/model_status",
                {"model_id": model_id, "status": "evicted" if evicted else "not_cached", "reason": "manual"},
                qos=0,
            )

        elif action == "evict_all_lazy":
            evicted = self._model_cache.evict_all_lazy(self._registry)
            log(logger, "info", f"Evicted all lazy models: {evicted}")

        elif action == "get_status":
            payload = self._health.build_heartbeat(
                self._model_cache, self._registry, self._baseline_cache, self._executor
            )
            await self._publish("service/status", payload, qos=0)

        elif action == "shutdown":
            reason = msg.get("reason", "control_message")
            log(logger, "info", f"Shutdown requested: {reason}")
            await self._publish(
                "service/status",
                {"status": "shutting_down", "reason": reason},
                qos=0,
            )
            self._shutdown_event.set()

        else:
            log(logger, "warning", f"Unknown control action: {action}")

    async def _reload_registry(self) -> None:
        try:
            self._registry.reload()
            log(logger, "info", "Registry reloaded via control message")
        except Exception as exc:
            log(logger, "error", f"Registry reload failed: {exc}", exc_info=True)

    async def _reload_baselines(self) -> None:
        try:
            failed = await self._baseline_cache.reload(self._config.BASELINES_DIR)
            log(logger, "info", f"Baselines reloaded. Failed: {failed}")
        except Exception as exc:
            log(logger, "error", f"Baseline reload failed: {exc}", exc_info=True)

    async def _refresh_model_meta(self) -> None:
        for model_id, entry in self._registry.all_entries().items():
            if not entry.training_model_id:
                continue
            try:
                meta = await refresh_meta(entry.training_model_id, self._config.MODELS_DIR)
                # Update in-memory cached model's meta
                cached = self._model_cache.get(model_id)
                if cached:
                    cached.meta = meta
                log(logger, "info", f"Meta refreshed for {model_id}", model_id=model_id)
            except Exception as exc:
                log(logger, "error", f"Meta refresh failed for {model_id}: {exc}", model_id=model_id, exc_info=True)
