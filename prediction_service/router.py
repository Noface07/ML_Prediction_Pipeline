"""
Prediction Service — Request Router.

Routes inbound MQTT prediction requests to the correct method/model,
runs inference, and publishes structured results.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from prediction_service import statistical_methods as sm
from prediction_service.baseline_cache import BaselineCache
from prediction_service.config import settings
from prediction_service.executor import ExecutorManager
from prediction_service.health import HealthMonitor
from prediction_service.logger import get_logger, log
from prediction_service.model_cache import ModelCache
from prediction_service.registry_loader import RegistryLoader
from prediction_service.response import build_error, build_success
from prediction_service.result_builder import (
    build_drift,
    build_isolation_forest,
    passthrough,
    build_ml_result,
)
from prediction_service.validator import (
    ValidationError,
    extract_request_id_fallback,
    validate_envelope,
    validate_model_routing,
    validate_ref_window,
    validate_single_row,
    validate_window,
)

logger = get_logger(__name__)


class Router:
    def __init__(
        self,
        registry: RegistryLoader,
        model_cache: ModelCache,
        baseline_cache: BaselineCache,
        executor: ExecutorManager,
        health: HealthMonitor,
        publish_fn,
    ) -> None:
        self._registry = registry
        self._model_cache = model_cache
        self._baseline_cache = baseline_cache
        self._executor = executor
        self._health = health
        self._publish = publish_fn

    async def handle_message(self, topic: str, payload_bytes: bytes) -> None:
        """Top-level message handler. Never raises — all errors published."""
        start = time.monotonic()
        request_id = "unknown"
        model_id = "unknown"
        use_case = "unknown"
        metadata = None

        try:
            # 1. Parse JSON
            try:
                raw_str = payload_bytes.decode("utf-8", errors="replace")
                msg = json.loads(raw_str)
            except Exception:
                request_id = extract_request_id_fallback(raw_str) or "unknown"
                latency = (time.monotonic() - start) * 1000
                await self._publish_error(
                    request_id, model_id, use_case, metadata,
                    "INVALID_JSON", "Message body is not parseable JSON.", latency,
                )
                return

            # 2. Extract top-level fields for error reporting
            request_id = msg.get("request_id", "unknown")
            model_id = msg.get("model_id", "unknown")
            use_case = msg.get("use_case", "unknown")
            metadata = msg.get("metadata")

            # 3. Validate envelope
            validate_envelope(msg)

            # 4. Resolve registry entry
            entry = self._registry.get_entry(model_id)
            if entry is None:
                raise ValidationError(
                    "UNKNOWN_MODEL_ID",
                    f"Model '{model_id}' not found in registry.",
                )

            # 5. Validate routing
            validate_model_routing(msg, entry)

            # Store entry on msg for response builder
            msg["_registry_entry"] = entry

            # 6. Dispatch by loader type
            timeout_ms = min(msg.get("timeout_ms", settings.DEFAULT_TIMEOUT_MS), settings.MAX_TIMEOUT_MS)
            timeout_s = timeout_ms / 1000.0

            if entry.is_statistical():
                result, warnings = await self._run_statistical(msg, entry, timeout_s)
            else:
                result, warnings = await self._run_ml(msg, entry, timeout_s)

            # 7. Build and publish success
            latency = (time.monotonic() - start) * 1000

            cached = self._model_cache.get(entry.model_id)
            training_model_id = cached.meta.get("model_id") if cached and cached.meta else entry.training_model_id
            model_name = cached.meta.get("model_name") if cached and cached.meta else None
            model_version = cached.meta.get("version") if cached and cached.meta else None
            fit_timestamp = cached.fit_timestamp if cached else None

            success_payload = build_success(
                msg, result, warnings, latency,
                model_version=model_version,
                training_model_id=training_model_id,
                model_name=model_name,
            )

            await self._publish(f"predict/res/{request_id}", success_payload, qos=1)

            if warnings:
                await self._publish(f"predict/warn/{request_id}", success_payload, qos=1)

            await self._health.record_success(latency, bool(warnings))
            log(
                logger, "info", "Request completed",
                request_id=request_id, model_id=model_id, latency_ms=latency,
            )

        except ValidationError as exc:
            latency = (time.monotonic() - start) * 1000
            await self._publish_error(
                request_id, model_id, use_case, metadata,
                exc.code, exc.message, latency,
                recoverable=exc.recoverable, **exc.extra,
            )
            await self._health.record_error(latency)
            log(
                logger, "warning", f"Validation error: {exc.code}",
                request_id=request_id, model_id=model_id, error_code=exc.code,
            )

        except Exception as exc:
            latency = (time.monotonic() - start) * 1000
            await self._publish_error(
                request_id, model_id, use_case, metadata,
                "INFERENCE_FAILED", f"Unexpected error: {exc}", latency,
                recoverable=False,
            )
            await self._health.record_error(latency)
            log(
                logger, "error", f"Unhandled exception: {exc}",
                request_id=request_id, model_id=model_id, exc_info=True,
            )

    # ── Statistical dispatch ─────────────────────────────────────────────

    async def _run_statistical(
        self,
        msg: dict[str, Any],
        entry,
        timeout_s: float,
    ) -> tuple[dict, list]:
        payload = msg["payload"]
        model_id = entry.model_id

        if model_id == "zscore_univariate":
            _, warnings = validate_window(payload, entry)
            coro = sm.zscore_univariate(payload, entry)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, warnings + stat_warnings

        elif model_id == "adaptive_threshold":
            _, warnings = validate_window(payload, entry)
            coro = sm.adaptive_threshold(payload, entry)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, warnings + stat_warnings

        elif model_id == "early_warning":
            _, warnings = validate_window(payload, entry)
            coro = sm.early_warning(payload, entry)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, warnings + stat_warnings

        elif model_id == "health_index":
            from prediction_service.validator import validate_single_row
            warnings = []
            coro = sm.health_index(payload, entry)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, stat_warnings

        elif model_id == "data_quality_monitor":
            _, warnings = validate_window(payload, entry)
            coro = sm.data_quality_monitor(payload, entry)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, warnings + stat_warnings

        elif model_id == "drift_detector":
            current_window, baseline, warnings = validate_ref_window(
                payload, entry, self._baseline_cache
            )
            columns = payload.get("columns", [])
            test = payload.get("test", "ks")
            baseline_ref = payload.get("baseline_ref", "")
            raw = await self._executor.run_in_process(
                sm.run_drift_detection,
                current_window,
                baseline.tolist(),
                columns,
                test,
                baseline_ref,
                timeout_seconds=timeout_s,
            )
            return build_drift(raw), warnings

        elif model_id == "pattern_detector":
            _, warnings = validate_window(payload, entry)
            coro = sm.pattern_detector(payload, entry, settings.PATTERNS_DIR)
            result, stat_warnings = await self._executor.run_async(coro, timeout_s)
            return result, warnings + stat_warnings

        elif model_id == "isolation_forest_mv":
            return await self._run_isolation_forest(msg, entry, timeout_s)

        else:
            raise ValidationError("UNKNOWN_MODEL_ID", f"No statistical handler for model '{model_id}'.")

    # ── Isolation Forest (hybrid: may need online fit or use cached model) ──

    async def _run_isolation_forest(
        self,
        msg: dict[str, Any],
        entry,
        timeout_s: float,
    ) -> tuple[dict, list]:
        payload = msg["payload"]
        warnings: list = []

        # Try to get cached model first (from model_cache)
        cached = self._model_cache.get(entry.model_id)

        # If no cached model and online_fit is enabled
        if cached is None and entry.online_fit:
            fit_data = payload.get("fit_data")
            if fit_data is None:
                raise ValidationError(
                    "MODEL_NOT_LOADED",
                    f"No model loaded. Provide fit_data with >= {entry.online_fit_min_rows} rows to trigger online fit.",
                    hint=f"Provide fit_data with >= {entry.online_fit_min_rows} rows to trigger online fit",
                    recoverable=False,
                )
            if len(fit_data) < entry.online_fit_min_rows:
                raise ValidationError(
                    "INSUFFICIENT_WINDOW_DATA",
                    f"fit_data has {len(fit_data)} rows, minimum required is {entry.online_fit_min_rows}.",
                    required=entry.online_fit_min_rows,
                    received=len(fit_data),
                )
            # Fit online
            model_obj = await self._executor.run_in_thread(
                sm.run_isolation_forest_fit, fit_data, timeout_seconds=timeout_s
            )
            import time as _time
            from datetime import datetime, timezone as tz
            fit_ts = datetime.now(tz.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

            from prediction_service.model_cache import CachedModel
            cached_entry = CachedModel(
                model_id=entry.model_id,
                model_object=model_obj,
                meta={},
                pkl_path="",
                fit_timestamp=fit_ts,
            )
            self._model_cache.put(entry.model_id, cached_entry)
            cached = cached_entry
            warnings.append({"code": "ONLINE_FIT_RECENT", "message": "Isolation Forest was fit less than 60 seconds ago — baseline unstable."})

        elif cached is None:
            # Try to load from Training API (lazy load)
            if entry.training_model_id:
                cached = await self._model_cache.ensure_loaded(entry)
            else:
                raise ValidationError(
                    "MODEL_NOT_LOADED",
                    "Isolation Forest model not loaded and no fit_data provided.",
                    recoverable=False,
                )

        # Check ONLINE_FIT_RECENT warning (fit within last 60s)
        if cached.fit_timestamp:
            import time as _time
            from datetime import datetime, timezone as tz
            fit_dt = datetime.fromisoformat(cached.fit_timestamp.replace("Z", "+00:00"))
            age = (datetime.now(tz.utc) - fit_dt).total_seconds()
            if age < 60:
                if not any(w["code"] == "ONLINE_FIT_RECENT" for w in warnings):
                    warnings.append({"code": "ONLINE_FIT_RECENT", "message": "Isolation Forest was fit recently — baseline unstable."})

        # Get window rows for prediction
        rows = payload.get("rows") or [payload.get("values")]
        if not rows or rows == [None]:
            raise ValidationError("MISSING_PAYLOAD_FIELD", "'rows' or 'values' required in payload.")

        raw = await self._executor.run_in_thread(
            sm.run_isolation_forest_predict, cached.model_object, rows,
            timeout_seconds=timeout_s,
        )
        result = build_isolation_forest(raw, cached.fit_timestamp)
        return result, warnings

    # ── ML model dispatch ────────────────────────────────────────────────

    async def _run_ml(
        self,
        msg: dict[str, Any],
        entry,
        timeout_s: float,
    ) -> tuple[dict, list]:
        payload = msg["payload"]
        use_case = msg.get("use_case", "")

        # Ensure model is loaded (lazy triggers load here)
        try:
            cached = await self._model_cache.ensure_loaded(entry)
        except Exception as exc:
            from prediction_service.training_api import TrainingAPIError
            if isinstance(exc, TrainingAPIError):
                raise ValidationError(exc.code, exc.message, recoverable=False) from exc
            raise ValidationError("MODEL_LOAD_FAILED", f"Failed to load model: {exc}", recoverable=False) from exc

        meta = cached.meta

        # Validate payload against meta
        warnings = validate_single_row(
            payload, meta, use_case, msg.get("metadata"), entry
        )

        # Build feature array in meta column order
        columns = meta.get("columns", [])
        if columns:
            feature_map: dict = {}
            feat_names = payload.get("feature_names", columns)
            for name, val in zip(feat_names, payload.get("features", [])):
                feature_map[name] = val
            features = [feature_map.get(col, payload["features"][i]) for i, col in enumerate(columns)]
        else:
            features = payload.get("features", [])

        # Run inference in thread pool
        try:
            result = await self._executor.run_in_thread(
                build_ml_result,
                cached.model_object,
                features,
                entry,
                meta,
                timeout_seconds=timeout_s,
            )
        except RuntimeError as exc:
            raise ValidationError("INFERENCE_FAILED", str(exc), recoverable=False) from exc

        # LOW_CONFIDENCE warning
        if entry.confidence_threshold is not None:
            val = result.get("value", 1.0)
            if val < entry.confidence_threshold:
                warnings.append({
                    "code": "LOW_CONFIDENCE",
                    "message": f"Model confidence {val:.4f} is below threshold {entry.confidence_threshold}.",
                    "confidence": val,
                    "threshold": entry.confidence_threshold,
                })

        # STALE_MODEL warning (handled by pkl watcher, attach if relevant)
        # (mtime mismatch logged in model_cache; not surfaced here)

        return result, warnings

    # ── Publish helpers ──────────────────────────────────────────────────

    async def _publish_error(
        self,
        request_id: str,
        model_id: str,
        use_case: str,
        metadata: Any,
        error_code: str,
        message: str,
        latency_ms: float,
        **kwargs,
    ) -> None:
        payload = build_error(
            request_id, model_id, use_case,
            error_code, message, latency_ms,
            metadata=metadata, **kwargs,
        )
        await self._publish(f"predict/error/{request_id}", payload, qos=1)
