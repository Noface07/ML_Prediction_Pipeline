"""
Prediction Service — Response Builders.

Constructs success, error, and warning MQTT payloads.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _utc_now_ms() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── Success response ────────────────────────────────────────────────────

def build_success(
    request: dict[str, Any],
    result: dict[str, Any],
    warnings: list[dict],
    latency_ms: float,
    model_version: str | None = None,
    training_model_id: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    entry_from_registry = request.get("_registry_entry")
    output_tag = entry_from_registry.output_tag if entry_from_registry else request.get("_output_tag", "result")

    payload = {
        "request_id": request.get("request_id", "unknown"),
        "model_id": request.get("model_id", "unknown"),
        "use_case": request.get("use_case", "unknown"),
        "status": "success",
        "output_tag": output_tag,
        "result": result,
        "latency_ms": round(latency_ms, 1),
        "computed_at": _utc_now_ms(),
        "warnings": warnings,
        "metadata": request.get("metadata"),
    }
    if training_model_id:
        payload["training_model_id"] = training_model_id
    if model_name:
        payload["model_name"] = model_name
    if model_version:
        payload["model_version"] = model_version
    return payload


# ── Error response ──────────────────────────────────────────────────────

_ERROR_RETRY_HINTS: dict[str, str] = {
    "MISSING_REQUIRED_FIELD": "Include all required fields: request_id, model_id, use_case, input_type, payload.",
    "INVALID_JSON": "Send a valid JSON object.",
    "UNKNOWN_MODEL_ID": "Check model_id against the service registry.",
    "INPUT_TYPE_MISMATCH": "Match input_type to the registry config for this model.",
    "USE_CASE_MISMATCH": "Match use_case to the model's training use_case.",
    "FEATURE_COUNT_MISMATCH": "Provide exactly the number of features expected by the model.",
    "FEATURE_NAME_MISMATCH": "Feature names must match meta columns exactly, in order.",
    "INVALID_FEATURE_TYPE": "Ensure all feature values are finite numbers.",
    "MISSING_PAYLOAD_FIELD": "Include all required payload fields for this input_type.",
    "EMPTY_PAYLOAD": "features/values/rows must be a non-empty list.",
    "INSUFFICIENT_WINDOW_DATA": "Accumulate more readings and resubmit.",
    "INVALID_VALUE_IN_WINDOW": "Remove or replace NaN/Inf/null values in the window.",
    "WINDOW_SHAPE_MISMATCH": "Ensure all rows have the same column count.",
    "BASELINE_NOT_FOUND": "Use one of the available_baselines listed in this error.",
    "BASELINE_COLUMN_MISMATCH": "Match column count between current_window and baseline.",
    "MODEL_NOT_LOADED": "Wait for model to load, or provide fit_data for online-fit models.",
    "MODEL_LOAD_FAILED": "Check Training API connectivity and model integrity.",
    "MODEL_FILE_NOT_FOUND": "Train a model first and register its UUID in registry.yaml.",
    "TRAINING_API_UNREACHABLE": "Check Training API is running and accessible.",
    "MODEL_VERSION_MISMATCH": "Omit model_version or match the currently loaded version.",
    "INFERENCE_FAILED": "Check feature values for extreme outliers.",
    "COMPUTATION_FAILED": "Retry; if persistent, check service logs.",
    "TIMEOUT": "Reduce payload size or increase timeout_ms.",
    "EXECUTOR_UNAVAILABLE": "Retry shortly; service is under heavy load.",
    "BASELINE_LOAD_FAILED": "Check baseline parquet file integrity.",
}

_RECOVERABLE: dict[str, bool] = {
    "MODEL_NOT_LOADED": False,
    "MODEL_LOAD_FAILED": False,
    "MODEL_FILE_NOT_FOUND": False,
    "TRAINING_API_UNREACHABLE": False,
    "INFERENCE_FAILED": False,
    "COMPUTATION_FAILED": False,
    "BASELINE_LOAD_FAILED": False,
}


def build_error(
    request_id: str,
    model_id: str,
    use_case: str,
    error_code: str,
    message: str,
    latency_ms: float,
    metadata: Any = None,
    recoverable: bool | None = None,
    **extra: Any,
) -> dict[str, Any]:
    if recoverable is None:
        recoverable = _RECOVERABLE.get(error_code, True)

    error_body: dict[str, Any] = {
        "code": error_code,
        "message": message,
        "recoverable": recoverable,
        "retry_hint": _ERROR_RETRY_HINTS.get(error_code, "See service logs for details."),
    }
    error_body.update(extra)

    return {
        "request_id": request_id,
        "model_id": model_id,
        "use_case": use_case,
        "status": "error",
        "error": error_body,
        "latency_ms": round(latency_ms, 1),
        "computed_at": _utc_now_ms(),
        "metadata": metadata,
    }
