"""
Prediction Service — Result Builder.

Constructs per-use-case result shapes from raw model outputs.
"""

from __future__ import annotations

from typing import Any


# ── Failure Prediction / Risk Scoring ──────────────────────────────────

def build_failure_prediction(
    proba: Any,  # array-like [p_low, p_high] or float
    threshold: float = 0.5,
    calibration: dict | None = None,
) -> dict[str, Any]:
    import numpy as np

    if hasattr(proba, "__len__") and len(proba) >= 2:
        p_high = float(proba[1])
        p_low = float(proba[0])
    else:
        p_high = float(proba)
        p_low = 1.0 - p_high

    label = "HIGH_RISK" if p_high >= threshold else "LOW_RISK"
    result: dict[str, Any] = {
        "value": round(p_high, 6),
        "label": label,
        "confidence": round(p_high, 6),
        "probabilities": {
            "HIGH_RISK": round(p_high, 6),
            "LOW_RISK": round(p_low, 6),
        },
        "threshold_used": threshold,
    }
    if calibration:
        result["calibration"] = {
            "log_loss": calibration.get("log_loss"),
            "brier_score": calibration.get("brier_score"),
        }
    return result


# ── RUL Estimation ──────────────────────────────────────────────────────

def build_rul(raw_value: float) -> dict[str, Any]:
    clipped = False
    value = float(raw_value)
    if value < 0.0:
        value = 0.0
        clipped = True
    elif value > 8760.0:
        value = 8760.0
        clipped = True
    return {"value": round(value, 2), "unit": "hours", "clipped": clipped}


# ── Next Interval / KPI ─────────────────────────────────────────────────

def build_continuous(raw_value: float, output_tag: str) -> dict[str, Any]:
    return {
        "value": round(float(raw_value), 6),
        "unit": "sensor_units",
        "horizon": 1,
    }


# ── Anomaly — Multivariate (Isolation Forest) ───────────────────────────

def build_isolation_forest(
    raw: dict[str, Any],
    fit_timestamp: str | None = None,
) -> dict[str, Any]:
    result = dict(raw)
    if fit_timestamp:
        result["fit_timestamp"] = fit_timestamp
    return result


# ── Drift Detection ─────────────────────────────────────────────────────

def build_drift(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "value": raw.get("drift_score", 0.0),
        "drift_score": raw.get("drift_score", 0.0),
        "test_used": raw.get("test", "ks"),
        "per_column": raw.get("per_col", {}),
        "drifted_columns": raw.get("drifted_columns", []),
        "baseline_ref": raw.get("baseline_ref", ""),
        "current_window_size": raw.get("current_window_size", 0),
        "baseline_size": raw.get("baseline_size", 0),
    }


# ── Generic passthrough (statistical results already shaped) ────────────

def passthrough(raw: dict[str, Any]) -> dict[str, Any]:
    return raw


# ── ML inference — dispatch by output_type ──────────────────────────────

def build_ml_result(
    model_object: Any,
    features: list[float],
    entry,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Run predict on an ML model and build the appropriate result dict."""
    import numpy as np

    X = np.array([features], dtype=float)
    output_type = entry.output_type
    output_tag = entry.output_tag

    if output_type == "probability":
        if hasattr(model_object, "predict_proba"):
            proba = model_object.predict_proba(X)[0]
        else:
            proba = model_object.predict(X)[0]
        threshold = entry.confidence_threshold or 0.5
        calibration = (
            meta.get("metrics", {}).get("calibration_metrics")
            if meta else None
        )
        return build_failure_prediction(proba, threshold=threshold, calibration=calibration)

    elif output_type == "continuous":
        val = float(model_object.predict(X)[0])
        if output_tag == "rul_hours":
            return build_rul(val)
        else:
            return build_continuous(val, output_tag)

    elif output_type == "score":
        val = float(model_object.predict(X)[0])
        return {"value": round(val, 6)}

    else:
        val = model_object.predict(X)[0]
        return {"value": val}
