"""
Prediction Service — Statistical Methods.

All builtin statistical functions.
These are always available (load_policy: none) and run as async coroutines.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from prediction_service.logger import get_logger, log
from prediction_service.validator import make_warning

logger = get_logger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── Z-score Univariate ──────────────────────────────────────────────────

async def zscore_univariate(
    payload: dict[str, Any],
    entry,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    values_raw = payload.get("values")
    if not values_raw:
        return {"value": 0.0, "z_score": 0.0, "mean": 0.0, "std": 0.0, "current_value": 0.0, "window_used": 0}, [make_warning("EMPTY_PAYLOAD", "No values provided")]
    try:
        values = np.array(values_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        return {"value": 0.0, "z_score": 0.0, "mean": 0.0, "std": 0.0, "current_value": 0.0, "window_used": 0}, [make_warning("INVALID_DATA", f"Could not parse values: {exc}")]
    
    preferred = getattr(entry, "preferred_window", 10)
    window = values[-min(len(values), preferred):]
    if len(window) == 0:
        return {"value": 0.0, "z_score": 0.0, "mean": 0.0, "std": 0.0, "current_value": 0.0, "window_used": 0}, [make_warning("EMPTY_WINDOW", "Window is empty")]
    mean = float(np.mean(window))
    std = float(np.std(window))
    current_value = float(values[-1])

    if std == 0.0:
        z = 0.0
        warnings.append(make_warning("ZERO_STD_WINDOW", "Std dev of window is zero — Z-score undefined, returned as 0.0"))
    else:
        # Preserve sign: positive = above mean, negative = below mean
        z = float((current_value - mean) / (std + 1e-9))

    result = {
        "value": round(abs(z), 6),    # unsigned magnitude for threshold comparison
        "z_score": round(z, 6),        # signed: positive = above mean, negative = below mean
        "mean": round(mean, 6),
        "std": round(std, 6),
        "current_value": round(current_value, 6),
        "window_used": len(window),
    }
    return result, warnings


# ── Adaptive Threshold ──────────────────────────────────────────────────

async def adaptive_threshold(
    payload: dict[str, Any],
    entry,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    values_raw = payload.get("values")
    if not values_raw:
        return {"value": 0.0, "is_anomaly": False, "breach_distance": 0.0, "current_value": 0.0, "upper_bound": 0.0, "lower_bound": 0.0, "mean": 0.0, "std": 0.0, "k": 0.0, "window_used": 0}, [make_warning("EMPTY_PAYLOAD", "No values provided")]
    try:
        values = np.array(values_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        return {"value": 0.0, "is_anomaly": False, "breach_distance": 0.0, "current_value": 0.0, "upper_bound": 0.0, "lower_bound": 0.0, "mean": 0.0, "std": 0.0, "k": 0.0, "window_used": 0}, [make_warning("INVALID_DATA", f"Could not parse values: {exc}")]
    
    preferred = getattr(entry, "preferred_window", 10)
    window = values[-preferred:] if preferred > 0 else values
    if len(window) == 0:
        return {"value": 0.0, "is_anomaly": False, "breach_distance": 0.0, "current_value": 0.0, "upper_bound": 0.0, "lower_bound": 0.0, "mean": 0.0, "std": 0.0, "k": 0.0, "window_used": 0}, [make_warning("EMPTY_WINDOW", "Window is empty")]
    k = float(payload.get("k", 2.0))
    mean = float(np.mean(window))
    std = float(np.std(window))
    upper_bound = mean + k * std
    lower_bound = mean - k * std
    current_value = float(values[-1])

    if std == 0.0:
        warnings.append(make_warning(
            "ZERO_STD_WINDOW",
            "Std dev of window is zero — bounds are degenerate (upper == lower == mean).",
        ))

    is_anomaly = current_value < lower_bound or current_value > upper_bound
    if current_value > upper_bound:
        breach_distance = round(current_value - upper_bound, 6)
    elif current_value < lower_bound:
        breach_distance = round(lower_bound - current_value, 6)
    else:
        breach_distance = 0.0

    result = {
        # Normalized anomaly score: 0 = inside bounds, >0 = breached (in units of std)
        "value": round(breach_distance / (std + 1e-9), 6),
        "current_value": round(current_value, 6),
        "is_anomaly": is_anomaly,
        "breach_distance": breach_distance,
        "upper_bound": round(upper_bound, 6),
        "lower_bound": round(lower_bound, 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "k": k,
        "window_used": len(window),
    }
    return result, warnings


# ── Early Warning ───────────────────────────────────────────────────────

async def early_warning(
    payload: dict[str, Any],
    entry,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    sigma_levels = getattr(entry, "sigma_levels", [1.0, 2.0, 3.0])
    values_raw = payload.get("values")
    if not values_raw:
        return {"value": 0.0, "severity": "NORMAL", "z_score": 0.0, "sigma_levels": sigma_levels, "current_value": 0.0, "mean": 0.0, "std": 0.0}, [make_warning("EMPTY_PAYLOAD", "No values provided")]
    try:
        values = np.array(values_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        return {"value": 0.0, "severity": "NORMAL", "z_score": 0.0, "sigma_levels": sigma_levels, "current_value": 0.0, "mean": 0.0, "std": 0.0}, [make_warning("INVALID_DATA", f"Could not parse values: {exc}")]
    
    preferred = getattr(entry, "preferred_window", 10)
    window = values[-min(len(values), preferred):]
    if len(window) == 0:
        return {"value": 0.0, "severity": "NORMAL", "z_score": 0.0, "sigma_levels": sigma_levels, "current_value": 0.0, "mean": 0.0, "std": 0.0}, [make_warning("EMPTY_WINDOW", "Window is empty")]
    mean = float(np.mean(window))
    std = float(np.std(window))
    current_value = float(values[-1])

    if std == 0.0:
        z = 0.0
        warnings.append(make_warning("ZERO_STD_WINDOW", "Std dev of window is zero."))
    else:
        # Preserve sign: positive = above mean, negative = below mean
        z = float((current_value - mean) / (std + 1e-9))

    sigma_levels = entry.sigma_levels
    # Validate order defensively
    if not (sigma_levels[0] < sigma_levels[1] < sigma_levels[2]):
        warnings.append(make_warning(
            "INVALID_SIGMA_LEVELS",
            f"sigma_levels must be strictly increasing; got {sigma_levels}. Severity may be wrong.",
        ))

    z_abs = abs(z)
    if z_abs < sigma_levels[0]:
        severity = "NORMAL"
    elif z_abs < sigma_levels[1]:
        severity = "WATCH"
    elif z_abs < sigma_levels[2]:
        severity = "WARNING"
    else:
        severity = "CRITICAL"

    result = {
        "value": round(z_abs, 6),      # unsigned magnitude drives severity banding
        "severity": severity,
        "z_score": round(z, 6),         # signed: positive = above mean, negative = below mean
        "sigma_levels": sigma_levels,
        "current_value": round(current_value, 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
    }
    return result, warnings


# ── Health Index ────────────────────────────────────────────────────────

async def health_index(
    payload: dict[str, Any],
    entry,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    features: list[float] = payload.get("features", [])
    feature_names: list[str] = payload.get("feature_names", [f"f{i}" for i in range(len(features))])
    weights: list[float] = payload.get("weights", [1.0] * len(features))
    bounds: dict[str, list] = payload.get("bounds", {})

    component_scores: dict[str, float] = {}
    norm_mode = "payload_bounds" if bounds else "auto"

    for name, val, w in zip(feature_names, features, weights):
        if name in bounds:
            mn, mx = bounds[name]
        else:
            mn, mx = min(features), max(features)

        rng = mx - mn
        normalized = float((val - mn) / (rng + 1e-9)) if rng > 0 else 0.5
        normalized = max(0.0, min(1.0, normalized))
        component_scores[name] = round(normalized, 6)

    total_weight = sum(weights) or 1.0
    score = sum(component_scores[n] * w for n, w in zip(feature_names, weights)) / total_weight

    result = {
        "value": round(score, 6),
        "health_score": round(score, 6),
        "component_scores": component_scores,
        "normalization": norm_mode,
    }
    return result, warnings


# ── Data Quality Monitor ────────────────────────────────────────────────

async def data_quality_monitor(
    payload: dict[str, Any],
    entry,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    values_raw = payload.get("values") or payload.get("rows")
    if not values_raw:
        return {
            "value": 0.0,
            "data_quality_score": 0.0,
            "checks": {},
            "error": "No 'values' or 'rows' provided — cannot assess data quality.",
        }, [make_warning("EMPTY_PAYLOAD", "No data provided for data_quality_monitor.")]
    is_multivariate = isinstance(values_raw[0], list)

    try:
        if is_multivariate:
            import numpy as np
            arr = np.array(values_raw, dtype=float)
            flat = arr.flatten()
        else:
            arr = np.array(values_raw, dtype=float)
            flat = arr
    except (TypeError, ValueError) as exc:
        return {
            "value": 0.0,
            "data_quality_score": 0.0,
            "checks": {},
            "error": f"Invalid data types in payload: {exc}",
        }, [make_warning("INVALID_DATA", f"Could not parse data for quality monitor: {exc}")]

    checks: dict[str, dict] = {}
    total_checks = 5
    failed_checks = 0

    # 1. Null rate
    null_count = int(np.sum(~np.isfinite(flat)))
    null_rate = null_count / len(flat)
    null_passed = null_rate <= 0.05
    checks["null_rate"] = {"passed": null_passed, "value": round(null_rate, 4)}
    if not null_passed:
        failed_checks += 1

    # 2. Stuck detection (last 5 values identical)
    last5 = flat[-5:] if len(flat) >= 5 else flat
    stuck = bool(np.all(last5 == last5[0]))
    checks["stuck"] = {
        "passed": not stuck,
        "value": stuck,
        "detail": "Last 5 readings identical" if stuck else "",
    }
    if stuck:
        failed_checks += 1

    # 3. Spike detection: > mean ± 5*std
    mean_v = float(np.mean(flat))
    std_v = float(np.std(flat))
    spikes = int(np.sum((flat > mean_v + 5 * std_v) | (flat < mean_v - 5 * std_v)))
    checks["spikes"] = {"passed": spikes == 0, "value": spikes}
    if spikes:
        failed_checks += 1

    # 4. Out-of-range
    min_exp = payload.get("min_expected")
    max_exp = payload.get("max_expected")
    if min_exp is not None and max_exp is not None:
        oor = int(np.sum((flat < min_exp) | (flat > max_exp)))
        checks["out_of_range"] = {"passed": oor == 0, "value": oor}
        if oor:
            failed_checks += 1
    else:
        checks["out_of_range"] = {"passed": True, "value": 0}

    # 5. Monotonic drift
    is_monotonic = bool(np.all(np.diff(flat) >= 0) or np.all(np.diff(flat) <= 0))
    checks["monotonic_drift"] = {"passed": not is_monotonic, "value": is_monotonic}
    if is_monotonic and len(flat) > 1:
        failed_checks += 1

    score = 1.0 - (failed_checks / total_checks)

    result = {
        "value": round(score, 4),
        "data_quality_score": round(score, 4),
        "checks": checks,
    }
    return result, warnings


# ── Drift Detection (runs in process pool) ──────────────────────────────

def _drift_ks(current: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    from scipy import stats
    per_col: dict[str, dict] = {}
    n_cols = current.shape[1] if current.ndim > 1 else 1

    drifted = []
    scores = []
    for col_i in range(n_cols):
        c_col = current[:, col_i] if current.ndim > 1 else current
        b_col = baseline[:, col_i] if baseline.ndim > 1 else baseline
        stat, p_value = stats.ks_2samp(c_col, b_col)
        col_name = f"col_{col_i}"
        per_col[col_name] = {
            "statistic": round(float(stat), 6),
            "p_value": round(float(p_value), 6),
            "drifted": p_value < 0.05,
        }
        if p_value < 0.05:
            drifted.append(col_name)
        scores.append(1 - p_value)

    drift_score = float(np.mean(scores))
    return {"per_col": per_col, "drifted_columns": drifted, "drift_score": drift_score}


def _drift_psi(current: np.ndarray, baseline: np.ndarray, bins: int = 10) -> dict[str, Any]:
    per_col: dict[str, dict] = {}
    n_cols = current.shape[1] if current.ndim > 1 else 1
    drifted = []
    scores = []

    for col_i in range(n_cols):
        c_col = current[:, col_i] if current.ndim > 1 else current
        b_col = baseline[:, col_i] if baseline.ndim > 1 else baseline
        breakpoints = np.linspace(
            min(c_col.min(), b_col.min()),
            max(c_col.max(), b_col.max()),
            bins + 1,
        )
        c_hist, _ = np.histogram(c_col, bins=breakpoints)
        b_hist, _ = np.histogram(b_col, bins=breakpoints)
        c_pct = c_hist / (len(c_col) + 1e-9)
        b_pct = b_hist / (len(b_col) + 1e-9)
        c_pct = np.where(c_pct == 0, 0.0001, c_pct)
        b_pct = np.where(b_pct == 0, 0.0001, b_pct)
        psi = float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))
        col_name = f"col_{col_i}"
        per_col[col_name] = {"psi": round(psi, 6), "drifted": psi > 0.2}
        if psi > 0.2:
            drifted.append(col_name)
        scores.append(psi)

    drift_score = float(np.mean(scores))
    return {"per_col": per_col, "drifted_columns": drifted, "drift_score": drift_score}


def _drift_chi2(current: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    from scipy import stats
    per_col: dict[str, dict] = {}
    n_cols = current.shape[1] if current.ndim > 1 else 1
    drifted = []
    scores = []

    for col_i in range(n_cols):
        c_col = current[:, col_i] if current.ndim > 1 else current
        b_col = baseline[:, col_i] if baseline.ndim > 1 else baseline
        # bin into 10 bins
        bins = np.linspace(min(c_col.min(), b_col.min()), max(c_col.max(), b_col.max()), 11)
        c_hist, _ = np.histogram(c_col, bins=bins)
        b_hist, _ = np.histogram(b_col, bins=bins)
        b_hist = np.where(b_hist == 0, 1, b_hist)
        chi2_stat, p_value, *_ = stats.chisquare(c_hist, f_exp=b_hist)
        col_name = f"col_{col_i}"
        per_col[col_name] = {
            "statistic": round(float(chi2_stat), 6),
            "p_value": round(float(p_value), 6),
            "drifted": p_value < 0.05,
        }
        if p_value < 0.05:
            drifted.append(col_name)
        scores.append(1 - p_value)

    drift_score = float(np.mean(scores))
    return {"per_col": per_col, "drifted_columns": drifted, "drift_score": drift_score}


def run_drift_detection(
    current_window_list: list,
    baseline_list: list,
    columns: list[str],
    test: str,
    baseline_ref: str,
) -> dict[str, Any]:
    """
    Serializable function for process pool execution.
    All args are plain Python types (no numpy/model objects).
    """
    current = np.array(current_window_list, dtype=float)
    baseline = np.array(baseline_list, dtype=float)

    if test == "ks":
        drift_data = _drift_ks(current, baseline)
    elif test == "psi":
        drift_data = _drift_psi(current, baseline)
    else:
        drift_data = _drift_chi2(current, baseline)

    # Rename per_col keys using actual column names if provided
    if columns:
        n_cols = min(len(columns), len(drift_data["per_col"]))
        renamed = {}
        for i, col_key in enumerate(list(drift_data["per_col"].keys())[:n_cols]):
            col_name = columns[i] if i < len(columns) else col_key
            renamed[col_name] = drift_data["per_col"][col_key]
        drift_data["per_col"] = renamed
        drift_data["drifted_columns"] = [
            columns[i] if i < len(columns) else k
            for i, k in enumerate(drift_data["drifted_columns"])
        ]

    return {
        "drift_score": round(drift_data["drift_score"], 6),
        "per_col": drift_data["per_col"],
        "drifted_columns": drift_data["drifted_columns"],
        "test": test,
        "baseline_ref": baseline_ref,
        "current_window_size": len(current_window_list),
        "baseline_size": len(baseline_list),
    }


# ── Pattern Detector ────────────────────────────────────────────────────

async def pattern_detector(
    payload: dict[str, Any],
    entry,
    patterns_dir: str,
) -> tuple[dict[str, Any], list[dict]]:
    warnings: list[dict] = []
    
    values_raw = payload.get("values")
    if not values_raw:
        return {
            "value": 0.0,
            "pattern_flag": False,
            "pattern_id": None,
            "confidence": 0.0,
            "detected_at_index": -1,
            "detail": "No pattern detected (no values provided)",
        }, [make_warning("EMPTY_PAYLOAD", "No values provided for pattern_detector.")]

    values = np.array(values_raw, dtype=float)
    if values.ndim > 1:
        values = values.flatten()

    # Load pattern definitions
    pattern_files = list(Path(patterns_dir).glob("*.json")) if patterns_dir and os.path.isdir(patterns_dir) else []

    best_confidence = 0.0
    best_pattern_id = None
    best_detail = ""
    detected_at_index = -1

    for pfile in pattern_files:
        try:
            with open(pfile) as f:
                pdef = json.load(f)
            ptype = pdef.get("type", "")
            pname = pfile.stem

            if ptype == "repeating":
                # Autocorrelation check
                if len(values) >= 10:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        c = np.corrcoef(values[:-1], values[1:])[0, 1]
                    corr = float(c) if not np.isnan(c) else 0.0
                    confidence = max(0.0, abs(corr))
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_pattern_id = pname
                        best_detail = f"Repeating pattern detected (autocorr={corr:.3f})"
                        detected_at_index = 0

            elif ptype == "spike_sequence":
                mean_v = float(np.mean(values))
                std_v = float(np.std(values))
                threshold = pdef.get("threshold_sigma", 3.0)
                spikes = np.where(np.abs(values - mean_v) > threshold * std_v)[0]
                min_spikes = pdef.get("min_spikes", 2)
                if len(spikes) >= min_spikes:
                    # scale so meeting the threshold gives > 0.5 confidence
                    confidence = min(1.0, 0.51 + 0.1 * (len(spikes) - min_spikes))
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_pattern_id = pname
                        best_detail = f"Spike sequence detected at indices {spikes[:3].tolist()}"
                        detected_at_index = int(spikes[0])

            elif ptype == "step_change":
                # Detect step: mean of first half vs second half differs by > threshold
                half = len(values) // 2
                if half > 0:
                    m1 = float(np.mean(values[:half]))
                    m2 = float(np.mean(values[half:]))
                    step_size = abs(m2 - m1)
                    threshold = pdef.get("min_step", 1.0)
                    if step_size > threshold:
                        if threshold > 0:
                            # scale so meeting the threshold gives > 0.5 confidence
                            confidence = min(1.0, 0.51 + 0.5 * (step_size - threshold) / threshold)
                        else:
                            confidence = 1.0
                        if confidence > best_confidence:
                            best_confidence = confidence
                            best_pattern_id = pname
                            sign = "+" if m2 > m1 else "-"
                            best_detail = f"Step change of {sign}{step_size:.2f} units detected at index {half}"
                            detected_at_index = half

            elif ptype == "ramp":
                if len(values) > 2:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        c = np.corrcoef(np.arange(len(values)), values)[0, 1]
                    corr = float(c) if not np.isnan(c) else 0.0
                    confidence = abs(corr)
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_pattern_id = pname
                        best_detail = f"Ramp pattern detected (pearsonr={corr:.3f})"
                        detected_at_index = 0

        except Exception as exc:
            log(logger, "warning", f"Pattern file {pfile.name} failed: {exc}")

    pattern_flag = best_confidence > 0.5

    result = {
        "value": round(best_confidence, 6),
        "pattern_flag": pattern_flag,
        "pattern_id": best_pattern_id,
        "confidence": round(best_confidence, 6),
        "detected_at_index": detected_at_index if pattern_flag else -1,
        "detail": best_detail if pattern_flag else "No pattern detected",
    }
    return result, warnings


# ── Isolation Forest Online Fit ─────────────────────────────────────────
# (Runs in thread pool via executor.run_in_thread)

def run_isolation_forest_fit(fit_data: list, contamination: float = 0.05) -> object:
    from sklearn.ensemble import IsolationForest
    import numpy as np
    X = np.array(fit_data, dtype=float)
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(X)
    return model


def run_isolation_forest_predict(model, rows: list) -> dict[str, Any]:
    import numpy as np
    X = np.array(rows, dtype=float)
    scores = model.decision_function(X).tolist()
    labels = model.predict(X).tolist()
    anomalies = [l == -1 for l in labels]
    # sklearn decision_function: negative = anomalous, positive = normal.
    # Normalize to [0, 1] then INVERT so that high score = more anomalous.
    scores_arr = np.array(scores)
    scores_norm = 1.0 - (scores_arr - scores_arr.min()) / (scores_arr.ptp() + 1e-9)
    value = float(np.mean(scores_norm))
    return {
        "value": round(value, 6),       # high = anomalous, low = normal
        "scores": [round(s, 6) for s in scores_norm.tolist()],
        "anomalies": anomalies,
        "threshold": 0.5,               # above 0.5 → anomalous
    }
