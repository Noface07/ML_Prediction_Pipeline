"""
Prediction Service — Request Validator.

Validates the request envelope and payload.
Returns structured validation errors using the full error taxonomy.
"""

from __future__ import annotations

import math
import re
from typing import Any

from prediction_service.baseline_cache import BaselineCache
from prediction_service.logger import get_logger, log
from prediction_service.registry_loader import RegistryEntry

logger = get_logger(__name__)

# Regex fallback to extract request_id from raw string before JSON parsing fails
_REQUEST_ID_RE = re.compile(r'"request_id"\s*:\s*"([^"]+)"')


def extract_request_id_fallback(raw: str) -> str | None:
    m = _REQUEST_ID_RE.search(raw)
    return m.group(1) if m else None


# ── Validation Error ───────────────────────────────────────────────────

class ValidationError(Exception):
    def __init__(self, code: str, message: str, recoverable: bool = True, **extra: Any) -> None:
        self.code = code
        self.message = message
        self.recoverable = recoverable
        self.extra = extra
        super().__init__(message)


# ── Warning builder ────────────────────────────────────────────────────

def make_warning(code: str, message: str, **kwargs: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **kwargs}


# ── Envelope validation ────────────────────────────────────────────────

REQUIRED_FIELDS = ("request_id", "model_id", "use_case", "input_type", "payload")


def validate_envelope(msg: dict[str, Any]) -> None:
    """Raise ValidationError if any required field is missing."""
    for field in REQUIRED_FIELDS:
        if field not in msg or msg[field] is None:
            raise ValidationError(
                "MISSING_REQUIRED_FIELD",
                f"Required field '{field}' is absent.",
                field=field,
            )
    # Validate timeout_ms
    timeout = msg.get("timeout_ms", 3000)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        msg["timeout_ms"] = 3000
    elif timeout > 30000:
        msg["timeout_ms"] = 30000

    # Validate input_type enum
    if msg["input_type"] not in ("single_row", "window", "ref_window"):
        raise ValidationError(
            "MISSING_REQUIRED_FIELD",
            f"'input_type' must be one of: single_row, window, ref_window. Got: {msg['input_type']}",
        )

    # Validate payload is a dict and non-empty
    if not isinstance(msg["payload"], dict):
        raise ValidationError("EMPTY_PAYLOAD", "'payload' must be a JSON object.")


def validate_model_routing(
    msg: dict[str, Any],
    entry: RegistryEntry,
) -> None:
    """Check input_type matches registry config."""
    if msg["input_type"] != entry.input_type:
        raise ValidationError(
            "INPUT_TYPE_MISMATCH",
            f"Request input_type '{msg['input_type']}' doesn't match registry '{entry.input_type}' for model '{entry.model_id}'.",
            expected=entry.input_type,
            received=msg["input_type"],
        )


# ── single_row validation ──────────────────────────────────────────────

def validate_single_row(
    payload: dict[str, Any],
    meta: dict[str, Any],
    use_case: str,
    request_metadata: dict[str, Any] | None,
    entry: RegistryEntry,
) -> list[dict]:
    """
    Validate single_row payload against _meta.json.
    Returns list of warning dicts (may be empty).
    Raises ValidationError for hard rejections.
    """
    warnings: list[dict] = []

    # use_case check
    meta_use_case = meta.get("use_case", "")
    if meta_use_case and use_case != meta_use_case:
        raise ValidationError(
            "USE_CASE_MISMATCH",
            f"Request use_case '{use_case}' doesn't match meta use_case '{meta_use_case}'.",
            expected=meta_use_case,
            received=use_case,
        )

    features = payload.get("features")
    if features is None:
        raise ValidationError("MISSING_PAYLOAD_FIELD", "'features' is required in payload for single_row.")
    if not isinstance(features, list) or len(features) == 0:
        raise ValidationError("EMPTY_PAYLOAD", "'features' must be a non-empty list.")

    columns = meta.get("columns", [])
    if not columns and "feature_schema_snapshot" in meta:
        snapshot = meta.get("feature_schema_snapshot") or {}
        columns = snapshot.get("feature_columns", [])
        
    expected_count = len(columns)

    # Feature count check
    if len(features) != expected_count:
        raise ValidationError(
            "FEATURE_COUNT_MISMATCH",
            f"Expected {expected_count} features, received {len(features)}.",
            expected=expected_count,
            received=len(features),
        )

    # Feature name check (optional but validated if provided)
    feature_names = payload.get("feature_names")
    if feature_names is not None:
        if feature_names != columns:
            raise ValidationError(
                "FEATURE_NAME_MISMATCH",
                "Provided feature_names don't match meta columns.",
                expected_names=columns,
                received_names=feature_names,
            )

    # Feature type and value checks
    for i, val in enumerate(features):
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            if entry.allow_imputation:
                # imputation handled in executor; just warn
                warnings.append(make_warning(
                    "HIGH_NULL_RATE",
                    f"Feature index {i} is null/non-finite — will be imputed.",
                    feature_index=i,
                ))
            else:
                raise ValidationError(
                    "INVALID_FEATURE_TYPE",
                    f"Feature at index {i} is not a finite number (got: {val!r}).",
                    feature_index=i,
                    recoverable=True,
                )

    # Range metadata checks (warning only)
    range_metadata = meta.get("range_metadata", {})
    for i, (col, val) in enumerate(zip(columns, features)):
        if col in range_metadata and val is not None:
            bounds = range_metadata[col]
            mn = bounds.get("min")
            mx = bounds.get("max")
            if mn is not None and val < mn:
                warnings.append(make_warning(
                    "FEATURE_OUT_OF_RANGE",
                    f"Feature '{col}' value {val} is below min {mn}.",
                    feature=col, value=val, min=mn, max=mx,
                ))
            elif mx is not None and val > mx:
                warnings.append(make_warning(
                    "FEATURE_OUT_OF_RANGE",
                    f"Feature '{col}' value {val} is above max {mx}.",
                    feature=col, value=val, min=mn, max=mx,
                ))

    # Wrong tags warning
    tags_used = meta.get("tags_used", [])
    if request_metadata and tags_used:
        sensor_id = request_metadata.get("sensor_id")
        if sensor_id and sensor_id not in tags_used:
            warnings.append(make_warning(
                "WRONG_TAGS",
                f"Request sensor_id '{sensor_id}' not in model tags_used.",
                sensor_id=sensor_id,
                tags_used=tags_used,
            ))

    return warnings


# ── window validation ──────────────────────────────────────────────────

def validate_window(
    payload: dict[str, Any],
    entry: RegistryEntry,
) -> tuple[list, list[dict]]:
    """
    Validate window payload.
    Returns (values_or_rows, warnings).
    Raises ValidationError on hard rejections.
    """
    warnings: list[dict] = []

    values = payload.get("values")
    rows = payload.get("rows")

    if values is not None and rows is not None:
        raise ValidationError(
            "MISSING_PAYLOAD_FIELD",
            "Provide 'values' (univariate) OR 'rows' (multivariate), not both.",
        )
    if values is None and rows is None:
        raise ValidationError(
            "MISSING_PAYLOAD_FIELD",
            "Either 'values' or 'rows' is required in payload for window input.",
        )

    data = values if values is not None else rows

    if not isinstance(data, list) or len(data) == 0:
        raise ValidationError("EMPTY_PAYLOAD", "'values'/'rows' must be a non-empty list.")

    n = len(data)

    # Validate all values are finite
    if values is not None:
        for i, v in enumerate(values):
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValidationError(
                    "INVALID_VALUE_IN_WINDOW",
                    f"Invalid value at index {i}: {v!r}",
                    first_bad_index=i,
                )
    else:
        # rows — check shape consistency
        if not isinstance(rows[0], list):
            raise ValidationError("WINDOW_SHAPE_MISMATCH", "'rows' must be a list of lists.")
        col_count = len(rows[0])
        for i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != col_count:
                raise ValidationError(
                    "WINDOW_SHAPE_MISMATCH",
                    f"Inconsistent column count at row {i}: expected {col_count}, got {len(row) if isinstance(row, list) else 'N/A'}.",
                    row_index=i,
                )
            for j, v in enumerate(row):
                if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValidationError(
                        "INVALID_VALUE_IN_WINDOW",
                        f"Invalid value at row {i} col {j}: {v!r}",
                        first_bad_index=i,
                    )

    # Minimum window check
    min_w = entry.min_window
    pref_w = entry.preferred_window

    if n < min_w:
        raise ValidationError(
            "INSUFFICIENT_WINDOW_DATA",
            f"Window has {n} values, minimum required is {min_w}.",
            required=min_w,
            received=n,
        )

    if n < pref_w:
        warnings.append(make_warning(
            "DATA_WINDOW_PARTIAL",
            f"Window has {n} values, preferred is {pref_w}.",
            received=n,
            preferred=pref_w,
        ))

    # Constant window check
    if values is not None:
        import numpy as np
        arr = np.array(values, dtype=float)
        if np.all(arr == arr[0]):
            warnings.append(make_warning("CONSTANT_WINDOW", "All values in window are identical — sensor may be stuck."))

    return data, warnings


# ── ref_window validation ──────────────────────────────────────────────

def validate_ref_window(
    payload: dict[str, Any],
    entry: RegistryEntry,
    baseline_cache: BaselineCache,
) -> tuple[list, "np.ndarray", list[dict]]:
    """
    Validate ref_window payload.
    Returns (current_window, baseline_array, warnings).
    """
    import numpy as np
    warnings: list[dict] = []

    current_window = payload.get("current_window")
    if not current_window or not isinstance(current_window, list):
        raise ValidationError("MISSING_PAYLOAD_FIELD", "'current_window' is required for ref_window input.")

    n = len(current_window)
    if n < entry.min_window:
        raise ValidationError(
            "INSUFFICIENT_WINDOW_DATA",
            f"current_window has {n} rows, minimum required is {entry.min_window}.",
            required=entry.min_window,
            received=n,
        )

    baseline_ref = payload.get("baseline_ref")
    if not baseline_ref:
        raise ValidationError("MISSING_PAYLOAD_FIELD", "'baseline_ref' is required for ref_window input.")

    baseline = baseline_cache.get(baseline_ref)
    if baseline is None:
        raise ValidationError(
            "BASELINE_NOT_FOUND",
            f"Baseline '{baseline_ref}' not found in cache.",
            available_baselines=baseline_cache.available(),
            recoverable=True,
        )

    # Shape check
    if not isinstance(current_window[0], list):
        raise ValidationError("WINDOW_SHAPE_MISMATCH", "'current_window' must be a list of lists.")

    current_cols = len(current_window[0])
    baseline_cols = baseline.shape[1] if baseline.ndim > 1 else 1
    if current_cols != baseline_cols:
        raise ValidationError(
            "BASELINE_COLUMN_MISMATCH",
            f"current_window has {current_cols} columns, baseline has {baseline_cols}.",
            current_cols=current_cols,
            baseline_cols=baseline_cols,
        )

    # Validate test type
    test = payload.get("test", "ks")
    if test not in ("ks", "psi", "chi2"):
        raise ValidationError(
            "MISSING_PAYLOAD_FIELD",
            f"'test' must be one of: ks, psi, chi2. Got: {test}",
        )

    return current_window, baseline, warnings
