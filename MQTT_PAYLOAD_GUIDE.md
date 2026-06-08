# Anexee ML Prediction Service — MQTT Payload Guide

This guide details the exact MQTT topic hierarchy, envelope structure, and specific payload examples for all **13 models and statistical methods** configured in the ML Prediction Service.

---

## 📡 MQTT Topic Routing

The prediction service listens for request payloads on a per-model topic, and returns output or error status on request-specific topics:

| Topic Pattern | Direction | Description |
|---|---|---|
| `predict/req/{model_id}` | Subscribe | Send prediction request payloads here. |
| `predict/res/{request_id}` | Publish | Prediction success results are published here. |
| `predict/warn/{request_id}` | Publish | Prediction success results with warnings are published here. |
| `predict/error/{request_id}` | Publish | Failed requests (validation errors, timeouts) are published here. |

---

## 📦 Request Envelope Format

Every MQTT request must use the standard envelope wrapper:

```json
{
  "request_id": "unique-request-id-12345",
  "model_id": "model_identifier",
  "use_case": "use_case_name",
  "input_type": "single_row | window | ref_window",
  "timeout_ms": 3000, 
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    // Model-specific payload contents go here
  }
}
```

* **`request_id`** (Required): A unique ID to identify this request. Responses are published back to `predict/res/{request_id}`.
* **`model_id`** (Required): Matches the registry entry name in `registry.yaml`.
* **`use_case`** (Required): Must match the model's training metadata use-case (validated for ML models).
* **`input_type`** (Required): Must match `single_row`, `window`, or `ref_window`.
* **`timeout_ms`** (Optional): Milliseconds to wait before timing out (default: `3000`, min: `1`, max: `30000`).
* **`metadata`** (Optional): Extra key-value pairs (e.g., `sensor_id`).
* **`payload`** (Required): The actual feature data array or list of values.

---

## 🚀 Model Payload Examples

### 1. `failure_predictor` (ML Classification)
* **Topic:** `predict/req/failure_predictor`
* **Input Type:** `single_row`
* **Features Required (10):** Must match the live trained features in the registry.

```json
{
  "request_id": "req-failure-001",
  "model_id": "failure_predictor",
  "use_case": "failure_prediction",
  "input_type": "single_row",
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    "features": [45.2, 1.2, 44.8, 0.5, 102.1, -0.1, 103.0, 0.8, 22.5, 0.85],
    "feature_names": [
      "tag_100_raw",
      "tag_100_roc_1",
      "tag_100_roll_mean",
      "tag_100_roll_std",
      "tag_200_raw",
      "tag_200_roc_1",
      "tag_200_roll_mean",
      "tag_200_roll_std",
      "factory_temp",
      "system_avg_pct"
    ]
  }
}
```

---

### 2. `risk_scorer` (ML Classification)
* **Topic:** `predict/req/risk_scorer`
* **Input Type:** `single_row`

```json
{
  "request_id": "req-risk-001",
  "model_id": "risk_scorer",
  "use_case": "risk_scoring",
  "input_type": "single_row",
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    "features": [45.2, 1.2, 44.8, 0.5, 102.1, -0.1, 103.0, 0.8, 22.5, 0.85],
    "feature_names": [
      "tag_100_raw",
      "tag_100_roc_1",
      "tag_100_roll_mean",
      "tag_100_roll_std",
      "tag_200_raw",
      "tag_200_roc_1",
      "tag_200_roll_mean",
      "tag_200_roll_std",
      "factory_temp",
      "system_avg_pct"
    ]
  }
}
```

---

### 3. `rul_estimator` (ML Regression)
* **Topic:** `predict/req/rul_estimator`
* **Input Type:** `single_row`

```json
{
  "request_id": "req-rul-001",
  "model_id": "rul_estimator",
  "use_case": "rul_estimation",
  "input_type": "single_row",
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    "features": [45.2, 1.2, 44.8, 0.5, 102.1, -0.1, 103.0, 0.8, 22.5, 0.85],
    "feature_names": [
      "tag_100_raw",
      "tag_100_roc_1",
      "tag_100_roll_mean",
      "tag_100_roll_std",
      "tag_200_raw",
      "tag_200_roc_1",
      "tag_200_roll_mean",
      "tag_200_roll_std",
      "factory_temp",
      "system_avg_pct"
    ]
  }
}
```

---

### 4. `next_interval` (ML Regression)
* **Topic:** `predict/req/next_interval`
* **Input Type:** `single_row`

```json
{
  "request_id": "req-next-001",
  "model_id": "next_interval",
  "use_case": "next_interval_prediction",
  "input_type": "single_row",
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    "features": [45.2, 1.2, 44.8, 0.5, 102.1, -0.1, 103.0, 0.8, 22.5, 0.85],
    "feature_names": [
      "tag_100_raw",
      "tag_100_roc_1",
      "tag_100_roll_mean",
      "tag_100_roll_std",
      "tag_200_raw",
      "tag_200_roc_1",
      "tag_200_roll_mean",
      "tag_200_roll_std",
      "factory_temp",
      "system_avg_pct"
    ]
  }
}
```

---

### 5. `kpi_predictor` (ML Regression)
* **Topic:** `predict/req/kpi_predictor`
* **Input Type:** `single_row`

```json
{
  "request_id": "req-kpi-001",
  "model_id": "kpi_predictor",
  "use_case": "kpi_prediction",
  "input_type": "single_row",
  "metadata": {
    "sensor_id": "S-99"
  },
  "payload": {
    "features": [45.2, 1.2, 44.8, 0.5, 102.1, -0.1, 103.0, 0.8, 22.5, 0.85],
    "feature_names": [
      "tag_100_raw",
      "tag_100_roc_1",
      "tag_100_roll_mean",
      "tag_100_roll_std",
      "tag_200_raw",
      "tag_200_roc_1",
      "tag_200_roll_mean",
      "tag_200_roll_std",
      "factory_temp",
      "system_avg_pct"
    ]
  }
}
```

---

### 6. `isolation_forest_mv` (ML Anomaly Detection - Multivariate)
* **Topic:** `predict/req/isolation_forest_mv`
* **Input Type:** `window`
* **Note:** Supports `online_fit: true`. If `fit_data` is supplied, it performs a real-time unsupervised fit.

```json
{
  "request_id": "req-iforest-001",
  "model_id": "isolation_forest_mv",
  "use_case": "anomaly_multivariate",
  "input_type": "window",
  "payload": {
    "rows": [
      [45.2, 102.1],
      [45.3, 102.2],
      [45.1, 101.9],
      [45.5, 102.0]
    ],
    "fit_data": [
      [45.0, 102.0],
      [45.1, 101.9],
      [45.2, 102.1],
      [45.0, 102.2],
      [45.3, 102.0]
    ],
    "contamination": 0.05
  }
}
```

---

### 7. `zscore_univariate` (Statistical Anomaly Detection)
* **Topic:** `predict/req/zscore_univariate`
* **Input Type:** `window`
* **Validation:** Min window size = 20, preferred = 60 values.

```json
{
  "request_id": "req-zscore-001",
  "model_id": "zscore_univariate",
  "use_case": "anomaly_detection_univariate",
  "input_type": "window",
  "payload": {
    "values": [
      23.1, 23.2, 22.9, 23.0, 23.1, 23.3, 22.8, 23.0, 23.1, 23.2,
      22.9, 23.1, 23.2, 23.0, 23.1, 23.0, 23.2, 23.4, 22.9, 27.5
    ]
  }
}
```

---

### 8. `adaptive_threshold` (Statistical Dynamic Limits)
* **Topic:** `predict/req/adaptive_threshold`
* **Input Type:** `window`
* **Validation:** Min window size = 20, preferred = 100 values.
* **Tuning:** Configures multiplier `k` (bounds = mean ± k * std).

```json
{
  "request_id": "req-adapt-001",
  "model_id": "adaptive_threshold",
  "use_case": "adaptive_threshold",
  "input_type": "window",
  "payload": {
    "values": [
      101.2, 101.5, 101.3, 101.1, 101.4, 101.6, 101.2, 101.3, 101.4, 101.1,
      101.5, 101.2, 101.3, 101.6, 101.4, 101.5, 101.2, 101.3, 101.1, 105.8
    ],
    "k": 2.5
  }
}
```

---

### 9. `early_warning` (Statistical Pre-anomaly Bands)
* **Topic:** `predict/req/early_warning`
* **Input Type:** `window`
* **Validation:** Min window size = 20, preferred = 60.
* **Result levels:** `NORMAL`, `WATCH`, `WARNING`, `CRITICAL` based on `sigma_levels` (default: `[1.5, 2.0, 3.0]`).

```json
{
  "request_id": "req-ewarn-001",
  "model_id": "early_warning",
  "use_case": "early_warning",
  "input_type": "window",
  "payload": {
    "values": [
      45.2, 45.1, 45.3, 44.9, 45.0, 45.2, 45.1, 45.3, 44.8, 45.2,
      45.0, 45.1, 45.4, 45.2, 45.3, 44.9, 45.1, 45.0, 45.2, 48.9
    ]
  }
}
```

---

### 10. `health_index` (Statistical Weighted Scoring)
* **Topic:** `predict/req/health_index`
* **Input Type:** `single_row`
* **Normalization Modes:** Use explicit sensor `bounds` (min/max range) to normalize inputs between `[0, 1]`.

```json
{
  "request_id": "req-health-001",
  "model_id": "health_index",
  "use_case": "health_index",
  "input_type": "single_row",
  "payload": {
    "features": [82.5, 340.2, 2.1],
    "feature_names": ["temperature", "pressure", "vibration"],
    "weights": [0.5, 0.3, 0.2],
    "bounds": {
      "temperature": [20.0, 100.0],
      "pressure": [100.0, 500.0],
      "vibration": [0.0, 5.0]
    }
  }
}
```

---

### 11. `data_quality_monitor` (Statistical Data Integrity Check)
* **Topic:** `predict/req/data_quality_monitor`
* **Input Type:** `window`
* **Modes:** Accepts either `values` (univariate) or `rows` (multivariate).
* **Checks:** Null rate, Stuck/Flatline, Spikes, Monotonic drift, Out-of-range bounds.

```json
{
  "request_id": "req-quality-001",
  "model_id": "data_quality_monitor",
  "use_case": "data_quality_monitoring",
  "input_type": "window",
  "payload": {
    "values": [45.2, 45.3, 45.2, 45.2, 45.3, 45.3, 45.2],
    "min_expected": 10.0,
    "max_expected": 100.0
  }
}
```

---

### 12. `drift_detector` (Statistical Data Drift Check)
* **Topic:** `predict/req/drift_detector`
* **Input Type:** `ref_window`
* **Reference File:** Must point to a valid `.parquet` file in the `baselines/` directory (e.g. `baselines/sensor_99_baseline.parquet` -> `"baseline_ref": "sensor_99_baseline"`).
* **Statistical tests (`test`):** `ks` (Kolmogorov-Smirnov), `psi` (Population Stability Index), or `chi2` (Chi-Square).

```json
{
  "request_id": "req-drift-001",
  "model_id": "drift_detector",
  "use_case": "drift_detection",
  "input_type": "ref_window",
  "payload": {
    "baseline_ref": "sensor_99_baseline",
    "test": "ks",
    "current_window": [
      [45.2],
      [45.3],
      [45.1],
      [46.2],
      [47.8],
      [48.1]
    ]
  }
}
```

---

### 13. `pattern_detector` (Statistical Pattern Scan)
* **Topic:** `predict/req/pattern_detector`
* **Input Type:** `window`
* **Note:** Matches incoming data against `.json` files defined inside the `patterns/` directory.

```json
{
  "request_id": "req-pattern-001",
  "model_id": "pattern_detector",
  "use_case": "pattern_detector",
  "input_type": "window",
  "payload": {
    "values": [
      12.1, 12.2, 12.0, 12.5, 12.1, 12.3, 12.4, 12.2, 12.1, 12.2,
      12.0, 12.3, 12.2, 12.1, 12.5, 12.6, 12.4, 12.3, 12.2, 12.1
    ]
  }
}
```
