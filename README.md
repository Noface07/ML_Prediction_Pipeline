# Anexee ML Prediction Service

A high-performance, asynchronous MQTT-based prediction service for processing machine learning inference and statistical anomaly detection on IoT/time-series data. 

This service acts as the inference engine for the ML Platform. It listens for incoming MQTT messages, routes them to the correct model (ML or Statistical), performs computation using tiered executor pools (Async/Threads/Processes), and publishes structured results back to MQTT.

---

## 🚀 Features

- **Asynchronous MQTT Client:** Built with `aiomqtt` and exponential backoff for resilient connections.
- **Multi-tiered Execution:**
  - **Async Loop:** Lightweight statistical methods (Z-Score, Adaptive Thresholding).
  - **Thread Pool:** ML Inference (Scikit-learn, Joblib) which releases the GIL.
  - **Process Pool:** Heavy statistical tasks (e.g., drift detection using Kolmogorov-Smirnov).
- **Hot-Reloadable Registry:** Update `registry.yaml` and the service will automatically detect changes without a restart.
- **Model Caching & Lifecycle Management:** Supports `always`, `lazy`, and `none` loading policies with TTL eviction.
- **Comprehensive Validation:** Validates incoming payloads against the exact schema required by the model (JSON schema validation + ML metadata validation).
- **Parquet Baseline Caching:** Fast memory-mapped loading of statistical baseline files, constrained by a memory budget (512MB default).

---

## 📁 Directory Structure

```text
D:\Anexee\ML\Prediction\
├── .env                              # Environment variables and secrets
├── requirements.txt                  # Python dependencies
├── registry.yaml                     # Model routing and configuration (HOT RELOADED)
├── main.py                           # Application entry point
├── prediction_service/               # Core application source code
│   ├── config.py                     # Pydantic settings definition
│   ├── logger.py                     # Structured JSON logging
│   ├── mqtt_client.py                # Async MQTT client logic
│   ├── registry_loader.py            # YAML registry parser
│   ├── model_cache.py                # LRU Cache and TTL eviction for models
│   ├── training_api.py               # HTTP client to fetch models from the Training API
│   ├── validator.py                  # Request validation logic
│   ├── executor.py                   # Thread and Process pool manager
│   ├── statistical_methods.py        # 8 built-in statistical algorithms
│   ├── result_builder.py             # Result payload formatters
│   ├── response.py                   # Standardized Success/Error payload formatters
│   ├── health.py                     # Heartbeat and metric counters
│   ├── baseline_cache.py             # Memory-budgeted Parquet loader
│   ├── control.py                    # MQTT service control message handler
│   └── router.py                     # Central request dispatcher
├── models/                           # Auto-created directory for downloaded .pkl and .json models
├── baselines/                        # Auto-created directory for baseline .parquet files
└── patterns/                         # Auto-created directory for pattern .json files
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- Python 3.10+
- Access to the MQTT Broker (`tcp://216.48.184.131:15579`)
- Access to the ML Training API (default: `http://localhost:8000`)

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configuration (`.env`)
Create or edit the `.env` file in the root directory:

```env
# MQTT Configuration
MQTT_BROKER=tcp://216.48.184.131:15579
MQTT_CLIENT_ID=prediction-svc-1    # MUST be unique on the broker!
MQTT_USERNAME=portal
MQTT_PASSWORD=dt0Unw7QRh
MQTT_KEEPALIVE=60

# ML Training API
TRAINING_API_BASE_URL=http://localhost:8000
TRAINING_API_TOKEN=                  # Optional Bearer token

# Paths
REGISTRY_PATH=registry.yaml
MODELS_DIR=models
BASELINES_DIR=baselines
PATTERNS_DIR=patterns

# Advanced Tuning
THREAD_POOL_SIZE=20                  # Defaults to CPU count + 4
PROCESS_POOL_SIZE=15                 # Defaults to CPU count - 1
ASYNC_CONCURRENCY_LIMIT=200
```

### 4. Running the Service
```powershell
python main.py
```

---

## 🧠 Model Registry (`registry.yaml`)

The `registry.yaml` file defines all models known to the service. 
**If you edit this file while the service is running, it will automatically hot-reload within 5 seconds.**

### Registry Fields
- `training_model_id`: The UUID of the trained model from the ML Training API. 
- `loader`: `joblib`, `statistical`, or `pickle`.
- `input_type`: `single_row` or `window`.
- `executor`: `thread`, `process`, or `async_coro`.
- `load_policy`: 
  - `always`: Download and load at startup. Keep in memory forever.
  - `lazy`: Download/load only on the first request. Evict after TTL.
  - `none`: Do not load a `.pkl` file (used for pure statistical methods).

**Example Entry:**
```yaml
models:
  failure_predictor:
    training_model_id:    "f849dd85-f3f1-49c3-bece-58aef160a6d8"
    loader:               joblib
    input_type:           single_row
    executor:             thread
    load_policy:          always
    output_type:          probability
    output_tag:           failure_probability
    confidence_threshold: 0.85
    use_case:             failure_prediction
```

*Note: After training a new model via the ML Platform Training API, copy the returned UUID into the `training_model_id` field.*

---

## 📡 MQTT Topics

The service communicates entirely over MQTT.

| Topic | Direction | Purpose |
|---|---|---|
| `predict/req/#` | Subscribe | Inbound prediction requests. |
| `service/control` | Subscribe | Administrative commands (reload, evict, etc). |
| `predict/res/{request_id}` | Publish | Successful prediction results. |
| `predict/warn/{request_id}` | Publish | Prediction results that triggered a warning. |
| `predict/error/{request_id}` | Publish | Failed requests (validation errors, timeouts). |
| `service/status` | Publish | Periodic health heartbeats (every 30s) and startup readiness. |
| `service/model_status` | Publish | Emitted when a model is loaded, evicted, or fails to load. |

---

## 📩 Message Formats

### 1. Request Payload (`predict/req/{model_id}`)

The payload structure strictly depends on the `input_type` configured for the model in `registry.yaml`.

#### Type A: Single Row (`input_type: single_row`)
Used for tabular ML models (e.g., `failure_predictor`, `rul_estimator`).
```json
{
  "request_id": "req-100",
  "model_id": "failure_predictor",
  "use_case": "failure_prediction",
  "input_type": "single_row",
  "metadata": { "sensor_id": "S-99" },
  "payload": {
    "features": [45.2, 102.1, 0.5, 22.5, ...],
    "feature_names": ["tag_100_raw", "tag_200_raw", ...] // Optional, but validated if sent
  }
}
```

#### Type B: Window Univariate (`input_type: window`)
Used for most built-in statistical models that evaluate a single metric over time (e.g., `zscore_univariate`, `adaptive_threshold`, `early_warning`, `pattern_detector`).
```json
{
  "request_id": "req-200",
  "model_id": "zscore_univariate",
  "use_case": "anomaly_univariate",
  "input_type": "window",
  "payload": {
    "values": [42.1, 42.3, 41.9, 43.1, 42.0, 55.8]
  }
}
```

#### Type C: Window Multivariate (`input_type: window`)
Used for anomaly detection ML models that can fit on windows or require multivariate context (e.g., `isolation_forest_mv`).
```json
{
  "request_id": "req-300",
  "model_id": "isolation_forest_mv",
  "use_case": "anomaly_multivariate",
  "input_type": "window",
  "payload": {
    "rows": [
      [45.2, 102.1],
      [45.3, 102.2],
      [45.1, 101.9]
    ]
  }
}
```

#### Type D: Reference Window (`input_type: ref_window`)
Used for data drift detection (`drift_detector`) comparing a current window to a cached baseline.
```json
{
  "request_id": "req-400",
  "model_id": "drift_detector",
  "use_case": "drift_detection",
  "input_type": "ref_window",
  "payload": {
    "baseline_ref": "sensor_99_baseline_Q1.parquet",
    "test": "ks",
    "current_window": [
      [45.2], [46.1], [47.3], [48.0], [49.2]
    ]
  }
}
```

### 2. Success Response (`predict/res/{request_id}`)
```json
{
  "request_id": "req-12345",
  "model_id": "failure_predictor",
  "use_case": "failure_prediction",
  "status": "success",
  "output_tag": "failure_probability",
  "result": {
    "value": 0.92,
    "label": "HIGH_RISK",
    "confidence": 0.92,
    "probabilities": {
      "HIGH_RISK": 0.92,
      "LOW_RISK": 0.08
    },
    "threshold_used": 0.85
  },
  "latency_ms": 15.2,
  "computed_at": "2026-06-03T14:30:00.123Z",
  "warnings": [],
  "metadata": { "sensor_id": "S-99" },
  "training_model_id": "f849dd85-f3f1-49c3-bece-58aef160a6d8",
  "model_name": "RandomForest_V1"
}
```

### 3. Error Response (`predict/error/{request_id}`)
```json
{
  "request_id": "req-999",
  "model_id": "failure_predictor",
  "use_case": "failure_prediction",
  "status": "error",
  "error": {
    "code": "FEATURE_COUNT_MISMATCH",
    "message": "Expected 5 features, got 3.",
    "recoverable": true,
    "retry_hint": "Provide exactly the number of features expected by the model."
  },
  "latency_ms": 2.1,
  "computed_at": "2026-06-03T14:30:05.000Z"
}
```

---

## 🧮 Built-in Statistical Methods

The service includes 8 heavily optimized statistical methods that run without needing a trained `.pkl` file.

1. **`zscore_univariate`**: Detects point anomalies in a 1D window.
2. **`adaptive_threshold`**: Evaluates values against dynamic upper/lower bounds.
3. **`early_warning`**: EWMA-based trend monitoring.
4. **`health_index`**: Multi-sensor weighted health score (0-100).
5. **`data_quality_monitor`**: Detects missing values, flatlines, and spikes.
6. **`drift_detector`**: Compares a `current_window` against a baseline Parquet file using KS tests (runs in Process Pool).
7. **`pattern_detector`**: Dynamic Time Warping (DTW) pattern matching.
8. **`isolation_forest_mv`**: Multivariate anomaly detection. Supports `online_fit` to train instantly on a provided `fit_data` matrix.

---

## 🛠️ Service Control

You can manage the service dynamically without restarting it by publishing JSON payloads to the `service/control` topic.

**Reload Registry (if you changed registry.yaml but don't want to wait 5 seconds):**
```json
{ "action": "reload_registry" }
```

**Reload Baseline Parquets:**
```json
{ "action": "reload_baselines" }
```

**Evict a Specific Model from Memory:**
```json
{ "action": "evict_model", "model_id": "failure_predictor" }
```

**Evict All Lazy Models from Memory:**
```json
{ "action": "evict_all_lazy" }
```

**Request Health Status (forces a heartbeat immediately):**
```json
{ "action": "get_status" }
```

**Graceful Shutdown:**
```json
{ "action": "shutdown", "reason": "Deploying new version" }
```

---

## 🐛 Troubleshooting & Logs

The service utilizes structured JSON logging. Check console output for logs like this:

```json
{"timestamp": "2026-06-03T07:33:50.002Z", "level": "INFO", "event": "=== Prediction Service starting ==="}
{"timestamp": "2026-06-03T07:33:51.153Z", "level": "INFO", "event": "MQTT connected"}
```

**Common Errors:**
- **`[code:128] Unspecified error` (MQTT Disconnect Loop):** This means the `MQTT_CLIENT_ID` in your `.env` is currently in use by another running service. The broker is kicking you out. Change your client ID to a unique value.
- **`MODEL_FILE_NOT_FOUND`**: You requested a model with an empty `training_model_id` in `registry.yaml`, or the Training API returned a 404. Ensure you train the model first.
- **`TIMEOUT`**: A statistical or ML payload took too long to process (default limit: 5 seconds). Try sending smaller windows. 
