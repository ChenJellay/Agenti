# Agenti

AI-powered ML model drift detection and automated remediation system. Agenti monitors production model behavior, detects statistical drift in features, predictions, and performance metrics, uses Claude to perform root-cause analysis, and executes or recommends remediation actions — all with safety mechanisms to prevent runaway automation.

## Project Goal

Machine learning models degrade silently in production. Feature distributions shift, upstream data pipelines change, user populations evolve, and model performance erodes before anyone notices. Manual monitoring doesn't scale.

Agenti solves this by combining **statistical drift detection** with **LLM-powered root-cause analysis** and **automated remediation**, creating a closed-loop system that can:

1. Detect drift as it happens (data drift, prediction drift, performance degradation)
2. Explain *why* drift is occurring and what the business impact is
3. Recommend and optionally auto-execute safe remediation actions
4. Learn from historical incidents to improve future responses

The system is designed around a **shadow mode first** philosophy — observe, log, and recommend before ever taking autonomous action in production.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    main.py (entrypoint)                  │
└──────────────────────┬──────────────────────────────────┘
                       │
        ┌──────────────▼──────────────┐
        │   DriftManagementOrchestrator│  core/orchestrate.py
        │   (coordinates all agents)   │
        └──┬──────────┬───────────┬───┘
           │          │           │
    ┌──────▼──┐ ┌─────▼─────┐ ┌──▼────────────┐
    │  Drift  │ │  Analysis │ │  Remediation   │
    │Detector │ │   Agent   │ │    Agent       │
    │(scipy)  │ │ (Claude)  │ │(action router) │
    └─────────┘ └───────────┘ └────────────────┘
    drift_detect  agenti_      remediation.py
    .py           analysis.py

        ┌─────────────────────────────────┐
        │         Testing / Safety         │
        │  ┌─────────┐ ┌───────────────┐  │
        │  │ Canary  │ │ SafetyMonitor │  │
        │  │ System  │ │ + CircuitBrkr │  │
        │  └─────────┘ └───────────────┘  │
        │  ┌─────────────────────────────┐ │
        │  │  Shadow Mode Detector      │ │
        │  │  (observe only, no action) │ │
        │  └─────────────────────────────┘ │
        └─────────────────────────────────┘

        ┌─────────────────────────────────┐
        │         Demo / Dashboard         │
        │  Streamlit UI + scenario inject  │
        └─────────────────────────────────┘
```

## Current Capabilities

### Drift Detection (`core/drift_detect.py`)
- **Numerical feature drift** via two-sample Kolmogorov-Smirnov test
- **Categorical feature drift** via chi-square contingency test
- **Prediction distribution drift** via Jensen-Shannon distance
- **Performance degradation** via relative metric change thresholds
- Configurable p-value and distance thresholds
- Handles missing columns, empty data, and zero-division edge cases

### Data Collection (`core/monitoring.py`)
- Sliding-window data collector with configurable window and reference sizes
- Support for fixed reference datasets (e.g., training-time baselines)
- Built-in binary classification metrics (F1, precision, recall, accuracy) computed without external ML libraries

### LLM Analysis (`core/agenti_analysis.py`)
- Claude-powered root-cause analysis with structured JSON output
- Drift classification (type, subtype), severity scoring, business impact assessment
- Historical case retrieval via feature-overlap matching
- File-backed knowledge base that persists across restarts
- Graceful degradation when the LLM is unavailable

### Remediation (`core/remediation.py`)
- Action routing: retrain, rollback, threshold adjustment, preprocessing update, human alert
- Confidence-gated auto-execution (only low-risk actions above confidence floor)
- File-based human approval queue for high-risk actions
- Execution logging and audit trail

### Orchestration (`core/orchestrate.py`)
- End-to-end pipeline: detect → analyze → alert → remediate → track outcome
- Async execution with non-blocking LLM calls and outcome tracking
- In-memory metrics tracker with bounded history
- Alert manager with file-persisted audit logs

### Safety & Testing
- **Shadow mode** (`testing/shadow_model_watch.py`) — full pipeline that observes and logs but never executes remediation
- **Canary system** (`testing/canary.py`) — consistent-hash traffic splitting, lift measurement, t-test significance
- **Circuit breaker** (`testing/protection.py`) — trips after N failures, auto-recovers after timeout
- **Safety monitor** — continuous canary watcher with anomaly detection (rolling mean/std) and emergency rollback
- **Rollback manager** — version-tracked rollback with alert integration

### Dashboard & Demo
- Streamlit dashboard with live monitoring, AI analysis, historical trends, and scenario injection
- Offline stakeholder demo that runs without an API key
- Scenario injector for gradual drift, sudden shift, concept drift, and performance degradation

### Infrastructure
- Centralized `config.py` with environment variable overrides (`AGENTI_*` prefix)
- Valid Kubernetes Deployment + Service manifests with health probes
- Dockerfile (non-root, layered caching)
- CLI entrypoint with `--demo`, `--loop`, and one-shot modes
- 45 unit tests across 5 test files

## Quickstart

```bash
# Clone and install
git clone <repo-url> && cd Agenti
pip install -r requirements.txt

# Run the offline demo (no API key needed)
python main.py --demo

# Run a one-shot detection cycle (needs ANTHROPIC_API_KEY for LLM analysis)
export ANTHROPIC_API_KEY=sk-ant-...
python main.py

# Launch the interactive dashboard
streamlit run demo/dashboard.py

# Run tests
pytest tests/ -v
```

## Configuration

All settings live in `config.py` with sensible defaults. Override via:

1. **Environment variables** — prefix with `AGENTI_`, e.g. `AGENTI_DRIFT_P_VALUE_THRESHOLD=0.01`
2. **Config file** — pass `--config path/to/config.json` to `main.py`
3. **Constructor arguments** — when using modules programmatically

See `.env.example` for the required and optional variables.

## Project Structure

```
Agenti/
├── main.py                  # CLI entrypoint
├── config.py                # Centralized configuration
├── core/
│   ├── drift_detect.py      # Statistical drift detection
│   ├── monitoring.py        # Data collection and windowing
│   ├── agenti_analysis.py   # LLM-powered root-cause analysis
│   ├── remediation.py       # Action execution and approval queue
│   └── orchestrate.py       # Pipeline orchestrator, alerts, metrics
├── testing/
│   ├── canary.py            # Canary deployment and A/B measurement
│   ├── protection.py        # Circuit breaker, rollback, safety monitor
│   └── shadow_model_watch.py # Shadow-mode detector and metrics DB
├── demo/
│   ├── dashboard.py         # Streamlit dashboard
│   └── demo_tests.py        # Offline stakeholder demo
├── tests/                   # 45 unit tests
├── deploy.yaml              # Kubernetes manifests
├── Dockerfile
├── requirements.txt
├── .env.example
└── .gitignore
```

## Known Weaknesses

These are understood limitations in the current implementation:

### Data Layer
- **In-memory metrics and state** — `MetricsTracker`, `AlertManager` history, and circuit breaker state are lost on restart. The `MetricsDatabase` and knowledge base use flat JSON files, which won't scale past thousands of records.
- **No real data pipeline integration** — `DataCollector.capture()` must be called by your application code. There is no Kafka consumer, webhook receiver, or polling adapter for production model serving platforms.
- **`_fetch_training_data()` is a stub** — the retrain handler logs intent but cannot actually fetch data from a warehouse or feature store.

### Remediation
- **External system handlers are stubs** — `_send_pagerduty()`, `_send_slack()`, `update_preprocessing()`, `rollback()`, and `start_training_job()` are interface-only. They log what would happen but don't call real APIs.
- **Approval queue is file-based** — works for single-node evaluation, but has no locking, no notification, and no UI for reviewers.
- **No dry-run or rollback verification** — auto-executed actions have no post-execution validation beyond the delayed outcome tracker.

### LLM Analysis
- **Single-provider dependency** — hardwired to Anthropic Claude. If the API is down, analysis falls back to a minimal stub.
- **JSON parsing is fragile** — relies on finding the first `{` and last `}` in the response. Nested JSON or markdown-wrapped JSON can fail.
- **Knowledge base retrieval is naive** — feature-name overlap matching. No embeddings, no semantic search, no weighting by recency or outcome.

### Safety
- **No authentication on the dashboard** — anyone with network access can view model internals and inject drift scenarios.
- **No input validation on incoming data** — malformed feature dicts or NaN-heavy data could produce misleading drift scores.
- **Circuit breaker state is not shared** — in a multi-replica deployment, each pod has its own breaker. One pod could be open while another keeps operating.

### Operations
- **No observability for the system itself** — no Prometheus metrics, no OpenTelemetry traces, no health endpoint (referenced in K8s probes but not yet implemented).
- **No CI/CD pipeline** — tests exist but there's no GitHub Actions, pre-commit hooks, or automated linting.
- **Logging only** — alerts go to Python logging. Integrations with Slack, PagerDuty, email are stubbed.

## Future Implementation Roadmap

### Phase 1: Production Data Layer
- [ ] Replace JSON-file stores with PostgreSQL or ClickHouse for metrics, knowledge base, and approval queue
- [ ] Build adapter for ingesting prediction events from Kafka, SQS, or webhook
- [ ] Implement `_fetch_training_data()` against a feature store (Feast, Tecton, or warehouse query)
- [ ] Add Redis or shared state for circuit breaker in multi-replica deployments

### Phase 2: Remediation Integrations
- [ ] Wire `_send_pagerduty()` and `_send_slack()` to real APIs via webhook URLs in config
- [ ] Implement `start_training_job()` against SageMaker, Vertex AI, or custom training infrastructure
- [ ] Implement `rollback()` via Kubernetes rollout or model registry (MLflow, W&B)
- [ ] Build approval UI — web page or Slack interactive message for reviewing queued actions

### Phase 3: Smarter Analysis
- [ ] Add embedding-based similar-case retrieval (vector DB for knowledge base)
- [ ] Support multi-provider LLM (OpenAI, local models) with fallback chain
- [ ] Improve JSON parsing with structured output / tool-use API instead of free-text extraction
- [ ] Add fine-tuning pipeline using `fine_tune_example.py` format against historical incidents

### Phase 4: Safety Hardening
- [ ] Add authentication to the Streamlit dashboard (Streamlit auth or reverse proxy)
- [ ] Input validation and sanitization on all incoming data points
- [ ] Post-execution verification — after auto-remediation, verify metrics improved before closing the loop
- [ ] Rate limiting on remediation actions (prevent rapid-fire retrain triggers)
- [ ] Shared circuit breaker state via Redis or etcd

### Phase 5: Observability & Operations
- [ ] Implement `/healthz` and `/readyz` HTTP endpoints referenced in `deploy.yaml`
- [ ] Add Prometheus metrics: detection latency, drift rate, remediation success rate, LLM call duration
- [ ] OpenTelemetry tracing across the detection → analysis → remediation pipeline
- [ ] GitHub Actions CI: lint, type-check, test on every PR
- [ ] Pre-commit hooks (ruff, mypy)

### Phase 6: Advanced Detection
- [ ] Multivariate drift detection (beyond per-feature tests)
- [ ] Time-series drift detection for sequential/temporal data
- [ ] Configurable detection strategies per feature (allow different thresholds per column)
- [ ] Drift severity scoring that accounts for feature importance in the model
- [ ] Support for regression models (current metrics assume binary classification)

## License

TBD
