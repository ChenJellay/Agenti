"""
Centralized configuration for Agenti drift detection system.
All thresholds, paths, and settings in one place.
"""

import os
import json
import logging

logger = logging.getLogger("agenti")


# ---------------------------------------------------------------------------
# Defaults (overridable via environment variables or load_config())
# ---------------------------------------------------------------------------

DEFAULTS = {
    # Drift detection thresholds
    "drift_p_value_threshold": 0.05,
    "prediction_drift_threshold": 0.1,
    "performance_degradation_threshold": 0.1,
    "canary_degradation_threshold": 0.10,

    # Remediation
    "auto_remediate": False,
    "auto_execute_confidence_floor": 0.9,
    "default_lookback_days": 30,

    # Monitoring windows
    "monitoring_window_size": 1000,
    "reference_window_size": 10000,
    "check_interval_seconds": 3600,

    # Canary
    "canary_percentage": 5,
    "canary_check_interval_seconds": 300,

    # Circuit breaker
    "circuit_breaker_failure_threshold": 3,
    "circuit_breaker_timeout_seconds": 3600,

    # Paths
    "knowledge_base_path": "data/knowledge_base.json",
    "drift_logs_dir": "data/drift_logs",
    "approval_queue_dir": "data/approval_queue",
    "metrics_db_path": "data/metrics.json",

    # LLM provider: "anthropic" or "mlx"
    "llm_provider": "anthropic",

    # Anthropic (when llm_provider == "anthropic")
    "anthropic_api_key": "",
    "anthropic_model": "claude-sonnet-4-20250514",
    "anthropic_max_tokens": 4000,

    # MLX-LM (when llm_provider == "mlx")
    "mlx_model_path": "mlx-community/Qwen2-7B-Instruct-4bit",
    "mlx_max_tokens": 4000,
}


def load_config(config_path=None):
    """
    Build configuration dict.

    Priority (highest wins):
        1. Environment variables  (AGENTI_<KEY> in uppercase)
        2. Config JSON file       (if config_path supplied)
        3. DEFAULTS above
    """
    config = dict(DEFAULTS)

    # Layer 2: JSON file
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                file_cfg = json.load(f)
            config.update(file_cfg)
            logger.info("Loaded config from %s", config_path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load config file %s: %s", config_path, exc)

    # Layer 3: Environment variables (AGENTI_ prefix)
    for key in DEFAULTS:
        env_key = f"AGENTI_{key.upper()}"
        env_val = os.environ.get(env_key)
        if env_val is not None:
            # Coerce to the same type as the default
            default_val = DEFAULTS[key]
            try:
                if isinstance(default_val, bool):
                    config[key] = env_val.lower() in ("1", "true", "yes")
                elif isinstance(default_val, int):
                    config[key] = int(env_val)
                elif isinstance(default_val, float):
                    config[key] = float(env_val)
                else:
                    config[key] = env_val
            except (ValueError, TypeError):
                logger.warning("Invalid env value for %s: %s", env_key, env_val)

    # Anthropic key can also come from standard env var
    if not config["anthropic_api_key"]:
        config["anthropic_api_key"] = os.environ.get("ANTHROPIC_API_KEY", "")

    return config


def ensure_directories(config):
    """Create required data directories if they do not exist."""
    for key in ("drift_logs_dir", "approval_queue_dir"):
        dirpath = config.get(key, "")
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)

    # Ensure parent directory of file-based stores
    for key in ("knowledge_base_path", "metrics_db_path"):
        filepath = config.get(key, "")
        if filepath:
            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
