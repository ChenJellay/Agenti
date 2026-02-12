"""
Shadow mode drift detector.

Runs alongside production without affecting it — collects data,
detects drift, runs LLM analysis, and logs what WOULD happen
if remediation were active.  Never executes remediation.
"""

import asyncio
import json
import logging
import os
import uuid
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.drift_detect import DriftDetector
from core.agenti_analysis import DriftAnalysisAgent
from core.monitoring import compute_basic_metrics

logger = logging.getLogger("agenti.shadow")


# ======================================================================
# MetricsDatabase  (simple file-backed JSON store)
# ======================================================================

class MetricsDatabase:
    """
    Lightweight JSON-file store for drift detection records.

    Good enough for shadow-mode evaluation; swap for a real DB
    (Postgres, ClickHouse, …) in production.
    """

    def __init__(self, db_path: str = "data/metrics.json"):
        self.db_path = db_path
        self._records: List[Dict] = self._load()

    # -- persistence --

    def _load(self) -> List[Dict]:
        if self.db_path and os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return []

    def _save(self):
        if not self.db_path:
            return
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        try:
            with open(self.db_path, "w") as f:
                json.dump(self._records, f, indent=2, default=str)
        except OSError as exc:
            logger.error("Failed to save metrics DB: %s", exc)

    # -- public API --

    async def store(self, record: Dict):
        self._records.append(record)
        self._save()

    def get_latest_detection(self) -> Optional[Dict]:
        if not self._records:
            return None
        return self._records[-1]

    def get_all(self) -> List[Dict]:
        return list(self._records)

    def get_metrics_history(self, days: int = 7) -> List[Dict]:
        """Return all records (optionally filtered by recency)."""
        # Simple: return last N records as proxy for 'days'
        return self._records[-(days * 24):]  # rough approximation


# ======================================================================
# DataWindow — lightweight windowed data container
# ======================================================================

class DataWindow:
    """Provides DataFrame / array accessors over a list of data-point dicts."""

    def __init__(self, data_points: list):
        self.data_points = data_points

    @property
    def features(self) -> pd.DataFrame:
        return pd.DataFrame([dp.get("features", {}) for dp in self.data_points])

    @property
    def predictions(self) -> np.ndarray:
        return np.array([dp.get("prediction", 0) for dp in self.data_points])

    @property
    def labels(self) -> np.ndarray:
        labelled = [dp["label"] for dp in self.data_points if dp.get("label") is not None]
        return np.array(labelled) if labelled else np.array([])

    @property
    def metrics(self) -> dict:
        labels = self.labels
        if len(labels) == 0:
            return {}
        preds = self.predictions[:len(labels)]
        return compute_basic_metrics(preds, labels)


# ======================================================================
# ProductionDataBuffer
# ======================================================================

class ProductionDataBuffer:
    """Ring-buffer that separates a reference window from a current window."""

    def __init__(self, window_size: int = 1000, reference_size: int = 10000):
        self.window_size = window_size
        self.reference_size = reference_size
        self.current_buffer: List[Dict] = []
        self.reference_buffer: deque = deque(maxlen=reference_size)

    def add(self, data_point: Dict):
        self.current_buffer.append(data_point)
        self.reference_buffer.append(data_point)

    def is_full(self) -> bool:
        return len(self.current_buffer) >= self.window_size

    def rotate(self):
        self.current_buffer = []

    def get_reference_window(self) -> DataWindow:
        return DataWindow(list(self.reference_buffer))

    def get_current_window(self) -> DataWindow:
        return DataWindow(self.current_buffer)


# ======================================================================
# ShadowModeDriftDetector
# ======================================================================

class ShadowModeDriftDetector:
    """
    Monitors production data passively.

    Detects drift and runs LLM analysis but NEVER executes remediation.
    Logs everything for human review.
    """

    def __init__(self, config: Dict):
        self.detector = DriftDetector(
            threshold=config.get("drift_p_value_threshold", 0.05),
        )
        provider = config.get("llm_provider", "anthropic")
        max_tokens = (
            config.get("mlx_max_tokens", 4000)
            if provider == "mlx"
            else config.get("anthropic_max_tokens", 4000)
        )
        self.analysis_agent = DriftAnalysisAgent(
            knowledge_base_path=config.get("knowledge_base_path", ""),
            provider=provider,
            api_key=config.get("anthropic_api_key", ""),
            model=config.get("anthropic_model", "claude-sonnet-4-20250514"),
            max_tokens=max_tokens,
            model_path=config.get("mlx_model_path", "mlx-community/Qwen2-7B-Instruct-4bit"),
        )
        self.metrics_db = MetricsDatabase(
            db_path=config.get("metrics_db_path", "data/metrics.json"),
        )
        self.drift_logs_dir = config.get("drift_logs_dir", "data/drift_logs")
        self.mode = "SHADOW"

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def passive_monitor(self, production_data_stream):
        """
        Consume an async iterable of data-point dicts and run
        detection when each window fills.
        """
        buffer = ProductionDataBuffer(
            window_size=1000,
            reference_size=10000,
        )

        async for data_point in production_data_stream:
            buffer.add(data_point)

            if buffer.is_full():
                drift_report = self._detect_drift(buffer)

                if drift_report["drift_detected"]:
                    analysis = await self._analyze_drift(drift_report)
                    await self._log_detection(drift_report, analysis)
                    self._display_recommendations(analysis)

                buffer.rotate()

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _detect_drift(self, buffer: ProductionDataBuffer) -> Dict:
        """Run all drift detectors on current vs reference windows."""
        ref = buffer.get_reference_window()
        cur = buffer.get_current_window()

        data_drift = self.detector.detect_data_drift(ref.features, cur.features)
        pred_drift = self.detector.detect_prediction_drift(ref.predictions, cur.predictions)

        ref_metrics = ref.metrics
        cur_metrics = cur.metrics
        perf_drift = self.detector.detect_performance_drift(ref_metrics, cur_metrics)

        # Determine if any drift is actually present
        drift_detected = (
            len(data_drift.get("drifted_features", [])) > 0
            or pred_drift.get("is_drifted", False)
            or any(m.get("is_degraded", False) for m in perf_drift.values())
        )

        return {
            "timestamp": datetime.now().isoformat(),
            "data_drift": data_drift,
            "prediction_drift": pred_drift,
            "performance_drift": perf_drift,
            "drift_detected": drift_detected,
        }

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    async def _analyze_drift(self, drift_report: Dict) -> Dict:
        """Run LLM analysis in a background thread."""
        try:
            return await asyncio.to_thread(
                self.analysis_agent.analyze_drift,
                drift_report,
                drift_report.get("performance_drift", {}),
                {"deployment_env": "shadow", "model_name": "production"},
            )
        except Exception as exc:
            logger.error("LLM analysis failed in shadow mode: %s", exc)
            return {
                "root_cause": f"Analysis unavailable: {exc}",
                "severity": "unknown",
                "recommended_actions": [],
            }

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    async def _log_detection(self, drift_report: Dict, analysis: Dict):
        """Persist detection + analysis for later review."""
        detection_id = str(uuid.uuid4())

        log_entry = {
            "detection_id": detection_id,
            "timestamp": drift_report.get("timestamp"),
            "drift_report": drift_report,
            "llm_analysis": analysis,
            "mode": self.mode,
            "production_impact": None,
            "human_validation": None,
        }

        await self.metrics_db.store(log_entry)

        # Also write individual log file
        os.makedirs(self.drift_logs_dir, exist_ok=True)
        filepath = os.path.join(self.drift_logs_dir, f"{detection_id}.json")
        try:
            with open(filepath, "w") as f:
                json.dump(log_entry, f, indent=2, default=str)
            logger.info("Logged detection %s to %s", detection_id, filepath)
        except OSError as exc:
            logger.error("Failed to write drift log: %s", exc)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    @staticmethod
    def _display_recommendations(analysis: Dict):
        """Print what the system WOULD recommend (but not execute)."""
        recommendations = analysis.get("recommended_actions", [])
        if not recommendations:
            return

        logger.info("=" * 60)
        logger.info("SHADOW MODE: Recommendations (NOT executed)")
        logger.info("=" * 60)

        for i, action in enumerate(recommendations, 1):
            logger.info(
                "  %d. %s  (confidence=%.0f%%, priority=%s)",
                i,
                action.get("type", "unknown"),
                action.get("confidence", 0) * 100,
                action.get("priority", "?"),
            )
