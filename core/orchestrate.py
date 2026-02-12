"""
Main orchestrator that coordinates drift detection, LLM analysis,
alerting, and remediation into a single monitoring loop.
"""

import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

from core.drift_detect import DriftDetector
from core.agenti_analysis import DriftAnalysisAgent
from core.remediation import RemediationAgent

logger = logging.getLogger("agenti.orchestrate")


class DriftManagementOrchestrator:
    """Coordinates detection -> analysis -> alerting -> remediation."""

    def __init__(self, config: Dict):
        self.config = config

        self.detector = DriftDetector(
            threshold=config.get("drift_p_value_threshold", 0.05),
            prediction_drift_threshold=config.get("prediction_drift_threshold", 0.1),
            performance_degradation_threshold=config.get(
                "performance_degradation_threshold", 0.1
            ),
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

        self.remediation_agent = RemediationAgent(
            model_registry=config.get("model_registry"),
            deployment_manager=config.get("deployment_manager"),
            approval_queue_dir=config.get("approval_queue_dir", "data/approval_queue"),
        )

        self.metrics_tracker = MetricsTracker()
        self.alert_manager = AlertManager(
            alert_log_dir=config.get("drift_logs_dir", "data/drift_logs")
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def monitor_and_respond(self, reference_data, current_data,
                                  model_metrics: Dict, context: Dict) -> Dict:
        """
        Run one detection cycle.

        Args:
            reference_data: DataFrame of baseline features + predictions column
            current_data:   DataFrame of current features + predictions column
            model_metrics:  dict of current metric_name -> value
            context:        dict with baseline_metrics, model_name, etc.

        Returns:
            dict with drift_detected flag and optional analysis/remediation.
        """
        # 1. Detect drift
        drift_report = self.detector.detect_data_drift(
            reference_data, current_data
        )

        prediction_drift = self.detector.detect_prediction_drift(
            reference_data.get("__prediction__", reference_data.iloc[:, -1]),
            current_data.get("__prediction__", current_data.iloc[:, -1]),
        )

        performance_drift = self.detector.detect_performance_drift(
            context.get("baseline_metrics", {}),
            model_metrics,
        )

        comprehensive_report = {
            "data_drift": drift_report,
            "prediction_drift": prediction_drift,
            "performance_drift": performance_drift,
            "timestamp": datetime.now().isoformat(),
        }

        # Track metrics
        self.metrics_tracker.log_metrics(model_metrics)

        # 2. Check if intervention needed
        if not self._requires_intervention(comprehensive_report):
            logger.info("No drift intervention required")
            return {"drift_detected": False}

        logger.warning("Drift detected, running LLM analysis")

        # 3. LLM analysis
        try:
            analysis = await self._async_analysis(
                comprehensive_report, model_metrics, context
            )
        except Exception as exc:
            logger.error("LLM analysis failed: %s", exc)
            analysis = {
                "root_cause": f"Analysis unavailable: {exc}",
                "severity": "medium",
                "recommended_actions": [],
                "business_impact": "Unable to assess (LLM unavailable)",
            }

        # 4. Alert stakeholders
        self.alert_manager.send_alert(
            severity=analysis.get("severity", "medium"),
            report=comprehensive_report,
            analysis=analysis,
        )

        # 5. Execute remediation
        remediation_result = self.remediation_agent.execute_remediation(
            analysis,
            auto_approve=context.get("auto_remediate", False),
        )

        # 6. Schedule outcome tracking (non-blocking)
        asyncio.ensure_future(
            self._track_remediation_outcome(
                comprehensive_report, analysis, remediation_result
            )
        )

        return {
            "drift_detected": True,
            "analysis": analysis,
            "remediation": remediation_result,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _async_analysis(self, report, metrics, context):
        """Run LLM analysis in a thread so it doesn't block the event loop."""
        return await asyncio.to_thread(
            self.analysis_agent.analyze_drift,
            report, metrics, context,
        )

    @staticmethod
    def _requires_intervention(report: Dict) -> bool:
        """Determine if any drift signal warrants intervention."""
        data_drifted = len(report["data_drift"].get("drifted_features", [])) > 0
        pred_drifted = report["prediction_drift"].get("is_drifted", False)
        perf_degraded = any(
            m.get("is_degraded", False)
            for m in report["performance_drift"].values()
        )
        return data_drifted or pred_drifted or perf_degraded

    async def _track_remediation_outcome(self, drift_report, analysis,
                                         remediation_result):
        """
        Wait, then measure post-remediation metrics and update knowledge base.

        Runs as a background task so it doesn't block the main loop.
        """
        delay = self.config.get("outcome_tracking_delay_seconds", 3600)
        logger.info("Will check remediation outcome in %d seconds", delay)
        await asyncio.sleep(delay)

        post_metrics = self.metrics_tracker.get_current_metrics()
        baseline = analysis.get("baseline_metrics") or {}
        improvement = _calculate_improvement(baseline, post_metrics)

        outcome_record = {
            "drift_report_timestamp": drift_report.get("timestamp"),
            "remediation": remediation_result,
            "improvement": improvement,
            "success": improvement > 0.05,
            "measured_at": datetime.now().isoformat(),
        }

        self.analysis_agent._update_knowledge_base(
            drift_report.get("data_drift", {}),
            {**analysis, "outcome": outcome_record},
        )
        logger.info("Recorded remediation outcome: improvement=%.3f", improvement)


# ======================================================================
# MetricsTracker
# ======================================================================

class MetricsTracker:
    """In-memory rolling tracker of model performance metrics."""

    def __init__(self, max_history: int = 10000):
        self.metrics_history: Dict[str, list] = defaultdict(list)
        self.max_history = max_history

    def log_metrics(self, metrics: Dict):
        timestamp = datetime.now()
        for name, value in metrics.items():
            history = self.metrics_history[name]
            history.append({"timestamp": timestamp, "value": value})
            # Trim to avoid unbounded growth
            if len(history) > self.max_history:
                self.metrics_history[name] = history[-self.max_history:]

    def get_current_metrics(self) -> Dict:
        return {
            name: history[-1]["value"]
            for name, history in self.metrics_history.items()
            if history
        }

    def get_history(self, metric_name: str, last_n: int = 100) -> List[Dict]:
        return self.metrics_history.get(metric_name, [])[-last_n:]


# ======================================================================
# AlertManager
# ======================================================================

class AlertManager:
    """
    Manages alerting to stakeholders.

    In production, wire up the _send_* methods to your actual
    PagerDuty / Slack / email integrations.  Currently logs + persists
    alerts to disk for auditability.
    """

    def __init__(self, alert_log_dir: str = "data/drift_logs"):
        self.alert_log_dir = alert_log_dir
        self.alert_history: List[Dict] = []

    def send_alert(self, severity: str, report: Dict, analysis: Dict):
        alert_record = {
            "severity": severity,
            "timestamp": datetime.now().isoformat(),
            "drifted_features": report.get("data_drift", {}).get(
                "drifted_features", []
            ),
            "root_cause": analysis.get("root_cause", ""),
            "recommended_actions": [
                a.get("type", "") for a in analysis.get("recommended_actions", [])
            ],
        }
        self.alert_history.append(alert_record)

        if severity in ("critical", "high"):
            self._send_pagerduty(alert_record)

        self._send_slack(alert_record)
        self._persist_alert(alert_record)

    def _send_pagerduty(self, alert: Dict):
        logger.critical(
            "PAGERDUTY ALERT [%s]: %s — features: %s",
            alert["severity"],
            alert.get("root_cause", "")[:120],
            alert.get("drifted_features"),
        )

    def _send_slack(self, alert: Dict):
        logger.warning(
            "SLACK ALERT [%s]: %s — features: %s",
            alert["severity"],
            alert.get("root_cause", "")[:120],
            alert.get("drifted_features"),
        )

    def _persist_alert(self, alert: Dict):
        """Write alert to a JSON file for audit trail."""
        os.makedirs(self.alert_log_dir, exist_ok=True)
        filename = f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = os.path.join(self.alert_log_dir, filename)
        try:
            with open(filepath, "w") as f:
                json.dump(alert, f, indent=2, default=str)
        except OSError as exc:
            logger.error("Failed to persist alert: %s", exc)


# ======================================================================
# Helpers
# ======================================================================

def _calculate_improvement(baseline: Dict, current: Dict) -> float:
    """Calculate average relative improvement across metrics."""
    if not baseline or not current:
        return 0.0

    improvements = []
    for name, ref_val in baseline.items():
        cur_val = current.get(name)
        if cur_val is None or ref_val == 0:
            continue
        improvements.append((cur_val - ref_val) / abs(ref_val))

    return sum(improvements) / len(improvements) if improvements else 0.0
