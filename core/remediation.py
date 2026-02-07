"""
Remediation agent that executes drift response actions.

Supports auto-execution of low-risk, high-confidence actions and
queues everything else for human approval (file-based queue).
"""

import json
import logging
import os
from datetime import datetime
from enum import Enum
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("agenti.remediation")


class RemediationAction(Enum):
    RETRAIN_MODEL = "retrain_model"
    UPDATE_PREPROCESSING = "update_preprocessing"
    ADJUST_THRESHOLDS = "adjust_thresholds"
    ROLLBACK_MODEL = "rollback_model"
    FEATURE_ENGINEERING = "feature_engineering"
    DATA_AUGMENTATION = "data_augmentation"
    ALERT_HUMANS = "alert_humans"


class RemediationAgent:
    """Routes and executes remediation actions recommended by the analysis agent."""

    def __init__(self, model_registry=None, deployment_manager=None,
                 approval_queue_dir: str = "data/approval_queue",
                 auto_execute_confidence: float = 0.9):
        self.model_registry = model_registry
        self.deployment_manager = deployment_manager
        self.approval_queue_dir = approval_queue_dir
        self.auto_execute_confidence = auto_execute_confidence

        self.action_handlers: Dict[str, Callable] = self._register_handlers()
        self.execution_log: List[Dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute_remediation(self, analysis: Dict,
                            auto_approve: bool = False) -> Dict:
        """
        Execute recommended remediation actions from an analysis dict.

        Returns summary of executed / queued actions.
        """
        actions = analysis.get("recommended_actions", [])
        if not actions:
            logger.info("No recommended actions to execute")
            return {"executed_actions": [], "timestamp": datetime.now().isoformat()}

        results = []
        for action in actions:
            action_type = action.get("type", "")
            confidence = action.get("confidence", 0)

            should_execute = auto_approve or (
                confidence >= self.auto_execute_confidence
                and self._is_low_risk(action_type)
            )

            if should_execute:
                result = self._execute_action(action)
                results.append(result)
                logger.info("Executed action %s: %s", action_type, result["status"])
            else:
                self._queue_for_approval(action)
                results.append({
                    "action": action_type,
                    "status": "pending_approval",
                    "confidence": confidence,
                })
                logger.info("Queued action %s for approval (confidence=%.2f)",
                            action_type, confidence)

        summary = {
            "executed_actions": results,
            "timestamp": datetime.now().isoformat(),
        }
        self.execution_log.append(summary)
        return summary

    # ------------------------------------------------------------------
    # Action dispatch
    # ------------------------------------------------------------------

    def _execute_action(self, action: Dict) -> Dict:
        """Route action to the registered handler."""
        action_type = action.get("type", "")
        handler = self.action_handlers.get(action_type)

        if handler is None:
            logger.warning("No handler for action type: %s", action_type)
            return {"action": action_type, "status": "no_handler"}

        try:
            result = handler(action)
            return {"action": action_type, "status": "success", "result": result}
        except Exception as exc:
            logger.error("Action %s failed: %s", action_type, exc)
            return {"action": action_type, "status": "failed", "error": str(exc)}

    def _register_handlers(self) -> Dict[str, Callable]:
        return {
            RemediationAction.RETRAIN_MODEL.value: self._retrain_model,
            RemediationAction.UPDATE_PREPROCESSING.value: self._update_preprocessing,
            RemediationAction.ADJUST_THRESHOLDS.value: self._adjust_thresholds,
            RemediationAction.ROLLBACK_MODEL.value: self._rollback_model,
            RemediationAction.ALERT_HUMANS.value: self._alert_humans,
        }

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _retrain_model(self, action: Dict) -> Dict:
        """Trigger model retraining through the model registry."""
        config = action.get("config", {})
        lookback = config.get("lookback_days", 30)

        if self.model_registry is None:
            logger.warning("No model registry configured; retrain is a no-op")
            return {"status": "skipped", "reason": "no_model_registry"}

        training_data = self._fetch_training_data(lookback_days=lookback)
        job_id = self.model_registry.start_training_job(
            data=training_data, config=config
        )
        return {"job_id": job_id, "status": "training_started"}

    def _update_preprocessing(self, action: Dict) -> Dict:
        updates = action.get("updates", {})
        if self.deployment_manager is None:
            logger.warning("No deployment manager; preprocessing update is a no-op")
            return {"status": "skipped", "reason": "no_deployment_manager"}
        self.deployment_manager.update_preprocessing(updates)
        return {"status": "preprocessing_updated"}

    def _adjust_thresholds(self, action: Dict) -> Dict:
        new_thresholds = action.get("thresholds", {})
        if self.deployment_manager is None:
            logger.warning("No deployment manager; threshold adjustment is a no-op")
            return {"status": "skipped", "reason": "no_deployment_manager"}
        self.deployment_manager.update_thresholds(new_thresholds)
        return {"status": "thresholds_adjusted", "thresholds": new_thresholds}

    def _rollback_model(self, action: Dict) -> Dict:
        target_version = action.get("target_version")
        if self.deployment_manager is None:
            logger.warning("No deployment manager; rollback is a no-op")
            return {"status": "skipped", "reason": "no_deployment_manager"}
        self.deployment_manager.rollback(target_version)
        return {"status": "rolled_back", "version": target_version}

    @staticmethod
    def _alert_humans(action: Dict) -> Dict:
        """Log an alert for human review."""
        message = action.get("message", "Drift remediation requires human review")
        logger.warning("HUMAN ALERT: %s", message)
        return {"status": "alert_sent", "message": message}

    # ------------------------------------------------------------------
    # Approval queue (file-based)
    # ------------------------------------------------------------------

    def _queue_for_approval(self, action: Dict):
        """Write action to a JSON file in the approval queue directory."""
        os.makedirs(self.approval_queue_dir, exist_ok=True)

        entry = {
            "action": action,
            "queued_at": datetime.now().isoformat(),
            "status": "pending",
        }
        filename = f"action_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = os.path.join(self.approval_queue_dir, filename)

        try:
            with open(filepath, "w") as f:
                json.dump(entry, f, indent=2, default=str)
            logger.info("Queued action for approval: %s", filepath)
        except OSError as exc:
            logger.error("Failed to write approval queue entry: %s", exc)

    def get_pending_approvals(self) -> List[Dict]:
        """List all pending approval items."""
        if not os.path.isdir(self.approval_queue_dir):
            return []

        pending = []
        for fname in sorted(os.listdir(self.approval_queue_dir)):
            if not fname.endswith(".json"):
                continue
            filepath = os.path.join(self.approval_queue_dir, fname)
            try:
                with open(filepath, "r") as f:
                    entry = json.load(f)
                if entry.get("status") == "pending":
                    entry["_file"] = fname
                    pending.append(entry)
            except (json.JSONDecodeError, OSError):
                continue
        return pending

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_low_risk(action_type: str) -> bool:
        low_risk = {
            RemediationAction.ADJUST_THRESHOLDS.value,
            RemediationAction.ALERT_HUMANS.value,
        }
        return action_type in low_risk

    def _fetch_training_data(self, lookback_days: int):
        """
        Fetch recent training data.

        In production, this connects to your data warehouse / feature store.
        Currently returns None as a placeholder.
        """
        logger.info("Fetching training data with %d-day lookback", lookback_days)
        return None
