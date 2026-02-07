"""
Safety monitors, circuit breakers, and rollback mechanisms.

Provides SafetyMonitor (continuous canary watcher), CircuitBreaker
(prevents repeated failures), RollbackManager (tracks and executes
rollbacks), and AlertSystem (paging / notifications).
"""

import asyncio
import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger("agenti.protection")


# ======================================================================
# AlertSystem
# ======================================================================

class AlertSystem:
    """
    Simple alert / paging system.

    In production, integrate with PagerDuty, Opsgenie, etc.
    Currently logs alerts and keeps an in-memory history.
    """

    def __init__(self):
        self.alert_history: List[Dict] = []

    def page_oncall(self, message: str):
        """Send a page to the on-call engineer."""
        record = {
            "message": message,
            "timestamp": datetime.now().isoformat(),
            "acknowledged": False,
        }
        self.alert_history.append(record)
        logger.critical("PAGE ON-CALL: %s", message)

    def send_warning(self, message: str):
        record = {
            "message": message,
            "timestamp": datetime.now().isoformat(),
            "level": "warning",
        }
        self.alert_history.append(record)
        logger.warning("ALERT: %s", message)


# ======================================================================
# RollbackManager
# ======================================================================

class RollbackManager:
    """
    Tracks deployed versions and can rollback to the previous one.

    In production, this wraps your deployment system (K8s, SageMaker, etc.).
    Currently maintains state in-memory.
    """

    def __init__(self):
        self.deployed_versions: List[Dict] = []
        self.current_version: Optional[str] = None

    def register_deployment(self, version: str, metadata: Optional[Dict] = None):
        """Record that a version has been deployed."""
        entry = {
            "version": version,
            "deployed_at": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        self.deployed_versions.append(entry)
        self.current_version = version
        logger.info("Registered deployment: %s", version)

    async def rollback_all(self):
        """Rollback to the previous known-good version."""
        if len(self.deployed_versions) < 2:
            logger.warning("No previous version to rollback to")
            return False

        previous = self.deployed_versions[-2]
        target = previous["version"]
        logger.warning("Rolling back from %s to %s", self.current_version, target)
        self.current_version = target
        return True

    def get_current_version(self) -> Optional[str]:
        return self.current_version


# ======================================================================
# CircuitBreaker
# ======================================================================

class CircuitBreaker:
    """
    Prevents repeated failures from cascading.

    States:
        CLOSED   - normal operation, failures are counted
        OPEN     - operations are blocked
        HALF_OPEN - one probe allowed to test recovery
    """

    def __init__(self, failure_threshold: int = 3, timeout_seconds: int = 3600):
        self.failure_threshold = failure_threshold
        self.timeout_seconds = timeout_seconds

        self.failure_count = 0
        self.state = "CLOSED"
        self.last_failure_time: Optional[datetime] = None

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        if self.failure_count >= self.failure_threshold:
            self.open()

    def record_success(self):
        """Reset after a successful operation."""
        self.failure_count = 0
        self.state = "CLOSED"

    def open(self):
        self.state = "OPEN"
        logger.critical("Circuit breaker OPEN — drift remediation disabled")

    def is_open(self) -> bool:
        if self.state != "OPEN":
            return False

        # Auto-recover after timeout
        if self.last_failure_time is not None:
            elapsed = (datetime.now() - self.last_failure_time).total_seconds()
            if elapsed > self.timeout_seconds:
                self.state = "HALF_OPEN"
                self.failure_count = 0
                logger.info("Circuit breaker moved to HALF_OPEN after timeout")
                return False

        return True

    def reset(self):
        self.state = "CLOSED"
        self.failure_count = 0
        self.last_failure_time = None


# ======================================================================
# SafetyMonitor
# ======================================================================

class SafetyMonitor:
    """
    Continuously watches a canary deployment for degradation.

    If metrics drop beyond thresholds, triggers emergency rollback
    and opens the circuit breaker to prevent re-enabling.
    """

    def __init__(self, degradation_threshold: float = -0.10,
                 anomaly_std_multiplier: float = 3.0,
                 check_interval_seconds: int = 300):
        self.circuit_breaker = CircuitBreaker()
        self.rollback_manager = RollbackManager()
        self.alert_system = AlertSystem()

        self.degradation_threshold = degradation_threshold
        self.anomaly_std_multiplier = anomaly_std_multiplier
        self.check_interval_seconds = check_interval_seconds

        # Rolling history for anomaly detection
        self._lift_history: List[Dict] = []

    async def monitor_canary(self, canary_system):
        """Run continuous safety loop (call as asyncio task)."""
        logger.info("SafetyMonitor started (interval=%ds)", self.check_interval_seconds)

        while True:
            if self.circuit_breaker.is_open():
                logger.warning("Circuit breaker is OPEN — skipping canary check")
                await asyncio.sleep(self.check_interval_seconds)
                continue

            try:
                metrics = await canary_system.measure_experiment()
            except Exception as exc:
                logger.error("Failed to measure canary experiment: %s", exc)
                self.circuit_breaker.record_failure()
                await asyncio.sleep(self.check_interval_seconds)
                continue

            # Track lift history
            self._lift_history.append(metrics.get("lift", {}))

            if self._is_degraded(metrics):
                await self._emergency_rollback(canary_system)
            elif self._has_anomaly(metrics):
                self.alert_system.page_oncall("Canary anomaly detected")

            await asyncio.sleep(self.check_interval_seconds)

    def _is_degraded(self, metrics: Dict) -> bool:
        """Check if any metric's lift is below the degradation threshold."""
        for metric_name, lift in metrics.get("lift", {}).items():
            if lift < self.degradation_threshold:
                logger.warning("Degradation detected: %s lift=%.3f", metric_name, lift)
                return True
        return False

    def _has_anomaly(self, metrics: Dict) -> bool:
        """
        Simple anomaly detection: flag if any current lift is more than
        N standard deviations from the historical mean.
        """
        if len(self._lift_history) < 5:
            # Not enough history to detect anomalies
            return False

        current_lifts = metrics.get("lift", {})
        for metric_name, current_lift in current_lifts.items():
            past_values = [
                h.get(metric_name, 0) for h in self._lift_history[:-1]
                if metric_name in h
            ]
            if len(past_values) < 3:
                continue

            mean = sum(past_values) / len(past_values)
            variance = sum((v - mean) ** 2 for v in past_values) / len(past_values)
            std = variance ** 0.5

            if std > 0 and abs(current_lift - mean) > self.anomaly_std_multiplier * std:
                logger.warning(
                    "Anomaly in %s: lift=%.3f, mean=%.3f, std=%.3f",
                    metric_name, current_lift, mean, std,
                )
                return True

        return False

    async def _emergency_rollback(self, canary_system):
        """Disable canary traffic, rollback, and trip the circuit breaker."""
        self.alert_system.page_oncall("EMERGENCY: Canary rollback initiated")

        # Disable canary
        canary_system.canary_percentage = 0
        logger.critical("Canary traffic set to 0%%")

        # Rollback
        await self.rollback_manager.rollback_all()

        # Prevent re-enabling
        self.circuit_breaker.open()
