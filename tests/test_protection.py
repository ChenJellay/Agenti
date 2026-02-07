"""Unit tests for testing.protection."""

import asyncio
import time

import pytest

from testing.protection import CircuitBreaker, AlertSystem, RollbackManager, SafetyMonitor


class TestCircuitBreaker:

    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.state == "CLOSED"
        assert cb.is_open() is False

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure()
        assert cb.is_open() is False
        cb.record_failure()
        assert cb.is_open() is True

    def test_auto_recovers_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, timeout_seconds=1)
        cb.record_failure()
        assert cb.is_open() is True
        time.sleep(1.1)
        assert cb.is_open() is False
        assert cb.state == "HALF_OPEN"

    def test_reset(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        cb.reset()
        assert cb.state == "CLOSED"
        assert cb.failure_count == 0

    def test_record_success_resets(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb.failure_count == 0
        assert cb.state == "CLOSED"


class TestAlertSystem:

    def test_page_oncall(self):
        a = AlertSystem()
        a.page_oncall("test")
        assert len(a.alert_history) == 1
        assert a.alert_history[0]["message"] == "test"

    def test_send_warning(self):
        a = AlertSystem()
        a.send_warning("warn")
        assert a.alert_history[0]["level"] == "warning"


class TestRollbackManager:

    def test_rollback(self):
        rm = RollbackManager()
        rm.register_deployment("v1")
        rm.register_deployment("v2")
        assert rm.get_current_version() == "v2"
        asyncio.run(rm.rollback_all())
        assert rm.get_current_version() == "v1"

    def test_rollback_no_previous(self):
        rm = RollbackManager()
        rm.register_deployment("v1")
        result = asyncio.run(rm.rollback_all())
        assert result is False


class TestSafetyMonitor:

    def test_is_degraded(self):
        sm = SafetyMonitor(degradation_threshold=-0.10)
        assert sm._is_degraded({"lift": {"f1": -0.15}}) is True
        assert sm._is_degraded({"lift": {"f1": 0.02}}) is False

    def test_has_anomaly_not_enough_history(self):
        sm = SafetyMonitor()
        assert sm._has_anomaly({"lift": {"f1": 100}}) is False

    def test_has_anomaly_detects_outlier(self):
        sm = SafetyMonitor(anomaly_std_multiplier=2.0)
        # Need slight variance so std > 0
        for i in range(10):
            sm._lift_history.append({"f1": 0.01 + i * 0.001})
        assert sm._has_anomaly({"lift": {"f1": 0.5}}) is True

    def test_has_anomaly_normal_value(self):
        sm = SafetyMonitor(anomaly_std_multiplier=2.0)
        for i in range(10):
            sm._lift_history.append({"f1": 0.01 + i * 0.001})
        # Value near the mean should not be anomalous
        assert sm._has_anomaly({"lift": {"f1": 0.014}}) is False
