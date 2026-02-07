"""Unit tests for core.remediation."""

import os
import tempfile

import pytest

from core.remediation import RemediationAgent, RemediationAction


@pytest.fixture
def agent():
    return RemediationAgent(approval_queue_dir=tempfile.mkdtemp())


class TestRemediationAgent:

    def test_auto_execute_low_risk_high_confidence(self, agent):
        analysis = {
            "recommended_actions": [
                {"type": "adjust_thresholds", "confidence": 0.95, "thresholds": {}}
            ]
        }
        result = agent.execute_remediation(analysis, auto_approve=False)
        assert result["executed_actions"][0]["status"] == "success"

    def test_queue_high_risk_action(self, agent):
        analysis = {
            "recommended_actions": [
                {"type": "retrain_model", "confidence": 0.85}
            ]
        }
        result = agent.execute_remediation(analysis, auto_approve=False)
        assert result["executed_actions"][0]["status"] == "pending_approval"

    def test_force_auto_approve(self, agent):
        analysis = {
            "recommended_actions": [
                {"type": "retrain_model", "confidence": 0.5}
            ]
        }
        result = agent.execute_remediation(analysis, auto_approve=True)
        assert result["executed_actions"][0]["status"] == "success"

    def test_unknown_action_type(self, agent):
        analysis = {
            "recommended_actions": [
                {"type": "destroy_everything", "confidence": 1.0}
            ]
        }
        result = agent.execute_remediation(analysis, auto_approve=True)
        assert result["executed_actions"][0]["status"] == "no_handler"

    def test_empty_actions(self, agent):
        result = agent.execute_remediation({"recommended_actions": []})
        assert result["executed_actions"] == []

    def test_pending_approvals_listed(self, agent):
        analysis = {
            "recommended_actions": [
                {"type": "rollback_model", "confidence": 0.6}
            ]
        }
        agent.execute_remediation(analysis)
        pending = agent.get_pending_approvals()
        assert len(pending) == 1

    def test_is_low_risk(self):
        assert RemediationAgent._is_low_risk("adjust_thresholds") is True
        assert RemediationAgent._is_low_risk("alert_humans") is True
        assert RemediationAgent._is_low_risk("retrain_model") is False
