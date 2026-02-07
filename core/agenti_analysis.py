"""
LLM-powered drift analysis agent.

Uses Anthropic Claude to perform root cause analysis on detected drift,
classify severity, assess business impact, and recommend remediation actions.
Maintains a file-backed knowledge base of historical cases.
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger("agenti.analysis")


class DriftAnalysisAgent:
    """LLM agent for drift root-cause analysis and remediation planning."""

    def __init__(self, api_key: str, knowledge_base_path: str,
                 model: str = "claude-sonnet-4-20250514", max_tokens: int = 4000):
        # Defer import so the rest of the codebase doesn't crash
        # when anthropic is not installed (e.g. during unit tests).
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._client = None  # lazy

        self.knowledge_base_path = knowledge_base_path
        self.knowledge_base = self._load_knowledge_base(knowledge_base_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_drift(self, drift_report: Dict, model_metrics: Dict,
                      context: Dict) -> Dict:
        """
        Send drift report + context to Claude and return structured analysis.

        Returns a dict with keys:
            root_cause, drift_classification, severity,
            business_impact, recommended_actions, monitoring_recommendations
        """
        similar_cases = self._retrieve_similar_cases(drift_report)

        prompt = self._construct_analysis_prompt(
            drift_report, model_metrics, context, similar_cases
        )

        response_text = self._call_llm(prompt)
        analysis = self._parse_analysis(response_text)

        # Persist for future retrieval
        self._update_knowledge_base(drift_report, analysis)

        return analysis

    # ------------------------------------------------------------------
    # LLM interaction
    # ------------------------------------------------------------------

    def _get_client(self):
        """Lazy-init the Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError:
                raise RuntimeError(
                    "The 'anthropic' package is required for LLM analysis. "
                    "Install it with: pip install anthropic"
                )
            if not self._api_key:
                raise ValueError(
                    "No Anthropic API key provided. Set ANTHROPIC_API_KEY "
                    "or pass api_key to DriftAnalysisAgent."
                )
            self._client = Anthropic(api_key=self._api_key)
        return self._client

    def _call_llm(self, prompt: str) -> str:
        """Call Claude and return the response text. Handles errors."""
        client = self._get_client()

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._get_system_prompt(),
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            logger.error("Anthropic API call failed: %s", exc)
            raise RuntimeError(f"LLM analysis failed: {exc}") from exc

        # Safely extract text
        if not response.content:
            logger.warning("LLM returned empty content")
            return ""

        block = response.content[0]
        return getattr(block, "text", str(block))

    @staticmethod
    def _get_system_prompt() -> str:
        return (
            "You are an expert ML drift detection and remediation agent.\n\n"
            "Your responsibilities:\n"
            "1. Analyze drift detection reports to identify root causes\n"
            "2. Classify drift types (data drift, concept drift, model drift)\n"
            "3. Assess severity and business impact\n"
            "4. Recommend specific remediation strategies\n"
            "5. Learn from historical drift patterns\n\n"
            "When analyzing drift:\n"
            "- Consider statistical significance vs practical significance\n"
            "- Identify whether drift is gradual or sudden\n"
            "- Determine if drift is seasonal/cyclical or systematic\n"
            "- Assess cascading effects on downstream systems\n"
            "- Prioritize remediations by ROI and urgency\n\n"
            "Output your analysis as a single JSON object with these keys:\n"
            "  root_cause, drift_classification (with type and subtype),\n"
            "  severity (critical/high/medium/low),\n"
            "  business_impact, recommended_actions (list with type/priority/"
            "confidence), monitoring_recommendations\n"
        )

    @staticmethod
    def _construct_analysis_prompt(drift_report, metrics, context, similar_cases):
        """Build comprehensive prompt with all context."""

        def _safe_json(obj):
            """Serialise to JSON, falling back to str for non-serialisable types."""
            try:
                return json.dumps(obj, indent=2, default=str)
            except (TypeError, ValueError):
                return str(obj)

        return (
            "# Drift Detection Report\n\n"
            "## Statistical Analysis\n"
            f"{_safe_json(drift_report)}\n\n"
            "## Model Performance Metrics\n"
            f"{_safe_json(metrics)}\n\n"
            "## Operational Context\n"
            f"- Model: {context.get('model_name', 'unknown')}\n"
            f"- Deployment: {context.get('deployment_env', 'unknown')}\n"
            f"- Traffic pattern: {context.get('traffic_pattern', 'unknown')}\n"
            f"- Recent changes: {context.get('recent_changes', 'none')}\n\n"
            "## Similar Historical Cases\n"
            f"{_safe_json(similar_cases)}\n\n"
            "Provide a comprehensive analysis and remediation plan as JSON."
        )

    # ------------------------------------------------------------------
    # Knowledge base (file-backed JSON)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_knowledge_base(path: str) -> Dict:
        """Load historical drift cases from a JSON file, or return empty."""
        if path and os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                logger.info("Loaded knowledge base from %s (%d cases)",
                            path, len(data.get("historical_cases", [])))
                return data
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to load knowledge base %s: %s", path, exc)

        return {
            "historical_cases": [],
            "remediation_playbooks": {},
            "performance_baselines": {},
        }

    def _save_knowledge_base(self):
        """Persist knowledge base to disk."""
        if not self.knowledge_base_path:
            return
        try:
            os.makedirs(os.path.dirname(self.knowledge_base_path) or ".", exist_ok=True)
            with open(self.knowledge_base_path, "w") as f:
                json.dump(self.knowledge_base, f, indent=2, default=str)
        except OSError as exc:
            logger.error("Failed to save knowledge base: %s", exc)

    def _update_knowledge_base(self, drift_report: Dict, analysis: Dict):
        """Append a new case and persist."""
        case = {
            "id": len(self.knowledge_base["historical_cases"]),
            "timestamp": datetime.now().isoformat(),
            "drifted_features": drift_report.get("drifted_features", []),
            "analysis": analysis,
            "resolution": None,
            "outcome": None,
        }
        self.knowledge_base["historical_cases"].append(case)
        self._save_knowledge_base()

    def _retrieve_similar_cases(self, drift_report) -> List[Dict]:
        """Simple feature-overlap retrieval from knowledge base."""
        drifted_features = set(drift_report.get("drifted_features", []))
        if not drifted_features:
            return []

        similar = []
        for case in self.knowledge_base.get("historical_cases", []):
            case_features = set(case.get("drifted_features", []))
            overlap = len(drifted_features & case_features)
            if overlap > 0:
                similar.append({
                    "case_id": case["id"],
                    "overlap_score": overlap / len(drifted_features),
                    "resolution": case.get("resolution"),
                    "outcome": case.get("outcome"),
                })

        return sorted(similar, key=lambda x: x["overlap_score"], reverse=True)[:5]

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_analysis(response_text: str) -> Dict:
        """Extract structured JSON analysis from LLM response."""
        if not response_text:
            return _fallback_analysis("Empty LLM response")

        try:
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start == -1 or end == 0:
                return _fallback_analysis(response_text)
            return json.loads(response_text[start:end])
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse LLM JSON: %s", exc)
            return _fallback_analysis(response_text)


def _fallback_analysis(raw_text: str) -> Dict:
    """Return a minimal analysis dict when parsing fails."""
    return {
        "root_cause": raw_text[:500] if raw_text else "Analysis unavailable",
        "drift_classification": {"type": "unknown", "subtype": "unknown"},
        "severity": "medium",
        "business_impact": "Unable to assess",
        "recommended_actions": [],
        "monitoring_recommendations": "Manual review required",
    }
