"""
Stakeholder demo scenarios.

These produce console output that walks through the system's
detection and analysis capabilities using simulated data.
No live LLM calls are needed — responses are pre-built so the
demo runs offline and deterministically.

Usage:
    python -m demo.demo_tests
"""

import asyncio
import logging

logger = logging.getLogger("agenti.demo")


# ======================================================================
# Simulated detection results (used instead of live LLM)
# ======================================================================

_SIMULATED_DETECTION_1 = {
    "detection_time_ms": 142,
    "drifted_features": ["age", "income"],
    "llm_analysis": {
        "root_cause": (
            "Population shift — younger demographic with different "
            "spending patterns entering the customer base. Age distribution "
            "mean shifted from 35 to 28, income distribution narrowed."
        ),
        "severity": "high",
        "business_impact": (
            "13% drop in F1 score means approx. 13% more fraud slipping "
            "through, estimated $500K/month in additional losses."
        ),
        "recommended_actions": [
            {
                "type": "retrain_model",
                "confidence": 0.95,
                "priority": 1,
                "config": {"lookback_days": 60, "sample_reweighting": True},
            },
            {
                "type": "feature_engineering",
                "confidence": 0.80,
                "priority": 2,
                "config": {},
            },
            {
                "type": "adjust_thresholds",
                "confidence": 0.70,
                "priority": 3,
                "config": {"fraud_threshold": 0.6},
            },
        ],
    },
}


# ======================================================================
# DemoScenario1 — Feature drift (demographic shift)
# ======================================================================

class DemoScenario1:
    """
    Scenario: Sudden demographic shift in user base.
    Shows: Detection speed, root cause analysis, recommendations.
    """

    async def run_demo(self):
        print("\n" + "=" * 60)
        print("DEMO: Feature Drift - Demographic Shift")
        print("=" * 60 + "\n")

        # 1. Inject drift
        print("Injecting demographic shift (age distribution)...")
        await self._inject_age_drift()

        # 2. Wait for detection
        print("Waiting for drift detection (simulated: 2 seconds)...")
        await asyncio.sleep(2)

        # 3. Show detection
        detection = self._get_detection_result()
        print(f"\nDRIFT DETECTED in {detection['detection_time_ms']}ms")
        print(f"   Drifted Features: {', '.join(detection['drifted_features'])}")

        # 4. Show AI analysis
        analysis = detection["llm_analysis"]
        print("\nAI Agent Analysis:")
        print(f"   Root Cause: {analysis['root_cause'][:100]}...")
        print(f"   Severity: {analysis['severity'].upper()}")
        print(f"   Business Impact: {analysis['business_impact'][:100]}...")

        # 5. Show recommendations
        print("\nRecommended Actions:")
        for i, action in enumerate(analysis["recommended_actions"], 1):
            print(
                f"   {i}. {action['type']}  "
                f"(Confidence: {action['confidence']:.0%}, "
                f"Priority: {action['priority']})"
            )

        # 6. Shadow-mode summary
        auto_actions = [
            a for a in analysis["recommended_actions"] if a["confidence"] > 0.9
        ]
        if auto_actions:
            print("\nShadow Mode: Would auto-execute:")
            for action in auto_actions:
                print(f"   - {action['type']}")

        print("\nScenario 1 complete.\n")

    @staticmethod
    async def _inject_age_drift():
        """Simulate injecting a drift signal (instant in demo)."""
        await asyncio.sleep(0.1)

    @staticmethod
    def _get_detection_result():
        """Return a pre-built detection result."""
        return _SIMULATED_DETECTION_1


# ======================================================================
# DemoScenario2 — Performance degradation
# ======================================================================

class DemoScenario2:
    """
    Scenario: Gradual performance degradation.
    Shows: Multi-metric monitoring, urgency escalation.
    """

    async def run_demo(self):
        print("\n" + "=" * 60)
        print("DEMO: Performance Degradation - Model Decay")
        print("=" * 60 + "\n")

        print("Simulating gradual performance decay...\n")

        baseline = {"f1": 0.85, "precision": 0.83, "recall": 0.87}

        for day in range(1, 8):
            current = {
                "f1": baseline["f1"] - (0.02 * day),
                "precision": baseline["precision"] - (0.015 * day),
                "recall": baseline["recall"] - (0.025 * day),
            }

            print(
                f"   Day {day}: F1={current['f1']:.3f}, "
                f"Precision={current['precision']:.3f}, "
                f"Recall={current['recall']:.3f}"
            )
            await asyncio.sleep(0.3)

        print("\n   THRESHOLD BREACHED on Day 7")
        print("   F1 Score degraded >10% — triggering analysis\n")

        print("AI urgency assessment:")
        print("   Severity: HIGH")
        print("   Trend: Monotonic decline (not cyclical)")
        print("   Estimated business impact: $2.1M/quarter")
        print("   Recommended action: Immediate retraining\n")

        print("Scenario 2 complete.\n")


# ======================================================================
# Demo orchestration
# ======================================================================

async def run_full_demo():
    """Run all demo scenarios sequentially."""
    print("=" * 60)
    print("Starting Agenti Drift Detection Demo")
    print("=" * 60)

    await DemoScenario1().run_demo()
    await asyncio.sleep(1)

    await DemoScenario2().run_demo()
    await asyncio.sleep(1)

    print("=" * 60)
    print("All demos complete.")
    print("To launch the interactive dashboard:")
    print("   streamlit run demo/dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_full_demo())
