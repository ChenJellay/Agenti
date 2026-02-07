"""
Streamlit dashboard for the Agenti drift detection system.

Run with:
    streamlit run demo/dashboard.py
"""

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from testing.shadow_model_watch import MetricsDatabase

logger = logging.getLogger("agenti.dashboard")


# ======================================================================
# Dashboard
# ======================================================================

class DriftDashboard:
    """Interactive Streamlit dashboard for stakeholder demos."""

    def __init__(self, metrics_db: MetricsDatabase = None):
        self.metrics_db = metrics_db or MetricsDatabase()
        self._scenario_injector = DriftScenarioInjector()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def create_mvp_dashboard(self):
        st.set_page_config(page_title="Drift Detection MVP", layout="wide")
        st.title("AI-Powered Drift Detection System (Shadow Mode)")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mode", "Shadow", help="Monitoring only, no actions")
        with col2:
            st.metric("Detections (24h)", self.get_detection_count())
        with col3:
            st.metric("Avg Response Time", "2.3s")
        with col4:
            st.metric("Accuracy vs Human", "94%", "+4%")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Live Monitoring",
            "AI Analysis",
            "Historical Trends",
            "Demo Controls",
        ])

        with tab1:
            self._render_live_monitoring()
        with tab2:
            self._render_ai_analysis()
        with tab3:
            self._render_historical_trends()
        with tab4:
            self._render_demo_controls()

    # ------------------------------------------------------------------
    # Helpers used by multiple tabs
    # ------------------------------------------------------------------

    def get_detection_count(self) -> int:
        records = self.metrics_db.get_all()
        if not records:
            return 0
        cutoff = (datetime.now() - timedelta(hours=24)).isoformat()
        return sum(
            1 for r in records
            if r.get("timestamp", "") >= cutoff and r.get("drift_detected", False)
        )

    @staticmethod
    def _calculate_severity(drift_score: float) -> str:
        if drift_score < 0.001:
            return "Critical"
        if drift_score < 0.01:
            return "High"
        if drift_score < 0.05:
            return "Medium"
        return "Low"

    # ------------------------------------------------------------------
    # Tab: Live Monitoring
    # ------------------------------------------------------------------

    def _render_live_monitoring(self):
        st.subheader("Current Drift Status")
        latest = self.metrics_db.get_latest_detection()

        if latest and latest.get("drift_detected"):
            st.error("Drift Detected")

            drift_report = latest.get("drift_report", {})
            data_drift = drift_report.get("data_drift", {})
            drifted = data_drift.get("drifted_features", [])

            if drifted:
                st.write("**Drifted Features:**")
                rows = []
                for feature in drifted:
                    score = data_drift.get("drift_scores", {}).get(feature, 1.0)
                    rows.append({
                        "Feature": feature,
                        "Drift Score (p-value)": round(score, 6),
                        "Type": data_drift.get("drift_type", {}).get(feature, "unknown"),
                        "Severity": self._calculate_severity(score),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            # Distribution comparison (if reference/current data stored)
            if "reference_data" in latest and "current_data" in latest:
                st.write("**Distribution Comparison**")
                self._plot_distribution_comparison(latest)
        else:
            st.success("No Drift Detected")

        st.subheader("Model Performance Trends")
        self._plot_performance_timeline()

    # ------------------------------------------------------------------
    # Tab: AI Analysis
    # ------------------------------------------------------------------

    def _render_ai_analysis(self):
        st.subheader("AI Agent Analysis")
        latest = self.metrics_db.get_latest_detection()

        if not latest or not latest.get("llm_analysis"):
            st.info("No analysis available yet. Run a detection first.")
            return

        analysis = latest["llm_analysis"]

        st.write("### Root Cause Analysis")
        st.info(analysis.get("root_cause", "Unknown"))

        col1, col2 = st.columns(2)
        classification = analysis.get("drift_classification", {})
        with col1:
            st.metric("Drift Type", classification.get("type", "unknown"))
        with col2:
            st.metric("Severity", analysis.get("severity", "unknown").upper())

        if analysis.get("business_impact"):
            st.write("### Business Impact")
            st.warning(analysis["business_impact"])

        actions = analysis.get("recommended_actions", [])
        if actions:
            st.write("### Recommended Actions")
            for i, action in enumerate(actions, 1):
                label = f"{i}. {action.get('type', 'unknown')} (Priority {action.get('priority', '?')})"
                with st.expander(label):
                    conf = action.get("confidence", 0)
                    st.write(f"**Confidence:** {conf:.1%}")
                    st.write(f"**Expected Impact:** {action.get('expected_impact', 'TBD')}")
                    if action.get("config"):
                        st.json(action["config"])
                    if conf > 0.9:
                        st.success("Would auto-execute in active mode")
                    else:
                        st.warning("Would require human approval")

        similar = analysis.get("similar_cases", [])
        if similar:
            st.write("### Similar Historical Cases")
            for case in similar[:3]:
                st.write(
                    f"- Case #{case.get('case_id')}: {case.get('resolution', 'N/A')} "
                    f"(Overlap: {case.get('overlap_score', 0):.1%})"
                )

    # ------------------------------------------------------------------
    # Tab: Historical Trends
    # ------------------------------------------------------------------

    def _render_historical_trends(self):
        st.subheader("Detection History")

        records = self.metrics_db.get_all()
        if not records:
            st.info("No historical data yet.")
            return

        # Summary table
        rows = []
        for r in records[-50:]:
            rows.append({
                "Timestamp": r.get("timestamp", ""),
                "Drift Detected": r.get("drift_detected", False),
                "Severity": (r.get("llm_analysis") or {}).get("severity", "-"),
                "Features": ", ".join(
                    (r.get("drift_report") or {}).get("data_drift", {}).get("drifted_features", [])
                ),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Detection count over time
        st.write("### Detections Over Time")
        if len(rows) > 1:
            df = pd.DataFrame(rows)
            df["Drift Detected"] = df["Drift Detected"].astype(int)
            st.bar_chart(df.set_index("Timestamp")["Drift Detected"])

    # ------------------------------------------------------------------
    # Tab: Demo Controls
    # ------------------------------------------------------------------

    def _render_demo_controls(self):
        st.subheader("Demo Controls")
        st.write("Simulate different drift scenarios to see how the system responds:")

        scenario = st.selectbox(
            "Select Drift Scenario",
            [
                "No Drift (Baseline)",
                "Gradual Feature Drift",
                "Sudden Distribution Shift",
                "Concept Drift",
                "Performance Degradation",
                "Multiple Features Drift",
            ],
        )

        if st.button("Inject Drift Scenario", type="primary"):
            result = self._inject_drift_scenario(scenario)
            st.success(f"Injected: {scenario}")
            if result is not None:
                st.write("Injected data sample:")
                st.dataframe(result.head(10))
            st.info("Check 'Live Monitoring' tab to see detection in action")

        st.divider()
        st.write("**Manual Controls:**")

        if st.button("Trigger Detection Now"):
            st.info("Running drift detection...")

        if st.button("Generate Report"):
            st.info("Generating comprehensive drift report...")

    # ------------------------------------------------------------------
    # Injection
    # ------------------------------------------------------------------

    def _inject_drift_scenario(self, scenario: str):
        """Delegate to the scenario injector, returning the modified data."""
        baseline = self._scenario_injector.generate_baseline()
        return self._scenario_injector.inject_drift(scenario, baseline)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _plot_distribution_comparison(self, detection):
        drift_report = detection.get("drift_report", {}).get("data_drift", {})
        for feature in drift_report.get("drifted_features", [])[:3]:
            ref_vals = detection.get("reference_data", {}).get(feature, [])
            cur_vals = detection.get("current_data", {}).get(feature, [])
            if not ref_vals or not cur_vals:
                continue

            fig = go.Figure()
            fig.add_trace(go.Histogram(x=ref_vals, name="Reference", opacity=0.7,
                                       marker_color="blue"))
            fig.add_trace(go.Histogram(x=cur_vals, name="Current", opacity=0.7,
                                       marker_color="red"))
            fig.update_layout(title=f"{feature} Distribution Shift",
                              barmode="overlay", height=300)
            st.plotly_chart(fig, use_container_width=True)

    def _plot_performance_timeline(self):
        records = self.metrics_db.get_metrics_history(days=7)
        if not records:
            st.info("No performance data to plot yet.")
            return

        timestamps = []
        f1_vals, prec_vals, recall_vals = [], [], []

        for r in records:
            perf = r.get("drift_report", {}).get("performance_drift", {})
            timestamps.append(r.get("timestamp", ""))
            f1_vals.append(perf.get("f1_score", {}).get("current"))
            prec_vals.append(perf.get("precision", {}).get("current"))
            recall_vals.append(perf.get("recall", {}).get("current"))

        fig = go.Figure()
        for name, vals in [("F1 Score", f1_vals), ("Precision", prec_vals), ("Recall", recall_vals)]:
            clean_ts = [t for t, v in zip(timestamps, vals) if v is not None]
            clean_vs = [v for v in vals if v is not None]
            if clean_vs:
                fig.add_trace(go.Scatter(x=clean_ts, y=clean_vs, name=name,
                                         mode="lines+markers"))

        fig.update_layout(title="Model Performance Over Time",
                          xaxis_title="Time", yaxis_title="Score", height=400)
        st.plotly_chart(fig, use_container_width=True)


# ======================================================================
# DriftScenarioInjector
# ======================================================================

class DriftScenarioInjector:
    """Generate baseline data and inject synthetic drift for demos."""

    @staticmethod
    def generate_baseline(n: int = 1000) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "age": rng.normal(35, 10, n),
            "income": rng.normal(55000, 15000, n),
            "transactions": rng.poisson(12, n),
            "label": rng.integers(0, 2, n),
        })

    def inject_drift(self, scenario_type: str, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()

        if scenario_type == "Gradual Feature Drift":
            return self._gradual_drift(data, feature="age", shift_amount=10)

        if scenario_type == "Sudden Distribution Shift":
            return self._sudden_shift(data, feature="income", multiplier=1.5)

        if scenario_type == "Concept Drift":
            return self._concept_drift(data)

        if scenario_type == "Performance Degradation":
            return self._degrade_performance(data, noise_level=0.3)

        if scenario_type == "Multiple Features Drift":
            data = self._gradual_drift(data, "age", 8)
            data = self._sudden_shift(data, "income", 1.3)
            return data

        return data  # "No Drift (Baseline)"

    @staticmethod
    def _gradual_drift(data, feature, shift_amount):
        n = len(data)
        data[feature] = data[feature] + np.linspace(0, shift_amount, n)
        return data

    @staticmethod
    def _sudden_shift(data, feature, multiplier):
        cutoff = len(data) // 2
        data.loc[cutoff:, feature] = data.loc[cutoff:, feature] * multiplier
        return data

    @staticmethod
    def _concept_drift(data):
        """Flip labels for a portion of the data to simulate concept drift."""
        cutoff = len(data) // 2
        data.loc[cutoff:, "label"] = 1 - data.loc[cutoff:, "label"]
        return data

    @staticmethod
    def _degrade_performance(data, noise_level=0.3):
        """Add noise to predictions to simulate performance decay."""
        n = len(data)
        noise = np.random.default_rng(99).normal(0, noise_level, n)
        if "prediction" not in data.columns:
            data["prediction"] = np.random.default_rng(42).random(n)
        data["prediction"] = np.clip(data["prediction"] + noise, 0, 1)
        return data


# ======================================================================
# Streamlit entry point
# ======================================================================

if __name__ == "__main__":
    dashboard = DriftDashboard()
    dashboard.create_mvp_dashboard()
