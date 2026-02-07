"""Unit tests for core.drift_detect."""

import numpy as np
import pandas as pd
import pytest

from core.drift_detect import DriftDetector


@pytest.fixture
def detector():
    return DriftDetector(threshold=0.05)


# ------------------------------------------------------------------
# detect_data_drift
# ------------------------------------------------------------------

class TestDetectDataDrift:

    def test_detects_shifted_numerical_feature(self, detector):
        ref = pd.DataFrame({"age": np.random.normal(30, 5, 500)})
        cur = pd.DataFrame({"age": np.random.normal(50, 5, 500)})
        report = detector.detect_data_drift(ref, cur)
        assert "age" in report["drifted_features"]
        assert report["drift_type"]["age"] == "numerical"

    def test_no_drift_same_distribution(self, detector):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({"x": rng.normal(0, 1, 500)})
        rng2 = np.random.default_rng(43)
        cur = pd.DataFrame({"x": rng2.normal(0, 1, 500)})
        report = detector.detect_data_drift(ref, cur)
        assert "x" not in report["drifted_features"]

    def test_categorical_drift(self, detector):
        ref = pd.DataFrame({"color": ["red"] * 200 + ["blue"] * 300})
        cur = pd.DataFrame({"color": ["red"] * 400 + ["blue"] * 100})
        report = detector.detect_data_drift(ref, cur)
        assert "color" in report["drifted_features"]
        assert report["drift_type"]["color"] == "categorical"

    def test_missing_column_skipped(self, detector):
        ref = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        cur = pd.DataFrame({"a": [1, 2, 3]})  # missing 'b'
        report = detector.detect_data_drift(ref, cur)
        assert "b" not in report["drift_scores"]

    def test_empty_column_skipped(self, detector):
        ref = pd.DataFrame({"x": [None, None, None]})
        cur = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        report = detector.detect_data_drift(ref, cur)
        assert "x" not in report["drifted_features"]


# ------------------------------------------------------------------
# detect_prediction_drift
# ------------------------------------------------------------------

class TestDetectPredictionDrift:

    def test_drifted_predictions(self, detector):
        ref = np.random.normal(0.5, 0.1, 500)
        cur = np.random.normal(0.8, 0.1, 500)
        result = detector.detect_prediction_drift(ref, cur)
        assert result["is_drifted"] is True
        assert result["prediction_drift_score"] > 0.1

    def test_same_predictions_no_drift(self, detector):
        rng = np.random.default_rng(42)
        ref = rng.normal(0.5, 0.1, 5000)
        rng2 = np.random.default_rng(43)
        cur = rng2.normal(0.5, 0.1, 5000)
        result = detector.detect_prediction_drift(ref, cur)
        # With large enough samples from the same distribution,
        # JS distance should be small
        assert result["prediction_drift_score"] < 0.15


# ------------------------------------------------------------------
# detect_performance_drift
# ------------------------------------------------------------------

class TestDetectPerformanceDrift:

    def test_degraded_metric(self, detector):
        ref = {"f1": 0.85}
        cur = {"f1": 0.72}
        result = detector.detect_performance_drift(ref, cur)
        assert result["f1"]["is_degraded"] is True

    def test_stable_metric(self, detector):
        ref = {"f1": 0.85}
        cur = {"f1": 0.84}
        result = detector.detect_performance_drift(ref, cur)
        assert result["f1"]["is_degraded"] is False

    def test_zero_baseline_no_crash(self, detector):
        ref = {"f1": 0.0}
        cur = {"f1": 0.5}
        result = detector.detect_performance_drift(ref, cur)
        assert "f1" in result


# ------------------------------------------------------------------
# _to_distribution
# ------------------------------------------------------------------

class TestToDistribution:

    def test_empty_array_returns_uniform(self, detector):
        dist = detector._to_distribution(np.array([]))
        assert abs(dist.sum() - 1.0) < 1e-6

    def test_normal_data(self, detector):
        dist = detector._to_distribution(np.random.normal(0, 1, 1000))
        assert abs(dist.sum() - 1.0) < 1e-6
        assert len(dist) == 50
