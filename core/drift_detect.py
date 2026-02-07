"""
Statistical drift detection for numerical and categorical features.

Uses KS-test for numerical columns, chi-square for categorical columns,
and Jensen-Shannon distance for prediction distribution drift.
"""

import logging
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from scipy.spatial.distance import jensenshannon

logger = logging.getLogger("agenti.drift_detect")


class DriftDetector:
    """Statistical drift detection across features, predictions, and performance."""

    def __init__(
        self,
        threshold: float = 0.05,
        prediction_drift_threshold: float = 0.1,
        performance_degradation_threshold: float = 0.1,
    ):
        self.threshold = threshold
        self.prediction_drift_threshold = prediction_drift_threshold
        self.performance_degradation_threshold = performance_degradation_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_data_drift(self, reference_data, current_data):
        """
        Detect feature drift using statistical tests.

        Args:
            reference_data: pandas DataFrame of baseline feature values
            current_data:   pandas DataFrame of current feature values

        Returns:
            dict with keys: drifted_features, drift_scores, drift_type
        """
        drift_report = {
            "drifted_features": [],
            "drift_scores": {},
            "drift_type": {},
        }

        for feature in reference_data.columns:
            if feature not in current_data.columns:
                logger.warning("Feature %s missing from current data, skipping", feature)
                continue

            ref_col = reference_data[feature].dropna()
            cur_col = current_data[feature].dropna()

            if len(ref_col) == 0 or len(cur_col) == 0:
                logger.warning("Feature %s has no non-null values, skipping", feature)
                continue

            if self._is_numerical(ref_col):
                p_value = self._ks_test(ref_col, cur_col)
                drift_report["drift_scores"][feature] = p_value
                if p_value < self.threshold:
                    drift_report["drifted_features"].append(feature)
                    drift_report["drift_type"][feature] = "numerical"
            else:
                p_value = self._chi_square_test(ref_col, cur_col)
                drift_report["drift_scores"][feature] = p_value
                if p_value < self.threshold:
                    drift_report["drifted_features"].append(feature)
                    drift_report["drift_type"][feature] = "categorical"

        return drift_report

    def detect_prediction_drift(self, reference_preds, current_preds):
        """
        Detect drift in model prediction distributions using JS distance.

        Returns:
            dict with prediction_drift_score and is_drifted flag
        """
        ref_dist = self._to_distribution(reference_preds)
        cur_dist = self._to_distribution(current_preds)

        # jensenshannon returns the distance (sqrt of divergence)
        js_dist = float(jensenshannon(ref_dist, cur_dist))

        return {
            "prediction_drift_score": js_dist,
            "is_drifted": js_dist > self.prediction_drift_threshold,
        }

    def detect_performance_drift(self, reference_metrics, current_metrics):
        """
        Detect significant performance degradation between two metric dicts.

        Returns:
            dict mapping metric_name -> {reference, current, relative_change, is_degraded}
        """
        degradation = {}
        for metric_name, ref_value in reference_metrics.items():
            curr_value = current_metrics.get(metric_name)
            if curr_value is None:
                continue
            if ref_value == 0:
                relative_change = 0.0 if curr_value == 0 else 1.0
            else:
                relative_change = abs(curr_value - ref_value) / abs(ref_value)

            degradation[metric_name] = {
                "reference": ref_value,
                "current": curr_value,
                "relative_change": relative_change,
                "is_degraded": relative_change > self.performance_degradation_threshold,
            }

        return degradation

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_numerical(series):
        return pd.api.types.is_numeric_dtype(series)

    @staticmethod
    def _ks_test(ref_col, cur_col):
        """Two-sample Kolmogorov-Smirnov test.  Returns p-value."""
        _stat, p_value = ks_2samp(ref_col, cur_col)
        return float(p_value)

    @staticmethod
    def _chi_square_test(ref_col, cur_col):
        """Chi-square test on a contingency table.  Returns p-value."""
        combined = pd.concat([ref_col, cur_col], ignore_index=True)
        labels = pd.Series(
            ["ref"] * len(ref_col) + ["curr"] * len(cur_col)
        )
        contingency_table = pd.crosstab(combined, labels)
        _stat, p_value, _dof, _expected = chi2_contingency(contingency_table)
        return float(p_value)

    @staticmethod
    def _to_distribution(data, bins=50):
        """Convert raw values to a normalised probability distribution."""
        data = np.asarray(data, dtype=float)
        hist, _ = np.histogram(data, bins=bins, density=False)
        total = hist.sum()
        if total == 0:
            # Uniform fallback when there is no data
            return np.ones(bins) / bins
        return hist / total
