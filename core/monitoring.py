"""
Data collection and snapshot management for drift monitoring.

DataCollector captures prediction events into windows and signals
when enough data has accumulated to run a drift check.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("agenti.monitoring")


@dataclass
class DataSnapshot:
    """A single prediction event captured at a point in time."""

    timestamp: datetime
    features: dict            # feature_name -> value
    prediction: float         # model output
    label: Optional[float] = None   # ground truth (may arrive later)
    metadata: dict = field(default_factory=dict)


class DataCollector:
    """
    Accumulates prediction events into sliding windows.

    - reference_window: stable baseline data (large, rolling)
    - current_window:   recent data checked against reference (small, flushed)

    When current_window fills, the collector returns both windows
    so a drift check can run.
    """

    def __init__(self, window_size: int = 1000, reference_size: int = 10000):
        self.window_size = window_size
        self.reference_size = reference_size

        self.current_window: List[DataSnapshot] = []
        self.reference_buffer: deque = deque(maxlen=reference_size)

        # Optional: a fixed reference set for the baseline
        self._fixed_reference: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reference(self, reference_df: pd.DataFrame):
        """
        Pin a fixed reference dataset (e.g. training-time distribution).
        When set, this is used instead of the rolling reference buffer.
        """
        self._fixed_reference = reference_df.copy()
        logger.info(
            "Fixed reference set with %d rows, %d columns",
            len(reference_df), len(reference_df.columns),
        )

    def capture(self, features: dict, prediction, label=None, metadata=None):
        """
        Record a single prediction event.

        Returns:
            (reference_df, current_df) when current window is full, else None.
        """
        snapshot = DataSnapshot(
            timestamp=datetime.now(),
            features=features,
            prediction=float(prediction),
            label=label,
            metadata=metadata or {},
        )

        self.current_window.append(snapshot)
        self.reference_buffer.append(snapshot)

        if len(self.current_window) >= self.window_size:
            result = self._build_window_pair()
            self.current_window = []
            return result

        return None

    def get_current_metrics(self):
        """
        Compute basic performance metrics from current window labels.

        Returns dict of metric_name -> value, or empty dict if no labels.
        """
        labelled = [s for s in self.current_window if s.label is not None]
        if not labelled:
            return {}

        preds = np.array([s.prediction for s in labelled])
        labels = np.array([s.label for s in labelled])
        return compute_basic_metrics(preds, labels)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_window_pair(self):
        """Build reference and current DataFrames from snapshot buffers."""
        current_df = self._snapshots_to_df(self.current_window)

        if self._fixed_reference is not None:
            reference_df = self._fixed_reference
        else:
            ref_snapshots = list(self.reference_buffer)
            if len(ref_snapshots) <= len(self.current_window):
                logger.warning(
                    "Reference buffer (%d) is not larger than current window (%d)",
                    len(ref_snapshots), len(self.current_window),
                )
            reference_df = self._snapshots_to_df(ref_snapshots)

        return reference_df, current_df

    @staticmethod
    def _snapshots_to_df(snapshots: List[DataSnapshot]) -> pd.DataFrame:
        """Convert list of snapshots to a DataFrame with features + predictions."""
        rows = []
        for s in snapshots:
            row = dict(s.features)
            row["__prediction__"] = s.prediction
            if s.label is not None:
                row["__label__"] = s.label
            rows.append(row)
        return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Standalone utility
# ------------------------------------------------------------------

def compute_basic_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute simple classification metrics without sklearn.

    Assumes binary classification with 0.5 threshold for predictions.
    """
    pred_classes = (predictions >= 0.5).astype(int)
    label_classes = labels.astype(int)

    tp = int(((pred_classes == 1) & (label_classes == 1)).sum())
    fp = int(((pred_classes == 1) & (label_classes == 0)).sum())
    fn = int(((pred_classes == 0) & (label_classes == 1)).sum())
    tn = int(((pred_classes == 0) & (label_classes == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0

    return {
        "f1_score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
    }
