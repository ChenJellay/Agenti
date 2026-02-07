"""Unit tests for core.monitoring."""

import numpy as np
import pandas as pd
import pytest

from core.monitoring import DataCollector, DataSnapshot, compute_basic_metrics


class TestDataCollector:

    def test_capture_returns_none_before_full(self):
        dc = DataCollector(window_size=3)
        assert dc.capture({"a": 1}, 0.5) is None
        assert dc.capture({"a": 2}, 0.6) is None

    def test_capture_returns_pair_when_full(self):
        dc = DataCollector(window_size=2)
        dc.capture({"a": 1}, 0.5)
        result = dc.capture({"a": 2}, 0.6)
        assert result is not None
        ref_df, cur_df = result
        assert isinstance(ref_df, pd.DataFrame)
        assert len(cur_df) == 2

    def test_window_clears_after_fill(self):
        dc = DataCollector(window_size=2)
        dc.capture({"a": 1}, 0.5)
        dc.capture({"a": 2}, 0.6)
        assert len(dc.current_window) == 0

    def test_fixed_reference(self):
        dc = DataCollector(window_size=2)
        ref = pd.DataFrame({"x": [1, 2, 3]})
        dc.set_reference(ref)
        dc.capture({"x": 10}, 0.9)
        result = dc.capture({"x": 11}, 0.8)
        ref_df, _cur = result
        assert len(ref_df) == 3  # fixed reference


class TestComputeBasicMetrics:

    def test_perfect_predictions(self):
        preds = np.array([0.9, 0.8, 0.1, 0.2])
        labels = np.array([1, 1, 0, 0])
        m = compute_basic_metrics(preds, labels)
        assert m["f1_score"] == 1.0
        assert m["accuracy"] == 1.0

    def test_all_wrong(self):
        preds = np.array([0.9, 0.8, 0.1, 0.2])
        labels = np.array([0, 0, 1, 1])
        m = compute_basic_metrics(preds, labels)
        assert m["accuracy"] == 0.0

    def test_empty_input(self):
        m = compute_basic_metrics(np.array([]), np.array([]))
        assert m["f1_score"] == 0.0
