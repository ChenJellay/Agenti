"""Unit tests for testing.canary."""

import asyncio

import pytest

from testing.canary import CanaryDriftSystem, TrafficGroup


class TestTrafficGroup:

    def test_process_default(self):
        tg = TrafficGroup("control")
        result = asyncio.run(tg.process({"user_id": "u1"}))
        assert result["model"] == "control"
        assert len(tg.requests) == 1

    def test_custom_predict_fn(self):
        def fn(req):
            return {"score": 0.99}
        tg = TrafficGroup("test", predict_fn=fn)
        result = asyncio.run(tg.process({}))
        assert result["score"] == 0.99

    def test_record_and_get_metrics(self):
        tg = TrafficGroup("test")
        tg.record_metric("acc", 0.8)
        tg.record_metric("acc", 0.9)
        metrics = asyncio.run(tg.get_metrics())
        assert abs(metrics["acc"] - 0.85) < 1e-6


class TestCanaryDriftSystem:

    def test_consistent_routing(self):
        cs = CanaryDriftSystem(canary_percentage=50)
        r1 = cs._assign_to_canary("user_42")
        r2 = cs._assign_to_canary("user_42")
        assert r1 == r2

    def test_routing_splits_traffic(self):
        cs = CanaryDriftSystem(canary_percentage=50)
        async def route_all():
            for i in range(100):
                await cs.route_traffic({"user_id": f"user_{i}"})
        asyncio.run(route_all())
        ctrl = len(cs.control_group.requests)
        treat = len(cs.treatment_group.requests)
        assert ctrl > 20
        assert treat > 20
        assert ctrl + treat == 100

    def test_measure_experiment(self):
        cs = CanaryDriftSystem()
        for i in range(10):
            cs.control_group.record_metric("f1", 0.8)
            cs.treatment_group.record_metric("f1", 0.85)
        result = asyncio.run(cs.measure_experiment())
        assert result["lift"]["f1"] > 0
        assert "f1" in result["statistical_significance"]
