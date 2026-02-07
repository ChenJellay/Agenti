"""
Canary deployment system for drift remediation.

Routes a configurable percentage of traffic to a treatment group
(drift-managed model) while the rest goes to a control group
(standard model). Measures lift and statistical significance.
"""

import hashlib
import logging
from collections import defaultdict
from typing import Callable, Dict, List, Optional

from scipy.stats import ttest_ind

logger = logging.getLogger("agenti.canary")


# ======================================================================
# Traffic groups
# ======================================================================

class TrafficGroup:
    """
    Base class for control / treatment traffic groups.

    In production, subclass and override `process()` to call your
    actual model serving endpoint.  The default implementation
    records requests and returns a placeholder prediction.
    """

    def __init__(self, name: str, predict_fn: Optional[Callable] = None):
        self.name = name
        self.predict_fn = predict_fn
        self.requests: List[Dict] = []
        self.metric_samples: Dict[str, List[float]] = defaultdict(list)

    async def process(self, request: Dict) -> Dict:
        """Process a single request and return a prediction dict."""
        self.requests.append(request)

        if self.predict_fn is not None:
            return self.predict_fn(request)

        # Default stub — returns a placeholder
        return {"prediction": 0.5, "model": self.name}

    def record_metric(self, metric_name: str, value: float):
        """Record an observed metric value (for later statistical tests)."""
        self.metric_samples[metric_name].append(value)

    async def get_metrics(self) -> Dict[str, float]:
        """Return mean of each recorded metric."""
        return {
            name: sum(vals) / len(vals) if vals else 0.0
            for name, vals in self.metric_samples.items()
        }

    def get_metric_samples(self, metric_name: str) -> List[float]:
        return self.metric_samples.get(metric_name, [])

    def reset(self):
        self.requests.clear()
        self.metric_samples.clear()


# Convenience aliases
ControlGroup = TrafficGroup
TreatmentGroup = TrafficGroup


# ======================================================================
# CanaryDriftSystem
# ======================================================================

class CanaryDriftSystem:
    """
    A/B-style canary that sends a small percentage of traffic to
    the drift-remediated model and compares against the control.
    """

    def __init__(self, canary_percentage: int = 5,
                 control_predict_fn: Optional[Callable] = None,
                 treatment_predict_fn: Optional[Callable] = None):
        self.canary_percentage = canary_percentage
        self.control_group = ControlGroup("control", predict_fn=control_predict_fn)
        self.treatment_group = TreatmentGroup("treatment", predict_fn=treatment_predict_fn)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    async def route_traffic(self, request: Dict) -> Dict:
        """Route request to control or treatment based on consistent hashing."""
        user_id = request.get("user_id", "")
        if self._assign_to_canary(user_id):
            return await self.treatment_group.process(request)
        else:
            return await self.control_group.process(request)

    def _assign_to_canary(self, user_id) -> bool:
        """Deterministic assignment via hash so the same user always
        goes to the same group."""
        raw = str(user_id).encode("utf-8")
        hash_int = int(hashlib.sha256(raw).hexdigest(), 16)
        return (hash_int % 100) < self.canary_percentage

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    async def measure_experiment(self) -> Dict:
        """
        Compare canary vs control metrics.

        Returns:
            dict with canary_performance, control_performance,
            lift (relative), and statistical_significance (p-values).
        """
        canary_metrics = await self.treatment_group.get_metrics()
        control_metrics = await self.control_group.get_metrics()

        comparison: Dict = {
            "canary_performance": canary_metrics,
            "control_performance": control_metrics,
            "lift": {},
            "statistical_significance": {},
        }

        for metric in canary_metrics:
            ctrl_val = control_metrics.get(metric, 0)
            canary_val = canary_metrics[metric]

            if ctrl_val != 0:
                comparison["lift"][metric] = (canary_val - ctrl_val) / abs(ctrl_val)
            else:
                comparison["lift"][metric] = 0.0

            # Statistical significance
            treat_samples = self.treatment_group.get_metric_samples(metric)
            ctrl_samples = self.control_group.get_metric_samples(metric)

            if len(treat_samples) >= 2 and len(ctrl_samples) >= 2:
                _stat, p_value = ttest_ind(treat_samples, ctrl_samples)
                comparison["statistical_significance"][metric] = float(p_value)
            else:
                comparison["statistical_significance"][metric] = 1.0  # not enough data

        return comparison
