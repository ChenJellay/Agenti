"""
Agenti — AI-powered ML drift detection and remediation.

Entry point for the monitoring service.

Usage:
    python main.py                      # Run one-shot detection cycle
    python main.py --loop               # Run continuous monitoring loop
    python main.py --demo               # Run stakeholder demo
    streamlit run demo/dashboard.py     # Launch interactive dashboard
"""

import argparse
import asyncio
import logging
import sys

from config import load_config, ensure_directories
from core.drift_detect import DriftDetector
from core.monitoring import DataCollector
from core.orchestrate import DriftManagementOrchestrator

logger = logging.getLogger("agenti")


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def run_demo():
    """Run the stakeholder demo (no LLM needed)."""
    from demo.demo_tests import run_full_demo
    await run_full_demo()


async def run_one_shot(config: dict):
    """Run a single detection cycle with synthetic data for validation."""
    import numpy as np
    import pandas as pd

    logger.info("Running one-shot detection cycle with synthetic data")

    orchestrator = DriftManagementOrchestrator(config)

    # Generate synthetic reference and current data
    rng = np.random.default_rng(42)
    n = 500

    # Use the SAME seed for both so there is no spurious drift
    reference = pd.DataFrame({
        "age": rng.normal(35, 10, n),
        "income": rng.normal(55000, 15000, n),
        "__prediction__": rng.random(n),
    })

    rng2 = np.random.default_rng(43)
    current = pd.DataFrame({
        "age": rng2.normal(35, 10, n),   # Same distribution — no drift
        "income": rng2.normal(55000, 15000, n),
        "__prediction__": rng2.random(n),
    })

    context = {
        "baseline_metrics": {"f1_score": 0.85, "precision": 0.83, "recall": 0.87},
        "model_name": "fraud_detector_v2",
        "deployment_env": "production",
        "auto_remediate": False,
    }

    current_metrics = {"f1_score": 0.84, "precision": 0.82, "recall": 0.86}

    result = await orchestrator.monitor_and_respond(
        reference, current, current_metrics, context
    )

    logger.info("Detection result: drift_detected=%s", result.get("drift_detected"))
    return result


async def run_loop(config: dict):
    """Run continuous monitoring (placeholder — connect to real data source)."""
    interval = config.get("check_interval_seconds", 3600)
    logger.info("Starting continuous monitoring (interval=%ds)", interval)

    while True:
        try:
            result = await run_one_shot(config)
            logger.info("Cycle complete: %s", result.get("drift_detected"))
        except Exception as exc:
            logger.error("Monitoring cycle failed: %s", exc)

        await asyncio.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Agenti drift detection system")
    parser.add_argument("--demo", action="store_true", help="Run stakeholder demo")
    parser.add_argument("--loop", action="store_true", help="Run continuous loop")
    parser.add_argument("--config", type=str, default=None, help="Path to config JSON")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    if args.demo:
        asyncio.run(run_demo())
        return

    config = load_config(args.config)
    ensure_directories(config)

    if args.loop:
        asyncio.run(run_loop(config))
    else:
        result = asyncio.run(run_one_shot(config))
        sys.exit(0 if not result.get("drift_detected") else 1)


if __name__ == "__main__":
    main()
