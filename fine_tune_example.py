"""
Example fine-tuning data format for the drift analysis LLM.

This shows how historical drift reports + expert responses can be
structured as training examples for fine-tuning Claude (or any LLM)
to improve domain-specific drift analysis.
"""

import json

training_examples = [
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "# Drift Detection Report\n"
                    "Drifted features: ['age', 'income']\n"
                    "Age: KS p-value = 0.001\n"
                    "Income: KS p-value = 0.003\n"
                    "Performance: F1 dropped from 0.85 to 0.72\n"
                    "Context: E-commerce fraud detection model"
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "root_cause": (
                        "Population shift — younger demographic with "
                        "different spending patterns entering customer base"
                    ),
                    "drift_classification": {
                        "type": "covariate_shift",
                        "subtype": "population_demographics",
                    },
                    "severity": "high",
                    "business_impact": (
                        "13% drop in F1 score means 13% more fraud passing "
                        "through, estimated $500K/month"
                    ),
                    "recommended_actions": [
                        {
                            "type": "retrain_model",
                            "priority": 1,
                            "confidence": 0.95,
                            "config": {
                                "lookback_days": 60,
                                "sample_reweighting": True,
                                "include_age_interactions": True,
                            },
                        },
                        {
                            "type": "feature_engineering",
                            "priority": 2,
                            "confidence": 0.80,
                            "details": "Add age-income interaction features",
                        },
                    ],
                    "monitoring_recommendations": (
                        "Monitor age/income distributions weekly"
                    ),
                }),
            },
        ]
    }
]

if __name__ == "__main__":
    print(json.dumps(training_examples, indent=2))
