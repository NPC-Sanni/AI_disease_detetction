import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from identification.identifier import DiseaseIdentifier


def test_identifier_label_confidence_consistency():
    identifier = DiseaseIdentifier()
    cases = [
        (28, "Male", 4, True),
        (45, "Female", 14, False),
        (19, "Male", 3, True),
        (60, "Female", 10, False),
        (35, "Male", 2, False),
    ]
    for age, gender, fever_days, rash in cases:
        res = identifier.predict_patient(age, gender, fever_days, rash)
        pred = res["predicted_disease"]
        probs = res["probabilities"]
        assert pred in {"Dengue", "Typhoid"}
        assert set(probs.keys()) == {"Dengue", "Typhoid"}
        assert abs(sum(probs.values()) - 1.0) < 1e-3
        assert abs(res["confidence"] - probs[pred]) < 1e-6
        assert abs(res["decision_threshold"] - round(identifier.optimal_threshold, 4)) < 1e-6


def test_threshold_monotonicity():
    identifier = DiseaseIdentifier()
    original_th = identifier.optimal_threshold
    sample_df = pd.DataFrame([
        {"Age": 25, "Gender": "Male", "Fever_Duration": 4, "Skin_Manifestation": 1},
        {"Age": 32, "Gender": "Female", "Fever_Duration": 7, "Skin_Manifestation": 0},
        {"Age": 60, "Gender": "Female", "Fever_Duration": 10, "Skin_Manifestation": 0},
        {"Age": 45, "Gender": "Female", "Fever_Duration": 14, "Skin_Manifestation": 0},
    ])
    try:
        dengue_counts = []
        for th in [0.10, 0.34, 0.50, 0.80, 0.95]:
            identifier.optimal_threshold = th
            out = identifier.predict_batch(sample_df)
            dengue_counts.append(int((out["Predicted_Disease"] == "Dengue").sum()))
            # Batch confidence must always equal the predicted class probability
            for _, row in out.iterrows():
                expected_conf = row[f"Prob_{row['Predicted_Disease']}"]
                assert abs(row["Confidence"] - expected_conf) < 1e-6
        # Raising Dengue threshold must monotonically non-increase Dengue predictions
        assert all(dengue_counts[i] >= dengue_counts[i + 1] for i in range(len(dengue_counts) - 1)), (
            f"Non-monotonic Dengue counts across increasing thresholds: {dengue_counts}"
        )
    finally:
        identifier.optimal_threshold = original_th
