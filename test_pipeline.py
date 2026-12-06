from pipeline import InfectiousDiseaseSystem


def run_checks():
    s = InfectiousDiseaseSystem()
    expected_threshold = round(float(s.identifier.optimal_threshold), 4)

    tests = [
        (28, "Male",   4,  True,  "Dengue",  "4-day fever with rash"),
        (45, "Female", 14, False, "Typhoid", "14-day fever no rash"),
        (19, "Male",   3,  True,  "Dengue",  "3-day fever with rash"),
        (55, "Female", 16, False, "Typhoid", "16-day fever no rash"),
        (60, "Female", 10, False, None,      "10-day fever no rash (borderline threshold check)"),
    ]

    for age, gender, dur, rash, expected_disease, desc in tests:
        res = s.screen_patient(age, gender, dur, rash)
        diag = res["clinical_diagnosis"]
        probs = diag["probabilities"]
        pred = diag["predicted_disease"]

        threshold_expected = "Dengue" if probs["Dengue"] >= expected_threshold else "Typhoid"
        assert pred == threshold_expected, (
            f"{desc}: threshold rule mismatch (Dengue={probs['Dengue']}, th={expected_threshold}, pred={pred})"
        )
        if expected_disease is not None:
            assert pred == expected_disease, f"{desc}: expected {expected_disease}, got {pred} (probs={probs})"
        assert set(probs.keys()) == {"Dengue", "Typhoid"}, f"Unexpected probability keys: {probs}"
        assert abs(sum(probs.values()) - 1.0) < 1e-3, f"Probabilities do not sum to 1: {probs}"
        assert abs(diag["confidence"] - probs[pred]) < 1e-6, (
            f"Confidence {diag['confidence']} does not match predicted class probability {probs[pred]}"
        )
        assert abs(diag["decision_threshold"] - expected_threshold) < 1e-6, (
            f"Threshold mismatch: {diag['decision_threshold']} != {expected_threshold}"
        )
        print(f"PASS: {desc} -> {pred} (conf={diag['confidence']*100:.1f}%, P(D)={probs['Dengue']*100:.1f}%, th={diag['decision_threshold']})")


if __name__ == "__main__":
    run_checks()
