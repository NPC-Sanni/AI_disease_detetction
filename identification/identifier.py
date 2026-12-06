import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import config
from training.train_identification import train_identification_model


class DiseaseIdentifier:
    def __init__(self, model_path: Path = None):
        self.model_path = model_path or config.IDENTIFICATION_MODEL
        self.raw_artifact = self._load_or_train()
        self._unpack_model()

    def _unpack_model(self):
        """Unpacks pipeline and threshold metadata from artifact."""
        if isinstance(self.raw_artifact, dict) and "pipeline" in self.raw_artifact:
            self.pipeline = self.raw_artifact["pipeline"]
            self.model_type = self.raw_artifact.get("model_type", type(self.pipeline.named_steps.get("classifier", self.pipeline)).__name__)
            self.sklearn_version = self.raw_artifact.get("sklearn_version")
            self.optimal_threshold = float(self.raw_artifact.get("optimal_threshold", 0.5))
            self.classes = list(self.raw_artifact.get("classes", ["Dengue", "Typhoid"]))
            self.dengue_index = int(self.raw_artifact.get("dengue_index", self.classes.index("Dengue") if "Dengue" in self.classes else 0))
            self.feature_names = self.raw_artifact.get("features", ["Age", "Gender", "Fever_Duration", "Skin_Manifestation"])
            self.metrics = self.raw_artifact.get("metrics", {})
            self.model_comparison = self.raw_artifact.get("model_comparison", {})
            self.ablations_and_cv = self.raw_artifact.get("ablations_and_cv", {})
        else:
            self.pipeline = self.raw_artifact
            self.model_type = type(self.pipeline).__name__
            self.sklearn_version = None
            self.optimal_threshold = 0.5
            self.classes = list(getattr(self.pipeline, "classes_", ["Dengue", "Typhoid"]))
            self.dengue_index = self.classes.index("Dengue") if "Dengue" in self.classes else 0
            self.feature_names = ["Age", "Gender", "Fever_Duration", "Skin_Manifestation"]
            self.metrics = {}
            self.model_comparison = {}
            self.ablations_and_cv = {}

    def _load_or_train(self):
        candidates = [
            self.model_path,
            config.BASE_DIR / "identification" / "disease_identification_rf.pkl",
            getattr(config, "LEGACY_IDENTIFICATION_MODEL", config.SAVED_MODELS_DIR / "disease_identification_svm.pkl"),
            config.BASE_DIR / "identification" / "disease_identification_svm.pkl",
        ]
        seen = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            if path.exists():
                try:
                    return joblib.load(path)
                except Exception as e:
                    print(f"Notice: Model at {path} cannot be unpickled ({e}).")

        # Train on the fly and persist
        print("Training fresh diagnostic model locally using available datasets...")
        return train_identification_model()

    def _clean_input(
        self,
        age: float,
        gender: str,
        fever_duration: float,
        skin_manifestation,
        platelet_count: float = None,
        wbc_count: float = None
    ) -> pd.DataFrame:
        clean_gender = str(gender).strip().title()
        if clean_gender not in ["Male", "Female"]:
            clean_gender = "Male" if clean_gender.lower().startswith("m") else "Female"

        if isinstance(skin_manifestation, bool):
            clean_skin = 1 if skin_manifestation else 0
        elif isinstance(skin_manifestation, (int, float)):
            clean_skin = 1 if skin_manifestation > 0 else 0
        else:
            clean_skin = 1 if str(skin_manifestation).strip().lower() in ["yes", "y", "true", "1", "rash"] else 0

        data = {
            "Age": [float(age)],
            "Gender": [clean_gender],
            "Fever_Duration": [float(fever_duration)],
            "Skin_Manifestation": [clean_skin]
        }

        # Include optional laboratory markers if expected by pipeline
        if "Platelet_Count" in self.feature_names:
            data["Platelet_Count"] = [float(platelet_count) if platelet_count is not None else np.nan]
        if "WBC" in self.feature_names:
            data["WBC"] = [float(wbc_count) if wbc_count is not None else np.nan]

        return pd.DataFrame(data)

    def predict_patient(
        self,
        age: float,
        gender: str,
        fever_duration: float,
        skin_manifestation,
        platelet_count: float = None,
        wbc_count: float = None
    ) -> dict:
        """
        Predict whether patient symptoms correspond to Dengue or Typhoid with calibrated probabilities.
        """
        input_df = self._clean_input(age, gender, fever_duration, skin_manifestation, platelet_count, wbc_count)

        if hasattr(self.pipeline, "predict_proba"):
            raw_probs = self.pipeline.predict_proba(input_df)[0]
            classes = list(getattr(self.pipeline, "classes_", self.classes))
            class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
            probs = {cls: round(float(raw_probs[idx]), 4) for cls, idx in class_to_idx.items()}

            d_idx = class_to_idx.get("Dengue", self.dengue_index)
            t_idx = class_to_idx.get("Typhoid", 1 - d_idx if len(classes) == 2 else 0)

            dengue_prob = float(raw_probs[d_idx])
            if dengue_prob >= self.optimal_threshold:
                pred_label = classes[d_idx]
            else:
                pred_label = classes[t_idx]
            confidence = probs[pred_label]
        else:
            pred_label = self.pipeline.predict(input_df)[0]
            probs = {"Dengue": 0.5, "Typhoid": 0.5}
            confidence = probs.get(pred_label, 0.5)

        return {
            "predicted_disease": pred_label,
            "confidence": confidence,
            "decision_threshold": round(float(self.optimal_threshold), 4),
            "probabilities": probs,
            "patient_features": {
                "age": float(age),
                "gender": input_df["Gender"].iloc[0],
                "fever_duration_days": float(fever_duration),
                "skin_manifestation": bool(input_df["Skin_Manifestation"].iloc[0]),
                "platelet_count": float(platelet_count) if platelet_count is not None else None,
                "wbc_count": float(wbc_count) if wbc_count is not None else None
            }
        }

    def predict_batch(self, patients_df: pd.DataFrame) -> pd.DataFrame:
        """
        Batch prediction on a DataFrame using the same decision threshold as single inference.
        """
        df = patients_df.copy()
        if hasattr(self.pipeline, "predict_proba"):
            raw_probs = self.pipeline.predict_proba(df)
            classes = list(getattr(self.pipeline, "classes_", self.classes))
            class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
            d_idx = class_to_idx.get("Dengue", self.dengue_index)
            t_idx = class_to_idx.get("Typhoid", 1 - d_idx if len(classes) == 2 else 0)

            dengue_probs = raw_probs[:, d_idx]
            preds = [classes[d_idx] if float(p) >= self.optimal_threshold else classes[t_idx] for p in dengue_probs]
            df["Predicted_Disease"] = preds
            for cls, idx in class_to_idx.items():
                df[f"Prob_{cls}"] = raw_probs[:, idx].round(4)
            df["Confidence"] = [
                round(float(raw_probs[i, class_to_idx[pred]]), 4)
                for i, pred in enumerate(preds)
            ]
            df["Decision_Threshold"] = round(float(self.optimal_threshold), 4)
        else:
            df["Predicted_Disease"] = self.pipeline.predict(df)

        return df
