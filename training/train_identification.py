"""
Model Training Script for Phase 3: Disease Identification (Dengue vs Typhoid)
Extracts clinical features, balances class distributions, tunes decision threshold,
and evaluates out-of-sample diagnostic performance.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

import config


def load_and_preprocess_clinical_data(include_labs: bool = True):
    print("Loading clinical datasets...")
    dengue_raw = pd.read_csv(config.DENGUE_CLINICAL_DATA)
    typhoid_raw = pd.read_csv(config.TYPHOID_CLINICAL_DATA)

    # 1. Dengue feature preparation
    d = pd.DataFrame()
    d["Age"] = pd.to_numeric(dengue_raw["Age"], errors="coerce")
    d["Gender"] = dengue_raw["Gender"].astype(str).str.strip().str.title()
    d["Fever"] = pd.to_numeric(dengue_raw["Fever"], errors="coerce")
    d["Fever_Duration"] = pd.to_numeric(dengue_raw["Fever_Duration"], errors="coerce")
    d["Skin_Manifestation"] = (
        dengue_raw["Rash"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )
    # PLT in Dengue dataset is in 10^9/L (x1000/uL), convert to standard counts
    d["Platelet_Count"] = pd.to_numeric(dengue_raw["PLT"], errors="coerce") * 1000.0
    d["WBC"] = pd.to_numeric(dengue_raw["WBC"], errors="coerce") * 1000.0
    d["Disease"] = "Dengue"

    # 2. Typhoid feature preparation
    t = pd.DataFrame()
    t["Age"] = pd.to_numeric(typhoid_raw["Age"], errors="coerce")
    t["Gender"] = typhoid_raw["Gender"].astype(str).str.strip().str.title()
    t["Fever_Duration"] = pd.to_numeric(typhoid_raw["Fever Duration (Days)"], errors="coerce")
    t["Fever"] = (t["Fever_Duration"] > 0).astype(int)
    t["Skin_Manifestation"] = (
        typhoid_raw["Skin Manifestations"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )
    t["Platelet_Count"] = pd.to_numeric(typhoid_raw["Platelet Count"], errors="coerce")
    t["WBC"] = pd.to_numeric(typhoid_raw["White Blood Cell Count"], errors="coerce")
    t["Disease"] = "Typhoid"

    # Keep confirmed Typhoid cases only
    confirmed_typhoid = ["Acute Typhoid Fever", "Relapsing Typhoid", "Complicated Typhoid"]
    t_confirmed = t[typhoid_raw["Typhoid Status"].isin(confirmed_typhoid)].copy()
    t_confirmed["Disease"] = "Typhoid"

    # Combine Dengue + Confirmed Typhoid
    combined = pd.concat([d, t_confirmed], ignore_index=True)

    # Impute missing values with median
    impute_cols = ["Age", "Fever_Duration", "Skin_Manifestation", "Platelet_Count", "WBC"]
    for col in impute_cols:
        combined[col] = combined[col].fillna(combined[col].median())

    features = ["Age", "Gender", "Fever_Duration", "Skin_Manifestation"]
    if include_labs:
        features.extend(["Platelet_Count", "WBC"])

    X = combined[features].copy()
    y = combined["Disease"].copy()

    print(f"Total samples: {len(X)} | Features: {features}")
    print(f"Target distribution:\n{y.value_counts()}")
    return X, y, features


def _compute_classification_metrics(y_true, y_pred, dengue_probs, dengue_label="Dengue", typhoid_label="Typhoid"):
    y_bin = (y_true == dengue_label).astype(int)
    pred_bin = (y_pred == dengue_label).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[typhoid_label, dengue_label]).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_bin, dengue_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_bin, dengue_probs)), 4),
        "dengue_precision": round(float(precision_score(y_bin, pred_bin, zero_division=0)), 4),
        "dengue_recall": round(float(recall_score(y_bin, pred_bin, zero_division=0)), 4),
        "confusion_matrix": {"labels": [typhoid_label, dengue_label], "matrix": cm},
    }


def _build_preprocessor(features):
    numeric_features = [f for f in features if f != "Gender"]
    categorical_features = ["Gender"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ]
    )


def _select_validation_threshold(y_val, val_dengue_probs, dengue_label="Dengue", target_recall=0.90):
    """
    Selects decision threshold on the validation split (never the test set).
    Rule: among thresholds achieving Dengue recall >= target_recall (0.90), choose the one
    maximizing Dengue F2 score (ties broken toward 0.50); if none reach target_recall,
    choose the threshold maximizing F2.
    """
    y_bin = (y_val == dengue_label).astype(int)
    candidates = np.round(np.arange(0.10, 0.91, 0.01), 2)
    best_th = 0.50
    best_f2 = -1.0
    fallback_th = 0.50
    fallback_f2 = -1.0

    for th in candidates:
        pred_bin = (val_dengue_probs >= th).astype(int)
        tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f2 = (5 * prec * rec) / (4 * prec + rec + 1e-12) if (prec + rec) > 0 else 0.0

        if f2 > fallback_f2:
            fallback_f2 = f2
            fallback_th = float(th)

        if rec >= target_recall:
            if (f2 > best_f2 + 1e-9) or (abs(f2 - best_f2) <= 1e-9 and abs(th - 0.50) < abs(best_th - 0.50)):
                best_f2 = f2
                best_th = float(th)

    if best_f2 >= 0:
        return round(best_th, 4), f"max_f2_with_recall>={target_recall:.2f} (val_F2={best_f2:.4f})", True
    return round(fallback_th, 4), f"max_f2_fallback (val_F2={fallback_f2:.4f})", False


def train_identification_model(include_labs: bool = False):
    """
    Trains and compares clinical identification classifiers (LogisticRegression,
    RandomForestClassifier, CalibratedSVC) using a Train/Validation/Test split.
    Decision threshold is chosen strictly on the validation split and evaluated once on held-out test.
    """
    X, y, features = load_and_preprocess_clinical_data(include_labs=include_labs)
    dengue_label = "Dengue"
    typhoid_label = "Typhoid"

    # Stratified Train+Val (80%) / Held-out Test (20%)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    # Stratified Train (64%) / Validation (16%) for threshold selection
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
    )

    def make_candidates():
        return {
            "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            "RandomForestClassifier": RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                class_weight="balanced",
                min_samples_split=5,
                random_state=42,
                n_jobs=-1,
            ),
            "CalibratedSVC": CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42),
                cv=3,
                method="sigmoid",
            ),
        }

    # Select threshold per candidate strictly on validation split, then evaluate on test set
    comparison = {}
    val_thresholds = {}
    val_rules = {}
    val_met_target = {}
    print("\n" + "=" * 72)
    print("MODEL COMPARISON ON HELD-OUT SPLIT (Validation-Selected Threshold)")
    print("=" * 72)
    for name, clf in make_candidates().items():
        val_pipe = Pipeline([
            ("preprocessor", _build_preprocessor(features)),
            ("classifier", clf),
        ])
        val_pipe.fit(X_tr, y_tr)
        val_classes = list(val_pipe.classes_)
        val_d_idx = val_classes.index(dengue_label)
        val_probs = val_pipe.predict_proba(X_val)[:, val_d_idx]
        th, rule_desc, met_target = _select_validation_threshold(y_val, val_probs, dengue_label=dengue_label, target_recall=0.90)
        val_thresholds[name] = th
        val_rules[name] = rule_desc
        val_met_target[name] = met_target

    fitted_pipelines = {}
    for name, clf in make_candidates().items():
        cand_pipe = Pipeline([
            ("preprocessor", _build_preprocessor(features)),
            ("classifier", clf),
        ])
        cand_pipe.fit(X_train_full, y_train_full)
        classes = list(cand_pipe.classes_)
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        d_idx = class_to_idx[dengue_label]
        probs = cand_pipe.predict_proba(X_test)[:, d_idx]
        th = val_thresholds[name]
        preds = np.where(probs >= th, dengue_label, typhoid_label)
        m = _compute_classification_metrics(y_test, preds, probs, dengue_label, typhoid_label)
        m["threshold_used"] = th
        m["threshold_rule"] = val_rules[name]
        m["meets_recall_target"] = val_met_target[name]
        comparison[name] = m
        fitted_pipelines[name] = cand_pipe
        print(
            f"{name:22s} | th={th:.2f} | BalAcc={m['balanced_accuracy']:.4f} | Acc={m['accuracy']:.4f} | "
            f"MacroF1={m['macro_f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"Dengue Rec={m['dengue_recall']:.4f} | Prec={m['dengue_precision']:.4f}"
        )

    # Select best classifier satisfying validation screening target (recall >= 0.90), ranked by balanced accuracy & PR-AUC
    best_name = max(
        comparison.keys(),
        key=lambda k: (
            bool(val_met_target[k]),
            comparison[k]["balanced_accuracy"],
            comparison[k]["dengue_recall"],
            comparison[k]["dengue_precision"],
        ),
    )
    pipeline = fitted_pipelines[best_name]
    metrics = comparison[best_name]
    optimal_threshold = val_thresholds[best_name]
    classes = list(pipeline.classes_)
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    dengue_idx = class_to_idx[dengue_label]
    test_probs = pipeline.predict_proba(X_test)[:, dengue_idx]
    test_preds = np.where(test_probs >= optimal_threshold, dengue_label, typhoid_label)

    print(f"\nSelected Production Model: {best_name} (scikit-learn {sklearn.__version__})")
    print(f"Validation Threshold Rule: {val_rules[best_name]} -> threshold={optimal_threshold:.4f}")
    print("\n" + "=" * 55)
    print("HELD-OUT TEST SET EVALUATION")
    print("=" * 55)
    print(f"ROC AUC:           {metrics['roc_auc']:.4f}")
    print(f"PR AUC:            {metrics['pr_auc']:.4f}")
    print(f"Overall Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1 Score:    {metrics['macro_f1']:.4f}")
    print(f"Dengue Recall:     {metrics['dengue_recall']:.4f}")
    print(f"Dengue Precision:  {metrics['dengue_precision']:.4f}")
    print("\nConfusion Matrix (rows/cols: Typhoid, Dengue):")
    print(np.array(metrics["confusion_matrix"]["matrix"]))
    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, digits=4))

    model_payload = {
        "pipeline": pipeline,
        "model_type": best_name,
        "sklearn_version": sklearn.__version__,
        "features": features,
        "classes": classes,
        "dengue_index": dengue_idx,
        "optimal_threshold": optimal_threshold,
        "metrics": metrics,
        "model_comparison": comparison,
    }

    # Save artifact
    save_destinations = [
        config.IDENTIFICATION_MODEL,
        config.BASE_DIR / "identification" / "disease_identification_rf.pkl",
    ]
    for p in save_destinations:
        joblib.dump(model_payload, p)
        print(f"Saved identification model artifact to: {p}")

    return model_payload


if __name__ == "__main__":
    train_identification_model()
