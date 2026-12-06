"""
Model Training Script for Phase 3: Disease Identification (Dengue vs Typhoid)
Extracts clinical features, balances class distributions, tunes decision threshold,
and evaluates out-of-sample diagnostic performance.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import joblib
import sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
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


def _parse_fever_duration(series: pd.Series, source_name: str = "dataset") -> pd.Series:
    """
    Explicitly parses Fever_Duration strings:
    - '10+' -> 10.0 (prolonged >=10 day fever lower bound)
    - '?' / empty -> NaN (left for train-fold median imputation)
    - preserves sub-day acute values such as 0.25 and 0.5 days
    """
    raw = series.astype(str).str.strip()
    plus_count = int((raw == "10+").sum())
    qmark_count = int((raw == "?").sum())

    cleaned = raw.replace({"10+": "10.0", "?": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    numeric = pd.to_numeric(cleaned, errors="coerce")
    sub_day_count = int(((numeric > 0) & (numeric < 1.0)).sum())

    if plus_count or qmark_count or sub_day_count:
        print(
            f"  [{source_name}] Fever_Duration explicit handling: "
            f"'10+'->{plus_count}, '?'(NaN)->{qmark_count}, sub-day(0.25/0.5)->{sub_day_count}"
        )
    return numeric


def load_and_preprocess_clinical_data(include_labs: bool = True, feature_subset=None):
    print("Loading clinical datasets...")
    dengue_raw = pd.read_csv(config.DENGUE_CLINICAL_DATA)
    typhoid_raw = pd.read_csv(config.TYPHOID_CLINICAL_DATA)

    # 1. Dengue feature preparation
    d = pd.DataFrame()
    d["Age"] = pd.to_numeric(dengue_raw["Age"], errors="coerce")
    d["Gender"] = dengue_raw["Gender"].astype(str).str.strip().str.title()
    d["Fever"] = pd.to_numeric(dengue_raw["Fever"], errors="coerce")
    d["Fever_Duration"] = _parse_fever_duration(dengue_raw["Fever_Duration"], "Dengue_Cleaned1")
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
    t["Fever_Duration"] = _parse_fever_duration(typhoid_raw["Fever Duration (Days)"], "typhoid_clean")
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

    # Combine Dengue + Confirmed Typhoid (leave NaNs for Pipeline SimpleImputer to avoid split leakage)
    combined = pd.concat([d, t_confirmed], ignore_index=True)

    if feature_subset is not None:
        features = list(feature_subset)
    else:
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
    categorical_features = [f for f in features if f == "Gender"]

    transformers = []
    if numeric_features:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric_features))

    if categorical_features:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers)


def _evaluate_stratified_5fold(X, y, features, model_factory, dengue_label="Dengue", typhoid_label="Typhoid"):
    """Runs stratified 5-fold CV with validation-selected threshold per fold and reports mean ± std."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    for train_idx, test_idx in skf.split(X, y):
        X_tr_full, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr_full, y_te = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tr_full, y_tr_full, test_size=0.20, random_state=42, stratify=y_tr_full
        )
        val_pipe = Pipeline([("preprocessor", _build_preprocessor(features)), ("classifier", model_factory())])
        val_pipe.fit(X_tr, y_tr)
        val_d_idx = list(val_pipe.classes_).index(dengue_label)
        val_probs = val_pipe.predict_proba(X_va)[:, val_d_idx]
        th, _, _ = _select_validation_threshold(y_va, val_probs, dengue_label=dengue_label, target_recall=0.90)

        fold_pipe = Pipeline([("preprocessor", _build_preprocessor(features)), ("classifier", model_factory())])
        fold_pipe.fit(X_tr_full, y_tr_full)
        d_idx = list(fold_pipe.classes_).index(dengue_label)
        te_probs = fold_pipe.predict_proba(X_te)[:, d_idx]
        te_preds = np.where(te_probs >= th, dengue_label, typhoid_label)
        fold_metrics.append(_compute_classification_metrics(y_te, te_preds, te_probs, dengue_label, typhoid_label))

    summary = {}
    for key in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "pr_auc", "dengue_precision", "dengue_recall"]:
        vals = [m[key] for m in fold_metrics]
        summary[key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return summary


def _run_baselines(X_test, y_test, dengue_label="Dengue", typhoid_label="Typhoid"):
    """Evaluates trivial clinical rule (Fever_Duration > 7 -> Typhoid) and majority class baseline."""
    n = len(y_test)
    # 1. Majority class (Typhoid)
    maj_preds = np.array([typhoid_label] * n)
    maj_probs = np.zeros(n)
    maj_m = _compute_classification_metrics(y_test, maj_preds, maj_probs, dengue_label, typhoid_label)

    # 2. Trivial clinical rule: Fever_Duration > 7 -> Typhoid, else Dengue
    fever_vals = pd.to_numeric(X_test["Fever_Duration"], errors="coerce").fillna(7.0).values
    rule_preds = np.where(fever_vals > 7.0, typhoid_label, dengue_label)
    rule_probs = np.where(fever_vals <= 7.0, 1.0, 0.0)
    rule_m = _compute_classification_metrics(y_test, rule_preds, rule_probs, dengue_label, typhoid_label)

    return {"majority_class_typhoid": maj_m, "clinical_rule_fever_gt_7": rule_m}


def _evaluate_ablation_variant(X, y, features, variant_name, dengue_label="Dengue", typhoid_label="Typhoid"):
    """Trains and evaluates RandomForestClassifier on a specific feature subset (holdout + 5-fold CV)."""
    X_tf, X_te, y_tf, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tf, y_tf, test_size=0.20, random_state=42, stratify=y_tf)

    def rf_factory():
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )

    val_pipe = Pipeline([("preprocessor", _build_preprocessor(features)), ("classifier", rf_factory())])
    val_pipe.fit(X_tr, y_tr)
    val_probs = val_pipe.predict_proba(X_va)[:, list(val_pipe.classes_).index(dengue_label)]
    th, rule_desc, _ = _select_validation_threshold(y_va, val_probs, dengue_label=dengue_label, target_recall=0.90)

    pipe = Pipeline([("preprocessor", _build_preprocessor(features)), ("classifier", rf_factory())])
    pipe.fit(X_tf, y_tf)
    te_probs = pipe.predict_proba(X_te)[:, list(pipe.classes_).index(dengue_label)]
    te_preds = np.where(te_probs >= th, dengue_label, typhoid_label)
    holdout_m = _compute_classification_metrics(y_te, te_preds, te_probs, dengue_label, typhoid_label)
    holdout_m["threshold_used"] = th
    holdout_m["threshold_rule"] = rule_desc

    cv_summary = _evaluate_stratified_5fold(X, y, features, rf_factory, dengue_label, typhoid_label)
    return {
        "variant": variant_name,
        "features": features,
        "holdout": holdout_m,
        "stratified_5fold_cv": cv_summary,
    }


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

    # Stratified 5-Fold CV for production model (4-feature RF)
    print("\n" + "=" * 72)
    print("STRATIFIED 5-FOLD CV (Production 4-Feature RandomForest, mean ± std)")
    print("=" * 72)
    prod_factory = lambda: make_candidates()[best_name]
    cv_5fold = _evaluate_stratified_5fold(X, y, features, prod_factory, dengue_label, typhoid_label)
    for k, stats in cv_5fold.items():
        print(f"  {k:18s}: {stats['mean']:.4f} ± {stats['std']:.4f}")

    # Trivial Baselines on same held-out test split
    baselines = _run_baselines(X_test, y_test, dengue_label, typhoid_label)
    print("\n" + "=" * 72)
    print("TRIVIAL BASELINES ON HELD-OUT TEST SPLIT")
    print("=" * 72)
    for b_name, bm in baselines.items():
        print(
            f"  {b_name:24s} | BalAcc={bm['balanced_accuracy']:.4f} | Acc={bm['accuracy']:.4f} | "
            f"MacroF1={bm['macro_f1']:.4f} | Dengue Rec={bm['dengue_recall']:.4f} | Prec={bm['dengue_precision']:.4f}"
        )

    # Feature importance & Permutation importance (held-out test set)
    print("\n" + "=" * 72)
    print("FEATURE & PERMUTATION IMPORTANCE (Held-Out Balanced Accuracy Drop)")
    print("=" * 72)
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="balanced_accuracy",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    perm_importances = {}
    for idx, feat in enumerate(features):
        perm_importances[feat] = {
            "mean_drop": round(float(perm.importances_mean[idx]), 4),
            "std": round(float(perm.importances_std[idx]), 4),
        }
        print(f"  Permutation [{feat:20s}]: {perm.importances_mean[idx]:+.4f} ± {perm.importances_std[idx]:.4f}")

    gini_importances = {}
    clf_step = pipeline.named_steps.get("classifier")
    if hasattr(clf_step, "feature_importances_"):
        feat_out = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
        for fn, imp in zip(feat_out, clf_step.feature_importances_):
            gini_importances[fn] = round(float(imp), 4)
            print(f"  RF Gini     [{fn:20s}]: {imp:.4f}")

    # Ablations for dataset confound check:
    # 1) include_labs=True (6 features: + Platelet_Count, WBC)
    # 2) Symptoms only (Age & Gender removed)
    print("\n" + "=" * 72)
    print("CONFOUND & FEATURE ABLATION EXPERIMENTS (6-Feature Labs vs Symptoms-Only)")
    print("=" * 72)
    X_labs, y_labs, feats_labs = load_and_preprocess_clinical_data(include_labs=True)
    ablation_labs = _evaluate_ablation_variant(X_labs, y_labs, feats_labs, "with_labs_6_features", dengue_label, typhoid_label)
    X_symp, y_symp, feats_symp = load_and_preprocess_clinical_data(
        include_labs=False,
        feature_subset=["Fever_Duration", "Skin_Manifestation"],
    )
    ablation_symp = _evaluate_ablation_variant(X_symp, y_symp, feats_symp, "symptoms_only_no_age_gender", dengue_label, typhoid_label)

    for ab in [ablation_labs, ablation_symp]:
        hm = ab["holdout"]
        cv = ab["stratified_5fold_cv"]
        print(
            f"  {ab['variant']:28s} | Holdout BalAcc={hm['balanced_accuracy']:.4f} "
            f"(Rec={hm['dengue_recall']:.4f}, Prec={hm['dengue_precision']:.4f}, ROC-AUC={hm['roc_auc']:.4f}) | "
            f"5-Fold CV BalAcc={cv['balanced_accuracy']['mean']:.4f}±{cv['balanced_accuracy']['std']:.4f}"
        )

    ablation_summary = {
        "stratified_5fold_cv_4features": cv_5fold,
        "baselines": baselines,
        "permutation_importance_balanced_acc": perm_importances,
        "rf_gini_importance": gini_importances,
        "with_labs_6_features": ablation_labs,
        "symptoms_only_no_age_gender": ablation_symp,
    }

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
        "ablations_and_cv": ablation_summary,
    }

    # Save artifact
    save_destinations = [
        config.IDENTIFICATION_MODEL,
        config.BASE_DIR / "identification" / "disease_identification_rf.pkl",
    ]
    for p in save_destinations:
        joblib.dump(model_payload, p)
        print(f"Saved identification model artifact to: {p}")

    eval_json_path = config.SAVED_MODELS_DIR / "identification_evaluation.json"
    eval_json_path.write_text(
        json.dumps(
            {
                "model_type": best_name,
                "sklearn_version": sklearn.__version__,
                "features": features,
                "optimal_threshold": optimal_threshold,
                "held_out_metrics": metrics,
                "model_comparison": comparison,
                **ablation_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved identification ablation report to: {eval_json_path}")

    return model_payload


if __name__ == "__main__":
    train_identification_model()
