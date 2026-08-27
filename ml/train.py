"""Train and evaluate the KisanGuard irrigation Random Forest models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "kisanguard_irrigation_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "irrigation_model.pkl"
METADATA_PATH = MODELS_DIR / "irrigation_model_metadata.json"

FEATURE_NAMES = [
    "air_temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "soil_temperature_c",
]
TARGET_NAME = "irrigation_required"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def validate_dataset(df: pd.DataFrame) -> None:
    """Reject schema, value, and target problems before any split or fitting."""
    expected_columns = FEATURE_NAMES + [TARGET_NAME]
    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Dataset columns must be exactly {expected_columns}; found {list(df.columns)}"
        )
    if df.empty:
        raise ValueError("Dataset must contain at least one row.")
    if df.isna().any().any():
        raise ValueError(f"Dataset contains missing values: {df.isna().sum().to_dict()}")
    if not np.isfinite(df[FEATURE_NAMES].to_numpy(dtype=float)).all():
        raise ValueError("Feature values must all be finite numbers.")
    if df[TARGET_NAME].dtype.kind not in "iu":
        raise ValueError("Target must be an integer column containing only 0 and 1.")
    target_values = set(df[TARGET_NAME].unique().tolist())
    if not target_values.issubset({0, 1}) or len(target_values) < 2:
        raise ValueError("Target must contain both classes 0 and 1, and no other values.")
    if df.duplicated().any():
        raise ValueError(f"Dataset contains {int(df.duplicated().sum())} duplicate rows.")


def load_dataset() -> pd.DataFrame:
    """Load and validate the unchanged source CSV."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    validate_dataset(df)
    return df


def metric_scores(y_true: pd.Series, y_pred: np.ndarray, y_probability: np.ndarray) -> dict[str, float]:
    """Calculate the requested binary-classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
    }


def cross_validate_model(model: RandomForestClassifier, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Any]:
    """Run stratified five-fold CV using training data only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    means = {metric: float(np.mean(scores[f"test_{metric}"])) for metric in scoring}
    standard_deviations = {metric: float(np.std(scores[f"test_{metric}"])) for metric in scoring}
    return {"mean": means, "std": standard_deviations}


def select_model(cv_results: dict[str, dict[str, Any]]) -> str:
    """Prioritize class-1 F1, then balanced accuracy, then PR-AUC."""
    return max(
        cv_results,
        key=lambda name: (
            cv_results[name]["mean"]["f1"],
            cv_results[name]["mean"]["balanced_accuracy"],
            cv_results[name]["mean"]["pr_auc"],
        ),
    )


def evaluate_on_test(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate once on the untouched test set."""
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]
    scores = metric_scores(y_test, y_pred, y_probability)
    return {
        **scores,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["No Irrigation", "Irrigation Required"],
            output_dict=True,
            zero_division=0,
        ),
    }


def main() -> None:
    print("=" * 72)
    print("KISANGUARD IRRIGATION RANDOM FOREST TRAINING")
    print("=" * 72)
    print(f"Dataset: {DATA_PATH}")

    df = load_dataset()
    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Validated rows: {len(df)}")
    print(f"Features: {FEATURE_NAMES}")
    print(f"Class distribution: 0={int((y == 0).sum())}, 1={int((y == 1).sum())}")
    print(f"Split: train={len(X_train)}, untouched test={len(X_test)}")

    model_configs = {
        "baseline": {"n_estimators": 300, "random_state": RANDOM_STATE, "class_weight": None, "n_jobs": -1},
        "primary": {"n_estimators": 300, "random_state": RANDOM_STATE, "class_weight": "balanced", "n_jobs": -1},
    }
    cv_results: dict[str, dict[str, Any]] = {}
    print("\n5-fold Stratified CV on training data:")
    for name, params in model_configs.items():
        model = RandomForestClassifier(**params)
        result = cross_validate_model(model, X_train, y_train)
        cv_results[name] = result
        mean = result["mean"]
        print(
            f"  {name:8s} | accuracy={mean['accuracy']:.4f} "
            f"balanced_accuracy={mean['balanced_accuracy']:.4f} "
            f"precision={mean['precision']:.4f} recall={mean['recall']:.4f} "
            f"f1={mean['f1']:.4f} roc_auc={mean['roc_auc']:.4f} pr_auc={mean['pr_auc']:.4f}"
        )

    selected_name = select_model(cv_results)
    selected_params = model_configs[selected_name]
    selected_model = RandomForestClassifier(**selected_params)
    selected_model.fit(X_train, y_train)
    test_metrics = evaluate_on_test(selected_model, X_test, y_test)

    dataset_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    metadata = {
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "random_state": RANDOM_STATE,
        "model_type": "RandomForestClassifier",
        "selected_model": selected_name,
        "selected_hyperparameters": selected_params,
        "test_size": TEST_SIZE,
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "scoring": ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"],
            "results": cv_results,
        },
        "final_test_metrics": test_metrics,
        "dataset_row_count": int(len(df)),
        "dataset_sha256": dataset_hash,
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSelected model: {selected_name}")
    print("Selection priority: class-1 F1, balanced accuracy, PR-AUC")
    print("\nUntouched test-set evaluation:")
    for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        print(f"  {metric:18s}: {test_metrics[metric]:.4f}")
    print("  confusion_matrix:")
    print(np.array(test_metrics["confusion_matrix"]))
    print("\nclassification_report:")
    print(pd.DataFrame(test_metrics["classification_report"]).T.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
