"""
train.py
────────
Trains two classifiers to predict brain fatigue level from eye-tracking features:
  1. Random Forest  — handles non-linearity, gives feature importances
  2. Support Vector Machine (RBF kernel) — strong baseline for tabular biometric data

Evaluation:
  • Stratified 5-fold cross-validation
  • Held-out test set (20%)
  • Classification report + confusion matrix
  • Feature importance plot (saved to assets/)

Models saved to models/ as .pkl files for the Streamlit dashboard.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import joblib, json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from features import load_and_prepare, get_feature_descriptions, ALL_FEATURES

MODEL_DIR = Path(__file__).parent.parent / "models"
ASSETS_DIR = Path(__file__).parent.parent / "assets"
LABEL_NAMES = ["Low", "Moderate", "High"]


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def train_svm(X_train, y_train) -> SVC:
    svm = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    svm.fit(X_train, y_train)
    return svm


def cross_validate(model, X, y, name: str) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"\n{name} — 5-Fold CV F1-macro: {scores.mean():.3f} ± {scores.std():.3f}")
    return {"model": name, "cv_f1_mean": round(float(scores.mean()), 4),
            "cv_f1_std": round(float(scores.std()), 4)}


def evaluate(model, X_test, y_test, name: str):
    y_pred = model.predict(X_test)
    print(f"\n── {name} Test Report ──")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    ASSETS_DIR.mkdir(exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name} — Confusion Matrix", fontsize=11)
    fig.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    fig.savefig(ASSETS_DIR / f"confusion_{safe_name}.png", dpi=120)
    plt.close(fig)
    print(f"✓ Confusion matrix saved → assets/confusion_{safe_name}.png")


def plot_feature_importance(rf_model: RandomForestClassifier, feature_names: list):
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[::-1]
    sorted_feats = [feature_names[i] for i in idx]
    sorted_imp = importances[idx]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#1D9E75" if i < 3 else "#9FE1CB" for i in range(len(sorted_feats))]
    bars = ax.barh(sorted_feats[::-1], sorted_imp[::-1], color=colors[::-1], height=0.6)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=10)
    ax.set_title("Random Forest — Feature Importances", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, color="#444")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)
    print("✓ Feature importance plot saved → assets/feature_importance.png")


def main():
    print("=" * 55)
    print("  Eye-Fatigue Classifier — Training Pipeline")
    print("=" * 55)

    X_train, X_test, y_train, y_test, scaler, feat_names = load_and_prepare()

    # ── Random Forest ──────────────────────────────────────────
    print("\n[1/2] Training Random Forest...")
    rf = train_random_forest(X_train, y_train)
    rf_cv = cross_validate(rf, X_train, y_train, "Random Forest")
    evaluate(rf, X_test, y_test, "Random Forest")
    plot_feature_importance(rf, feat_names)
    joblib.dump(rf, MODEL_DIR / "random_forest.pkl")
    print("✓ Random Forest saved → models/random_forest.pkl")

    # ── SVM ───────────────────────────────────────────────────
    print("\n[2/2] Training SVM...")
    svm = train_svm(X_train, y_train)
    svm_cv = cross_validate(svm, X_train, y_train, "SVM (RBF)")
    evaluate(svm, X_test, y_test, "SVM (RBF)")
    joblib.dump(svm, MODEL_DIR / "svm.pkl")
    print("✓ SVM saved → models/svm.pkl")

    # ── Save metrics summary ───────────────────────────────────
    metrics = {"random_forest": rf_cv, "svm": svm_cv}
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n✓ Metrics summary saved → models/metrics.json")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
