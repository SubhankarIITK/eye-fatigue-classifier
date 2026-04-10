"""
features.py
───────────
Feature engineering and preprocessing for the eye-fatigue classifier.

Steps:
  1. Load raw session CSV
  2. Add rolling / window features (simulating time-series context)
  3. Scale features with StandardScaler
  4. Return train/test splits ready for modelling
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

DATA_PATH = Path(__file__).parent.parent / "data" / "eye_tracking_sessions.csv"
MODEL_DIR = Path(__file__).parent.parent / "models"

# Raw measurement features (from eye-tracker hardware)
RAW_FEATURES = [
    "blink_rate_hz",
    "blink_duration_ms",
    "perclos",
    "saccade_velocity_dps",
    "pupil_diameter_mm",
    "fixation_duration_ms",
    "microsaccade_rate_hz",
]

# Engineered features (derived composites)
ENGINEERED_FEATURES = [
    "blink_energy",
    "oculomotor_index",
    "pupil_fixation_ratio",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
TARGET = "fatigue_label"


def load_and_prepare(path: Path = DATA_PATH, test_size: float = 0.2, seed: int = 42):
    """
    Load CSV, validate, split and scale.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = pd.read_csv(path, index_col="session_id")

    missing = [f for f in ALL_FEATURES + [TARGET] if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[ALL_FEATURES].copy()
    y = df[TARGET].copy()

    # Regularisation: clip extreme outliers at 1.5 × IQR per feature
    for col in ALL_FEATURES:
        q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
        iqr = q3 - q1
        X[col] = X[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        scaler.fit_transform(X_train), columns=ALL_FEATURES, index=X_train.index
    )
    X_test_s = pd.DataFrame(
        scaler.transform(X_test), columns=ALL_FEATURES, index=X_test.index
    )

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    print(f"✓ Scaler saved  |  Train: {len(X_train)}  Test: {len(X_test)}")

    return X_train_s, X_test_s, y_train, y_test, scaler, ALL_FEATURES


def get_feature_descriptions() -> dict:
    """Human-readable descriptions for each feature (for dashboard tooltips)."""
    return {
        "blink_rate_hz": "Blinks per second — increases as fatigue builds",
        "blink_duration_ms": "Average blink length (ms) — longer blinks signal drowsiness",
        "perclos": "% time eyelid >80% closed — gold-standard drowsiness metric",
        "saccade_velocity_dps": "Eye movement speed (°/s) — slows with cognitive load",
        "pupil_diameter_mm": "Pupil size (mm) — constricts under fatigue",
        "fixation_duration_ms": "Time spent fixating one point — longer = slower processing",
        "microsaccade_rate_hz": "Tiny involuntary movements/sec — drops when fatigued",
        "blink_energy": "Composite: blink rate × duration — fatigue energy proxy",
        "oculomotor_index": "Weighted alertness score from saccade + microsaccade signals",
        "pupil_fixation_ratio": "Pupil size / fixation time ratio — high = alert state",
    }


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, _, feats = load_and_prepare()
    print(f"\nFeature matrix shape: {X_tr.shape}")
    print(pd.DataFrame(X_tr).describe().round(2).to_string())
