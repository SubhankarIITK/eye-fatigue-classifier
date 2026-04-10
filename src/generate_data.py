"""
generate_data.py
────────────────
Generates synthetic eye-tracking sessions that simulate real fatigue progression.

Signals modelled (inspired by ZEN EYE Pro's measurement approach):
  • Blink rate        — increases with fatigue
  • Blink duration    — increases with fatigue
  • PERCLOS           — % of time eyelid is 80%+ closed (gold-standard drowsiness metric)
  • Saccade velocity  — decreases with fatigue
  • Pupil diameter    — constricts with fatigue
  • Fixation duration — increases (slower processing) with fatigue
  • Microsaccade rate — decreases with fatigue

Fatigue labels: 0 = low, 1 = moderate, 2 = high
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SESSIONS = 600   # total sessions across all fatigue levels
OUTPUT_DIR = Path(__file__).parent.parent / "data"


def _add_noise(arr: np.ndarray, scale: float) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    return arr + rng.normal(0, scale, len(arr))


def generate_sessions(n: int = N_SESSIONS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_per_class = n // 3
    records = []

    fatigue_profiles = {
        0: dict(  # LOW fatigue — alert, fresh
            blink_rate_hz=(0.15, 0.25),      # blinks/sec
            blink_duration_ms=(150, 200),    # ms
            perclos=(0.01, 0.04),            # proportion
            saccade_velocity_dps=(400, 500), # degrees/sec
            pupil_diameter_mm=(4.5, 5.5),    # mm
            fixation_duration_ms=(180, 250), # ms
            microsaccade_rate_hz=(0.8, 1.2), # per sec
        ),
        1: dict(  # MODERATE fatigue
            blink_rate_hz=(0.25, 0.40),
            blink_duration_ms=(200, 280),
            perclos=(0.04, 0.12),
            saccade_velocity_dps=(300, 400),
            pupil_diameter_mm=(3.8, 4.5),
            fixation_duration_ms=(250, 350),
            microsaccade_rate_hz=(0.5, 0.8),
        ),
        2: dict(  # HIGH fatigue — drowsy, impaired
            blink_rate_hz=(0.40, 0.70),
            blink_duration_ms=(280, 450),
            perclos=(0.12, 0.35),
            saccade_velocity_dps=(180, 300),
            pupil_diameter_mm=(2.8, 3.8),
            fixation_duration_ms=(350, 550),
            microsaccade_rate_hz=(0.1, 0.5),
        ),
    }

    for label, profile in fatigue_profiles.items():
        for _ in range(n_per_class):
            row = {"fatigue_label": label}
            for feat, (lo, hi) in profile.items():
                # base value from uniform, then add small gaussian jitter
                base = rng.uniform(lo, hi)
                jitter = rng.normal(0, (hi - lo) * 0.08)
                row[feat] = round(float(np.clip(base + jitter, lo * 0.7, hi * 1.3)), 4)
            records.append(row)

    df = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.index.name = "session_id"

    # ── derived features ─────────────────────────────────────────────────────
    # Blink energy: rate × duration proxy
    df["blink_energy"] = (df["blink_rate_hz"] * df["blink_duration_ms"]).round(4)

    # Oculomotor index: composite of saccade speed + microsaccade rate (higher = more alert)
    df["oculomotor_index"] = (
        (df["saccade_velocity_dps"] / 500) * 0.6 +
        (df["microsaccade_rate_hz"] / 1.2) * 0.4
    ).round(4)

    # Pupil-fixation ratio (alert = large pupil + short fixation)
    df["pupil_fixation_ratio"] = (
        df["pupil_diameter_mm"] / df["fixation_duration_ms"] * 1000
    ).round(4)

    return df


def save_data(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "eye_tracking_sessions.csv"
    df.to_csv(path, index=True)
    print(f"✓ Saved {len(df)} sessions → {path}")
    print(df["fatigue_label"].value_counts().sort_index().rename({0:"Low",1:"Moderate",2:"High"}).to_string())


if __name__ == "__main__":
    df = generate_sessions()
    save_data(df)
    print("\nFeature sample:")
    print(df.head(3).to_string())
