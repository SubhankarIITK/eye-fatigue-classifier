# 👁️ Eye-Fatigue Classifier
### Brain Fatigue Scoring from Eye-Tracking Signals

> Inspired by **NeuralPort's ZEN EYE Pro** — a system that measures brain fatigue in under 1 minute from eye data.

---

## Overview

This project builds a complete machine learning pipeline that **scores cognitive fatigue from eye-tracking biometrics** — replicating the core science behind ZEN EYE Pro's 1-minute brain fatigue measurement.

Eye-tracking signals are powerful, non-invasive windows into cognitive state. As the brain fatigues:
- Blink rate and duration **increase**
- Saccade (eye movement) velocity **decreases**
- PERCLOS (% eyelid closure) **rises sharply**
- Pupil diameter **constricts**
- Fixation duration **lengthens**

This pipeline captures all of these signals, engineers meaningful features, and classifies fatigue into three levels: **Low / Moderate / High**.

---

## Features

| Signal | Description | Fatigue direction |
|--------|-------------|-------------------|
| `blink_rate_hz` | Blinks per second | ↑ increases |
| `blink_duration_ms` | Average blink length (ms) | ↑ increases |
| `perclos` | % time eyelid >80% closed | ↑ increases |
| `saccade_velocity_dps` | Eye movement speed (°/s) | ↓ decreases |
| `pupil_diameter_mm` | Pupil size in mm | ↓ decreases |
| `fixation_duration_ms` | Time spent on one point | ↑ increases |
| `microsaccade_rate_hz` | Involuntary micro-movements/sec | ↓ decreases |
| `blink_energy` | Derived: rate × duration composite | ↑ increases |
| `oculomotor_index` | Derived: alertness score | ↓ decreases |
| `pupil_fixation_ratio` | Derived: pupil / fixation proxy | ↓ decreases |

**PERCLOS** is a gold-standard drowsiness metric validated in sleep science and driving safety research. A PERCLOS > 8% indicates drowsiness; > 20% indicates severe impairment.

---

## Project Structure

```
eye-fatigue-classifier/
├── app.py                    # Streamlit dashboard (4 interactive pages)
├── src/
│   ├── generate_data.py      # Synthetic eye-tracking dataset generator
│   ├── features.py           # Feature engineering & preprocessing pipeline
│   └── train.py              # Model training: Random Forest + SVM
├── notebooks/
│   └── eda_analysis.ipynb    # Exploratory data analysis & PCA
├── data/                     # Generated CSV (after running pipeline)
├── models/                   # Saved .pkl models + metrics.json
├── assets/                   # Plots: confusion matrices, feature importances
├── requirements.txt
└── Makefile
```

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/<your-username>/eye-fatigue-classifier.git
cd eye-fatigue-classifier
pip install -r requirements.txt

# 2. Generate data, train models, launch dashboard (one command)
make run

# Or step by step:
make data       # generate 600 synthetic sessions
make train      # train RF + SVM, save models + plots
streamlit run app.py
```

---

## ML Pipeline

### Data Generation
600 synthetic eye-tracking sessions are generated with realistic signal profiles for each fatigue class. Each profile uses validated physiological ranges drawn from peer-reviewed fatigue research.

### Feature Engineering
- **IQR-based outlier clipping** (regularisation before scaling)
- **StandardScaler** normalisation
- **3 derived composite features** for richer signal representation
- **Stratified train/test split** (80/20)

### Models

| Model | Approach | Hyperparameters |
|-------|----------|-----------------|
| Random Forest | Ensemble, non-linear | 300 trees, balanced weights |
| SVM (RBF) | Margin-based, kernel trick | C=10, gamma=scale |

**Evaluation**: 5-fold stratified cross-validation, F1-macro scoring, confusion matrix on held-out test set.

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Live Scoring** | Adjust eye-tracking sliders → instant fatigue prediction + PERCLOS gauge |
| **Session Simulation** | 60-minute fatigue progression timeline with zone annotations |
| **Model Comparison** | CV results, confusion matrices, feature importances |
| **Dataset Explorer** | Interactive scatter plots across all feature pairs |

---

## Results

Both models achieve strong separation across fatigue classes. Random Forest provides interpretable feature importances — PERCLOS and blink energy emerge as the most predictive signals, consistent with the neuroscience literature.

---

## Background & Motivation

NeuralPort's **ZEN EYE Pro** uses a 1-minute eye-tracking measurement to score brain fatigue, enabling athletes and professionals to make data-driven decisions about rest and performance. This project applies the same scientific principles to demonstrate:

1. End-to-end biometric signal processing
2. Feature engineering for physiological time-series
3. Multi-class fatigue classification
4. Interactive deployment via Streamlit

---

## References

- Wierwille & Ellsworth (1994) — PERCLOS as a validated drowsiness metric
- Stern et al. (1994) — Blink rate as cognitive load indicator
- Di Stasi et al. (2013) — Microsaccades as fatigue markers
- NeuralPort ZEN EYE Pro — [neuralport.jp](https://neuralport.jp)

---

*Built as part of sports-brain-tech research aligned with NeuralPort's mission to quantify the invisible.*
