"""
app.py — Eye-Fatigue Classifier Dashboard
──────────────────────────────────────────
Interactive Streamlit app for:
  • Live fatigue scoring from manual eye-tracking input
  • Session simulation with time-series fatigue trend
  • Model comparison (Random Forest vs SVM)
  • Feature importance visualisation
  • PERCLOS deep-dive explainer

Run: streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib, json
from features import ALL_FEATURES, get_feature_descriptions
from generate_data import generate_sessions

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ZEN EYE — Brain Fatigue Analyser",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABEL_MAP = {0: "🟢 Low", 1: "🟡 Moderate", 2: "🔴 High"}
LABEL_COLOR = {0: "#1D9E75", 1: "#EF9F27", 2: "#E24B4A"}
MODEL_DIR = Path(__file__).parent / "models"
ASSETS_DIR = Path(__file__).parent / "assets"

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa; border-radius: 10px; padding: 1rem 1.2rem;
        border-left: 4px solid #1D9E75; margin-bottom: 0.5rem;
    }
    .fatigue-badge {
        font-size: 2rem; font-weight: 700; text-align: center;
        padding: 1rem; border-radius: 12px; margin: 1rem 0;
    }
    .section-header {
        font-size: 1.1rem; font-weight: 600; color: #333;
        border-bottom: 2px solid #eee; padding-bottom: 4px; margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    rf = joblib.load(MODEL_DIR / "random_forest.pkl")
    svm = joblib.load(MODEL_DIR / "svm.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return rf, svm, scaler, metrics


@st.cache_data
def load_dataset():
    path = Path(__file__).parent / "data" / "eye_tracking_sessions.csv"
    return pd.read_csv(path, index_col="session_id")


def score_fatigue(features_dict: dict, scaler, model) -> tuple[int, np.ndarray]:
    X = pd.DataFrame([features_dict])[ALL_FEATURES]
    X_scaled = scaler.transform(X)
    label = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]
    return label, proba


def simulate_session(n_steps: int = 60) -> pd.DataFrame:
    """Simulate a 60-minute session with gradually increasing fatigue."""
    rng = np.random.default_rng(99)
    steps = []
    for i in range(n_steps):
        t = i / n_steps  # 0 → 1 (fresh → fatigued)
        steps.append({
            "minute": i + 1,
            "blink_rate_hz": 0.18 + 0.45 * t + rng.normal(0, 0.02),
            "blink_duration_ms": 160 + 260 * t + rng.normal(0, 12),
            "perclos": 0.01 + 0.30 * t**1.5 + rng.normal(0, 0.01),
            "saccade_velocity_dps": 480 - 280 * t + rng.normal(0, 15),
            "pupil_diameter_mm": 5.3 - 2.3 * t + rng.normal(0, 0.15),
            "fixation_duration_ms": 185 + 340 * t + rng.normal(0, 20),
            "microsaccade_rate_hz": 1.1 - 0.9 * t + rng.normal(0, 0.05),
        })
    df = pd.DataFrame(steps)
    df["blink_energy"] = df["blink_rate_hz"] * df["blink_duration_ms"]
    df["oculomotor_index"] = (df["saccade_velocity_dps"] / 500) * 0.6 + (df["microsaccade_rate_hz"] / 1.2) * 0.4
    df["pupil_fixation_ratio"] = df["pupil_diameter_mm"] / df["fixation_duration_ms"] * 1000
    return df.clip(lower=0)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.image("https://img.icons8.com/fluency/96/eye.png", width=60)
st.sidebar.title("ZEN EYE Pro")
st.sidebar.caption("Brain Fatigue Analyser — NeuralPort")

page = st.sidebar.radio(
    "Navigation",
    ["Live Scoring", "Session Simulation", "Model Comparison", "Dataset Explorer"],
    index=0,
)

try:
    rf, svm, scaler, metrics = load_models()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False
    st.sidebar.error("Models not found. Run `python src/train.py` first.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE SCORING
# ══════════════════════════════════════════════════════════════════════════════
if page == "Live Scoring":
    st.title("👁️ Real-Time Brain Fatigue Scoring")
    st.caption("Adjust eye-tracking parameters to score fatigue level instantly.")

    feat_desc = get_feature_descriptions()

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown('<div class="section-header">Eye-Tracking Inputs</div>', unsafe_allow_html=True)
        model_choice = st.selectbox("Classifier", ["Random Forest", "SVM (RBF)"])
        model = rf if model_choice == "Random Forest" else svm

        c1, c2 = st.columns(2)
        with c1:
            blink_rate = st.slider("Blink rate (Hz)", 0.10, 0.80, 0.22, 0.01,
                                   help=feat_desc["blink_rate_hz"])
            blink_dur = st.slider("Blink duration (ms)", 130, 460, 175, 5,
                                  help=feat_desc["blink_duration_ms"])
            perclos = st.slider("PERCLOS", 0.00, 0.40, 0.03, 0.01,
                                help=feat_desc["perclos"])
            saccade_vel = st.slider("Saccade velocity (°/s)", 150, 520, 440, 5,
                                    help=feat_desc["saccade_velocity_dps"])
        with c2:
            pupil = st.slider("Pupil diameter (mm)", 2.5, 6.0, 5.0, 0.1,
                              help=feat_desc["pupil_diameter_mm"])
            fixation = st.slider("Fixation duration (ms)", 150, 560, 210, 5,
                                 help=feat_desc["fixation_duration_ms"])
            microsacc = st.slider("Microsaccade rate (Hz)", 0.05, 1.30, 1.0, 0.05,
                                  help=feat_desc["microsaccade_rate_hz"])

    feats = {
        "blink_rate_hz": blink_rate, "blink_duration_ms": blink_dur,
        "perclos": perclos, "saccade_velocity_dps": saccade_vel,
        "pupil_diameter_mm": pupil, "fixation_duration_ms": fixation,
        "microsaccade_rate_hz": microsacc,
        "blink_energy": blink_rate * blink_dur,
        "oculomotor_index": (saccade_vel / 500) * 0.6 + (microsacc / 1.2) * 0.4,
        "pupil_fixation_ratio": pupil / fixation * 1000,
    }

    with col_right:
        if models_loaded:
            label, proba = score_fatigue(feats, scaler, model)
            color = LABEL_COLOR[label]
            st.markdown(f"""
            <div class="fatigue-badge" style="background: {color}22; border: 2px solid {color}; color: {color}">
                Brain Fatigue<br>{LABEL_MAP[label]}
            </div>""", unsafe_allow_html=True)

            # Probability bars
            st.markdown("**Class probabilities**")
            fig_proba = go.Figure(go.Bar(
                x=["Low", "Moderate", "High"],
                y=[round(p * 100, 1) for p in proba],
                marker_color=["#1D9E75", "#EF9F27", "#E24B4A"],
                text=[f"{p*100:.1f}%" for p in proba],
                textposition="outside",
            ))
            fig_proba.update_layout(
                height=220, margin=dict(t=10, b=10, l=10, r=10),
                yaxis=dict(range=[0, 110], showticklabels=False),
                showlegend=False, plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_proba, use_container_width=True)

            # PERCLOS gauge
            st.markdown("**PERCLOS meter**")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=round(perclos * 100, 1),
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 40]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 8], "color": "#E1F5EE"},
                        {"range": [8, 20], "color": "#FAEEDA"},
                        {"range": [20, 40], "color": "#FCEBEB"},
                    ],
                    "threshold": {"line": {"color": "red", "width": 2}, "value": 20},
                },
            ))
            fig_gauge.update_layout(height=200, margin=dict(t=10, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SESSION SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Session Simulation":
    st.title("📈 Session Fatigue Progression")
    st.caption("Simulate a 60-minute eye-tracking session with gradual fatigue buildup.")

    sim_df = simulate_session(60)

    if models_loaded:
        labels, scores = [], []
        for _, row in sim_df.iterrows():
            feats = row[ALL_FEATURES].to_dict()
            lbl, proba = score_fatigue(feats, scaler, rf)
            labels.append(lbl)
            scores.append(float(proba[1] * 0.5 + proba[2] * 1.0))  # weighted fatigue score
        sim_df["fatigue_label"] = labels
        sim_df["fatigue_score"] = scores

    tab1, tab2 = st.tabs(["Fatigue Timeline", "Raw Signals"])

    with tab1:
        if models_loaded:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=sim_df["minute"], y=sim_df["fatigue_score"],
                mode="lines", line=dict(width=2.5, color="#7F77DD"),
                fill="tozeroy", fillcolor="rgba(127,119,221,0.12)",
                name="Fatigue score",
            ))
            # Colour zones
            for lo, hi, col, lbl in [(0, 0.3, "#1D9E75", "Alert"), (0.3, 0.65, "#EF9F27", "Moderate"), (0.65, 1.1, "#E24B4A", "High")]:
                fig.add_hrect(y0=lo, y1=hi, fillcolor=col, opacity=0.06, line_width=0, annotation_text=lbl, annotation_position="right")
            fig.update_layout(
                height=380, xaxis_title="Minute", yaxis_title="Fatigue score",
                margin=dict(t=20, b=40), plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
                yaxis=dict(showgrid=True, gridcolor="#f0f0f0", range=[0, 1.05]),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Summary stats
            c1, c2, c3 = st.columns(3)
            c1.metric("Peak fatigue minute", f"Min {sim_df['fatigue_score'].idxmax() + 1}")
            c2.metric("Time in High zone", f"{(sim_df['fatigue_label'] == 2).sum()} min")
            c3.metric("Final fatigue score", f"{sim_df['fatigue_score'].iloc[-1]:.2f}")

    with tab2:
        signal = st.selectbox("Signal to plot", [
            "perclos", "blink_rate_hz", "saccade_velocity_dps",
            "pupil_diameter_mm", "fixation_duration_ms", "microsaccade_rate_hz"
        ])
        feat_desc = get_feature_descriptions()
        st.caption(feat_desc[signal])
        fig2 = px.line(sim_df, x="minute", y=signal, labels={"minute": "Minute", signal: signal})
        fig2.update_traces(line_color="#1D9E75", line_width=2)
        fig2.update_layout(height=320, plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(t=10, b=40))
        st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    st.title("🤖 Model Comparison")

    if models_loaded:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Random Forest")
            st.metric("CV F1-macro", f"{metrics['random_forest']['cv_f1_mean']:.3f}",
                      f"± {metrics['random_forest']['cv_f1_std']:.3f}")
            st.caption("300 trees · balanced class weights · Gini criterion")
            if (ASSETS_DIR / "confusion_random_forest.png").exists():
                st.image(str(ASSETS_DIR / "confusion_random_forest.png"))
        with c2:
            st.subheader("SVM (RBF kernel)")
            st.metric("CV F1-macro", f"{metrics['svm']['cv_f1_mean']:.3f}",
                      f"± {metrics['svm']['cv_f1_std']:.3f}")
            st.caption("C=10 · gamma=scale · balanced class weights")
            if (ASSETS_DIR / "confusion_svm_(rbf).png").exists():
                st.image(str(ASSETS_DIR / "confusion_svm_(rbf).png"))

        if (ASSETS_DIR / "feature_importance.png").exists():
            st.subheader("Feature Importances (Random Forest)")
            st.image(str(ASSETS_DIR / "feature_importance.png"))
    else:
        st.warning("Train models first: `python src/train.py`")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Dataset Explorer":
    st.title("🔬 Dataset Explorer")
    df = load_dataset()
    df["Fatigue"] = df["fatigue_label"].map({0: "Low", 1: "Moderate", 2: "High"})

    c1, c2 = st.columns(2)
    with c1:
        feat_x = st.selectbox("X axis", ALL_FEATURES, index=0)
    with c2:
        feat_y = st.selectbox("Y axis", ALL_FEATURES, index=3)

    fig = px.scatter(df, x=feat_x, y=feat_y, color="Fatigue",
                     color_discrete_map={"Low": "#1D9E75", "Moderate": "#EF9F27", "High": "#E24B4A"},
                     opacity=0.7, height=420)
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View raw data"):
        st.dataframe(df.drop(columns=["Fatigue"]).head(100), use_container_width=True)

    st.caption(f"Total sessions: {len(df)} | Features: {len(ALL_FEATURES)}")
