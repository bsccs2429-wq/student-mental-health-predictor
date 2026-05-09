"""
app.py  —  Student Mental Health Risk Predictor
================================================
Streamlit app with 3 tabs:
  1. 📊 Data Overview  – dataset stats + charts
  2. 🤖 Model Results  – accuracy comparison + confusion matrix + feature importance
  3. 🔮 Predict Risk   – live sliders → prediction + wellness tips

Run:  streamlit run app.py
Pre-requisites (run once):
  python generate_dataset.py
  python model_trainer.py
"""

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Student Mental Health Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS — premium dark theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
}

/* Remove default top padding */
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.hero p {
    color: #94a3b8;
    font-size: 1.1rem;
}

/* Metric cards */
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.metric-card .label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.4rem;
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 800;
    color: #e2e8f0;
}

/* Risk badge */
.risk-badge {
    display: inline-block;
    padding: 0.6rem 2.5rem;
    border-radius: 50px;
    font-size: 1.6rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    margin: 1rem 0;
}
.risk-low    { background: linear-gradient(135deg,#059669,#34d399); color: #fff; }
.risk-medium { background: linear-gradient(135deg,#d97706,#fbbf24); color: #fff; }
.risk-high   { background: linear-gradient(135deg,#dc2626,#f87171); color: #fff; }

/* Suggestion cards */
.suggestion {
    background: rgba(255,255,255,0.06);
    border-left: 4px solid #a78bfa;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    color: #e2e8f0;
    font-size: 0.95rem;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 0.3rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #3b82f6) !important;
    color: white !important;
}

/* Sliders */
.stSlider > div > div { background: rgba(255,255,255,0.1); }

/* Section headings */
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2e8f0;
    border-bottom: 2px solid rgba(167,139,250,0.4);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Hero header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🧠 Student Mental Health Predictor</h1>
  <p>Machine Learning · Risk Classification · Wellness Insights</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    return pd.read_csv("student_mental_health.csv")


@st.cache_resource
def load_model_artifacts():
    model   = joblib.load("model/best_model.pkl")
    scaler  = joblib.load("model/scaler.pkl")
    le      = joblib.load("model/label_encoder.pkl")
    metrics = joblib.load("model/metrics.pkl")
    cm      = np.load("model/confusion_matrix.npy")
    return model, scaler, le, metrics, cm


def dark_fig(figsize=(7, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#1e1b4b")
    ax.set_facecolor("#1e1b4b")
    for spine in ax.spines.values():
        spine.set_edgecolor("#4b5563")
    ax.tick_params(colors="#94a3b8")
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")
    ax.title.set_color("#e2e8f0")
    return fig, ax


RISK_COLORS = {"Low": "#34d399", "Medium": "#fbbf24", "High": "#f87171"}

# ══════════════════════════════════════════════════════════════════════════════
# Guard: ensure model trained
# ══════════════════════════════════════════════════════════════════════════════
model_ready = os.path.exists("model/best_model.pkl")

if not model_ready:
    st.error(
        "⚠️ **Model not found!** Please run the setup commands first:\n\n"
        "```\npython generate_dataset.py\npython model_trainer.py\n```"
    )
    st.stop()

df = load_data()
model, scaler, le, metrics, cm = load_model_artifacts()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "🤖 Model Results", "🔮 Predict Risk"])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Data Overview
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    # Top metrics
    risk_counts = df["mental_health_risk"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("Total Students", len(df), "#a78bfa"),
        ("Low Risk",    risk_counts.get("Low",    0), "#34d399"),
        ("Medium Risk", risk_counts.get("Medium", 0), "#fbbf24"),
        ("High Risk",   risk_counts.get("High",   0), "#f87171"),
    ]
    for col, (label, val, _) in zip([c1, c2, c3, c4], cards):
        col.markdown(f"""
        <div class="metric-card">
          <div class="label">{label}</div>
          <div class="value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="section-title">Risk Level Distribution</div>', unsafe_allow_html=True)
        fig, ax = dark_fig((6, 3.5))
        labels  = list(risk_counts.index)
        values  = list(risk_counts.values)
        colors  = [RISK_COLORS.get(l, "#a78bfa") for l in labels]
        bars    = ax.bar(labels, values, color=colors, width=0.5, edgecolor="none")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                    str(v), ha="center", color="#e2e8f0", fontsize=11, fontweight="bold")
        ax.set_xlabel("Risk Level")
        ax.set_ylabel("Count")
        ax.set_title("Mental Health Risk Distribution")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.markdown('<div class="section-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        feat_cols = ["study_hours", "sleep_hours", "stress_level", "gpa"]
        corr = df[feat_cols].corr()
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        fig2.patch.set_facecolor("#1e1b4b")
        ax2.set_facecolor("#1e1b4b")
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax2, linewidths=0.5, linecolor="#4b5563",
            annot_kws={"size": 11, "color": "#e2e8f0"},
            cbar_kws={"shrink": 0.8}
        )
        ax2.tick_params(colors="#94a3b8")
        ax2.set_title("Feature Correlations", color="#e2e8f0")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(
        df.head(15).style.applymap(
            lambda v: f"color: {RISK_COLORS.get(v, '#e2e8f0')}; font-weight:bold"
            if v in RISK_COLORS else "color: #e2e8f0",
        ),
        use_container_width=True,
        height=320,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Model Results
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Model Accuracy Comparison</div>', unsafe_allow_html=True)

    acc_data = metrics["accuracies"]
    best_name = metrics["best_model"]

    # Accuracy cards
    cols = st.columns(len(acc_data))
    model_colors = {
        "Random Forest":      "#a78bfa",
        "Decision Tree":      "#60a5fa",
        "Logistic Regression": "#34d399",
    }
    for col, (mname, acc) in zip(cols, acc_data.items()):
        crown = " 👑" if mname == best_name else ""
        col.markdown(f"""
        <div class="metric-card">
          <div class="label">{mname}{crown}</div>
          <div class="value" style="color:{model_colors.get(mname,'#e2e8f0')}">{acc*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown('<div class="section-title">Confusion Matrix — Best Model</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        fig3.patch.set_facecolor("#1e1b4b")
        ax3.set_facecolor("#1e1b4b")
        classes = metrics["classes"]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Purples",
            ax=ax3, xticklabels=classes, yticklabels=classes,
            linewidths=1, linecolor="#1e1b4b",
            annot_kws={"size": 14, "weight": "bold", "color": "#1e1b4b"}
        )
        ax3.set_xlabel("Predicted",  color="#94a3b8")
        ax3.set_ylabel("Actual",     color="#94a3b8")
        ax3.set_title(f"Confusion Matrix ({best_name})", color="#e2e8f0")
        ax3.tick_params(colors="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    with col_r:
        if "feature_importances" in metrics:
            st.markdown('<div class="section-title">Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
            feat_names = metrics["feature_names"]
            importances = metrics["feature_importances"]
            sorted_idx  = np.argsort(importances)[::-1]
            fig4, ax4   = dark_fig((6, 4))
            bars4 = ax4.barh(
                [feat_names[i] for i in sorted_idx],
                [importances[i] for i in sorted_idx],
                color=["#a78bfa", "#60a5fa", "#34d399", "#fbbf24"],
                edgecolor="none",
            )
            for bar, imp in zip(bars4, [importances[i] for i in sorted_idx]):
                ax4.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                         f"{imp:.3f}", va="center", color="#e2e8f0", fontsize=10)
            ax4.set_xlabel("Importance Score")
            ax4.set_title("Which features matter most?")
            ax4.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

    # Bar chart comparing models
    st.markdown('<div class="section-title">Model Accuracy Bar Chart</div>', unsafe_allow_html=True)
    fig5, ax5 = dark_fig((8, 3))
    mnames  = list(acc_data.keys())
    maccs   = [acc_data[m] * 100 for m in mnames]
    mcolors = [model_colors.get(m, "#e2e8f0") for m in mnames]
    bars5   = ax5.bar(mnames, maccs, color=mcolors, width=0.4, edgecolor="none")
    for bar, acc in zip(bars5, maccs):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{acc:.1f}%", ha="center", color="#e2e8f0", fontsize=12, fontweight="bold")
    ax5.set_ylim(0, 110)
    ax5.set_ylabel("Accuracy (%)")
    ax5.set_title("Classifier Performance Comparison")
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Predict Risk
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">Enter Student Information</div>', unsafe_allow_html=True)

    col_inp1, col_inp2 = st.columns(2)
    with col_inp1:
        study_hours_in = st.slider("📚 Study Hours per Day",    min_value=0.0, max_value=14.0, value=6.0, step=0.5)
        sleep_hours_in = st.slider("😴 Sleep Hours per Night",  min_value=2.0, max_value=12.0, value=7.0, step=0.5)
    with col_inp2:
        stress_level_in = st.slider("😤 Stress Level (1–10)",  min_value=1.0, max_value=10.0, value=5.0, step=0.5)
        gpa_in          = st.slider("🎓 GPA / Academic Score", min_value=4.0, max_value=10.0, value=7.5, step=0.1)

    st.markdown("<br>", unsafe_allow_html=True)

    predict_btn = st.button("🔮 Predict Mental Health Risk", use_container_width=True)

    SUGGESTIONS = {
        "Low": [
            "✅ Great balance! Keep maintaining your current sleep and study routine.",
            "🧘 Continue practicing mindfulness or light relaxation techniques.",
            "🏃 Regular physical activity is helping your mental well-being — maintain it.",
            "📖 Engage in hobbies outside academics to stay refreshed.",
            "🤝 Stay socially connected — peer support boosts resilience.",
        ],
        "Medium": [
            "⚠️ Watch your stress levels — try the 4-7-8 breathing technique when overwhelmed.",
            "📅 Build a structured weekly schedule to reduce last-minute pressure.",
            "😴 Aim for 7–8 hours of sleep; avoid screens 30 minutes before bed.",
            "🏋️ Add at least 20 minutes of physical activity per day to reduce cortisol.",
            "🗣️ Talk to a counselor or a trusted friend about what's stressing you.",
            "📵 Take short digital detox breaks during the day.",
        ],
        "High": [
            "🚨 You may be experiencing significant burnout — please seek professional support.",
            "🛌 Prioritize sleep immediately — chronic sleep deprivation worsens mental health.",
            "📉 Reduce your study hours temporarily; quality beats quantity.",
            "💬 Speak with your college counselor or a mental health professional today.",
            "🧘 Practice meditation or yoga daily — even 10 minutes makes a difference.",
            "👨‍👩‍👧 Lean on family and friends for emotional support — you're not alone.",
            "🏖️ Schedule mandatory rest days with no academic work.",
        ],
    }

    if predict_btn:
        input_arr   = np.array([[study_hours_in, sleep_hours_in, stress_level_in, gpa_in]])
        input_scaled = scaler.transform(input_arr)
        pred_encoded = model.predict(input_scaled)[0]
        pred_label   = le.inverse_transform([pred_encoded])[0]
        pred_proba   = model.predict_proba(input_scaled)[0]

        badge_cls = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}[pred_label]

        st.markdown(f"""
        <div style="text-align:center; margin: 1.5rem 0 0.5rem;">
          <div style="color:#94a3b8; font-size:0.9rem; margin-bottom:0.5rem;">PREDICTED RISK LEVEL</div>
          <span class="risk-badge {badge_cls}">{pred_label} Risk</span>
        </div>
        """, unsafe_allow_html=True)

        # Probability breakdown
        st.markdown("<br>", unsafe_allow_html=True)
        prob_cols = st.columns(len(le.classes_))
        for col, cls_name, prob in zip(prob_cols, le.classes_, pred_proba):
            col.markdown(f"""
            <div class="metric-card">
              <div class="label">{cls_name}</div>
              <div class="value" style="color:{RISK_COLORS.get(cls_name,'#e2e8f0')};font-size:1.4rem">{prob*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        # Wellness suggestions
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">💡 Personalized Wellness Suggestions</div>',
                    unsafe_allow_html=True)
        for tip in SUGGESTIONS[pred_label]:
            st.markdown(f'<div class="suggestion">{tip}</div>', unsafe_allow_html=True)

        # Radar-style summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">📈 Input Summary</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame({
            "Feature": ["Study Hours", "Sleep Hours", "Stress Level", "GPA"],
            "Your Value": [study_hours_in, sleep_hours_in, stress_level_in, gpa_in],
            "Healthy Range": ["5 – 8 hrs", "7 – 9 hrs", "≤ 4", "≥ 7.0"],
        })
        st.table(summary_df)