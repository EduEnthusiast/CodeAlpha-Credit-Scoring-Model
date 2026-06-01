"""
app.py — CreditIQ: Credit Scoring Intelligence Dashboard
Main Streamlit application entry-point.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import time

from config import (
    APP_TITLE, AVAILABLE_MODELS, FEATURE_COLUMNS, TARGET_COLUMN
)
from utils.data_generator     import generate_credit_dataset, preprocess_data
from utils.feature_engineering import engineer_features, get_feature_importance_labels, score_to_band
from models.trainer            import (
    train_model, evaluate_model, cross_validate_model,
    get_feature_importance, save_model, load_model, predict_single,
)
from utils.visualizations      import (
    plot_roc_curve, plot_precision_recall, plot_confusion_matrix,
    plot_feature_importance, plot_score_distribution, plot_correlation_heatmap,
    plot_metrics_bar, plot_credit_gauge, plot_prob_bar,
)
from utils.gemini_helper import (
    explain_prediction, generate_model_insights, answer_credit_question,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditIQ",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

:root {
  --bg:       #0F0F1A;
  --card:     #16213E;
  --card2:    #1A2540;
  --primary:  #00D4AA;
  --accent:   #E94560;
  --gold:     #F5A623;
  --text:     #E0E0E0;
  --muted:    #7A8BA8;
  --border:   #1E2D4A;
}

html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
  background-color: var(--bg);
  color: var(--text);
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0D1B2A 0%, #16213E 100%);
  border-right: 1px solid var(--border);
}

/* Headers */
h1, h2, h3 { font-family: 'DM Sans', sans-serif; }

/* Cards */
.credit-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px;
  margin: 8px 0;
}

/* KPI metric cards */
.kpi-card {
  background: linear-gradient(135deg, var(--card) 0%, var(--card2) 100%);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 24px;
  text-align: center;
  transition: transform 0.2s, border-color 0.2s;
}
.kpi-card:hover { transform: translateY(-2px); border-color: var(--primary); }
.kpi-label  { font-size: 12px; font-weight: 600; letter-spacing: 1px; color: var(--muted); text-transform: uppercase; }
.kpi-value  { font-size: 32px; font-weight: 700; margin: 4px 0; color: var(--primary); font-family: 'Space Mono', monospace; }
.kpi-sub    { font-size: 11px; color: var(--muted); }

/* Header banner */
.header-banner {
  background: linear-gradient(135deg, #0D1B2A 0%, #16213E 50%, #1A2040 100%);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 32px 40px;
  margin-bottom: 24px;
  position: relative;
  overflow: hidden;
}
.header-banner::before {
  content: '';
  position: absolute; top: 0; right: 0;
  width: 300px; height: 100%;
  background: radial-gradient(circle at 80% 50%, rgba(0,212,170,0.08) 0%, transparent 70%);
  pointer-events: none;
}
.header-title { font-size: 36px; font-weight: 700; margin: 0; color: #fff; }
.header-title span { color: var(--primary); }
.header-sub   { font-size: 15px; color: var(--muted); margin-top: 6px; }

/* Section heading */
.section-heading {
  font-size: 18px; font-weight: 600;
  color: var(--primary);
  border-left: 3px solid var(--primary);
  padding-left: 12px; margin: 20px 0 12px;
}

/* Verdict badge */
.verdict-approved {
  background: rgba(0,212,170,0.15);
  border: 2px solid var(--primary);
  color: var(--primary);
  border-radius: 50px;
  padding: 8px 28px;
  font-size: 22px; font-weight: 700;
  text-align: center; letter-spacing: 2px;
}
.verdict-declined {
  background: rgba(233,69,96,0.15);
  border: 2px solid var(--accent);
  color: var(--accent);
  border-radius: 50px;
  padding: 8px 28px;
  font-size: 22px; font-weight: 700;
  text-align: center; letter-spacing: 2px;
}

/* Chat bubble */
.chat-user {
  background: rgba(0,212,170,0.12);
  border: 1px solid rgba(0,212,170,0.3);
  border-radius: 12px 12px 2px 12px;
  padding: 12px 16px; margin: 8px 0;
}
.chat-ai {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px 12px 12px 2px;
  padding: 12px 16px; margin: 8px 0;
}

/* Streamlit overrides */
.stButton > button {
  background: linear-gradient(135deg, var(--primary), #009E7F) !important;
  color: #0F0F1A !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 10px !important;
  padding: 10px 24px !important;
  transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

div[data-testid="stMetric"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
}

.stTabs [data-baseweb="tab"] { color: var(--muted) !important; font-weight: 500; }
.stTabs [aria-selected="true"] { color: var(--primary) !important; }

.stSelectbox label, .stSlider label, .stNumberInput label { color: var(--muted) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "dataset":       None,
        "trained_model": None,
        "trained_scaler":None,
        "eval_metrics":  None,
        "model_name":    None,
        "X_test":        None,
        "y_test":        None,
        "feature_imp":   None,
        "chat_history":  [],
        "last_prediction": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💳 CreditIQ")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Overview", "📊 Data Explorer", "🤖 Train Model",
         "🔍 Predict", "💬 AI Assistant"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    selected_model = st.selectbox("Algorithm", list(AVAILABLE_MODELS.keys()))
    n_samples       = st.slider("Dataset Size", 500, 5000, 2000, 250)
    test_size       = st.slider("Test Split (%)", 10, 40, 20, 5) / 100

    st.markdown("---")
    if st.session_state.trained_model:
        st.success(f"✅ Model: {st.session_state.model_name}")
    else:
        st.warning("⚠️ No model trained yet")

    st.markdown("---")
    st.caption("Powered by Gemini AI + scikit-learn")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
  <div class="header-title">Credit<span>IQ</span></div>
  <div class="header-sub">AI-Powered Credit Scoring Intelligence Platform · Gemini + scikit-learn</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Overview
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""<div class="kpi-card">
            <div class="kpi-label">ML Models</div>
            <div class="kpi-value">5</div>
            <div class="kpi-sub">Algorithms available</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        trained = "✓" if st.session_state.trained_model else "—"
        val = f"{st.session_state.eval_metrics['roc_auc']*100:.1f}%" if st.session_state.eval_metrics else "—"
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">ROC-AUC</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">Best trained model</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        ds = f"{len(st.session_state.dataset):,}" if st.session_state.dataset is not None else "—"
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">Dataset</div>
            <div class="kpi-value">{ds}</div>
            <div class="kpi-sub">Records loaded</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        acc = f"{st.session_state.eval_metrics['accuracy']*100:.1f}%" if st.session_state.eval_metrics else "—"
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">Accuracy</div>
            <div class="kpi-value">{acc}</div>
            <div class="kpi-sub">On held-out test set</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-heading'>How CreditIQ Works</div>", unsafe_allow_html=True)

    steps = [
        ("📊", "Data Explorer", "Explore synthetic credit data — distributions, correlations, and statistical summaries."),
        ("🤖", "Train Model", "Select an algorithm, train on financial features, and evaluate with Precision, Recall, F1, ROC-AUC."),
        ("🔍", "Predict", "Input an applicant's financial profile and get an instant AI-powered credit decision."),
        ("💬", "AI Assistant", "Ask CreditIQ anything about credit risk, model performance, or financial health — powered by Gemini."),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""<div class="credit-card" style="text-align:center;min-height:160px">
                <div style="font-size:32px">{icon}</div>
                <div style="font-weight:700;margin:8px 0;color:#fff">{title}</div>
                <div style="font-size:13px;color:var(--muted)">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-heading'>Quick Start</div>", unsafe_allow_html=True)
    st.info("👆 Navigate to **📊 Data Explorer** → **🤖 Train Model** → **🔍 Predict** using the sidebar.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Data Explorer
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Data Explorer":
    st.markdown("<div class='section-heading'>Dataset Generation & Exploration</div>", unsafe_allow_html=True)

    col_btn, col_info = st.columns([2, 5])
    with col_btn:
        generate = st.button("🔄 Generate Dataset", use_container_width=True)

    if generate or st.session_state.dataset is None:
        with st.spinner("Generating synthetic credit dataset …"):
            df = generate_credit_dataset(n_samples=n_samples)
            df = engineer_features(df)
            st.session_state.dataset = df
        st.success(f"✅ Generated {n_samples:,} records with {len(df.columns)} features.")

    df = st.session_state.dataset
    if df is None:
        st.warning("Click **Generate Dataset** to begin.")
        st.stop()

    # Stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",    f"{len(df):,}")
    c2.metric("Features",         f"{len(FEATURE_COLUMNS)}")
    c3.metric("Creditworthy",     f"{df['creditworthy'].sum():,} ({df['creditworthy'].mean()*100:.1f}%)")
    c4.metric("Avg Credit Score", f"{df['credit_score'].mean():.0f}")

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Table", "📈 Distributions", "🔥 Correlations", "📊 Summary Stats"])

    with tab1:
        st.dataframe(df.head(200).style.format({
            col: "{:.2f}" for col in df.select_dtypes(float).columns
        }), use_container_width=True, height=400)

    with tab2:
        feat_for_dist = st.selectbox("Select Feature", FEATURE_COLUMNS + ["credit_score"])
        fig = plot_score_distribution(df) if feat_for_dist == "credit_score" else None

        if fig is None:
            import plotly.graph_objects as go
            fig = go.Figure()
            for label, colour in [(1, "#00D4AA"), (0, "#E94560")]:
                subset = df[df["creditworthy"] == label][feat_for_dist]
                fig.add_trace(go.Histogram(
                    x=subset, name="Creditworthy" if label else "Not Creditworthy",
                    marker_color=colour, opacity=0.75, nbinsx=40))
            fig.update_layout(
                paper_bgcolor="#0F0F1A", plot_bgcolor="#16213E",
                font=dict(color="#E0E0E0"), barmode="overlay",
                xaxis_title=feat_for_dist, yaxis_title="Count",
                title=f"Distribution of {feat_for_dist}",
                margin=dict(l=40, r=20, t=50, b=40),
            )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        num_cols = FEATURE_COLUMNS[:10]
        fig = plot_correlation_heatmap(df, num_cols)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.dataframe(df[FEATURE_COLUMNS].describe().T.style.format("{:.2f}"),
                     use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Train Model
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Train Model":
    st.markdown("<div class='section-heading'>Model Training & Evaluation</div>", unsafe_allow_html=True)

    if st.session_state.dataset is None:
        st.warning("⚠️ Generate a dataset first in **📊 Data Explorer**.")
        st.stop()

    df = st.session_state.dataset

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown(f"""<div class="credit-card">
            <b>Selected Algorithm</b><br>
            <span style="font-size:24px;color:#00D4AA;font-weight:700">{selected_model}</span><br><br>
            <b>Dataset</b>: {len(df):,} rows<br>
            <b>Test split</b>: {int(test_size*100)}%<br>
            <b>Features</b>: {len(FEATURE_COLUMNS)}
        </div>""", unsafe_allow_html=True)

        do_cv = st.checkbox("Run Cross-Validation (5-fold)", value=True)
        train_btn = st.button("🚀 Train Model", use_container_width=True)

    if train_btn:
        with st.spinner(f"Training {selected_model} …"):
            X_scaled, y, scaler = preprocess_data(df, FEATURE_COLUMNS, TARGET_COLUMN)
            model, X_train, X_test, y_train, y_test = train_model(
                X_scaled, y, selected_model, test_size)
            metrics  = evaluate_model(model, X_test, y_test)
            feat_imp = get_feature_importance(model, FEATURE_COLUMNS)
            save_model(model, scaler, selected_model)

            st.session_state.trained_model  = model
            st.session_state.trained_scaler = scaler
            st.session_state.eval_metrics   = metrics
            st.session_state.model_name     = selected_model
            st.session_state.X_test         = X_test
            st.session_state.y_test         = y_test
            st.session_state.feature_imp    = feat_imp

        st.success(f"✅ {selected_model} trained and saved!")

        if do_cv:
            with st.spinner("Running cross-validation …"):
                cv_results = cross_validate_model(X_scaled, y, selected_model)
            with col_right:
                st.markdown("**Cross-Validation Results (5-fold)**")
                cv_df = pd.DataFrame({
                    "Metric": ["Accuracy", "F1-Score", "ROC-AUC"],
                    "Mean":   [cv_results["accuracy"]["mean"],
                               cv_results["f1"]["mean"],
                               cv_results["roc_auc"]["mean"]],
                    "Std Dev":[cv_results["accuracy"]["std"],
                               cv_results["f1"]["std"],
                               cv_results["roc_auc"]["std"]],
                })
                st.dataframe(cv_df.style.format({"Mean": "{:.4f}", "Std Dev": "{:.4f}"}),
                             use_container_width=True)

    # ── Results ──────────────────────────────────────────────────────────────
    if st.session_state.eval_metrics:
        m   = st.session_state.eval_metrics
        imp = st.session_state.feature_imp

        st.markdown("<div class='section-heading'>Evaluation Results</div>", unsafe_allow_html=True)

        k1, k2, k3, k4, k5 = st.columns(5)
        for col, label, val in zip(
            [k1, k2, k3, k4, k5],
            ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            [m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"]],
        ):
            color = "#00D4AA" if val >= 0.80 else ("#FFC107" if val >= 0.60 else "#E94560")
            col.markdown(f"""<div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value" style="color:{color}">{val*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        tab_roc, tab_cm, tab_pr, tab_fi, tab_mb = st.tabs(
            ["📈 ROC Curve", "🟦 Confusion Matrix", "📉 PR Curve",
             "🎯 Feature Importance", "📊 Metrics Bar"])

        with tab_roc:
            st.plotly_chart(plot_roc_curve(m["fpr"], m["tpr"], m["roc_auc"]),
                            use_container_width=True)
        with tab_cm:
            st.plotly_chart(plot_confusion_matrix(m["confusion_matrix"]),
                            use_container_width=True)
        with tab_pr:
            st.plotly_chart(plot_precision_recall(m["prec_curve"], m["rec_curve"]),
                            use_container_width=True)
        with tab_fi:
            if imp is not None and len(imp) > 0:
                st.plotly_chart(plot_feature_importance(imp), use_container_width=True)
            else:
                st.info("Feature importance not available for this model.")
        with tab_mb:
            st.plotly_chart(plot_metrics_bar(m), use_container_width=True)

        # Gemini insights
        st.markdown("<div class='section-heading'>🤖 AI Model Insights (Gemini)</div>", unsafe_allow_html=True)
        if st.button("Generate AI Insights"):
            with st.spinner("Asking Gemini to interpret the results …"):
                insight = generate_model_insights(m, st.session_state.model_name, len(df))
            st.markdown(f"""<div class="credit-card">{insight}</div>""", unsafe_allow_html=True)
    else:
        st.info("Train a model to see evaluation results.")


# ─────────────────────────────────────────────────────────────────────────────
# # PAGE: Predict
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Predict":
    st.markdown("<div class='section-heading'>Applicant Credit Assessment</div>", unsafe_allow_html=True)

    if not st.session_state.trained_model:
        st.warning("⚠️ Train a model first in **🤖 Train Model**.")
        st.stop()

    st.markdown(f"Using model: **{st.session_state.model_name}**")

    # Input form
    with st.expander("📝 Applicant Financial Profile", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            age              = st.number_input("Age",                           18, 80, 35)
            income           = st.number_input("Annual Income ($)",             10_000, 500_000, 65_000, 1_000)
            employment_years = st.slider("Years Employed",                      0.0, 40.0, 5.0, 0.5)
            debt_amount      = st.number_input("Total Debt ($)",                0, 200_000, 15_000, 500)
        with c2:
            num_credit_accounts      = st.slider("# Credit Accounts",          0, 20, 4)
            credit_utilization_ratio = st.slider("Credit Utilization (%)",      0.0, 1.0, 0.30, 0.01)
            num_late_payments        = st.slider("# Late Payments",             0, 20, 1)
            num_hard_inquiries       = st.slider("# Hard Inquiries",            0, 10, 2)
        with c3:
            loan_amount      = st.number_input("Requested Loan ($)",            1_000, 150_000, 20_000, 500)
            savings_balance  = st.number_input("Savings Balance ($)",           0, 300_000, 8_000, 500)
            monthly_expenses = st.number_input("Monthly Expenses ($)",          500, 20_000, 2_500, 100)

    loan_to_income_ratio = loan_amount / max(income, 1)

    input_data = {
        "age":                    age,
        "income":                 income,
        "employment_years":       employment_years,
        "debt_amount":            debt_amount,
        "num_credit_accounts":    num_credit_accounts,
        "credit_utilization_ratio": credit_utilization_ratio,
        "num_late_payments":      num_late_payments,
        "num_hard_inquiries":     num_hard_inquiries,
        "loan_amount":            loan_amount,
        "loan_to_income_ratio":   loan_to_income_ratio,
        "savings_balance":        savings_balance,
        "monthly_expenses":       monthly_expenses,
    }

    predict_btn = st.button("⚡ Run Credit Assessment", use_container_width=False)

    if predict_btn:
        with st.spinner("Analysing applicant profile …"):
            try:
                # Convert features to DataFrame ensuring matching feature order
                import pandas as pd
                df_input = pd.DataFrame([input_data])[FEATURE_COLUMNS]
                
                # Transform data via your pre-trained pipeline scaler
                scaled_input = st.session_state.trained_scaler.transform(df_input)
                
                # Get mathematical probabilities rather than a flat binary 0 or 1
                probabilities = st.session_state.trained_model.predict_proba(scaled_input)
                prob_value = float(probabilities[0][1]) # True risk probability
                
                # Calibrate credit metric mappings dynamically from probability
                is_creditworthy = bool(prob_value >= 0.5)
                calculated_score = int(300 + (prob_value * (850 - 300)))
                
                if prob_value >= 0.8:
                    derived_risk = "Very Low Risk"
                elif prob_value >= 0.6:
                    derived_risk = "Low Risk"
                elif prob_value >= 0.4:
                    derived_risk = "Medium Risk"
                else:
                    derived_risk = "High Risk"
                
                result = {
                    "creditworthy": is_creditworthy,
                    "probability": prob_value,
                    "credit_score": calculated_score,
                    "risk_level": derived_risk
                }
                st.session_state.last_prediction = (input_data, result)
            except Exception as pipeline_error:
                st.error(f"Prediction Pipeline Error: {pipeline_error}")
        time.sleep(0.3)

    if st.session_state.last_prediction:
        inp, res = st.session_state.last_prediction

        st.markdown("---")
        c_verdict, c_gauge, c_prob = st.columns([2, 2, 2])

        with c_verdict:
            verdict_class = "verdict-approved" if res["creditworthy"] else "verdict-declined"
            verdict_text  = "✅ APPROVED"   if res["creditworthy"] else "❌ DECLINED"
            band, band_color = score_to_band(res["credit_score"])
            st.markdown(f"""
            <div class="credit-card" style="text-align:center">
              <div class="{verdict_class}">{verdict_text}</div>
              <br>
              <div style="font-size:14px;color:var(--muted)">Risk Level</div>
              <div style="font-size:20px;font-weight:700;color:#fff">{res['risk_level']}</div>
              <br>
              <div style="font-size:14px;color:var(--muted)">Credit Band</div>
              <div style="font-size:20px;font-weight:700;color:{band_color}">{band}</div>
            </div>""", unsafe_allow_html=True)

        with c_gauge:
            st.markdown("**Estimated Credit Score**")
            st.plotly_chart(plot_credit_gauge(res["credit_score"]), use_container_width=True)

        with c_prob:
            st.plotly_chart(plot_prob_bar(res["probability"]), use_container_width=True)

        # Feature importance for this prediction
        if st.session_state.feature_imp is not None:
            top_features = list(st.session_state.feature_imp.head(5).index)
        else:
            top_features = ["credit_utilization_ratio", "num_late_payments",
                            "income", "debt_amount", "loan_to_income_ratio"]

        # Gemini explanation
        st.markdown("<div class='section-heading'>🤖 AI Credit Explanation (Gemini)</div>", unsafe_allow_html=True)
        if st.button("📄 Generate Full AI Explanation"):
            with st.spinner("Generating personalised credit explanation …"):
                explanation = explain_prediction(inp, res, top_features)
            st.markdown(f"""<div class="credit-card">{explanation}</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: AI Assistant
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💬 AI Assistant":
    st.markdown("<div class='section-heading'>CreditIQ AI Assistant (Gemini)</div>", unsafe_allow_html=True)
    st.caption("Ask anything about credit scoring, financial risk, or model performance.")

    # Chat history
    for role, msg in st.session_state.chat_history:
        css_class = "chat-user" if role == "user" else "chat-ai"
        icon      = "🧑" if role == "user" else "🤖"
        st.markdown(f'<div class="{css_class}"><b>{icon}</b> {msg}</div>',
                    unsafe_allow_html=True)

    # Quick prompts
    st.markdown("**Quick Prompts:**")
    quick_cols = st.columns(3)
    quick_qs   = [
        "What is credit utilization ratio?",
        "How can I improve my credit score?",
        "Explain ROC-AUC in simple terms.",
        "What factors hurt a credit score most?",
        "What is the difference between precision and recall?",
        "How does Random Forest work?",
    ]
    for i, col in enumerate(quick_cols):
        with col:
            for j in range(2):
                idx = i * 2 + j
                if idx < len(quick_qs):
                    if st.button(quick_qs[idx], key=f"quick_{idx}"):
                        q = quick_qs[idx]
                        st.session_state.chat_history.append(("user", q))
                        with st.spinner("Thinking …"):
                            ans = answer_credit_question(q)
                        st.session_state.chat_history.append(("assistant", ans))
                        st.rerun()

    # Free-text input
    user_q = st.chat_input("Type your question …")
    if user_q:
        st.session_state.chat_history.append(("user", user_q))
        context = ""
        if st.session_state.eval_metrics:
            m = st.session_state.eval_metrics
            context = (f"Trained model: {st.session_state.model_name}. "
                       f"Accuracy={m['accuracy']:.2%}, ROC-AUC={m['roc_auc']:.4f}.")
        with st.spinner("Gemini is thinking …"):
            ans = answer_credit_question(user_q, context)
        st.session_state.chat_history.append(("assistant", ans))
        st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()
