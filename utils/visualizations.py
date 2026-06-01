"""
utils/visualizations.py — Plotly chart builders for CreditIQ
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express       as px
from plotly.subplots        import make_subplots

# ── Palette ────────────────────────────────────────────────────────────────────
BG      = "#0F0F1A"
CARD    = "#16213E"
PRIMARY = "#00D4AA"
ACCENT  = "#E94560"
TEXT    = "#E0E0E0"
GRID    = "#1E2D4A"

BASE_LAYOUT = dict(
    paper_bgcolor=BG, plot_bgcolor=CARD,
    font=dict(color=TEXT, family="DM Sans"),
    xaxis=dict(gridcolor=GRID, zeroline=False),
    yaxis=dict(gridcolor=GRID, zeroline=False),
    margin=dict(l=40, r=20, t=50, b=40),
)


# ── ROC Curve ─────────────────────────────────────────────────────────────────
def plot_roc_curve(fpr, tpr, auc_score: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc_score:.3f})",
        line=dict(color=PRIMARY, width=2.5)))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color=ACCENT, width=1.5, dash="dash")))
    fig.update_layout(**BASE_LAYOUT, title="ROC Curve",
                      xaxis_title="False Positive Rate",
                      yaxis_title="True Positive Rate")
    return fig


# ── Precision-Recall ──────────────────────────────────────────────────────────
def plot_precision_recall(prec, rec) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rec, y=prec, mode="lines", name="PR Curve",
        fill="tozeroy", fillcolor="rgba(0,212,170,0.10)",
        line=dict(color=PRIMARY, width=2.5)))
    fig.update_layout(**BASE_LAYOUT, title="Precision–Recall Curve",
                      xaxis_title="Recall", yaxis_title="Precision")
    return fig


# ── Confusion Matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    labels = [["TN", "FP"], ["FN", "TP"]]
    text   = [[f"<b>{labels[i][j]}</b><br>{cm[i, j]}" for j in range(2)] for i in range(2)]
    
    fig = go.Figure(go.Heatmap(
        z=cm, 
        text=text, 
        texttemplate="%{text}",
        colorscale=[[0, CARD], [1, PRIMARY]],
        showscale=False
    ))
    
    # Apply standard base styles first
    fig.update_layout(**BASE_LAYOUT)
    
    # Safely apply custom overrides for this specific matrix layout
    fig.update_layout(
        title="Confusion Matrix",
        xaxis=dict(title="Predicted Label", tickvals=[0, 1], ticktext=["Negative", "Positive"]),
        yaxis=dict(title="True Label", tickvals=[0, 1], ticktext=["Negative", "Positive"])
    )
    
    return fig


# ── Feature Importance ────────────────────────────────────────────────────────
def plot_feature_importance(importance: pd.Series, top_n: int = 15) -> go.Figure:
    top = importance.head(top_n).sort_values()
    colors = [PRIMARY if v >= top.median() else "#4A90D9" for v in top.values]
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h",
        marker_color=colors, text=[f"{v:.3f}" for v in top.values],
        textposition="outside"))
    fig.update_layout(**BASE_LAYOUT, title=f"Top {top_n} Feature Importances",
                      xaxis_title="Importance", height=420)
    return fig


# ── Score Distribution ────────────────────────────────────────────────────────
def plot_score_distribution(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label, colour in [(1, PRIMARY), (0, ACCENT)]:
        subset = df[df["creditworthy"] == label]["credit_score"]
        fig.add_trace(go.Histogram(
            x=subset, name="Creditworthy" if label else "Not Creditworthy",
            marker_color=colour, opacity=0.75, nbinsx=40))
    fig.update_layout(**BASE_LAYOUT, title="Credit Score Distribution",
                      barmode="overlay", xaxis_title="Credit Score",
                      yaxis_title="Count")
    return fig


# ── Correlation Heatmap ───────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, cols: list) -> go.Figure:
    corr = df[cols].corr().round(2)
    fig  = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0,
        text=corr.values, texttemplate="%{text:.2f}",
        showscale=True))
    layout = {**BASE_LAYOUT, "title": "Feature Correlation Matrix", "height": 560}
    layout["xaxis"] = dict(tickangle=-35, gridcolor=GRID)
    layout["yaxis"] = dict(gridcolor=GRID)
    fig.update_layout(**layout)
    return fig


# ── Metrics Bar ───────────────────────────────────────────────────────────────
def plot_metrics_bar(metrics: dict) -> go.Figure:
    keys   = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    values = [
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"], metrics["roc_auc"],
    ]
    colors = [PRIMARY if v >= 0.8 else ("#FFC107" if v >= 0.6 else ACCENT) for v in values]
    
    fig = go.Figure(go.Bar(
        x=keys, 
        y=values, 
        marker_color=colors,
        text=[f"{v*100:.1f}%" for v in values], 
        textposition="outside"
    ))
    
    # 1. First apply the base styles safely
    fig.update_layout(**BASE_LAYOUT)
    
    # 2. Then apply the custom title and y-axis scale overrides
    fig.update_layout(
        title="Model Performance Metrics",
        yaxis=dict(range=[0, 1.15], tickformat=".0%"),
        showlegend=False
    )
    
    return fig


# ── Credit Gauge ──────────────────────────────────────────────────────────────
def plot_credit_gauge(score: int) -> go.Figure:
    colour = (
        PRIMARY if score >= 740 else
        "#4CAF50" if score >= 670 else
        "#FFC107" if score >= 580 else ACCENT
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        number={"font": {"size": 48, "color": colour}},
        gauge={
            "axis":      {"range": [300, 850], "tickfont": {"color": TEXT}},
            "bar":       {"color": colour, "thickness": 0.3},
            "bgcolor":   CARD,
            "bordercolor": GRID,
            "steps": [
                {"range": [300, 580], "color": "#2A1020"},
                {"range": [580, 670], "color": "#2A2010"},
                {"range": [670, 740], "color": "#102A18"},
                {"range": [740, 850], "color": "#102A2A"},
            ],
            "threshold": {"line": {"color": colour, "width": 3},
                          "thickness": 0.8, "value": score},
        }
    ))
    fig.update_layout(paper_bgcolor=BG, font=dict(color=TEXT),
                      height=280, margin=dict(l=20, r=20, t=30, b=10))
    return fig


# ── Probability Distribution (single prediction) ──────────────────────────────
def plot_prob_bar(prob: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Not Creditworthy", "Creditworthy"],
        y=[1 - prob, prob],
        marker_color=[ACCENT, PRIMARY],
        text=[f"{(1-prob)*100:.1f}%", f"{prob*100:.1f}%"],
        textposition="outside"))
    layout = {**BASE_LAYOUT, "title": "Approval Probability", "height": 300}
    layout["yaxis"] = dict(range=[0, 1.2], tickformat=".0%")
    fig.update_layout(**layout)
    return fig
