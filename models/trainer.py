"""
models/trainer.py — Train, evaluate, and persist credit scoring models
"""
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from config import MODEL_SAVE_PATH


# ── Model registry ─────────────────────────────────────────────────────────────
def _get_model(name: str):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=1, random_state=42, n_jobs=-1)
    return models.get(name)


# ── Train ──────────────────────────────────────────────────────────────────────
def train_model(X: pd.DataFrame, y: pd.Series, model_name: str,
                test_size: float = 0.2):
    """Fit a model and return split data + fitted estimator."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42)

    model = _get_model(model_name)
    if model is None:
        raise ValueError(f"Unknown model: {model_name}")

    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


# ── Evaluate ───────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute all evaluation metrics."""
    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

    return {
        "accuracy":         accuracy_score(y_test, y_pred),
        "precision":        precision_score(y_test, y_pred, zero_division=0),
        "recall":           recall_score(y_test, y_pred, zero_division=0),
        "f1":               f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":          roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report":           classification_report(y_test, y_pred, output_dict=True),
        "y_pred":           y_pred,
        "y_prob":           y_prob,
        "fpr":              fpr,
        "tpr":              tpr,
        "prec_curve":       prec_curve,
        "rec_curve":        rec_curve,
    }


# ── Cross-validation ───────────────────────────────────────────────────────────
def cross_validate_model(X: pd.DataFrame, y: pd.Series, model_name: str,
                         cv: int = 5) -> dict:
    model = _get_model(model_name)
    skf   = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    scores = {
        metric: cross_val_score(model, X, y, cv=skf, scoring=metric, n_jobs=-1)
        for metric in ["accuracy", "f1", "roc_auc"]
    }
    return {k: {"mean": v.mean(), "std": v.std(), "values": v} for k, v in scores.items()}


# ── Feature importance ─────────────────────────────────────────────────────────
def get_feature_importance(model, feature_names: list) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    else:
        return pd.Series(dtype=float)
    return pd.Series(imp, index=feature_names).sort_values(ascending=False)


# ── Persist ────────────────────────────────────────────────────────────────────
def save_model(model, scaler, model_name: str) -> str:
    slug = model_name.lower().replace(" ", "_")
    path = os.path.join(MODEL_SAVE_PATH, f"{slug}.joblib")
    joblib.dump({"model": model, "scaler": scaler}, path)
    return path


def load_model(model_name: str):
    slug = model_name.lower().replace(" ", "_")
    path = os.path.join(MODEL_SAVE_PATH, f"{slug}.joblib")
    if not os.path.exists(path):
        return None, None
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"]


# ── Single-applicant prediction ────────────────────────────────────────────────
def predict_single(model, scaler, input_dict: dict, feature_cols: list) -> dict:
    """Transform incoming user features and evaluate via production classifier."""
    # 1. Structure raw data to align with historical column order training matrices
    row        = pd.DataFrame([input_dict])[feature_cols]
    row_scaled = scaler.transform(row)
    
    # 2. Extract probability score for target class 1 (Creditworthy)
    prob          = model.predict_proba(row_scaled)
    prob_positive = float(prob[0][1])

    # 3. Apply standard 0.5 decision boundary to get a clear boolean verdict
    creditworthy = bool(prob_positive >= 0.5)

    # 4. Map the probability smoothly onto a synthetic FICO scale (300-850)
    credit_score = int(300 + (prob_positive * 550))

    return {
        "creditworthy":  creditworthy,
        "probability":   prob_positive,
        "credit_score":  credit_score,
        "risk_level":    _risk_label(prob_positive),
    }


def _risk_label(prob: float) -> str:
    """Determine client risk categorization band from probability."""
    if prob >= 0.80: return "Very Low Risk"
    if prob >= 0.60: return "Low Risk"
    if prob >= 0.40: return "Medium Risk"
    if prob >= 0.20: return "High Risk"
    return "Very High Risk"
