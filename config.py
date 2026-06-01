"""
config.py — Central configuration for CreditIQ
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── App ──────────────────────────────────────────────────────────────────────
APP_TITLE   = os.getenv("APP_TITLE", "CreditIQ - Credit Scoring Intelligence")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
DEBUG       = os.getenv("DEBUG", "False").lower() == "true"

# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_PATH = os.path.join(BASE_DIR, os.getenv("MODEL_SAVE_PATH", "models/saved_models/"))
DATA_PATH       = os.path.join(BASE_DIR, os.getenv("DATA_PATH", "data/"))

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(DATA_PATH,       exist_ok=True)

# ── ML Models ─────────────────────────────────────────────────────────────────
AVAILABLE_MODELS = {
    "Logistic Regression":   "logistic_regression",
    "Decision Tree":         "decision_tree",
    "Random Forest":         "random_forest",
    "XGBoost":               "xgboost",
    "Gradient Boosting":     "gradient_boosting",
}

# ── Feature Definitions ───────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    "age", "income", "employment_years", "debt_amount",
    "num_credit_accounts", "credit_utilization_ratio",
    "num_late_payments", "num_hard_inquiries",
    "loan_amount", "loan_to_income_ratio",
    "savings_balance", "monthly_expenses",
]

TARGET_COLUMN = "creditworthy"

CREDIT_SCORE_THRESHOLDS = {
    "Excellent":  (800, 850),
    "Very Good":  (740, 799),
    "Good":       (670, 739),
    "Fair":       (580, 669),
    "Poor":       (300, 579),
}

# ── UI theme colours (for reference in app.py) ────────────────────────────────
THEME = {
    "primary":    "#00D4AA",
    "secondary":  "#1A1A2E",
    "accent":     "#E94560",
    "bg":         "#0F0F1A",
    "card":       "#16213E",
    "text":       "#E0E0E0",
}
