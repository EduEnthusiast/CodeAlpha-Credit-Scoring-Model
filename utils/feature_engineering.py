"""
utils/feature_engineering.py — Feature derivation & selection helpers
"""
import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive additional features from raw financial data."""
    df = df.copy()

    # Ratios
    df["debt_to_income"]          = df["debt_amount"] / (df["income"] + 1)
    df["savings_to_income"]       = df["savings_balance"] / (df["income"] + 1)
    df["expense_ratio"]           = df["monthly_expenses"] / (df["income"] / 12 + 1)
    df["net_worth_proxy"]         = df["savings_balance"] - df["debt_amount"]
    df["payment_reliability"]     = 1 / (df["num_late_payments"] + 1)
    df["inquiry_burden"]          = df["num_hard_inquiries"] / (df["num_credit_accounts"] + 1)

    # Interaction features
    df["income_x_employment"]     = df["income"] * df["employment_years"]
    df["utilization_x_accounts"]  = df["credit_utilization_ratio"] * df["num_credit_accounts"]

    return df


def get_feature_importance_labels() -> dict:
    """Human-readable descriptions for each feature."""
    return {
        "age":                      "Applicant Age",
        "income":                   "Annual Income ($)",
        "employment_years":         "Years Employed",
        "debt_amount":              "Total Debt ($)",
        "num_credit_accounts":      "No. of Credit Accounts",
        "credit_utilization_ratio": "Credit Utilization Ratio",
        "num_late_payments":        "Late Payment Count",
        "num_hard_inquiries":       "Hard Credit Inquiries",
        "loan_amount":              "Requested Loan Amount ($)",
        "loan_to_income_ratio":     "Loan-to-Income Ratio",
        "savings_balance":          "Savings Balance ($)",
        "monthly_expenses":         "Monthly Expenses ($)",
        "debt_to_income":           "Debt-to-Income Ratio",
        "savings_to_income":        "Savings-to-Income Ratio",
        "expense_ratio":            "Expense Ratio",
        "net_worth_proxy":          "Net Worth Proxy ($)",
        "payment_reliability":      "Payment Reliability Score",
        "inquiry_burden":           "Inquiry Burden Score",
        "income_x_employment":      "Income × Employment",
        "utilization_x_accounts":   "Utilization × Accounts",
    }


def score_to_band(score: float) -> tuple[str, str]:
    """Map a numeric credit score to a band label and hex colour."""
    bands = [
        (800, "Excellent", "#00D4AA"),
        (740, "Very Good", "#4CAF50"),
        (670, "Good",      "#8BC34A"),
        (580, "Fair",      "#FFC107"),
        (300, "Poor",      "#E94560"),
    ]
    for threshold, label, colour in bands:
        if score >= threshold:
            return label, colour
    return "Poor", "#E94560"
