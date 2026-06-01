"""
utils/data_generator.py — Synthetic credit dataset generator
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def generate_credit_dataset(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic credit scoring dataset."""
    rng = np.random.default_rng(random_state)

    age                    = rng.integers(18, 75, n_samples).astype(float)
    income                 = rng.lognormal(mean=10.8, sigma=0.6, size=n_samples).clip(15_000, 500_000)
    employment_years       = (rng.beta(2, 1, n_samples) * 40).clip(0, 40)
    debt_amount            = rng.lognormal(mean=9.5, sigma=0.8, size=n_samples).clip(0, 200_000)
    num_credit_accounts    = rng.integers(0, 20, n_samples).astype(float)
    credit_utilization_ratio = rng.beta(2, 5, n_samples)          # skewed low is good
    num_late_payments      = rng.negative_binomial(1, 0.7, n_samples).astype(float)
    num_hard_inquiries     = rng.integers(0, 10, n_samples).astype(float)
    loan_amount            = rng.lognormal(mean=10.0, sigma=0.7, size=n_samples).clip(1_000, 150_000)
    savings_balance        = rng.lognormal(mean=9.0, sigma=1.0, size=n_samples).clip(0, 300_000)
    monthly_expenses       = (income / 12 * rng.uniform(0.3, 0.9, n_samples)).clip(500, 20_000)
    loan_to_income_ratio   = (loan_amount / income).clip(0, 5)

    # Deterministic credit score (300–850)
    score = (
        850
        - 0.5  * np.maximum(0, 30 - age)
        - 0.00008 * np.maximum(0, 60_000 - income)
        - 1.5  * num_late_payments
        - 80   * credit_utilization_ratio
        - 5    * num_hard_inquiries
        + 0.5  * employment_years
        + 0.0001 * savings_balance
        - 60   * loan_to_income_ratio
        + 2    * num_credit_accounts.clip(0, 8)
        + rng.normal(0, 25, n_samples)
    ).clip(300, 850)

    creditworthy = (score >= 670).astype(int)

    df = pd.DataFrame({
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
        "credit_score":           score.round(0),
        "creditworthy":           creditworthy,
    })

    return df


def preprocess_data(df: pd.DataFrame, feature_cols: list, target_col: str):
    """Split into X / y and scale features."""
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    return X_scaled, y, scaler
