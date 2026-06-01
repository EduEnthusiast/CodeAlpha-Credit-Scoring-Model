# 💳 CreditIQ — AI-Powered Credit Scoring Platform

A production-grade credit scoring application built with **Streamlit**, **scikit-learn**, and **Google Gemini AI**.

---

## 📁 Project Structure

```
credit_scoring/
├── app.py                        # Main Streamlit application
├── config.py                     # Central configuration
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables (API keys, paths)
├── .streamlit/
│   └── config.toml               # Streamlit theme & server config
├── models/
│   ├── __init__.py
│   ├── trainer.py                # ML training, evaluation, persistence
│   └── saved_models/             # Auto-created; stores trained .joblib files
├── utils/
│   ├── __init__.py
│   ├── data_generator.py         # Synthetic credit dataset generator
│   ├── feature_engineering.py    # Feature derivation & labelling
│   ├── visualizations.py         # All Plotly chart builders
│   └── gemini_helper.py          # Google Gemini AI integration
└── data/                         # Auto-created; for uploaded datasets
```

---

## ⚙️ Setup

### 1. Clone / unzip

```bash
unzip credit_scoring.zip
cd credit_scoring
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Edit `.env` and replace the placeholder:

```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Get a free key at: https://aistudio.google.com/app/apikey

### 5. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🚀 Features

| Page | Description |
|---|---|
| 🏠 Overview | KPI dashboard, architecture summary |
| 📊 Data Explorer | Generate synthetic data, distributions, correlations |
| 🤖 Train Model | 5 algorithms, cross-validation, ROC/PR/CM charts |
| 🔍 Predict | Real-time credit assessment with Gemini explanation |
| 💬 AI Assistant | Gemini-powered Q&A chatbot |

## 🤖 ML Algorithms

- Logistic Regression
- Decision Tree
- Random Forest *(recommended)*
- Gradient Boosting
- XGBoost

## 📊 Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score
- ROC-AUC with curve visualization
- Precision-Recall curve
- Confusion matrix
- 5-fold stratified cross-validation
- Feature importance (tree models) / coefficient magnitude (linear)

---

## 🔑 Environment Variables

| Variable | Description | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key | *(required)* |
| `APP_TITLE` | Application title | CreditIQ |
| `DEBUG` | Debug mode | False |
| `MODEL_SAVE_PATH` | Where trained models are saved | `models/saved_models/` |
| `DATA_PATH` | Data directory | `data/` |
