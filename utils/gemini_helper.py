"""
utils/gemini_helper.py — Gemini AI integration for credit scoring insights
"""
import google.generativeai as genai
from config import GEMINI_API_KEY, GEMINI_MODEL


def _get_client():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in .env")
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(GEMINI_MODEL)


def explain_prediction(input_data: dict, prediction: dict, top_features: list) -> str:
    """Ask Gemini to explain a single credit decision in plain language."""
    try:
        model = _get_client()
        feature_str = "\n".join(
            f"  • {k}: {v:.4f}" if isinstance(v, float) else f"  • {k}: {v}"
            for k, v in input_data.items()
        )
        top_str = "\n".join(f"  {i+1}. {f}" for i, f in enumerate(top_features))

        prompt = f"""
You are a senior credit analyst. Explain the following credit assessment to the applicant 
in clear, empathetic, professional language (3-4 paragraphs).

Applicant Profile:
{feature_str}

Model Decision:
- Creditworthy: {"Yes" if prediction["creditworthy"] else "No"}
- Approval Probability: {prediction["probability"]*100:.1f}%
- Estimated Credit Score: {prediction["credit_score"]}
- Risk Level: {prediction["risk_level"]}

Top Influencing Factors:
{top_str}

Write:
1. A summary of the decision and overall financial profile.
2. Key positive factors supporting the applicant.
3. Areas of concern or improvement (if any).
4. Actionable advice to improve creditworthiness.

Keep the tone professional yet accessible. Do not use jargon.
"""
        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"⚠️ Gemini AI unavailable: {e}"


def generate_model_insights(metrics: dict, model_name: str, dataset_size: int) -> str:
    """Ask Gemini to interpret model performance metrics."""
    try:
        model = _get_client()
        prompt = f"""
You are a machine learning expert specialising in credit risk models. 
Analyse the following model evaluation metrics and provide a concise 2-3 paragraph 
interpretation suitable for a non-technical stakeholder.

Model: {model_name}
Dataset Size: {dataset_size:,} samples
Metrics:
  - Accuracy:  {metrics["accuracy"]*100:.2f}%
  - Precision: {metrics["precision"]*100:.2f}%
  - Recall:    {metrics["recall"]*100:.2f}%
  - F1-Score:  {metrics["f1"]*100:.2f}%
  - ROC-AUC:   {metrics["roc_auc"]:.4f}

Cover:
1. Overall model quality and what the metrics mean in credit risk context.
2. Trade-offs (e.g. precision vs recall) and business implications.
3. Whether this model is suitable for production deployment.
"""
        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"⚠️ Gemini AI unavailable: {e}"


def answer_credit_question(question: str, context: str = "") -> str:
    """General Q&A about credit scoring."""
    try:
        model = _get_client()
        system = (
            "You are CreditIQ Assistant, an expert in credit scoring, financial risk, "
            "and machine learning. Answer clearly and concisely."
        )
        prompt = f"{system}\n\nContext: {context}\n\nUser question: {question}"
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"⚠️ Gemini AI unavailable: {e}"
