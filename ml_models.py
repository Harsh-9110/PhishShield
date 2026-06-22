"""Deterministic phishing-risk scoring for serverless deployments.

The public result keys are kept for compatibility with the existing templates.
Each score is an independent group of observable signals, not a trained model.
"""


def _clamp(value):
    return max(0.01, min(0.99, float(value)))


def _result(risk_score):
    risk_score = _clamp(risk_score)
    is_phishing = risk_score >= 0.5
    return {
        "prediction": int(is_phishing),
        "confidence": risk_score if is_phishing else 1 - risk_score,
        "is_phishing": is_phishing,
        "risk_score": risk_score,
    }


def predict_phishing(features_or_models, features=None):
    """Score URL, domain, and page-content signals.

    The optional second argument supports the previous ``predict_phishing(models,
    features)`` call shape while deployments use the feature dictionary directly.
    """
    values = features if isinstance(features, dict) else features_or_models

    url_risk = 0.06
    url_risk += 0.20 if not values.get("has_https") else 0
    url_risk += 0.34 if values.get("has_ip") else 0
    url_risk += min(values.get("suspicious_keywords_count", 0) * 0.09, 0.27)
    url_risk += 0.16 if values.get("url_length", 0) > 75 else 0
    url_risk += 0.10 if values.get("url_length", 0) > 120 else 0
    url_risk += 0.18 if values.get("has_at_symbol") else 0
    url_risk += 0.12 if values.get("is_shortener") else 0

    domain_risk = 0.05
    domain_risk += 0.35 if values.get("has_ip") else 0
    domain_risk += 0.28 if values.get("suspicious_tld") else 0
    domain_risk += 0.17 if values.get("subdomain_count", 0) >= 3 else 0
    domain_risk += 0.12 if values.get("hostname_length", 0) > 45 else 0
    domain_risk += 0.16 if values.get("has_punycode") else 0
    domain_risk += min(values.get("hyphen_count", 0) * 0.05, 0.15)
    domain_risk += min(values.get("numeric_chars_in_domain", 0) * 0.025, 0.15)

    content_risk = (url_risk + domain_risk) * 0.18
    content_risk += 0.22 if values.get("has_password_field") else 0
    content_risk += 0.17 if values.get("has_login_form") else 0
    content_risk += 0.16 if values.get("has_suspicious_html") else 0
    content_risk += 0.12 if values.get("has_meta_redirect") else 0
    content_risk += 0.10 if values.get("has_popup_window") else 0
    content_risk += min(values.get("suspicious_content_words", 0) * 0.04, 0.20)

    return {
        "decision_tree": _result(url_risk),
        "random_forest": _result(domain_risk),
        "xgboost": _result(content_risk),
    }


def train_models(_x=None, _y=None):
    """Compatibility shim: scoring is deterministic and needs no cold-start training."""
    return {"models": {}, "metrics": {}, "feature_names": []}
