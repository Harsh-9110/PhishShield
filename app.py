import logging
import os
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
from werkzeug.middleware.proxy_fix import ProxyFix

from feature_extraction import extract_features_from_url
from ml_models import predict_phishing
from utils import is_valid_url, normalize_url


logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


db = SQLAlchemy(model_class=Base)
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "local-development-only-change-me")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)


def _database_url():
    database_url = os.environ.get("DATABASE_URL")
    if database_url and database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql://", 1)
    if database_url:
        return database_url
    if os.environ.get("VERCEL"):
        return "sqlite:////tmp/phishguard.db"
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    return "sqlite:///phishing.db"


app.config.update(
    SQLALCHEMY_DATABASE_URI=_database_url(),
    SQLALCHEMY_ENGINE_OPTIONS={"pool_pre_ping": True},
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    MAX_CONTENT_LENGTH=16 * 1024,
)
db.init_app(app)

database_available = True
with app.app_context():
    try:
        import models

        db.create_all()
    except Exception:
        database_available = False
        logger.exception("History storage is unavailable; URL analysis will still work")


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/analyze")
def analyze():
    url = normalize_url(request.form.get("url", ""))
    if not url:
        flash("Please enter a URL", "danger")
        return redirect(url_for("index"))
    if not is_valid_url(url):
        flash("Enter a public HTTP or HTTPS website URL.", "danger")
        return redirect(url_for("index"))

    try:
        _, feature_dict = extract_features_from_url(url)
        results = predict_phishing(feature_dict)
        predictions = [result["prediction"] for result in results.values()]
        is_phishing = predictions.count(1) > predictions.count(0)
        top_features = sorted(
            feature_dict.items(), key=lambda item: abs(float(item[1])), reverse=True
        )[:8]
        max_feature_value = max((abs(float(value)) for _, value in top_features), default=1)

        if database_available:
            try:
                check_result = models.CheckResult(
                    url=url,
                    dt_prediction=results["decision_tree"]["prediction"],
                    rf_prediction=results["random_forest"]["prediction"],
                    xgb_prediction=results["xgboost"]["prediction"],
                    dt_confidence=results["decision_tree"]["confidence"],
                    rf_confidence=results["random_forest"]["confidence"],
                    xgb_confidence=results["xgboost"]["confidence"],
                )
                db.session.add(check_result)
                db.session.commit()
            except Exception:
                db.session.rollback()
                logger.exception("Could not save analysis history")

        return render_template(
            "results.html",
            url=url,
            results=results,
            is_phishing=is_phishing,
            feature_dict=feature_dict,
            top_features=top_features,
            max_feature_value=max_feature_value,
        )
    except Exception:
        logger.exception("URL analysis failed")
        flash("The website could not be analyzed. Please try another URL.", "danger")
        return redirect(url_for("index"))


@app.get("/results")
def results():
    return redirect(url_for("index"))


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/history")
def history():
    check_results = []
    if database_available:
        try:
            check_results = (
                models.CheckResult.query.order_by(models.CheckResult.timestamp.desc())
                .limit(10)
                .all()
            )
        except Exception:
            logger.exception("Could not load analysis history")
    return render_template(
        "history.html",
        check_results=check_results,
        history_is_persistent=bool(os.environ.get("DATABASE_URL")),
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=True)
