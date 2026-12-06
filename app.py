"""PhishLens – Flask entry point.   Run:  python app.py   →  http://127.0.0.1:5000"""
import json
import logging

from flask import Flask, jsonify, render_template, request

from phishlens import __version__, config
from phishlens.explain import Explainer
from phishlens.features import is_known
from phishlens.models import ModelHub
from phishlens.security import normalize_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def create_app(hub=None) -> Flask:
    app = Flask(__name__)
    hub = hub or ModelHub()
    explainer = Explainer(hub)
    examples = json.loads((config.DATA_DIR / "examples.json").read_text())

    try:
        from flask_limiter import Limiter
        from flask_limiter.util import get_remote_address
        limit = Limiter(get_remote_address, app=app, default_limits=[], storage_uri="memory://").limit(config.RATE_LIMIT)
    except ImportError:
        limit = lambda f: f

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", version=__version__, models=list(hub.models), skipped=hub.skipped)

    @app.get("/api/examples")
    def get_examples():
        return jsonify(examples)

    @app.get("/api/insights")
    def insights():
        return jsonify(importance=explainer.global_importance(), metrics=hub.metrics)

    @app.post("/api/analyze")
    @limit
    def analyze():
        body = request.get_json(silent=True) or {}
        try:
            url = normalize_url(body.get("url", ""))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        X, feats = hub.vectorize(url)
        results = hub.predict(X)
        if not results:
            return jsonify(error="No models available."), 503
        notes = ["Based on the domain name only. The page itself is never opened, so a clean-looking domain "
                 "does not guarantee a safe page."]
        if feats["is_ip"]:
            notes.append("Raw IP addresses are a common phishing trait.")
        ens = hub.ensemble(results)
        known = is_known(url)
        if known:
            if ens["verdict"] != "LEGITIMATE":
                notes.insert(0, f"The models were suspicious of the wording, but the registered domain '{known}' is on "
                                "the known-legitimate list, so it is treated as legitimate.")
            ens["verdict"] = "LEGITIMATE"
        return jsonify(url=url, known_domain=known, notes=notes, ensemble=ens, models=results,
                       shap=explainer.shap(X, feats))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
