"""Model hub: loads the six trained models and predicts P(phishing).

Dataset encoding: label 0 = phishing, 1 = legitimate  ->  P(phishing) = predict_proba(...)[:, 0].
"""
from __future__ import annotations

import json
import logging
import warnings

import joblib
import numpy as np

from . import config
from .features import FEATURES, lexical

warnings.filterwarnings("ignore")
log = logging.getLogger("phishlens")

MODELS = {"Random Forest": ("rf", "ML"), "XGBoost": ("xgb", "ML"), "LightGBM": ("lgb", "ML"),
          "Logistic Regression": ("lr", "ML"), "KNN": ("knn", "ML"), "Neural Net (MLP)": ("mlp", "DL")}


class ModelHub:
    def __init__(self):
        md = config.MODEL_DIR
        self.features = json.loads((md / "feature_names.json").read_text())
        assert self.features == FEATURES, "Model/feature mismatch – retrain with scripts/train.py"
        self.metrics = json.loads((md / "metrics.json").read_text())
        self.global_importance = json.loads((md / "global_importance.json").read_text())
        self.models, self.skipped = {}, {}
        for name, (key, family) in MODELS.items():
            try:
                self.models[name] = (family, joblib.load(md / f"model_{key}.pkl"), key)
            except Exception as e:
                self.skipped[name] = str(e)[:120]
        self.xgb = self.models["XGBoost"][1] if "XGBoost" in self.models else None
        log.info("Loaded %d models; skipped: %s", len(self.models), list(self.skipped) or "none")

    def vectorize(self, url: str):
        feats = lexical(url)
        return np.array([[float(feats[f]) for f in self.features]]), feats

    def predict(self, X: np.ndarray) -> list[dict]:
        out = []
        for name, (family, mdl, key) in self.models.items():
            try:
                p = float(mdl.predict_proba(X)[0][0])
                out.append({"name": name, "family": family, "p_phishing": round(p, 4),
                            "verdict": "PHISHING" if p > 0.5 else "LEGITIMATE",
                            "holdout_f1": self.metrics.get(key, {}).get("f1_phishing")})
            except Exception as e:
                log.warning("%s failed: %s", name, e)
        return out

    @staticmethod
    def ensemble(results: list[dict]) -> dict:
        ph = sum(r["verdict"] == "PHISHING" for r in results)
        total = len(results)
        risk = float(np.mean([r["p_phishing"] for r in results])) * 100 if total else 50.0
        verdict = "PHISHING" if risk >= 60 else "LEGITIMATE" if risk <= 40 else "UNCERTAIN"
        return {"verdict": verdict, "risk_score": round(risk, 1), "phishing_votes": ph,
                "legitimate_votes": total - ph, "total": total}
