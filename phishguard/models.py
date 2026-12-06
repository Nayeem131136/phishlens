"""Model hub: loads 5 classical-ML + 3 deep-learning models and predicts P(phishing).

Dataset encoding (PhiUSIIL): label 0 = PHISHING, label 1 = LEGITIMATE,
so ``predict_proba(...)[:, 0]`` is the phishing probability.
Models that fail to load are skipped and reported – their outputs are never fabricated.
"""
from __future__ import annotations

import logging
import warnings

import joblib
import numpy as np

from . import config

warnings.filterwarnings("ignore")
log = logging.getLogger("phishguard")

ML_FILES = {"Random Forest": "model_rf.pkl", "XGBoost": "model_xgb.pkl", "LightGBM": "model_lgb.pkl",
            "Logistic Regression": "model_lr.pkl", "KNN": "model_knn.pkl"}


def _build_torch_nets(n):
    import torch.nn as nn

    class CNN1D(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 32), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(32, 2))

        def forward(self, x):
            return self.net(x.unsqueeze(1))

    class MLPNet(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))

        def forward(self, x):
            return self.net(x)

    return CNN1D(n), MLPNet(n)


class ModelHub:
    def __init__(self):
        md = config.MODEL_DIR
        self.scaler = joblib.load(md / "scaler.pkl")
        self.features = list(joblib.load(md / "feature_names.pkl"))
        self.n = len(self.features)
        self.shap_global = joblib.load(md / "shap_global.pkl")
        self.lime_global = joblib.load(md / "lime_global.pkl")
        self.models: dict[str, tuple[str, callable]] = {}   # name -> (family, fn(X)->P(phish))
        self.skipped: dict[str, str] = {}
        self._load_ml(md)
        self._load_dl(md)
        log.info("Loaded %d models; skipped: %s", len(self.models), list(self.skipped) or "none")

    # ------------------------------------------------------------------ loading
    def _load_ml(self, md):
        for name, fname in ML_FILES.items():
            try:
                m = joblib.load(md / fname)
                self.models[name] = ("ML", lambda X, m=m: float(m.predict_proba(X)[0][0]))
            except Exception as e:
                self.skipped[name] = str(e)[:120]
        self.xgb = joblib.load(md / "model_xgb.pkl") if "XGBoost" in self.models else None

    def _load_dl(self, md):
        try:
            import torch
        except ImportError:
            for k in ("TabNet", "1D-CNN", "MLP"):
                self.skipped[k] = "PyTorch not installed"
            return
        cnn, mlp = _build_torch_nets(self.n)
        for name, net, fname in (("1D-CNN", cnn, "model_cnn.pt"), ("MLP", mlp, "model_mlp.pt")):
            try:
                net.load_state_dict(torch.load(md / fname, map_location="cpu", weights_only=True))
                net.eval()

                def fn(X, net=net):
                    with torch.no_grad():
                        return float(torch.softmax(net(torch.FloatTensor(X)), 1)[0][0])
                self.models[name] = ("DL", fn)
            except Exception as e:
                self.skipped[name] = str(e)[:120]
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
            t = TabNetClassifier()
            t.load_model(str(md / "model_tabnet.zip"))
            self.models["TabNet"] = ("DL", lambda X, t=t: float(t.predict_proba(X)[0][0]))
        except Exception as e:
            self.skipped["TabNet"] = str(e)[:120]

    # --------------------------------------------------------------- inference
    def scale(self, feats: dict) -> np.ndarray:
        raw = np.array([[float(feats[f]) for f in self.features]], dtype=np.float64)
        return self.scaler.transform(raw).astype(np.float32)

    def predict(self, X: np.ndarray) -> list[dict]:
        out = []
        for name, (family, fn) in self.models.items():
            try:
                p = fn(X)
                out.append({"name": name, "family": family, "p_phishing": round(p, 4),
                            "verdict": "PHISHING" if p > 0.5 else "LEGITIMATE"})
            except Exception as e:
                log.warning("%s failed: %s", name, e)
        return out

    @staticmethod
    def ensemble(results: list[dict]) -> dict:
        ph = sum(r["verdict"] == "PHISHING" for r in results)
        total = len(results)
        risk = float(np.mean([r["p_phishing"] for r in results])) if total else 0.5
        return {"verdict": "PHISHING" if ph * 2 > total else "LEGITIMATE", "risk_score": round(risk * 100, 1),
                "phishing_votes": ph, "legitimate_votes": total - ph, "total": total}
