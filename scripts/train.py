"""
Train all PhishLens models from the PhiUSIIL dataset.

    python scripts/train.py path/to/PhiUSIIL_Phishing_URL_Dataset.csv

Outputs (models/, data/): model_*.pkl, feature_names.json, metrics.json, global_importance.json,
data/tld_stats.json, data/examples.json
Label convention (dataset): 0 = phishing, 1 = legitimate.
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from phishlens.features import FEATURES, lexical  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42


def main(csv_path: str):
    df = pd.read_csv(csv_path, encoding="utf-8-sig", usecols=["URL", "label"])
    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df.label)
    tr, te = df.loc[tr_idx], df.loc[te_idx]

    # TLD target encoding learned from the TRAIN split only (smoothed) – no test leakage
    tlds = tr.URL.str.extract(r"^(?:https?://)?[^/:?#]*?\.([a-z0-9\-]+)(?::\d+)?(?:[/?#]|$)", expand=False).str.lower()
    prior = float(tr.label.mean()); m = 20
    g = pd.DataFrame({"t": tlds, "y": tr.label}).groupby("t").y.agg(["sum", "count"])
    table = ((g["sum"] + m * prior) / (g["count"] + m)).round(5).to_dict()
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "tld_stats.json").write_text(json.dumps({"prior": round(prior, 5), "table": table}))

    feat = lambda urls: pd.DataFrame([lexical(u, table, prior) for u in urls])[FEATURES].values.astype(float)
    Xtr, Xte = feat(tr.URL), feat(te.URL)
    ytr, yte = tr.label.values, te.label.values
    print("features:", Xtr.shape, Xte.shape)

    knn_idx = np.random.RandomState(SEED).choice(len(Xtr), 40000, replace=False)
    models = {
        "rf": RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "xgb": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=-1, eval_metric="logloss", random_state=SEED),
        "lgb": LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.1, verbose=-1, random_state=SEED),
        "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), early_stopping=True, max_iter=80, random_state=SEED)),
    }
    metrics, probs = {}, []
    for k, mdl in models.items():
        Xf, yf = (Xtr[knn_idx], ytr[knn_idx]) if k == "knn" else (Xtr, ytr)
        mdl.fit(Xf, yf)
        p_legit = mdl.predict_proba(Xte)[:, 1]; probs.append(p_legit)
        pred = (p_legit > 0.5).astype(int)
        metrics[k] = {"accuracy": accuracy_score(yte, pred), "precision_phishing": precision_score(yte, pred, pos_label=0),
                      "recall_phishing": recall_score(yte, pred, pos_label=0), "f1_phishing": f1_score(yte, pred, pos_label=0),
                      "roc_auc": roc_auc_score(yte, p_legit)}
        print(k, {a: round(b, 4) for a, b in metrics[k].items()})
        joblib.dump(mdl, ROOT / "models" / f"model_{k}.pkl", compress=3)
    ens = (np.mean(probs, axis=0) > 0.5).astype(int)
    metrics["ensemble"] = {"accuracy": accuracy_score(yte, ens), "f1_phishing": f1_score(yte, ens, pos_label=0),
                           "recall_phishing": recall_score(yte, ens, pos_label=0), "precision_phishing": precision_score(yte, ens, pos_label=0)}
    print("ensemble", {a: round(b, 4) for a, b in metrics["ensemble"].items()})
    metrics = {k: {a: round(float(b), 4) for a, b in v.items()} for k, v in metrics.items()}
    metrics["_meta"] = {"train": int(len(Xtr)), "test": int(len(Xte)), "features": len(FEATURES)}
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (ROOT / "models" / "feature_names.json").write_text(json.dumps(FEATURES))

    # Explainability artefacts
    sv = shap.TreeExplainer(models["xgb"]).shap_values(Xte[np.random.RandomState(SEED).choice(len(Xte), 3000, replace=False)])
    (ROOT / "models" / "global_importance.json").write_text(json.dumps(dict(zip(FEATURES, np.abs(sv).mean(0).round(5).tolist()))))


    # Example chips: 3 random held-out phishing URLs (dataset) + 3 well-known legit sites
    ph = te[te.label == 0].sample(3, random_state=SEED).URL.tolist()
    (ROOT / "data" / "examples.json").write_text(json.dumps(
        [{"url": u, "kind": "phishing"} for u in ph] +
        [{"url": u, "kind": "legit"} for u in ("https://www.wikipedia.org", "https://github.com", "https://www.paypal.com")], indent=1))
    print("done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PhiUSIIL_Phishing_URL_Dataset.csv")
