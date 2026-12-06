"""Live SHAP explanations (TreeExplainer on XGBoost) + global importance."""
from __future__ import annotations

import numpy as np

LABELS = {
    'host_len': 'Domain length', 'label_len': 'Main domain-name length', 'n_dots': 'Dots in domain',
    'n_sub': 'Number of sub-domains', 'is_ip': 'Domain is a raw IP address', 'https': 'Uses HTTPS',
    'hyph_host': 'Hyphens in domain', 'dig_host': 'Digits in domain', 'dig_ratio_host': 'Digit ratio in domain',
    'ent_host': 'Randomness of domain name', 'tld_len': 'TLD length', 'tld_prob': 'TLD trust score',
    'kw_host': 'Scam keywords in domain', 'brand_in_sub': 'Brand name used as sub-domain',
    'brand_other': 'Brand name inside unrelated domain', 'puny': 'Punycode (xn--) domain',
    'nonstd_port': 'Non-standard port', 'long_token': 'Longest word in domain', 'n_tokens': 'Word parts in domain',
    'has_at': "'@' in URL",
}


class Explainer:
    def __init__(self, hub):
        self.hub = hub
        self.tree = None
        if hub.xgb is not None:
            import shap
            self.tree = shap.TreeExplainer(hub.xgb)

    def shap(self, X: np.ndarray, feats: dict, top: int = 8) -> list[dict]:
        """SHAP values are for class 1 (legitimate); sign is flipped so + means 'pushes toward phishing'."""
        if self.tree is None:
            return []
        risk = -np.asarray(self.tree.shap_values(X)).reshape(-1)
        order = np.argsort(-np.abs(risk))[:top]
        peak = float(np.abs(risk[order]).max()) or 1.0
        return [{"feature": self.hub.features[i], "label": LABELS[self.hub.features[i]],
                 "value": round(float(feats[self.hub.features[i]]), 3), "impact": round(float(risk[i]), 3),
                 "strength": round(abs(float(risk[i])) / peak, 3),
                 "direction": "phishing" if risk[i] > 0 else "legitimate"} for i in order]

    def global_importance(self, top: int = 10) -> list[dict]:
        items = sorted(self.hub.global_importance.items(), key=lambda kv: -kv[1])[:top]
        peak = items[0][1] or 1.0
        return [{"label": LABELS[k], "value": round(v / peak, 3)} for k, v in items]
