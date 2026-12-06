"""Live SHAP explanations (TreeExplainer on XGBoost) + global SHAP/LIME importance."""
from __future__ import annotations

import numpy as np

LABELS = {
    'URLSimilarityIndex': 'Similarity to known legitimate sites', 'TLDLegitimateProb': 'TLD trust score',
    'IsHTTPS': 'Uses HTTPS', 'HasTitle': 'Page has a title', 'HasCopyrightInfo': 'Copyright notice',
    'HasSocialNet': 'Social-media links', 'HasFavicon': 'Favicon present', 'Robots': 'Robots meta tag',
    'IsResponsive': 'Responsive layout', 'HasDescription': 'Meta description',
    'IsDomainIP': 'Domain is a raw IP', 'NoOfURLRedirect': 'Redirects followed', 'NoOfiFrame': 'iFrames on page',
    'HasExternalFormSubmit': 'Form posts to another domain', 'HasHiddenFields': 'Hidden form fields',
    'HasPasswordField': 'Password field', 'NoOfEmptyRef': 'Empty / dead links', 'URLLength': 'URL length',
    'DomainLength': 'Domain length', 'SpacialCharRatioInURL': 'Special-character ratio',
    'DegitRatioInURL': 'Digit ratio in URL', 'LetterRatioInURL': 'Letter ratio in URL',
    'NoOfSubDomain': 'Sub-domain count', 'LineOfCode': 'Page size (lines of HTML)',
    'NoOfExternalRef': 'Links to other domains', 'NoOfSelfRef': 'Internal links', 'NoOfImage': 'Images',
    'NoOfJS': 'JavaScript files', 'NoOfCSS': 'CSS files', 'DomainTitleMatchScore': 'Domain ↔ title match',
    'HasObfuscation': 'URL obfuscation', 'CharContinuationRate': 'Character continuity',
    'URLCharProb': 'URL character likelihood', 'LargestLineLength': 'Longest HTML line',
    'HasSubmitButton': 'Submit button', 'NoOfPopup': 'Pop-ups',
}


class Explainer:
    def __init__(self, hub):
        self.hub = hub
        self.tree = None
        if hub.xgb is not None:
            import shap
            self.tree = shap.TreeExplainer(hub.xgb)

    def local(self, X: np.ndarray, raw: dict, top: int = 10) -> list[dict]:
        """SHAP values are for class 1 (legitimate); we flip the sign so + = pushes toward phishing."""
        if self.tree is None:
            return []
        sv = np.asarray(self.tree.shap_values(X)).reshape(-1)
        risk = -sv
        order = np.argsort(-np.abs(risk))[:top]
        peak = float(np.abs(risk[order]).max()) or 1.0
        return [{"feature": self.hub.features[i], "label": LABELS.get(self.hub.features[i], self.hub.features[i]),
                 "value": round(float(raw[self.hub.features[i]]), 3), "impact": round(float(risk[i]), 4),
                 "strength": round(abs(float(risk[i])) / peak, 3),
                 "direction": "phishing" if risk[i] > 0 else "legitimate"} for i in order]

    def global_importance(self, top: int = 10) -> dict:
        feats = self.hub.features

        def top_of(d):
            v = np.asarray(d.get("XGBoost", next(iter(d.values())))).reshape(-1)
            idx = np.argsort(-v)[:top]
            m = float(v[idx].max()) or 1.0
            return [{"label": LABELS.get(feats[i], feats[i]), "value": round(float(v[i]) / m, 3)} for i in idx]
        return {"shap": top_of(self.hub.shap_global), "lime": top_of(self.hub.lime_global)}
