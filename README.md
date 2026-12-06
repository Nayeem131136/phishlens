<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=230&section=header&text=PhishLens&fontSize=76&fontAlignY=36&desc=See%20why%20a%20link%20is%20phishing&descSize=22&descAlignY=58&animation=twinkling&fontColor=ffffff" alt="PhishLens banner" width="100%"/>

<a href="https://github.com/Nayeem131136/phishlens">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3200&pause=900&color=7C8CFF&center=true&vCenter=true&width=640&lines=6+ML+models+vote+on+every+URL;Live+SHAP+shows+WHY+it+is+suspicious;Domain-based%2C+never+opens+the+page;Paste+a+link.+Get+a+verdict+and+the+reasons." alt="Typing animation" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-1F8ACB?style=for-the-badge)
![SHAP](https://img.shields.io/badge/XAI-SHAP-7C8CFF?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-34D399?style=for-the-badge)

**[Quick start](#-quick-start)** · **[How it works](#%EF%B8%8F-how-it-works)** · **[Results](#-results)** · **[API](#-api)** · **[Limitations](#%EF%B8%8F-limitations-please-read)**

</div>

---

<p align="center">
  <img src="docs/screenshot.png" alt="PhishLens screenshot" width="90%"/>
</p>

## ✨ Why PhishLens?

Most phishing detectors give you a verdict and nothing else. **PhishLens shows its work.** Every URL is scored by six models, and SHAP tells you which signals pushed the decision up or down.

<table>
<tr>
<td width="50%" valign="top">

### 🧠 6-model ensemble
Random Forest · XGBoost · LightGBM · Logistic Regression · KNN · Neural Net (MLP). The mean probability sets the risk score.

</td>
<td width="50%" valign="top">

### 🔍 Live explainability
SHAP `TreeExplainer` runs on every request (~20 ms) and shows the exact signals behind the verdict. Global importance is shown too.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🌐 Domain-based and private
Analyses the domain name only (20 signals: TLD trust, scam keywords, brand look-alikes, digits, hyphens…). The page is **never opened**, so there is no SSRF risk and no data leaves your machine.

</td>
<td width="50%" valign="top">

### 🛡️ Built to avoid false alarms
A reputation layer (Chrome UX Report top sites, shared-hosting domains excluded) stops big brands' sub-domains like `accounts.google.com` from being flagged. Returns **Uncertain** when the models disagree.

</td>
</tr>
</table>

**Plus:** an animated, responsive UI (border beam, shimmer button, number ticker, risk gauge), keyboard accessibility and `prefers-reduced-motion` support.

---

## 🚀 Quick start

```bash
git clone https://github.com/Nayeem131136/phishlens.git
cd phishlens

python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                            # → http://127.0.0.1:5000
```

<details>
<summary><b>Retrain the models (optional)</b></summary>

Download the [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) CSV, then:

```bash
pip install pandas
python scripts/train.py path/to/PhiUSIIL_Phishing_URL_Dataset.csv   # ~1-2 min, writes models/ and data/
python scripts/build_known_domains.py                               # refreshes the reputation list
pip install -r requirements-dev.txt && pytest
```

</details>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A([🔗 URL]) --> B[Validate]
    B --> C[20 domain<br/>signals]
    C --> D1[5 ML models]
    C --> D2[Neural net]
    D1 --> E[Mean risk score]
    D2 --> E
    C --> G[SHAP<br/>explanation]
    B --> K{Known<br/>site?}
    E --> H([🎯 Verdict])
    K --> H
    G --> H
```

1. **Extract:** 20 lexical signals from the scheme + host. The path is deliberately ignored (see [Limitations](#%EF%B8%8F-limitations-please-read)).
2. **Predict:** six models output a phishing probability; the mean sets the risk (≥60 phishing, ≤40 legitimate, otherwise uncertain).
3. **Explain:** SHAP attributes the XGBoost prediction to individual signals.

---

## 📈 Results

Held-out test set: **47,159 URLs** (20 % stratified split of the PhiUSIIL dataset; TLD statistics learned on the training split only).

| Model | Accuracy | Precision (phishing) | Recall (phishing) | F1 (phishing) |
|---|:---:|:---:|:---:|:---:|
| Random Forest | 96.3 % | 99.1 % | 92.2 % | 95.5 % |
| XGBoost | 96.3 % | 99.1 % | 92.2 % | 95.5 % |
| LightGBM | 96.5 % | 99.0 % | 92.8 % | 95.8 % |
| Logistic Regression | 94.5 % | 96.7 % | 90.2 % | 93.3 % |
| KNN | 95.7 % | 98.4 % | 91.4 % | 94.8 % |
| Neural Net (MLP) | 95.9 % | 98.7 % | 91.7 % | 95.1 % |
| **Mean ensemble** | **96.2 %** | **99.1 %** | **92.1 %** | **95.4 %** |

> These numbers come from the dataset's own distribution and are optimistic for the open web. As a quick sanity check on 48 hand-written URLs (20 phishing-style, 28 well-known legitimate), 20/20 phishing-style and 26/28 legitimate were classified correctly. That is **not** a benchmark.

---

## 🧩 Project structure

```text
phishlens/
├── app.py                    Flask app factory + REST API
├── phishlens/
│   ├── features.py           20 host-level signals + reputation lookup
│   ├── models.py             ModelHub: loads and runs the 6 models
│   ├── explain.py            live SHAP + global importance
│   ├── security.py           URL validation
│   └── config.py
├── scripts/
│   ├── train.py              trains everything from the dataset CSV
│   └── build_known_domains.py  builds the reputation list (CrUX)
├── models/                   trained models, metrics, SHAP importance
├── data/                     TLD statistics, known domains, examples
├── templates/ static/        animated UI
├── docs/                     screenshot
└── tests/                    pytest suite
```

---

## 🔌 API

| Method | Route | Purpose |
|:---:|---|---|
| `POST` | `/api/analyze` | `{"url": "..."}` → verdict, risk score, per-model probabilities, SHAP |
| `GET` | `/api/examples` | example URLs for the UI |
| `GET` | `/api/insights` | global SHAP importance + held-out metrics |
| `GET` | `/api/health` | loaded / skipped models |

<details>
<summary><b>Example</b></summary>

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"url": "http://paypal-secure-login.verify-account.xyz/signin"}'
```

Rate limit: `PL_RATE_LIMIT` (default `60 per minute`).

</details>

---

## 📊 Dataset and sources

- [PhiUSIIL Phishing URL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset): 235,795 URLs (134,850 legitimate, 100,945 phishing). Prasad & Chandra, *Computers & Security*, 2024. Only the URL and label columns are used.
- Reputation list: [Chrome UX Report top sites](https://github.com/zakird/crux-top-lists) (global top 10,000 origins).

---

## ⚠️ Limitations (please read)

> [!WARNING]
> PhishLens is a research and educational project, not a security product. A "legitimate" verdict does **not** prove a page is safe.

- **Domain only.** The page content is never inspected, so a compromised legitimate site, or a phishing page hosted on a clean-looking domain, can pass. The path is ignored on purpose: the dataset's legitimate URLs are almost all home pages, and models trained on paths wrongly flag normal deep links (news articles, GitHub repos).
- **Dataset bias.** Legitimate samples are mostly popular home pages. Expect false positives on unusual but harmless domains and on legitimate sub-domains outside the reputation list (e.g. `login.microsoftonline.com`; `dev.to` comes out *uncertain*). The HTTPS flag is a strong signal in the data, but modern phishing often uses HTTPS too.
- **Reputation list.** Popularity is not safety. Shared-hosting domains (`sites.google.com`, `github.io`, `web.app`, …) are never trusted, but the list is not exhaustive.
- Metrics are measured on the dataset's own distribution (see [Results](#-results)).

## 🗺️ Roadmap

- [ ] Add page-content features (needs a fresh, self-collected crawl; the dataset's page features proved unreliable)
- [ ] Evaluate on fresh PhishTank / OpenPhish feeds
- [ ] Probability calibration
- [ ] Docker image

---

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

If PhishLens helped you, consider leaving a ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=110&section=footer" width="100%" alt=""/>

</div>
