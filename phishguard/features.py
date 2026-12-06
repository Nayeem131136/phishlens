"""
Feature extraction for the 48 PhiUSIIL features.

* URL-lexical features are computed directly from the URL string.
* Page features (HTML/DOM) are computed by really fetching the page (SSRF-guarded,
  size/time limited, static analysis only – no JavaScript is executed).
* Four dataset-specific scores (URLSimilarityIndex, CharContinuationRate, URLCharProb,
  TLDLegitimateProb) are reconstructed from statistics bundled in ``data/``.
  They are approximations – see README → Limitations.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from urllib.parse import urljoin, urlparse

from . import config
from .security import is_public_host, normalize_url

FEATURES = [
    'URLLength', 'DomainLength', 'IsDomainIP', 'URLSimilarityIndex', 'CharContinuationRate',
    'TLDLegitimateProb', 'URLCharProb', 'TLDLength', 'NoOfSubDomain', 'HasObfuscation',
    'NoOfObfuscatedChar', 'ObfuscationRatio', 'LetterRatioInURL', 'NoOfDegitsInURL',
    'DegitRatioInURL', 'NoOfEqualsInURL', 'NoOfQMarkInURL', 'NoOfAmpersandInURL',
    'NoOfOtherSpecialCharsInURL', 'SpacialCharRatioInURL', 'IsHTTPS', 'LineOfCode',
    'LargestLineLength', 'HasTitle', 'DomainTitleMatchScore', 'HasFavicon', 'Robots',
    'IsResponsive', 'NoOfURLRedirect', 'NoOfSelfRedirect', 'HasDescription', 'NoOfPopup',
    'NoOfiFrame', 'HasExternalFormSubmit', 'HasSocialNet', 'HasSubmitButton', 'HasHiddenFields',
    'HasPasswordField', 'Bank', 'Pay', 'Crypto', 'HasCopyrightInfo', 'NoOfImage', 'NoOfCSS',
    'NoOfJS', 'NoOfSelfRef', 'NoOfEmptyRef', 'NoOfExternalRef',
]
PAGE_FEATURES = FEATURES[FEATURES.index('LineOfCode'):]

_IP_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
_TWO_LEVEL = {'co', 'com', 'org', 'net', 'gov', 'edu', 'ac'}
_SOCIAL = ('facebook.com', 'twitter.com', 'x.com', 'instagram.com', 'linkedin.com', 'youtube.com')
_BRANDS = ('paypal', 'amazon', 'google', 'facebook', 'apple', 'microsoft', 'netflix',
           'instagram', 'linkedin', 'ebay', 'wellsfargo', 'chase', 'dropbox', 'office365')
_BAIT = ('login', 'verify', 'secure', 'account', 'update', 'confirm', 'signin', 'password', 'wallet')


@lru_cache(maxsize=1)
def _tables():
    d = config.DATA_DIR
    with gzip.open(d / 'legit_domains.txt.gz', 'rt') as f:
        legit = set(f.read().split('\n'))
    return (json.loads((d / 'tld_legit_prob.json').read_text()),
            json.loads((d / 'char_prob.json').read_text()), legit)


@dataclass
class Extraction:
    url: str
    features: dict
    page_fetched: bool = False
    known_domain: bool = False
    notes: list = field(default_factory=list)


def registrable_domain(host: str) -> str:
    parts = host.lower().removeprefix('www.').split('.')
    if len(parts) >= 3 and (parts[-2] in _TWO_LEVEL):
        return '.'.join(parts[-3:])
    return '.'.join(parts[-2:]) if len(parts) >= 2 else host


def url_features(url: str) -> dict:
    tld_table, char_prob, legit = _tables()
    p = urlparse(url)
    host = (p.hostname or '').lower()
    n = max(len(url), 1)
    tld = host.rsplit('.', 1)[-1] if '.' in host else ''
    is_ip = int(bool(_IP_RE.match(host)))

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    eq, qm, amp = url.count('='), url.count('?'), url.count('&')
    other = sum(1 for c in url if not c.isalnum() and c not in '=?&')
    obf = len(re.findall(r'%[0-9a-fA-F]{2}', url))

    # --- reconstructed dataset scores -------------------------------------------------
    runs = re.findall(r'[A-Za-z]+|\d+|[^A-Za-z\d]+', url)
    char_cont = sum(len(r) ** 2 for r in runs) / n ** 2
    url_char_prob = sum(char_prob.get(c, 1e-4) for c in url) / n
    tld_prob = tld_table.get(tld, 0.08 if tld else 0.0)
    sub = max(len(host.split('.')) - 2, 0) if not is_ip else 0

    dom = registrable_domain(host)
    if dom in legit:
        similarity = 100.0
    else:  # lexical-risk heuristic in [5, 70]
        low = url.lower()
        risk = (0.25 * (1 - tld_prob) + 0.15 * min(digits / n * 4, 1) + 0.12 * min(sub / 3, 1)
                + 0.12 * (host.count('-') > 1) + 0.2 * any(b in low for b in _BRANDS)
                + 0.1 * any(b in low for b in _BAIT) + 0.2 * is_ip + 0.06 * (len(url) > 75))
        similarity = round(70 - 65 * min(risk, 1), 2)

    f = {
        'URLLength': len(url), 'DomainLength': len(host), 'IsDomainIP': is_ip,
        'URLSimilarityIndex': similarity, 'CharContinuationRate': round(char_cont, 4),
        'TLDLegitimateProb': tld_prob, 'URLCharProb': round(url_char_prob, 5),
        'TLDLength': len(tld), 'NoOfSubDomain': sub, 'HasObfuscation': int(obf > 0),
        'NoOfObfuscatedChar': obf, 'ObfuscationRatio': round(obf / n, 5),
        'LetterRatioInURL': round(letters / n, 5), 'NoOfDegitsInURL': digits,
        'DegitRatioInURL': round(digits / n, 5), 'NoOfEqualsInURL': eq, 'NoOfQMarkInURL': qm,
        'NoOfAmpersandInURL': amp, 'NoOfOtherSpecialCharsInURL': other,
        'SpacialCharRatioInURL': round((eq + qm + amp + other) / n, 5),
        'IsHTTPS': int(p.scheme == 'https'),
    }
    return f


# ----------------------------------------------------------------------------- page --
def _empty_page() -> dict:
    return {k: 0 for k in PAGE_FEATURES}


def fetch_html(url: str):
    """Download a page with manual, validated redirects. Returns (html, final_url, hops, same_host_hops)."""
    import requests
    hops = same = 0
    current = url
    for _ in range(config.FETCH_MAX_REDIRECTS + 1):
        host = urlparse(current).hostname or ''
        if not is_public_host(host):
            raise PermissionError(f'Blocked non-public or unresolvable host: {host or "?"}')
        r = requests.get(current, timeout=config.FETCH_TIMEOUT, allow_redirects=False, stream=True,
                         headers={'User-Agent': config.USER_AGENT}, verify=True)
        if r.is_redirect and r.headers.get('location'):
            nxt = urljoin(current, r.headers['location'])
            hops += 1
            same += int(urlparse(nxt).hostname == urlparse(current).hostname)
            current = normalize_url(nxt)
            r.close()
            continue
        body = b''
        for chunk in r.iter_content(65536):
            body += chunk
            if len(body) > config.FETCH_MAX_BYTES:
                break
        r.close()
        return body.decode(r.encoding or 'utf-8', errors='ignore'), current, hops, same
    raise RuntimeError('Too many redirects')


def page_features(html: str, final_url: str, hops: int, same_hops: int) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    host = (urlparse(final_url).hostname or '').lower()
    text = soup.get_text(' ', strip=True).lower()
    lines = html.splitlines() or ['']
    title = (soup.title.string or '').strip() if soup.title and soup.title.string else ''
    label = registrable_domain(host).split('.')[0]

    selfref = emptyref = extref = 0
    for a in soup.find_all('a'):
        href = (a.get('href') or '').strip()
        if href in ('', '#') or href.lower().startswith('javascript:'):
            emptyref += 1
            continue
        h = urlparse(urljoin(final_url, href)).hostname
        if h and h.lower().removeprefix('www.') != host.removeprefix('www.'):
            extref += 1
        else:
            selfref += 1

    ext_form = 0
    for form in soup.find_all('form'):
        act = form.get('action') or ''
        h = urlparse(urljoin(final_url, act)).hostname
        if h and h.lower().removeprefix('www.') != host.removeprefix('www.'):
            ext_form = 1
    scripts = ' '.join(s.get_text() for s in soup.find_all('script'))
    links = [str(a.get('href', '')).lower() for a in soup.find_all('a')]
    rel = lambda r: soup.find('link', rel=lambda v: v and r in ' '.join(v if isinstance(v, list) else [v]).lower())

    return {
        'LineOfCode': len(lines), 'LargestLineLength': max(len(l) for l in lines),
        'HasTitle': int(bool(title)),
        'DomainTitleMatchScore': round(100 * SequenceMatcher(None, label, title.lower()).ratio(), 2) if title else 0,
        'HasFavicon': int(rel('icon') is not None),
        'Robots': int(soup.find('meta', attrs={'name': re.compile('^robots$', re.I)}) is not None),
        'IsResponsive': int(soup.find('meta', attrs={'name': re.compile('^viewport$', re.I)}) is not None),
        'NoOfURLRedirect': hops, 'NoOfSelfRedirect': same_hops,
        'HasDescription': int(soup.find('meta', attrs={'name': re.compile('^description$', re.I)}) is not None),
        'NoOfPopup': len(re.findall(r'window\.open\(|alert\(', scripts)),
        'NoOfiFrame': len(soup.find_all('iframe')), 'HasExternalFormSubmit': ext_form,
        'HasSocialNet': int(any(s in l for l in links for s in _SOCIAL)),
        'HasSubmitButton': int(bool(soup.select('input[type=submit], button[type=submit], button:not([type])'))),
        'HasHiddenFields': int(bool(soup.select('input[type=hidden]'))),
        'HasPasswordField': int(bool(soup.select('input[type=password]'))),
        'Bank': int(bool(re.search(r'\bbank(ing)?\b', text))),
        'Pay': int(bool(re.search(r'\b(pay|payment|paypal)\b', text))),
        'Crypto': int(bool(re.search(r'\b(crypto|bitcoin|ethereum|wallet)\b', text))),
        'HasCopyrightInfo': int('©' in html or 'copyright' in text),
        'NoOfImage': len(soup.find_all('img')),
        'NoOfCSS': len(soup.find_all('link', rel=lambda v: v and 'stylesheet' in ' '.join(v if isinstance(v, list) else [v]).lower())),
        'NoOfJS': len(soup.find_all('script', src=True)) + len([s for s in soup.find_all('script') if not s.get('src')]),
        'NoOfSelfRef': selfref, 'NoOfEmptyRef': emptyref, 'NoOfExternalRef': extref,
    }


def extract(raw_url: str, fetch: bool | None = None) -> Extraction:
    """Full pipeline: validate → URL features → (optionally) fetch page → 48-feature dict."""
    url = normalize_url(raw_url)
    f = url_features(url)
    out = Extraction(url=url, features={})
    fetch = config.FETCH_PAGES if fetch is None else fetch
    page = _empty_page()
    if fetch:
        try:
            html, final, hops, same = fetch_html(url)
            page = page_features(html, final, hops, same)
            out.page_fetched = True
        except Exception as e:  # network/DNS/TLS/blocked – degrade gracefully, never fake it
            out.notes.append(f'Page could not be analysed ({type(e).__name__}: {str(e)[:90]}). '
                             'Result is based on URL signals only and is less reliable.')
    else:
        out.notes.append('Page fetching is disabled – URL-only analysis.')
    out.features = {**f, **page}
    out.known_domain = registrable_domain(urlparse(url).hostname or '') in _tables()[2]
    if not out.known_domain:
        out.notes.append('This domain is not in the training data, so URLSimilarityIndex is estimated. '
                         'Treat the verdict as an experimental indication, not a final answer.')
    return out
