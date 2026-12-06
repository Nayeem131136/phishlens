"""
Host-level lexical features.

Why host-only? The training data's legitimate URLs are almost all site home pages, so models that
see the path learn "has a path ⇒ phishing" and wrongly flag normal deep links (news articles,
GitHub repos…). Features are therefore computed from the scheme + host only. The very same function
is used for training (scripts/train.py) and serving, so there is no train/serve skew.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlparse

from . import config

KEYWORDS = ('login', 'signin', 'verify', 'secure', 'account', 'update', 'confirm', 'password', 'wallet',
            'bank', 'free', 'bonus', 'support', 'webscr', 'auth', 'billing', 'recover', 'unlock', 'alert')
BRANDS = ('paypal', 'amazon', 'google', 'facebook', 'apple', 'microsoft', 'netflix', 'instagram', 'linkedin',
          'ebay', 'whatsapp', 'dropbox', 'chase', 'wellsfargo', 'office365', 'outlook', 'icloud', 'binance',
          'coinbase', 'steam')
# Hosts where *anyone* can publish pages: never trusted by the reputation layer.
SHARED_HOSTING = ('sites.google.com', 'docs.google.com', 'drive.google.com', 'forms.gle', 'storage.googleapis.com',
                  'firebaseapp.com', 'web.app', 'github.io', 'gitlab.io', 'pages.dev', 'netlify.app', 'vercel.app',
                  'herokuapp.com', 'blogspot.com', 'wordpress.com', 'weebly.com', 'weeblysite.com', 'wixsite.com',
                  '000webhostapp.com', 'azurewebsites.net', 'amazonaws.com', 'cloudfront.net', 'notion.site',
                  'glitch.me', 'repl.co', 'myshopify.com', 'typeform.com', 'sharepoint.com', 'dropboxusercontent.com')
_IP = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
_SECOND_LEVEL = {'co', 'com', 'org', 'net', 'gov', 'edu', 'ac'}

FEATURES = ['host_len', 'label_len', 'n_dots', 'n_sub', 'is_ip', 'https', 'hyph_host', 'dig_host',
            'dig_ratio_host', 'ent_host', 'tld_len', 'tld_prob', 'kw_host', 'brand_in_sub', 'brand_other',
            'puny', 'nonstd_port', 'long_token', 'n_tokens', 'has_at']


@lru_cache(maxsize=1)
def tld_stats() -> dict:
    return json.loads((config.DATA_DIR / 'tld_stats.json').read_text())


@lru_cache(maxsize=1)
def known_domains() -> frozenset:
    import gzip
    with gzip.open(config.DATA_DIR / 'known_domains.txt.gz', 'rt') as f:
        return frozenset(f.read().split('\n'))


def is_known(url: str) -> str | None:
    """Matched host/registered domain if it is on the reputation list, else None."""
    host = (urlparse(url if '://' in url else 'http://' + url).hostname or '').lower().removeprefix('www.')
    if any(host == h or host.endswith('.' + h) for h in SHARED_HOSTING):
        return None
    known = known_domains()
    if host in known:                      # exact host (e.g. login.microsoftonline.com)
        return host
    dom = registrable(host)
    return dom if dom in known else None


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in Counter(s).values())


def registrable(host: str) -> str:
    p = host.split('.')
    return '.'.join(p[-3:]) if len(p) >= 3 and p[-2] in _SECOND_LEVEL else '.'.join(p[-2:])


def lexical(url: str, tld_table: dict | None = None, prior: float | None = None) -> dict:
    if tld_table is None:
        st = tld_stats()
        tld_table, prior = st['table'], st['prior']
    p = urlparse(url if '://' in url else 'http://' + url)
    host = (p.hostname or '').lower()
    h = host.removeprefix('www.')
    tld = host.rsplit('.', 1)[-1] if '.' in host else ''
    dom = registrable(h)
    label = dom.split('.')[0]
    sub = h[:-len(dom)].strip('.') if h.endswith(dom) else ''
    tokens = re.split(r'[.\-]', h)
    try:
        port = p.port
    except ValueError:
        port = None
    return {
        'host_len': len(h), 'label_len': len(label), 'n_dots': h.count('.'),
        'n_sub': len([x for x in sub.split('.') if x]), 'is_ip': int(bool(_IP.match(host))),
        'https': int(p.scheme == 'https'), 'hyph_host': h.count('-'), 'dig_host': sum(c.isdigit() for c in h),
        'dig_ratio_host': sum(c.isdigit() for c in h) / max(len(h), 1), 'ent_host': _entropy(label),
        'tld_len': len(tld), 'tld_prob': tld_table.get(tld, prior), 'kw_host': sum(k in h for k in KEYWORDS),
        'brand_in_sub': int(any(b in sub for b in BRANDS)),
        'brand_other': int(any(b in h and b != label for b in BRANDS)), 'puny': int('xn--' in h),
        'nonstd_port': int(port is not None and port not in (80, 443)),
        'long_token': max((len(t) for t in tokens), default=0), 'n_tokens': len(tokens),
        'has_at': int('@' in (p.netloc or '')),
    }
