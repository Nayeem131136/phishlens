"""Input validation. PhishLens never fetches the submitted URL, so there is no SSRF surface."""
from urllib.parse import urlparse


def normalize_url(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Please enter a URL.")
    if len(raw) > 2048:
        raise ValueError("URL is too long (max 2048 characters).")
    if "://" not in raw:
        raw = "http://" + raw
    p = urlparse(raw)
    try:
        p.port  # raises ValueError on malformed ports such as "javascript:alert(1)"
    except ValueError:
        raise ValueError("Only valid http(s) URLs are supported.")
    if p.scheme.lower() not in {"http", "https"} or not p.hostname or "." not in p.hostname and not p.hostname.replace(".", "").isdigit():
        raise ValueError("Only valid http(s) URLs with a domain are supported.")
    return raw
