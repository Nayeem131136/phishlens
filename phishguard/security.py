"""SSRF guard. The server downloads user-supplied URLs, so every hop must be validated."""
import ipaddress
import socket
from urllib.parse import urlparse

ALLOWED_SCHEMES = {"http", "https"}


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
    if p.scheme.lower() not in ALLOWED_SCHEMES or not p.hostname:
        raise ValueError("Only valid http(s) URLs are supported.")
    return raw


def is_public_host(host: str) -> bool:
    """True only if *every* resolved address is a public, routable IP."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            return False
    return bool(infos)
