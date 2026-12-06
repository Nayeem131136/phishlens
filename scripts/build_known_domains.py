"""
Build data/known_domains.txt.gz – the popularity-based reputation list.

Source: Chrome UX Report top sites (https://github.com/zakird/crux-top-lists), keeping origins ranked in the
global top 10,000. Apex origins (example.com, www.example.com) trust the whole registered domain; sub-domain origins
(login.microsoftonline.com) trust only that exact host. Shared-hosting domains are removed.

    python scripts/build_known_domains.py
"""
import csv
import gzip
import io
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from phishlens.features import SHARED_HOSTING, registrable  # noqa: E402

URL = "https://raw.githubusercontent.com/zakird/crux-top-lists/main/data/global/current.csv.gz"
MAX_RANK = 10_000


def main():
    raw = urllib.request.urlopen(URL, timeout=120).read()
    out = set()
    with gzip.open(io.BytesIO(raw), "rt") as f:
        for row in csv.DictReader(f):
            if int(row["rank"]) > MAX_RANK:
                continue
            host = (urlparse(row["origin"]).hostname or "").lower().removeprefix("www.")
            dom = registrable(host)
            if any(host == h or host.endswith("." + h) for h in SHARED_HOSTING):
                continue
            out.add(dom if host == dom else host)   # apex -> whole domain trusted; sub-domain -> that exact host only
    with gzip.open(ROOT / "data" / "known_domains.txt.gz", "wt") as f:
        f.write("\n".join(sorted(out)))
    print(f"wrote {len(out)} known domains")


if __name__ == "__main__":
    main()
