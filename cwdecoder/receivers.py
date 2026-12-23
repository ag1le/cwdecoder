"""The public KiwiSDR receivers, for picking one to listen on.

kiwisdr.com publishes its list only as a web page. rx.linkfanel.net turns
that page into data every few minutes for its map of receivers, and that is
what is read here: one entry per receiver with its address, position, the
number of listeners and the signal-to-noise ratio it measures on itself.
"""
import html
import json
import math
import re
import threading
import time
import urllib.request
from urllib.parse import urlparse

LIST_URL = "http://rx.linkfanel.net/kiwisdr_com.js"
KEEP_S = 600.0            # the list is asked for again after this long
TIMEOUT_S = 15.0


def parse_list(text):
    """Entries of the list file: JavaScript that assigns one array, with a comma after its last entry."""
    start, end = text.index("["), text.rindex("]")
    return json.loads(re.sub(r",\s*$", "", text[start + 1:end].rstrip()).join("[]"))


def _position(text):
    m = re.match(r"\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 and (lat or lon) else None


def _int(text, default=0):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return default


def _plain(text):
    """Owners decorate their entries with HTML; the page shows text only."""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", html.unescape(text or ""))).split())


def receiver(entry):
    """What is needed of one entry, or None for a receiver that cannot be used from here."""
    url = urlparse(entry.get("url", ""))
    if url.scheme != "http" or not url.hostname:
        return None
    if entry.get("offline") != "no" or entry.get("status") != "active":
        return None
    # Owners set how many channels programs may use, as opposed to people at the receiver's own web page.
    # With none, the receiver takes the connection and then says nothing.
    if entry.get("ext_api") == "0":
        return None
    # receivers reached through kiwisdr.com's proxy are listed without a port, and the proxy sends port 80 on to 8073
    port = url.port or (8073 if url.hostname.endswith(".proxy.kiwisdr.com") else 80)
    low, _, high = entry.get("bands", "").partition("-")
    offset = float(entry.get("freq_offset") or 0) * 1000
    snr = entry.get("snr", "").split(",")
    return {"name": _plain(entry.get("name")) or url.hostname, "host": url.hostname, "port": port,
            "loc": _plain(entry.get("loc")), "antenna": _plain(entry.get("antenna")),
            "users": _int(entry.get("users")), "max": _int(entry.get("users_max")),
            "snr": _int(snr[-1], None) if snr[-1] else None,           # the second figure is for 1.8 to 30 MHz
            "low": _int(low) + offset, "high": (_int(high) or 30e6) + offset, "position": _position(entry.get("gps"))}


def distance_km(a, b):
    """Great-circle distance between two (latitude, longitude) pairs."""
    la, lb = math.radians(a[0]), math.radians(b[0])
    h = math.sin((lb - la) / 2) ** 2 + math.cos(la) * math.cos(lb) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(h))


def status(host, port, timeout=5.0):
    """A receiver's own account of itself (its /status page), as a dict."""
    with urllib.request.urlopen("http://%s:%d/status" % (host, port), timeout=timeout) as r:
        text = r.read(65536).decode("utf-8", "replace")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def search(receivers, words="", khz=None, home=None, nearest=False, limit=60):
    """The receivers that match, best first. Returns (shown, number that matched).

    `words` must all occur in the name, place, antenna or address. `khz`
    leaves out receivers that do not cover that frequency. With `home`, a
    (latitude, longitude), each gets its distance, and `nearest` puts the
    close ones first; otherwise the order is by signal-to-noise ratio, as
    on kiwisdr.com.
    """
    words = words.lower().split()
    found = []
    for r in receivers:
        if khz is not None and not r["low"] <= khz * 1000 <= r["high"]:
            continue
        text = " ".join((r["name"], r["loc"], r["antenna"], r["host"])).lower()
        if not all(w in text for w in words):
            continue
        r = dict(r, km=round(distance_km(home, r["position"])) if home and r["position"] else None)
        r["full"] = r["users"] >= r["max"]
        found.append(r)
    if nearest and home:
        found.sort(key=lambda r: (r["km"] is None, r["km"] or 0))
    else:
        found.sort(key=lambda r: -(r["snr"] if r["snr"] is not None else -1))
    return [{k: v for k, v in r.items() if k not in ("position", "low", "high")} for r in found[:limit]], len(found)


class Directory:
    """The list, fetched when first asked for and again when it has grown old."""

    def __init__(self, url=LIST_URL):
        self.url = url
        self.lock = threading.Lock()
        self.receivers, self.fetched = [], 0.0

    def all(self):
        with self.lock:
            if time.time() - self.fetched > KEEP_S:
                request = urllib.request.Request(self.url, headers={"User-Agent": "cwdecoder"})
                try:
                    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as r:
                        entries = parse_list(r.read(8 << 20).decode("utf-8", "replace"))
                except Exception:
                    if not self.receivers:
                        raise
                    entries = None                       # keep the old list; ask again next time
                if entries is not None:
                    self.receivers = [r for r in map(receiver, entries) if r]
                    self.fetched = time.time()
            return self.receivers

    def find(self, host, port):
        return next((r for r in self.all() if r["host"] == host and r["port"] == port), None)
