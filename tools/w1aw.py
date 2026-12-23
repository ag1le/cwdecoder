#!/usr/bin/env python3
"""Fetch W1AW code practice files from arrl.org: the audio and the text sent.

Usage (from the project root):

    .venv/bin/python tools/w1aw.py                 the current set, every speed
    .venv/bin/python tools/w1aw.py --speeds 20,30  only these
    .venv/bin/python tools/w1aw.py --archive 20    every archived 20 WPM run as well

The ARRL publishes each practice run as an MP3 with the exact text beside
it (www.arrl.org/code-practice-files). Each pair becomes a recording in
captures/ (mono WAV; needs ffmpeg) and a transcript in truth/, ready for
tools/cer.py. These are studio files: one 750 Hz tone, no noise, perfect
keying, at 15 WPM character speed with wide spacing up to 15 WPM and
standard timing above. They are not off-air signals; what they give is real
text of known content, and tools/cer.py adds noise to them.

The text is the ARRL's, from QST. Fetch it for measuring; it is not
something to redistribute, and truth/.gitignore keeps it out of the
repository.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

SITE = "https://www.arrl.org"
CURRENT = SITE + "/code-practice-files"
ARCHIVE = SITE + "/%s-wpm-code-archive"
AGENT = "Mozilla/5.0 (cwdecoder tools/w1aw.py)"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def pairs(page_url):
    """(date, speed, mp3 url, text url) for every run linked from a page."""
    html = get(page_url).decode("utf-8", "replace")
    links = [urllib.parse.unquote(h) for h in re.findall(r'href="([^"]*/Morse/[^"]*)"', html)]
    mp3s = {}
    for h in links:
        m = re.search(r"/(\d{6})_(\d+)WPM\.mp3$", h, re.I)
        if m:
            mp3s[(m.group(1), m.group(2).lstrip("0"))] = h
    out = []
    for h in links:
        m = re.search(r"/(\d{6})_(\d+(?:_\d)?)\.txt$", h, re.I)
        if not m:
            continue
        key = (m.group(1), m.group(2).replace("_", "").lstrip("0"))      # 07_5 -> 75, as in 075WPM
        if key in mp3s:
            speed = "7.5" if key[1] == "75" else key[1]
            out.append((m.group(1), speed, mp3s[key], h))
    return sorted(set(out))


def url_of(href):
    return SITE + urllib.parse.quote(href) if href.startswith("/") else href


def fetch(date, speed, mp3, txt, captures, truth, force=False):
    name = "arrl_%s_%swpm" % (date, speed.replace(".", "_"))
    wav = os.path.join(captures, name + ".wav")
    transcript = os.path.join(truth, name + ".txt")
    if os.path.exists(wav) and os.path.exists(transcript) and not force:
        print("have   " + name)
        return
    text = get(url_of(txt)).decode("latin-1").replace("\r", "").replace("\x1a", "")
    text = text.replace("\x89", " = ")      # the break sign, in the files of 15 WPM and below
    with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
        tmp.write(get(url_of(mp3)))
        tmp.flush()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp.name, "-ac", "1", "-c:a", "pcm_s16le", wav],
                       check=True)
    with open(transcript, "w", encoding="utf-8") as f:
        f.write("# recording: %s.wav\n" % name)
        f.write("# source: %s\n" % url_of(mp3))
        f.write("# text: %s\n" % url_of(txt))
        f.write("# speed: %s WPM\n" % speed)
        f.write("# noise: none\n")
        f.write(text.strip("\n") + "\n")
    print("fetched " + name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", help="comma-separated speeds to fetch, e.g. 7.5,20,35 (default: all)")
    ap.add_argument("--archive", metavar="WPM", action="append", default=[],
                    help="also fetch the archive of this speed (may be given several times; several hundred MB each)")
    ap.add_argument("--limit", type=int, help="with --archive: only the newest N runs of each speed")
    ap.add_argument("--captures", default="captures")
    ap.add_argument("--truth", default="truth")
    ap.add_argument("--force", action="store_true", help="fetch again what is already there")
    args = ap.parse_args()

    os.makedirs(args.captures, exist_ok=True)
    os.makedirs(args.truth, exist_ok=True)
    found = pairs(CURRENT)
    if args.speeds:
        want = set(args.speeds.split(","))
        found = [p for p in found if p[1] in want]
    for wpm in args.archive:
        old = pairs(ARCHIVE % wpm.replace(".", "-"))
        found += old[-args.limit:] if args.limit else old
    if not found:
        sys.exit("no practice files found; has the page changed? " + CURRENT)
    for p in sorted(set(found)):
        fetch(*p, args.captures, args.truth, args.force)


if __name__ == "__main__":
    main()
