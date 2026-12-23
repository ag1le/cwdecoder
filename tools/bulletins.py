#!/usr/bin/env python3
"""Rebuild the transcripts of W1AW bulletins from the ARRL's own pages.

Usage (from the project root):

    .venv/bin/python tools/bulletins.py              write every transcript to truth/
    .venv/bin/python tools/bulletins.py --check      compare with the files already there
    .venv/bin/python tools/bulletins.py --add truth/w1aw_x.txt --source arlp052 \\
        --page "w1awbulletinspropagationissue?issue=2026-12-18&code=ARLP052"

A bulletin's text is the ARRL's, so it is not kept in this repository.
What is kept, in truth/bulletins.json, is how each transcript is made from
the bulletin as the ARRL publishes it (www.arrl.org/w1aw-bulletins-archive):
which words of the page it takes, in order, and the few words W1AW keys
that the page does not have (`<AS> QST DE W1AW` every ten minutes, the
closing lines, a paragraph sign). The page is brought to what is keyed
first: upper case, `DASH` for a hyphen, `=` between paragraphs.

Each transcript carries a checksum. If the ARRL changes a page, the
rebuilt text no longer matches, and the tool says so and does not write it.

--add records transcripts corrected by hand against one page, so that they
can be rebuilt in the same way.
"""
import argparse
import difflib
import hashlib
import html
import json
import os
import re
import sys
import textwrap
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from cwdecoder import score  # noqa: E402

SITE = "https://www.arrl.org/"
AGENT = "Mozilla/5.0 (cwdecoder tools/bulletins.py)"
MANIFEST = os.path.join(ROOT, "truth", "bulletins.json")
WIDTH = 76


def fetch(page):
    req = urllib.request.Request(SITE + page, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def page_text(page_html):
    """The bulletin on an archive page, as plain text with blank lines between paragraphs."""
    a, b = page_html.find('<div id="content">'), page_html.find('<div id="ZONE-C">')
    if a < 0 or b < a:
        raise ValueError("not a bulletin page")
    c = re.sub(r"<(script|style|title|head)\b.*?</\1>", "", page_html[a:b], flags=re.S)
    c = re.sub(r"<br\s*/?>", "\n", c)
    c = re.sub(r"</(p|div|td|tr|h\d)>", "\n\n", c)
    c = html.unescape(re.sub(r"<[^>]+>", "", c)).replace("\xa0", " ").replace("\ufeff", "")
    return re.sub(r"[ \t]+", " ", c)


def on_air(text):
    """Published text as W1AW keys it, word by word."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.strip())]
    t = " = ".join(p for p in paras if p).replace("-", " DASH ")
    return re.sub(r"\s+([.,])", r"\1", score.normalise(t)).split()


def digest(words):
    return hashlib.sha256(" ".join(words).encode()).hexdigest()[:16]


def split(path):
    """A transcript file as its notes and its words."""
    with open(path) as f:
        lines = f.read().split("\n")
    notes = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    return notes, " ".join(ln for ln in lines if not ln.startswith("#")).split()


def recipe(source, words):
    """`words` as stretches of `source` ([from, to]) and the words in between that it lacks."""
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, source, words, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append([i1, i2])
        elif j2 > j1:
            out.append(" ".join(words[j1:j2]))
    return out


def build(source, steps):
    words = []
    for s in steps:
        words += s.split() if isinstance(s, str) else source[s[0]:s[1]]
    return words


def load():
    if not os.path.exists(MANIFEST):
        return {"sources": {}, "transcripts": {}}
    with open(MANIFEST) as f:
        return json.load(f)


def add(args):
    man = load()
    page = args.page or man["sources"].get(args.source, {}).get("page")
    if not page:
        sys.exit("--page is needed the first time a source is used")
    source = on_air(page_text(fetch(page)))
    man["sources"][args.source] = {"page": page, "words": len(source), "sha256": digest(source)}
    for path in args.add:
        notes, words = split(path)
        steps = recipe(source, words)
        own = sum(len(s.split()) for s in steps if isinstance(s, str))
        assert build(source, steps) == words
        name = os.path.splitext(os.path.basename(path))[0]
        man["transcripts"][name] = {"source": args.source, "notes": notes, "text": steps, "sha256": digest(words)}
        print("%-36s %5d words, %d of them not on the page" % (name, len(words), own))
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")


def rebuild(args):
    man = load()
    sources, bad = {}, 0
    for name, t in sorted(man["transcripts"].items()):
        key = t["source"]
        if key not in sources:
            src = man["sources"][key]
            try:
                sources[key] = on_air(page_text(fetch(src["page"])))
            except (OSError, ValueError) as e:
                sources[key] = None
                print("%s: could not read %s%s (%s)" % (key, SITE, src["page"], e))
            else:
                if digest(sources[key]) != src["sha256"]:
                    print("%s: the page has changed since the transcripts were made" % key)
        if sources[key] is None:
            bad += 1
            continue
        words = build(sources[key], t["text"])
        path = os.path.join(ROOT, "truth", name + ".txt")
        if digest(words) != t["sha256"]:
            bad += 1
            print("%-36s does not match its checksum; not written" % name)
        elif args.check:
            same = os.path.exists(path) and split(path) == (t["notes"], words)
            bad += not same
            print("%-36s %s" % (name, "same" if same else "differs" if os.path.exists(path) else "missing"))
        else:
            with open(path, "w") as f:
                f.write("".join("# %s\n" % n for n in t["notes"]) + "\n".join(textwrap.wrap(" ".join(words), WIDTH)) + "\n")
            print("%-36s %5d words" % (name, len(words)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files in truth/ and write nothing")
    ap.add_argument("--add", metavar="FILE", nargs="+", help="record how these transcripts are made from their page")
    ap.add_argument("--source", help="with --add: a short name for the bulletin, shared by its transcripts")
    ap.add_argument("--page", help="with --add: the bulletin's page on arrl.org, without the site name")
    args = ap.parse_args()
    if args.add:
        if not args.source:
            ap.error("--add needs --source")
        add(args)
    else:
        sys.exit(rebuild(args))


if __name__ == "__main__":
    main()
