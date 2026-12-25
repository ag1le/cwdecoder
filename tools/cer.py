#!/usr/bin/env python3
"""Character error rate of the decoder against transcripts of real signals.

Usage (from the project root):

    .venv/bin/python tools/cer.py                  every transcript in truth/
    .venv/bin/python tools/cer.py truth/x.txt -d   one of them, with the differences
    .venv/bin/python tools/cer.py --draft captures/rec_iq.wav --freq 3581.5 --from 300 --to 660

    .venv/bin/python tools/cer.py --locate bulletin.txt captures/rec_iq.wav --freq 7047.5 > truth/x.txt

`--draft` prints what the decoder copied in the form of a transcript, to be
corrected by hand and saved in truth/. `--locate` is for a text known from
elsewhere, a published bulletin for one: it finds where in the recording
the text was sent and prints a transcript with those times and that text.
The format of a transcript is described in cwdecoder/score.py.
"""
import argparse
import functools
from collections import Counter
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, score, wavio  # noqa: E402
from cwdecoder.elements import Elements  # noqa: E402
from cwdecoder.lexicon import DEFAULT as LEXICON  # noqa: E402

ELEMENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cwdecoder", "elements.npz")

print = functools.partial(print, flush=True)      # a row at a time, also into a file


def copy(path, start, end, offset, snr=None, lexicon=LEXICON, elements=None):
    """Decode part of a recording. Returns (signal or None, seconds decoded)."""
    x, fs = score.load_segment(path, start, end)
    if snr is not None:
        if np.iscomplexobj(x):
            raise SystemExit("%s: noise can only be added to a mono recording" % path)
        x = score.add_noise(x, fs, snr)
    return score.pick(decode(x, fs, lexicon, elements=elements), offset), len(x) / fs


def draft(args):
    lo = wavio.guess_lo(args.draft)
    offset = None if args.freq is None else args.freq * 1000.0 - lo
    s, _ = copy(args.draft, args.start, args.end, offset)
    print("# recording: %s" % os.path.basename(args.draft))
    if args.freq is not None:
        print("# freq: %.2f" % args.freq)
    if args.start:
        print("# from: %g" % args.start)
    if args.end is not None:
        print("# to: %g" % args.end)
    if s is None:
        print("# nothing was copied there")
        return
    print("# draft: decoder output at %.1f dB, %.0f WPM; not yet corrected" % (s.snr_db, s.wpm))
    for t in s.transmissions:
        print("# %.1f s" % (args.start + t.start))
        wrap(t.text)


def wrap(text, width=76):
    line = ""
    for w in text.split():
        if line and len(line) + len(w) > width:
            print(line.rstrip())
            line = ""
        line += w + " "
    if line:
        print(line.rstrip())


def locate(args):
    text_path, rec = args.locate
    with open(text_path, encoding="utf-8", errors="replace") as f:
        text = score.parse(f.read()).text
    offset = None if args.freq is None else args.freq * 1000.0 - wavio.guess_lo(rec)
    s, _ = copy(rec, args.start, args.end, offset)
    if s is None:
        raise SystemExit("nothing was copied there")
    r, start, end = score.locate(text, s)
    if r.cer > args.max_cer:
        raise SystemExit("%s is not in %s: the closest stretch of the copy differs in %.0f%% of the characters"
                         % (text_path, os.path.basename(rec), r.cer))
    print("# recording: %s" % os.path.basename(rec))
    if args.freq is not None:
        print("# freq: %.2f" % args.freq)
    print("# from: %.0f" % (args.start + start))
    print("# to: %.0f" % (args.start + end))
    print("# text: %s" % os.path.basename(text_path))
    print("# located: copy at %.0f dB and %.0f WPM differed from the text in %.1f%% of the characters"
          % (s.snr_db, s.wpm, r.cer))
    wrap(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", nargs="*", help="transcript files (default: truth/*.txt)")
    ap.add_argument("--captures", nargs="+", default=["captures"], metavar="DIR",
                    help="directories holding the recordings (default: captures, and those listed in truth/captures.txt)")
    ap.add_argument("-d", "--diff", action="store_true", help="show where the copy differs from the text")
    ap.add_argument("-k", "--kinds", action="store_true", help="count the errors by what went wrong (see score.kinds)")
    ap.add_argument("--snr", default="20", help="noise added to studio recordings (those marked 'noise: none'), "
                    "as key-down SNR in dB in 2500 Hz; several values separated by commas give one row each")
    ap.add_argument("--no-lexicon", action="store_true", help="do not settle doubtful elements by the word list")
    ap.add_argument("--nn", nargs="?", const=ELEMENTS, metavar="NPZ", help="read the keying with the trained network "
                    "(cwdecoder/elements.py) in place of the thresholds; its weights default to cwdecoder/elements.npz")
    ap.add_argument("--draft", metavar="WAV", help="print a draft transcript of this recording instead")
    ap.add_argument("--freq", type=float, help="with --draft and --locate: the station's frequency in kHz")
    ap.add_argument("--from", dest="start", type=float, default=0.0, help="with --draft: seconds into the recording")
    ap.add_argument("--to", dest="end", type=float, help="with --draft: seconds into the recording")
    ap.add_argument("--locate", nargs=2, metavar=("TEXT", "WAV"), help="find this text in this recording and print a transcript")
    ap.add_argument("--max-cer", type=float, default=40.0, help="with --locate: the text counts as found below this error rate")
    args = ap.parse_args()
    if args.draft:
        return draft(args)
    if args.locate:
        return locate(args)

    paths = args.transcripts or sorted(glob.glob(os.path.join("truth", "*.txt")))
    if not paths:
        raise SystemExit("no transcripts in truth/")
    lexicon = None if args.no_lexicon else LEXICON
    elements = Elements.load(args.nn) if args.nn else None
    dirs = list(args.captures)
    extra = os.path.join("truth", "captures.txt")       # one directory per line: where else recordings are kept
    if os.path.exists(extra):
        with open(extra) as f:
            dirs += [line.strip() for line in f if line.strip() and not line.startswith("#")]
    snrs = [float(v) for v in args.snr.split(",")]
    print("%-34s %6s %5s %5s %5s %6s %5s %5s %5s %7s" %
          ("transcript", "noise", "dB", "WPM", "sent", "errors", "sub", "lost", "extra", "CER %"))
    total_err = total_len = missing = 0
    by_kind = Counter()
    for path in paths:
        t = score.read(path)
        rec = next((os.path.join(d, t.recording) for d in dirs if os.path.exists(os.path.join(d, t.recording))), None)
        if rec is None:
            print("%-34s recording %s not found" % (t.name[:34], t.recording))
            missing += 1
            continue
        for snr in (snrs if t.clean else [None]):
            s, seconds = copy(rec, t.start, t.end, score.offset_hz(t, rec), snr, lexicon, elements)
            r = score.align(t.text, s.text if s else "")
            total_err, total_len = total_err + r.errors, total_len + r.ref_len
            by_kind.update(score.kinds(r))
            print("%-34s %6s %5s %5s %5d %6d %5d %5d %5d %7.2f" % (
                t.name[:34], "off air" if snr is None else "%+.0f dB" % snr,
                "%.0f" % s.snr_db if s else "-", "%.0f" % s.wpm if s else "-",
                r.ref_len, r.errors, r.subs, r.dels, r.ins, r.cer))
            if args.diff:
                for line in score.differences(r):
                    print("      " + line)
    if total_len:
        print("%-34s %6s %5s %5s %5d %6d %5s %5s %5s %7.2f" %
              ("all", "", "", "", total_len, total_err, "", "", "", 100.0 * total_err / total_len))
    if args.kinds:
        print()
        for kind, n in by_kind.most_common():
            print("%-34s %6d" % (kind, n))
    if missing:
        print("%d transcript(s) skipped: recordings are not kept in the repository. tools/w1aw.py fetches "
              "the ARRL practice files; other directories go in truth/captures.txt" % missing)


if __name__ == "__main__":
    main()
