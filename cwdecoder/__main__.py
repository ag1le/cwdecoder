"""Decode every CW signal in a WAV file.

Mono WAV is treated as audio; stereo WAV as I/Q (left = I, right = Q).
Callsigns are validated when the data directory holds MASTER.DTA,
Patt3Ch.lst and PortPref.lst; each is printed with its validation result.
"""
import argparse
import os

from . import wavio
from .callsign import LEVELS, Validator, elect
from .decoder import decode
from .lexicon import Lexicon

DEFAULT_DATA_DIR = "data"


def describe(e):
    """'N7US x3 (known; also read as N7UEE)' or 'N7UX (typical; perhaps N7US)'"""
    out = e.call + (" x%d" % e.count if e.count > 1 else "")
    notes = [e.status.name.lower()] if e.status is not None else []
    if e.variants:
        notes.append("also read as " + ", ".join(e.variants))
    if e.suggest:
        notes.append("perhaps " + e.suggest)
    return out + (" (%s)" % "; ".join(notes) if notes else "")


def main():
    ap = argparse.ArgumentParser(prog="cwdecoder", description=__doc__)
    ap.add_argument("wav")
    ap.add_argument("--swap-iq", action="store_true", help="left = Q, right = I")
    ap.add_argument("--lo", type=float, help="dial frequency in Hz, added to reported frequencies (default: taken from a KiwiSDR-style file name)")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else None,
                    help="directory with MASTER.DTA, Patt3Ch.lst, PortPref.lst (default: %(default)s)")
    ap.add_argument("--master", help="Master.dta file to use instead of the one in the data directory")
    ap.add_argument("--watch", default="", help="comma-separated watch list of callsigns")
    ap.add_argument("--level", choices=list(LEVELS), default="normal", help="callsign validation level")
    ap.add_argument("--min-copies", type=int, default=1, help="only report callsigns copied at least this many times")
    ap.add_argument("--nn", nargs="?", const="", metavar="NPZ", help="read machine-sent code with the trained network "
                    "(better through fading and on weak signals, about twice the work); NPZ is another network than the one supplied")
    ap.add_argument("--no-validation", action="store_true", help="print every callsign-shaped word")
    ap.add_argument("--db", metavar="FILE", help="also add what was copied to this SQLite database (see cwdecoder/db.py)")
    args = ap.parse_args()

    validator = None
    if not args.no_validation and (args.data_dir or args.master or args.watch):
        validator = Validator(args.data_dir, args.master, [c for c in args.watch.split(",") if c], args.level)

    data, fs = wavio.load(args.wav, args.swap_iq)
    if args.lo is None:
        args.lo = wavio.guess_lo(args.wav)

    elements = None
    if args.nn is not None:
        from .elements import Elements
        elements = Elements.load(args.nn)
    signals = decode(data, fs, Lexicon(validator.known if validator else ()), elements=elements)
    for s in sorted(signals, key=lambda s: s.freq):
        calls = ", ".join(describe(e) for e in elect(s.callsign_copies, validator, min_count=args.min_copies))
        print("%12.1f Hz  %5.1f dB  %2.0f WPM  %s" % (s.freq + args.lo, s.snr_db, s.wpm, calls))
        for t in s.transmissions:
            print("    %7.1fs  %5.1f dB  %2.0f WPM  %s" % (t.start, t.snr_db, t.wpm, t.text))
    if not signals:
        print("no CW signals found")
    if args.db:
        from .db import Database
        db = Database(args.db, validator)
        session = db.session(args.lo, fs, source=os.path.abspath(args.wav), started=wavio.guess_start(args.wav),
                             network=elements is not None)
        db.write(session, [(s.freq + args.lo, [{"start": t.start, "end": t.end, "wpm": t.wpm, "snr": t.snr_db, "cost": t.cost,
                                                "text": t.text, "times": t.word_starts} for t in s.transmissions])
                           for s in signals])
        db.end(session, None)
        db.close()


if __name__ == "__main__":
    main()
