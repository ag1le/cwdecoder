#!/usr/bin/env python3
"""Does simulated fading make the decoder fail the way real fading does?

Usage (from the project root):

    .venv/bin/python tools/simfade.py truth/w1aw_0625T0259_n1nte_arlp025.txt [more transcripts]

For each transcript the recording is decoded, and so is its text keyed by
`synth.py` at the same speed and strength through a path that fades at
random (`synth.fading`). The error rates are printed side by side, and
under them the errors of each kind (`score.kinds`). A simulator worth
training or tuning on gives about the same figures in both columns.
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, score, synth  # noqa: E402
from cwdecoder.lexicon import DEFAULT as LEXICON  # noqa: E402

FS = 6000


def off_air(path, dirs):
    t = score.read(path)
    rec = next((os.path.join(d, t.recording) for d in dirs if os.path.exists(os.path.join(d, t.recording))), None)
    if rec is None:
        raise SystemExit("recording %s not found" % t.recording)
    x, fs = score.load_segment(rec, t.start, t.end)
    s = score.pick(decode(x, fs, LEXICON), score.offset_hz(t, rec))
    if s is None:
        raise SystemExit("%s: nothing was copied at that frequency" % t.name)
    return t, score.align(t.text, s.text), s.wpm, s.snr_db


def path_for(args, rng):
    """The path's gain: fast fading, times a slow swing of the whole level."""
    fast = synth.fading(FS, args.spread, args.steady, rng)
    if not args.slow:
        return fast
    slow = synth.fading(FS, args.slow, args.slow_steady, rng)
    return lambda n: fast(n) * slow(n)


def simulated(job):
    text, wpm, snr, args, seed = job
    rng = np.random.default_rng(seed)
    sig = synth.tone(text, 700, wpm, FS, start=1.0, path=path_for(args, rng))
    x = synth.mix([sig], FS, snr_db=snr, rng=rng, crashes=(args.crashes, args.crash_db) if args.crashes else None)
    s = score.pick(decode(x, FS, LEXICON))
    return score.align(text, s.text if s else "", free_ends=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", nargs="+")
    ap.add_argument("--captures", nargs="+", default=["captures"], metavar="DIR")
    ap.add_argument("--spread", type=float, default=5.0, help="Doppler spread of the fast fading, Hz (default 5)")
    ap.add_argument("--steady", type=float, default=4.0, help="a steady ray this many dB above the scattered signal (default 4)")
    ap.add_argument("--slow", type=float, default=0.05, help="spread of the slow swing of the level, Hz; 0 for none (default 0.05)")
    ap.add_argument("--slow-steady", type=float, default=3.0, help="its steady part, dB (default 3)")
    ap.add_argument("--crashes", type=float, default=0.0, help="static crashes a second (default: none)")
    ap.add_argument("--crash-db", type=float, default=20.0, help="their level above the noise, dB (default 20)")
    ap.add_argument("--snr", type=float, help="strength of the simulated signal, dB in 2500 Hz (default: as measured off the air)")
    ap.add_argument("--words", type=int, default=150, help="words of the text to simulate at a time (default 150)")
    ap.add_argument("--seeds", type=int, default=4, help="how many such pieces, each with a path of its own (default 4)")
    args = ap.parse_args()

    air, sim, air_kinds, sim_kinds, jobs = [0, 0], [0, 0], Counter(), Counter(), []
    print("%-34s %5s %5s %9s %9s" % ("transcript", "dB", "WPM", "off air %", "simul. %"))
    with ProcessPoolExecutor() as pool:
        measured = list(pool.map(off_air, args.transcripts, [args.captures] * len(args.transcripts)))
        for t, r, wpm, snr in measured:
            words = t.text.split()
            for seed in range(args.seeds):
                at = (seed * args.words) % max(1, len(words) - args.words)
                jobs.append((" ".join(words[at:at + args.words]), round(wpm), snr if args.snr is None else args.snr, args, seed))
        results = list(pool.map(simulated, jobs))
    for i, (t, r, wpm, snr) in enumerate(measured):
        mine = results[i * args.seeds:(i + 1) * args.seeds]
        e, n = sum(m.errors for m in mine), sum(m.ref_len for m in mine)
        print("%-34s %5.0f %5.0f %9.2f %9.2f" % (t.name[:34], snr, wpm, r.cer, 100.0 * e / n))
        air[0] += r.errors
        air[1] += r.ref_len
        sim[0] += e
        sim[1] += n
        air_kinds.update(score.kinds(r))
        for m in mine:
            sim_kinds.update(score.kinds(m))
    print("%-34s %5s %5s %9.2f %9.2f" % ("all", "", "", 100.0 * air[0] / air[1], 100.0 * sim[0] / sim[1]))
    print("\nerrors per 1000 characters sent, by kind")
    for kind in sorted(set(air_kinds) | set(sim_kinds), key=lambda k: -air_kinds[k]):
        print("%-34s %15.1f %9.1f" % (kind, 1000.0 * air_kinds[kind] / air[1], 1000.0 * sim_kinds[kind] / sim[1]))


if __name__ == "__main__":
    main()
