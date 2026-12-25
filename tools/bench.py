#!/usr/bin/env python3
"""Character error rate of the decoder on synthetic CW, by speed and SNR.

Usage (from the project root): .venv/bin/python tools/bench.py [--nn [weights.npz]]

With --nn the keying is read by the trained network (cwdecoder/elements.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, synth  # noqa: E402
from cwdecoder.elements import Elements  # noqa: E402

ELEMENTS = None

TEXT = "CQ CQ TEST DE OH2XYZ OH2XYZ K N1MM 5NN 042 TU W7RN/6 DL1ABC 73 QRZ? VE3NEA UR 599 = BK"
FS = 6000


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(snr, wpm, jitter=0.0, trials=3, fading=None):
    errs = []
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        sig = synth.tone(TEXT, 700 + 13 * seed, wpm, FS, start=0.5, jitter=jitter, rng=rng)
        if fading:
            sig = synth.fade(sig, FS, *fading, phase=seed)
        x = synth.mix([sig], FS, snr_db=snr, rng=rng)
        got = decode(x, FS, elements=ELEMENTS)
        best = min((edit_distance(TEXT, s.text) for s in got), default=len(TEXT))
        errs.append(min(1.0, best / len(TEXT)))
    return 100 * float(np.mean(errs))


def table(title, jitter, fading=None):
    snrs = [20, 10, 5, 0, -3, -6, -9]
    print("\n%s\nCER %%   " % title + "".join("%7d dB" % s for s in snrs))
    for wpm in (12, 20, 30, 40, 50):
        print("%2d WPM  " % wpm + "".join("%10.1f" % cer(s, wpm, jitter, fading=fading) for s in snrs))


if __name__ == "__main__":
    if "--nn" in sys.argv:
        given = sys.argv[sys.argv.index("--nn") + 1:]
        ELEMENTS = Elements.load(given[0] if given else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cwdecoder", "elements.npz"))
    table("Machine keying (SNR in 2500 Hz)", 0.0)
    table("Hand keying, 15% timing jitter", 0.15)
    table("Machine keying, fading by 10 dB three times a second (SNR at full strength)", 0.0, fading=(10, 0.31))
