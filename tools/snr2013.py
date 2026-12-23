#!/usr/bin/env python3
"""The fldigi test of January 2013, repeated on this decoder.

ag1le.blogspot.com/2013/01/morse-decoder-snr-vs-cer-testing.html sent 869
characters at 20 WPM through PathSim, with white noise in a 3 kHz band, and
counted fldigi's character errors at -10, -13, -14, -15 and -20 dB.

PathSim's page (moetronix.com/ae4jy/pathsim.htm) says the input's RMS
voltage is "measured and averaged over a second or so" and the noise passes
a 3 kHz low-pass filter. Its S/N for a keyed signal is therefore the
average power, key-up time included, and that is the reading to compare.
The same figures taken as key-down power are printed as well.

Usage (from the project root): .venv/bin/python tools/snr2013.py [--trials 3]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, decoder, synth  # noqa: E402

FS = 8000
WPM = 20
TONE = 700.0
BAND = (0.0, 3000.0)        # the 3 kHz low-pass filter the noise passes
SNRS = (0, -6, -8, -10, -13, -14, -15, -20)
FLDIGI = {-10: "1.0-1.4", -13: "15-19", -14: "30-37", -15: "47-51", -20: "68-74"}   # 35 Hz filter, four settings

# 869 characters, as many as the 2013 run got through. Plain prose that the
# word list was not built from; the text of 2013 is not known.
TEXT = (
    "THE WIND CAME UP FROM THE SOUTH BEFORE DAWN AND BY SEVEN THE HARBOR WAS WHITE WITH SPRAY. "
    "NOBODY ON THE PIER EXPECTED THE FERRY TO SAIL, YET AT HALF PAST EIGHT HER WHISTLE SOUNDED TWICE "
    "AND SHE BACKED SLOWLY OUT INTO THE CHANNEL. THERE WERE 14 PASSENGERS, 3 TRUCKS AND A HORSE BOX "
    "ON BOARD. THE CROSSING TAKES 50 MINUTES IN FAIR WEATHER. THAT MORNING IT TOOK 2 HOURS, AND THE "
    "MATE SAID LATER THAT HE HAD NOT SEEN THE LIKE SINCE 1987. WHEN THEY CAME UNDER THE LEE OF THE "
    "ISLAND THE SEA WENT FLAT AS A TABLE AND THE GULLS SETTLED ON THE RAIL AGAIN. A BOY WITH A "
    "BICYCLE WAS FIRST DOWN THE RAMP. HE RODE UP THE HILL WITHOUT LOOKING BACK, PAST THE CHAPEL AND "
    "THE SHOP, TO TELL HIS MOTHER THAT THE BOAT WAS IN AND THE MAIL WITH IT. BY NOON THE SKY HAD "
    "CLEARED AND THE WHOLE VILLAGE WAS DOWN AT THE QUAY, ASKING FOR NEWS OF THE MAINLAND. = QUIET "
    "AGAIN BY DARK. THE END OF IT."
)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def band_noise(n, rng):
    """White noise of unit power, all of it inside BAND."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spec[(f < BAND[0]) | (f > BAND[1])] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def copy(x, lexicon):
    """What was copied on the tone's frequency, in the order it was sent."""
    kw = {} if lexicon else {"lexicon": None}
    txs = [t for s in decode(x, FS, **kw) if abs(s.freq - TONE) < 50 for t in s.transmissions]
    return " ".join(t.text for t in sorted(txs, key=lambda t: t.start))


def cer(signal, power, snr, trials, lexicon=True):
    errs = []
    for seed in range(trials):
        rng = np.random.default_rng(100 + seed)
        x = signal + band_noise(len(signal), rng) * np.sqrt(power / 10 ** (snr / 10))
        errs.append(min(1.0, edit_distance(TEXT, copy(x, lexicon)) / len(TEXT)))
    return 100 * float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", type=int, default=3, help="noise realisations per cell (default 3)")
    args = ap.parse_args()

    sig = synth.tone(TEXT, TONE, WPM, FS, start=1.0)
    sig = np.concatenate([sig, np.zeros(FS)])
    down, average = 0.5, float(np.mean(sig[FS:-FS] ** 2))
    print("%d characters at %d WPM, %.1f minutes; noise in %d Hz; %d trials a cell"
          % (len(TEXT), WPM, len(sig) / FS / 60, BAND[1] - BAND[0], args.trials))
    print("average power is %.1f dB below key-down power" % (10 * np.log10(down / average)))
    print("in this decoder's own terms (key down, 2500 Hz) the first column is %.1f dB higher\n"
          % (10 * np.log10((BAND[1] - BAND[0]) / synth.SNR_REF_BW)))

    readable, junk = decoder.is_readable, decoder.is_junk
    rows = []
    for name, power in (("average power (PathSim)", average), ("key-down power", down)):
        for check in (True, False):
            decoder.is_readable = readable if check else (lambda *a, **k: True)
            decoder.is_junk = junk if check else (lambda chars: False)
            label = "%s, readability check %s" % (name, "on" if check else "off")
            rows.append((label, [cer(sig, power, s, args.trials) for s in SNRS]))
            if not check:
                rows.append((label + ", no word list", [cer(sig, power, s, args.trials, lexicon=False) for s in SNRS]))
    decoder.is_readable, decoder.is_junk = readable, junk

    width = max(len(r[0]) for r in rows) + 2
    print("CER %".ljust(width) + "".join("%8d dB" % s for s in SNRS))
    for label, vals in rows:
        print(label.ljust(width) + "".join("%11.1f" % v for v in vals))
    print("fldigi 3.21.64, January 2013".ljust(width) + "".join("%11s" % FLDIGI.get(s, "") for s in SNRS))


if __name__ == "__main__":
    main()
