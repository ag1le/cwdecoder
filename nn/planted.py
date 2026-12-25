"""Signals of known text planted in recordings, read by the decoder with and without a network.

    python -m nn.planted name=weights.npz ... -- recording.wav ...

A test in the noise a band really has, with the truth known to the
letter: a stretch of a recording is taken at random, a frequency nobody
is using is found in it, and a keyed carrier is added there at a given
strength over the noise measured on that frequency. The decoder is then
run on that frequency as it would be on any other. The recordings named
here should be ones no noise was taken from for training.
"""
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cwdecoder import decoder as D
from cwdecoder import score, synth, wavio
from cwdecoder.elements import Elements
from cwdecoder.lexicon import DEFAULT as LEXICON

from . import noise
from .data import front, key, random_text

CELLS = [(wpm, fading, snr) for wpm in (18, 30) for fading in (False, True) for snr in (10, 5, 0, -3, -6, -9, -12)]
LEAD_S = 1.0
_NETS = {}


def plant(job):
    """One planted signal: (cell, recording, sent, {name: copy})."""
    cell, k, path, nets = job
    wpm, fading, snr = cell
    rng = np.random.default_rng([CELLS.index(cell), k, zlib.crc32(path.split("/")[-1].encode())])
    fs, data = wavio.read(path)
    text = random_text(rng, 800)
    env, _ = key(text, 1.2 / wpm, fs, rng, lead=LEAD_S, tail=1.5)
    span = len(env) / fs
    for _ in range(20):
        start = float(rng.uniform(0, len(data) / fs - span - 1))
        x, fs = wavio.load(path, start=start, end=start + span)
        freqs, density, _ = noise.empty(x, fs)
        if freqs:
            break
    else:
        return None
    f = float(rng.choice(freqs))
    n = min(len(x), len(env))
    g = np.ones(n)
    if fading:                                              # the path fitted to the night recordings (tools/simfade.py)
        g = synth.fading(fs, 5.0, 4.0, rng)(n) * synth.fading(fs, 0.05, 3.0, rng)(n)
    amp = np.sqrt(10 ** (snr / 10) * density(f) * synth.SNR_REF_BW)
    x = x[:n] + amp * env[:n] * g * np.exp(2j * np.pi * (f * np.arange(n) / fs + rng.random()))
    y, fs_y, level = front(x, fs, f)
    out = {}
    for name, weights in nets:
        if weights and weights not in _NETS:
            _NETS[weights] = Elements.load(weights)
        out[name] = " ".join(t.text for t in D.decode_track(y, fs_y, level, LEXICON, None, _NETS.get(weights)))
    return cell, path, text, out


def main():
    cut = sys.argv.index("--")
    nets = [("classic", None)] + [tuple(a.split("=", 1)) for a in sys.argv[1:cut]]
    paths = sys.argv[cut + 1:]
    jobs = [(c, k, p, nets) for c in CELLS for k, p in enumerate(paths)]
    with ProcessPoolExecutor(8) as pool:
        done = [r for r in pool.map(plant, jobs, chunksize=2) if r]
    names = [n for n, _ in nets]
    err = {n: {} for n in names}
    for cell, path, text, copies in done:
        for n in names:
            r = score.align(text, copies[n], free_ends=False)
            for where in (cell, path, "all"):
                e = err[n].setdefault(where, [0, 0])
                e[0] += min(r.errors, r.ref_len)
                e[1] += r.ref_len
    rate = lambda n, where: 100.0 * err[n][where][0] / err[n][where][1] if where in err[n] else float("nan")
    snrs = sorted({c[2] for c in CELLS}, reverse=True)
    print("%d signals planted in %d recordings" % (len(done), len(set(paths))))
    for wpm in sorted({c[0] for c in CELLS}):
        for fading in (False, True):
            print("\n%d WPM, %s: CER %% by strength (dB in 2500 Hz)" % (wpm, "fading path" if fading else "steady"))
            print("%-10s" % "" + "".join("%7d" % s for s in snrs))
            for n in names:
                print("%-10s" % n + "".join("%7.1f" % rate(n, (wpm, fading, s)) for s in snrs))
    print("\nby recording" + " " * 44 + "".join("%10s" % n for n in names))
    for p in sorted(set(paths)):
        print("%-56s" % p.split("/")[-1][:56] + "".join("%10.2f" % rate(n, p) for n in names))
    print("%-56s" % "all" + "".join("%10.2f" % rate(n, "all") for n in names))


if __name__ == "__main__":
    main()
