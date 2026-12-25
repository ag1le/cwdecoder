"""Noise off the air for the training examples: what an empty frequency holds.

    python -m nn.noise out.npy recording.wav ...     at most PER_FILE clips from each recording

White noise is the least of what a band holds. On a frequency nobody is
using there is static, the clicks and the splatter of the stations
around, the hum of whatever is switched on in the house, and a receiver
that is overloaded now and then. A clip here is CLIP_S seconds of such
a frequency, at the baseband rate of the examples, scaled so that the
decoder's own figure for the noise there is one all the way through:
the level is taken out, what the noise is like is kept.

A frequency counts as empty where the decoder detects nothing within
CLEAR_HZ at any time in the stretch.
"""
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from cwdecoder import decoder as D
from cwdecoder import wavio

FS_Y = 1000.0             # as in data.py
CLIP_S = 40.0
STRETCH_S = 280.0         # a recording is gone through in stretches of this length (a whole number of clips)
STRETCHES = 8             # ... of which at most this many are used, drawn at random,
FREQS = 6                 # with this many empty frequencies from each
PER_FILE = 150            # clips kept from one recording
CLEAR_HZ = 100.0          # nothing detected this close
INSIDE_HZ = 350.0         # and the receiver's passband reaches this far either side
STEP_HZ = 250.0           # frequencies tried are this far apart
LEVEL = (0.5, 2.0)        # a clip's usual level (the median over half seconds) is within this of the decoder's figure


def empty(x, fs):
    """The front end's view of a stretch, and the frequencies in it that are empty.

    Returns (frequencies, density, noise): density(f) is the noise power
    per hertz at f, and noise(f, y, fs_y) the decoder's figure for the
    noise at every sample of the baseband y taken at f.
    """
    P, freqs, dt, wss = D.stft_power(x, fs)
    gain, band = D.noise_gain(P)
    P /= gain[:, None]
    N = D.noise_floor(P)
    bin_hz = freqs[1] - freqs[0]
    taken = np.array([freqs[0] + p * bin_hz for p in D.detect(P, N, freqs, dt, np.iscomplexobj(x), band)])
    inside = freqs[band]
    out = []
    for f in np.arange(inside.min() + INSIDE_HZ, inside.max() - INSIDE_HZ, STEP_HZ):
        k = np.abs(freqs - f) <= INSIDE_HZ
        if band[k].all() and (not len(taken) or np.abs(taken - f).min() > CLEAR_HZ) and (np.iscomplexobj(x) or f > INSIDE_HZ):
            out.append(float(f))
    nfft = 1 << int(round(np.log2(fs / D.BIN_HZ)))
    frame_t = np.arange(len(gain)) * dt + 0.5 * nfft / fs

    def density(f):
        return float(N[int(np.argmin(np.abs(freqs - f)))]) / (fs * wss)

    def noise(f, y, fs_y):
        level = density(f) * fs_y * np.interp(np.arange(len(y)) / fs_y, frame_t, gain)
        over = D.gap_noise(y, fs_y) / level
        lo, hi = D.GAP_NOISE_OVER
        return level * (1 + np.clip((over - lo) / (hi - lo), 0, 1) * (over - 1))

    return out, density, noise


def baseband(x, fs, f):
    """The band around f at FS_Y, as `decoder.baseband` takes it but left where it is:
    with nobody sending there is no carrier to centre on."""
    q = max(1, int(round(fs / D.ENV_FS)))
    y = resample_poly(x * np.exp(-2j * np.pi * f * np.arange(len(x)) / fs), 1, q)
    return y, fs / q


def to_rate(y, fs_y):
    r = Fraction(FS_Y / fs_y).limit_denominator(100)
    return y if abs(fs_y / FS_Y - 1) < 1e-3 else resample_poly(y, r.numerator, r.denominator)


def clips(path):
    """Clips from one recording: (PER_FILE at most, samples) complex64."""
    rng = np.random.default_rng(zlib.crc32(path.split("/")[-1].encode()))
    fs, data = wavio.read(path)
    total = len(data) / fs
    starts = np.arange(0.0, max(total - CLIP_S, 0.1), STRETCH_S)
    out = []
    for start in rng.permutation(starts)[:STRETCHES]:
        x, fs = wavio.load(path, start=start, end=start + STRETCH_S)
        if len(x) < (CLIP_S + 1) * fs:
            continue
        freqs, _, noise = empty(x, fs)
        for f in rng.permutation(freqs)[:FREQS]:
            y, fs_y = baseband(x, fs, f)
            y = to_rate(y / np.sqrt(noise(f, y, fs_y)), fs_y)
            n = int(CLIP_S * FS_Y)
            for a in range(0, len(y) - n + 1, n):
                c = y[a:a + n]
                usual = np.median((np.abs(c[:n - n % 500]) ** 2).reshape(-1, 500).mean(axis=1))
                if LEVEL[0] < usual < LEVEL[1]:
                    out.append(c.astype(np.complex64))
    keep = rng.permutation(len(out))[:PER_FILE]
    return np.array([out[i] for i in sorted(keep)], np.complex64).reshape(-1, int(CLIP_S * FS_Y))


def describe(bank):
    """How far the clips are from white noise: one line."""
    p = np.abs(bank) ** 2
    half = p.reshape(len(p), -1, 500).mean(axis=2)
    loud = (half.max(axis=1) > 4).mean()
    return ("mean power %.2f; in %.0f%% of the clips some half second is 6 dB or more above the usual level; "
            "samples 10 dB above it: %.2f%% (white noise: %.3f%%)" % (p.mean(), 100 * loud, 100 * (p > 10).mean(), 100 * np.exp(-10)))


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(clips, paths))
    for path, c in zip(paths, got):
        print("%4d clips  %s" % (len(c), path.split("/")[-1]), flush=True)
    bank = np.concatenate(got)
    np.save(out, bank)
    print("%d clips (%.1f hours) in %s\n%s" % (len(bank), len(bank) * CLIP_S / 3600, out, describe(bank)))


if __name__ == "__main__":
    main()
