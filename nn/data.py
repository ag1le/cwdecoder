"""Features, labels and training examples for the element network.

The network replaces one stage of the decoder: from the baseband of one
signal to what the key was doing, a step at a time. Everything before
that stage is kept and feeds it: the carrier is already at zero, the
noise is measured, and the speed is known to a few per cent. So the
input is drawn on a time scale of eight steps to the unit, in decibels
over the noise, and a network never has to learn speed or gain.

    python -m nn.data train 24000 out.pkl     examples made at the baseband
    python -m nn.data test out.pkl            a test set made as audio, through the decoder's own front end
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from cwdecoder import decoder as D
from cwdecoder import synth
from cwdecoder.elements import CHANNELS, DASH, DOT, ELEMENT, LETTER, STEPS, WORD, features  # noqa: F401
from cwdecoder.morse import CODE, pattern, symbols

FS_Y = 1000.0             # sample rate of the baseband the examples are made at
SETS = {                  # the inputs compared: which channels a network sees
    "B": ("long",),
    "C": ("long", "fine", "level"),
    "D": ("long", "fine", "level", "phase"),
    "E": ("long", "fine", "level", "phase", "beside"),
}
SPEC_HZ = 250.0           # frame rate of the plain spectrogram (input A)
SPEC_WINDOW = 32          # samples at FS_Y: bins 31 Hz apart
SPEC_BINS = 3             # bins kept either side of the carrier

_LETTERS = [c for c in CODE if c.isalpha()]
_DIGITS = [c for c in CODE if c.isdigit()]
_OTHER = [c for c in CODE if not c.isalnum()]


def spectrogram(y, fs_y):
    """The plain input: log power in the bins around the carrier, SPEC_HZ
    frames a second whatever the speed, with only its median taken off."""
    hop = int(round(fs_y / SPEC_HZ))
    frames = np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(SPEC_WINDOW // 2, complex), y, np.zeros(SPEC_WINDOW // 2, complex)], SPEC_WINDOW)[::hop]
    S = np.abs(np.fft.fft(frames * np.hanning(SPEC_WINDOW), axis=1)) ** 2
    S = np.concatenate([S[:, -SPEC_BINS:], S[:, :SPEC_BINS + 1]], axis=1).T
    L = 10 * np.log10(S + 1e-12)
    return ((L - np.median(L)) / 20).astype(np.float32)


def _edge(n):
    h = np.hanning(n + 2)[1:-1]
    return h / h.sum()


def random_text(rng, units):
    """Characters at random in words of one to seven: nothing a network
    could learn to guess from the letters before."""
    words, n = [], 0
    while n < units:
        w = "".join(rng.choice(_LETTERS if r < 0.7 else _DIGITS if r < 0.9 else _OTHER) for r in rng.random(rng.integers(1, 8)))
        words.append(w)
        n += sum(sum(1 if e == "." else 3 for e in CODE[c]) + len(CODE[c]) + 2 for c in w) + 4
    return " ".join(words)


def key(text, unit, fs, rng, jitter=0.0, weight=0.0, rise=0.005, lead=1.0, tail=1.0, dash=3.0, letter=3.0, word=7.0):
    """Key-down envelope (0..1) and what each sample belongs to.

    `jitter` is the relative spread of every length, `weight` what every
    mark gains from the space after it, in units; `dash`, `letter` and
    `word` are the lengths of a dash and of the spaces between letters
    and words, in units, for a fist that is not a machine's.
    """
    segs = [(lead, 0, WORD)]
    for each in text.split():
        for ch in symbols(each):
            for e in pattern(ch):
                segs.append(((1 if e == "." else dash) * unit + weight * unit, 1, DOT if e == "." else DASH))
                segs.append((unit - weight * unit, 0, ELEMENT))
            segs[-1] = (letter * unit - weight * unit, 0, LETTER)
        segs[-1] = (word * unit - weight * unit, 0, WORD)
    segs[-1] = (tail, 0, WORD)
    env, lab = [], []
    for k, (d, on, what) in enumerate(segs):
        if jitter and 0 < k < len(segs) - 1:
            d *= max(0.5, 1 + jitter * rng.standard_normal())
        n = max(1, int(round(d * fs)))
        env.append(np.full(n, float(on)))
        lab.append(np.full(n, what, np.int8))
    env, lab = np.concatenate(env), np.concatenate(lab)
    return np.convolve(env, _edge(max(1, int(rise * fs))), mode="same"), lab


def _noise(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def example(seed):
    """One training example, made at the baseband with noise of unit power:
    a keyed carrier through a path drawn at random, and at times static,
    a carrier close by or another station beside it."""
    rng = np.random.default_rng(seed)
    wpm = float(np.exp(rng.uniform(np.log(10), np.log(45))))
    unit = 1.2 / wpm
    text = random_text(rng, 150)
    hand = rng.random() < 0.5                               # a machine, or a hand: uneven, with dashes and spaces of its own
    letter = rng.uniform(2.6, 4.5) if hand else 3.0
    env, lab = key(text, unit, FS_Y, rng, jitter=rng.uniform(0.05, 0.2) if hand else rng.uniform(0, 0.05), weight=rng.uniform(-0.12, 0.12),
                   rise=rng.uniform(0.002, 0.008), lead=rng.uniform(0.3, 1.5), tail=rng.uniform(0.3, 1.5),
                   dash=rng.uniform(2.6, 4.2) if hand else 3.0, letter=letter, word=letter * rng.uniform(1.8, 2.8) if hand else 7.0)
    n = len(env)
    t = np.arange(n) / FS_Y
    snr = rng.uniform(-12, 30) if rng.random() < 0.75 else rng.uniform(30, 48)
    amp = np.sqrt(10 ** (snr / 10) * synth.SNR_REF_BW / FS_Y)
    g = np.ones(n, complex)
    kind = rng.random()
    faded = kind < 0.7
    if kind < 0.45:                                         # scattered: nulls at random
        g = synth.fading(FS_Y, float(np.exp(rng.uniform(np.log(0.3), np.log(8)))), None if rng.random() < 0.4 else rng.uniform(0, 8), rng)(n)
    elif faded:                                             # two rays beating: a smooth ripple, as often as not at the pace of the keying
        r = 10 ** (-rng.uniform(3, 25) / 20)
        beat = 1.0 / (unit * float(np.exp(rng.uniform(np.log(1.5), np.log(12)))))
        wander = np.cumsum(1 + 0.2 * synth.fading(FS_Y, 0.2, None, rng)(n).real) / FS_Y
        g = (1 + (1 - r) / (1 + r) * np.exp(2j * np.pi * (beat * wander + rng.random()))) / (1 + (1 - r) / (1 + r))
    if faded and rng.random() < 0.5:
        g = g * synth.fading(FS_Y, rng.uniform(0.03, 0.1), 3.0, rng)(n)
    y = amp * env * g * np.exp(2j * np.pi * (rng.uniform(-1.5, 1.5) * t + rng.random())) + _noise(rng, n)
    if rng.random() < 0.2:                                  # static
        for at in np.flatnonzero(rng.random(n) < rng.uniform(0.2, 2.0) / FS_Y):
            m = max(2, int(rng.exponential(0.02) * FS_Y))
            y[at:at + m] += (_noise(rng, m) * np.hanning(m) * 10 ** (rng.uniform(10, 25) / 20))[:n - at]
    if rng.random() < 0.1:                                  # a carrier a few hertz away, for a while
        a, b = sorted(rng.integers(0, n, 2))
        y[a:b] += amp * 10 ** (rng.uniform(-30, -6) / 20) * np.exp(2j * np.pi * rng.choice([-1, 1]) * rng.uniform(2, 40) * t[a:b])
    if rng.random() < 0.15:                                 # another station beside it
        other, _ = key(random_text(rng, 200), 1.2 / rng.uniform(12, 40), FS_Y, rng, lead=rng.uniform(0, 2))
        m = min(n, len(other))
        y[:m] += amp * 10 ** (rng.uniform(-10, 15) / 20) * other[:m] * np.exp(2j * np.pi * rng.choice([-1, 1]) * rng.uniform(60, 250) * t[:m])
    noise_seen = 10 ** (1.5 * rng.standard_normal() / 10)   # the decoder's figure is good to a decibel or two
    unit_seen = unit * float(np.exp(np.clip(0.03 * rng.standard_normal(), -0.07, 0.07)))
    f = features(y, FS_Y, noise_seen, unit_seen)
    at = np.minimum((np.arange(f.shape[1]) * unit_seen / STEPS * FS_Y).astype(int), n - 1)
    spec = spectrogram(y, FS_Y)
    at_a = np.minimum((np.arange(spec.shape[1]) * FS_Y / SPEC_HZ).astype(int), n - 1)
    return dict(feat=f.astype(np.float16), lab=lab[at], spec=spec.astype(np.float16), lab_a=lab[at_a], text=text, wpm=wpm, snr=snr, faded=faded)


def front(x, fs, f_offset):
    """Baseband and noise of the signal at `f_offset`, as `decoder.decode` works them out."""
    P, freqs, dt, wss = D.stft_power(x, fs)
    gain, band = D.noise_gain(P)
    P /= gain[:, None]
    N = D.noise_floor(P)
    nfft = 1 << int(round(np.log2(fs / D.BIN_HZ)))
    frame_t = np.arange(len(gain)) * dt + 0.5 * nfft / fs
    density = float(N[int(np.argmin(np.abs(freqs - f_offset)))]) / (fs * wss)
    y, fs_y, f0 = D.baseband(x, fs, f_offset)
    noise = density * fs_y * np.interp(np.arange(len(y)) / fs_y, frame_t, gain)
    over = D.gap_noise(y, fs_y) / noise
    lo, hi = D.GAP_NOISE_OVER
    return y, fs_y, noise * (1 + np.clip((over - lo) / (hi - lo), 0, 1) * (over - 1))


TEST_FS = 6000
TEST_CELLS = [(wpm, fading, snr) for wpm in (18, 30) for fading in (False, True) for snr in (20, 10, 5, 0, -3, -6, -9)]
TEST_EACH = 12


def test_example(job):
    """One example of the test set: audio as `synth` makes it, decoded by
    the decoder as it is, and the same signal through `front` as the
    network would be given it."""
    from cwdecoder import decode, score
    (wpm, fading, snr), k = job
    rng = np.random.default_rng(100000 + 1000 * TEST_CELLS.index((wpm, fading, snr)) + k)
    text = random_text(rng, 400)
    path = None
    if fading:                                              # the path fitted to the night recordings (tools/simfade.py)
        fast, slow = synth.fading(TEST_FS, 5.0, 4.0, rng), synth.fading(TEST_FS, 0.05, 3.0, rng)
        path = lambda n: fast(n) * slow(n)
    x = synth.mix([synth.tone(text, 700, wpm, TEST_FS, start=1.0, path=path)], TEST_FS, snr_db=snr, rng=rng)
    s = score.pick(decode(x, TEST_FS), 700.0)
    y, fs_y, noise = front(x, TEST_FS, 700.0)
    unit = 1.2 / s.wpm if s is not None and abs(np.log(s.wpm / wpm)) < 0.1 else 1.2 / wpm * 1.03
    return dict(cell=(wpm, fading, snr), text=text, classic=s.text if s else "", feat=features(y, fs_y, noise, unit).astype(np.float16),
                spec=spectrogram(y, fs_y).astype(np.float16), unit=unit, wpm=wpm)


def main():
    if sys.argv[1] == "train":
        n, out = int(sys.argv[2]), sys.argv[3]
        with ProcessPoolExecutor() as pool:
            data = list(pool.map(example, range(n), chunksize=64))
    else:
        out = sys.argv[2]
        with ProcessPoolExecutor() as pool:
            data = list(pool.map(test_example, [(c, k) for c in TEST_CELLS for k in range(TEST_EACH)], chunksize=4))
    with open(out, "wb") as f:
        pickle.dump(data, f, protocol=4)
    print(len(data), "examples in", out)


if __name__ == "__main__":
    main()
