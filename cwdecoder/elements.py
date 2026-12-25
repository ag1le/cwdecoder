"""An optional stage: a small network that says what the key was doing.

The decoder as it is decides key down or up by thresholds on the
envelope. This stage puts a trained network in their place. It is given
what the decoder already knows of one signal (the baseband with the
carrier at zero, the noise, the dot length) and says for every step,
eight to the unit, whether that step is part of a dot, a dash, or the
space between elements, letters or words. Everything after it, from the
timing fit to the word list, stays as it is.

The network is trained on simulated signals (see nn/). Its weights are
plain arrays in an .npz file and it runs in numpy.
"""
import os

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import erf

STEPS = 8                 # steps to the unit
ELEMENT, LETTER, WORD, DOT, DASH = range(5)      # what a step belongs to
CHANNELS = ("long", "fine", "level", "phase", "beside")
DOT_STEPS = (3, 14)       # how long a dot may last, in steps, and
DASH_STEPS = (15, 48)     # a dash: wide enough for a heavy fist and for an end lost in a fade
GAP_STEPS = 3             # the shortest space


def _hann(n):
    h = np.hanning(n + 2)[1:-1]
    return h / h.sum()


def features(y, fs_y, noise, unit):
    """The network's input for one signal: (channels, steps), STEPS to the unit.

    `noise` is the noise power in the full baseband, one figure or one a
    sample, and `unit` the dot length in seconds. Channels, in CHANNELS
    order: power in a filter one unit long and in one half as long, in
    dB over the noise there (divided by 20); the first again, against the
    key-down level around it; how far the phase turned since the last
    step (in half turns: steady under a carrier, anything in noise); and
    the power a little way off the frequency on both sides, where keying
    leaves nothing and static and neighbours do.
    """
    noise = np.broadcast_to(np.asarray(noise, float), y.shape)
    at = np.arange(0.0, len(y) / fs_y, unit / STEPS) * fs_y
    idx = np.arange(len(y))
    take = lambda v: np.interp(at, idx, v)
    h1, h2 = _hann(int(round(unit * fs_y)) | 1), _hann(int(round(0.5 * unit * fs_y)) | 1)
    a1, a2 = np.convolve(y, h1, mode="same"), np.convolve(y, h2, mode="same")
    db = lambda p, h: 10 * np.log10(take(p) / (take(noise) * float((h ** 2).sum())) + 1e-3)
    long_, fine = db(np.abs(a1) ** 2, h1), db(np.abs(a2) ** 2, h2)
    level = uniform_filter1d(maximum_filter1d(long_, 32 * STEPS + 1), 8 * STEPS)
    z = take(a2.real) + 1j * take(a2.imag)
    phase = np.angle(z * np.conj(np.r_[z[:1], z[:-1]])) / np.pi
    off = min(6.0 / unit, 0.4 * fs_y)
    turn = np.exp(2j * np.pi * off * idx / fs_y)
    beside = 0.5 * (np.abs(np.convolve(y * turn, h2, mode="same")) ** 2 + np.abs(np.convolve(y * np.conj(turn), h2, mode="same")) ** 2)
    return np.stack([long_ / 20, fine / 20, (long_ - level) / 20, phase, db(beside, h2) / 20]).astype(np.float32)


_GELU_STEP = 2000.0       # entries to the unit of a table of the activation from -6 to 6
_GELU_AT = np.arange(-6.0, 6.0 + 1e-9, 1.0 / _GELU_STEP)
_GELU = (0.5 * _GELU_AT * (1.0 + erf(_GELU_AT / np.sqrt(2.0)))).astype(np.float32)


def _gelu(x):
    """x times the share of a normal distribution below x, from a table
    (the function itself is slow); beyond the table it is 0 and x."""
    at = np.clip((x + 6.0) * _GELU_STEP + 0.5, 0, len(_GELU) - 1).astype(np.int32)
    return np.where(x > 6.0, x, _GELU[at])


def _conv(x, w, b, dilation=1):
    """Convolution over time, zeros beyond the ends: x (channels, steps), w (out, in, taps)."""
    taps, n = w.shape[2], x.shape[1]
    pad = dilation * (taps // 2)
    xp = np.pad(x, ((0, 0), (pad, pad)))
    out = b[:, None].astype(np.float32).repeat(n, axis=1)
    for k in range(taps):
        out += w[:, :, k] @ xp[:, k * dilation:k * dilation + n]
    return out


class Elements:
    """The trained network. `Elements.load(path)` reads its weights."""

    def __init__(self, arrays):
        self.channels = [str(c) for c in arrays["channels"]]
        self.rows = [CHANNELS.index(c) for c in self.channels]
        self.dilations = [int(d) for d in arrays["dilations"]]
        self.w = {k: np.asarray(v, np.float32) for k, v in arrays.items() if k not in ("channels", "dilations")}

    @classmethod
    def load(cls, path=None):
        """The network stored in `path`, or the one that comes with the program."""
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "elements.npz")
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def probabilities(self, x):
        """(5, steps): how likely each step is each of ELEMENT .. DASH, from features (channels, steps)."""
        w = self.w
        h = _gelu(_conv(x[self.rows], w["in.w"], w["in.b"]))
        for i, d in enumerate(self.dilations):
            r = _gelu(_conv(h, w["%d.a.w" % i], w["%d.a.b" % i], d))
            h = _gelu(h + _conv(r, w["%d.b.w" % i], w["%d.b.b" % i], d))
        z = _conv(h, w["out.w"], w["out.b"])
        z -= z.max(axis=0)
        p = np.exp(z)
        return p / p.sum(axis=0)

    def read(self, y, fs_y, noise, unit):
        """Probabilities (5, steps) for one signal, and the length of a step in seconds."""
        return self.probabilities(features(y, fs_y, noise, unit)), unit / STEPS


def marks(prob):
    """The likeliest keying given the probabilities (5, steps): a list of
    (first step, steps, is dash) for every dot and dash.

    Each step on its own would be read as whatever is likeliest there, and
    a dip in the middle of a dash would cut it in two. Here the steps are
    read together: a dot and a dash each have a length they can be, the
    spaces between them at least GAP_STEPS, and of all keyings that obey
    this the one that fits the probabilities best is taken. Two halves
    that both look like parts of a dash, too short to be dashes
    themselves, come out as one.
    """
    lp = np.log(np.maximum(prob.astype(np.float64), 1e-6))
    n = lp.shape[1]
    cg = np.r_[0.0, np.cumsum(np.log(np.maximum(prob[:3].sum(axis=0).astype(np.float64), 1e-6)))]
    cm = [np.r_[0.0, np.cumsum(lp[DOT])], np.r_[0.0, np.cumsum(lp[DASH])]]
    spans = (DOT_STEPS, DASH_STEPS)
    G, M = np.full(n + 1, -np.inf), np.full(n + 1, -np.inf)     # best score with a space, a mark, ending before step t
    G[0] = 0.0
    h = [np.full(n + 1, -np.inf), np.full(n + 1, -np.inf)]      # G[s] - cm[c][s]: a mark of kind c begun at s
    h[0][0] = h[1][0] = 0.0
    back_m = np.zeros((n + 1, 2), np.int32)                     # kind and length of the mark ending before t
    grew = np.zeros(n + 1, bool)                                # the space before t went on from t - 1
    for t in range(1, n + 1):
        best = -np.inf
        for c, (lo, hi) in enumerate(spans):
            a, b = max(0, t - hi), t - lo + 1
            if b > a:
                k = int(h[c][a:b].argmax())
                v = h[c][a + k] + cm[c][t]
                if v > best:
                    best, back_m[t] = v, (c, t - a - k)
        M[t] = best
        on = G[t - 1] + cg[t] - cg[t - 1]
        new = M[t - GAP_STEPS] + cg[t] - cg[t - GAP_STEPS] if t >= GAP_STEPS else -np.inf
        G[t], grew[t] = (on, True) if on >= new else (new, False)
        h[0][t], h[1][t] = G[t] - cm[0][t], G[t] - cm[1][t]
    out, t, in_gap = [], n, G[n] >= M[n]
    while t > 0:
        if in_gap:
            if grew[t]:
                t -= 1
            else:
                t -= GAP_STEPS
                in_gap = False
        else:
            c, d = back_m[t]
            out.append((t - d, int(d), bool(c)))
            t -= d
            in_gap = True
    return out[::-1]
