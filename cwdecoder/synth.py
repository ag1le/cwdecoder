"""Synthetic CW test signals."""
import numpy as np

from .morse import pattern, symbols

SNR_REF_BW = 2500.0  # Hz; SNR figures are key-down power over noise in this bandwidth


def keying(text, wpm, fs, rise=0.005, jitter=0.0, rng=None):
    """Key-down envelope (0..1) for `text` with raised-cosine edges.

    `jitter` is the relative standard deviation applied to every element and
    gap length, to imitate hand keying.
    """
    rng = rng or np.random.default_rng(0)
    dot = 1.2 / wpm

    def dur(units):
        d = units * dot
        if jitter:
            d *= max(0.3, 1 + jitter * rng.standard_normal())
        return int(round(d * fs))

    parts = []
    for word in text.upper().split():
        for ch in symbols(word):
            for el in pattern(ch):
                parts.append(np.ones(dur(1 if el == "." else 3)))
                parts.append(np.zeros(dur(1)))
            parts[-1] = np.zeros(dur(3))
        parts[-1] = np.zeros(dur(7))
    env = np.concatenate(parts)
    n = max(1, int(rise * fs))
    kernel = np.hanning(n + 2)[1:-1]
    return np.convolve(env, kernel / kernel.sum(), mode="same")


def tone(text, freq, wpm, fs, start=0.0, amp=1.0, **kw):
    """Keyed real tone, preceded by `start` seconds of silence."""
    env = np.concatenate([np.zeros(int(start * fs)), keying(text, wpm, fs, **kw)])
    t = np.arange(len(env)) / fs
    return amp * env * np.cos(2 * np.pi * freq * t)


def fade(signal, fs, depth_db, period, phase=0.0):
    """Apply periodic fading: the amplitude swings smoothly between full and
    `depth_db` below it, once every `period` seconds. A third of a second
    and 10 dB is what a strong station on 40 m does at night, within the
    length of a single dash."""
    t = np.arange(len(signal)) / fs
    return signal * 10 ** (-depth_db / 20 * (0.5 - 0.5 * np.cos(2 * np.pi * t / period + phase)))


def mix(signals, fs, snr_db=None, pad=0.5, rng=None):
    """Sum real signals and add white noise.

    `snr_db` is the SNR of a unit-amplitude signal in SNR_REF_BW.
    """
    rng = rng or np.random.default_rng(1)
    n = max(len(s) for s in signals) + int(pad * fs)
    out = np.zeros(n)
    for s in signals:
        out[:len(s)] += s
    if snr_db is not None:
        noise_power = 0.5 / 10 ** (snr_db / 10) * (fs / 2) / SNR_REF_BW
        out += rng.standard_normal(n) * np.sqrt(noise_power)
    return out
