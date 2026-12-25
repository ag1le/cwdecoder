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


def tone(text, freq, wpm, fs, start=0.0, amp=1.0, path=None, **kw):
    """Keyed real tone, preceded by `start` seconds of silence.

    `path` is a function giving the complex gain of the path for a number
    of samples (see `fading`).
    """
    env = np.concatenate([np.zeros(int(start * fs)), keying(text, wpm, fs, **kw)])
    t = np.arange(len(env)) / fs
    if path is None:
        return amp * env * np.cos(2 * np.pi * freq * t)
    return amp * env * (path(len(env)) * np.exp(2j * np.pi * freq * t)).real


def fading(fs, spread_hz, steady_db=None, rng=None):
    """A path that fades at random: returns a function of the number of samples.

    The signal arrives scattered: its gain is complex Gaussian noise with a
    Gaussian spectrum `spread_hz` wide (two standard deviations), as in the
    Watterson model of an ionospheric path. That is Rayleigh fading: 10 dB
    down a tenth of the time, 20 dB down a hundredth, and the nulls last
    about 0.03 / spread_hz seconds at 20 dB. With `steady_db`, a steady ray
    that many dB above the scattered power arrives as well, and the nulls
    are shallower and rarer. The mean power is one.
    """
    rng = rng or np.random.default_rng(2)
    rate = max(50.0, 40.0 * spread_hz)                   # the gain is drawn at this rate and interpolated

    def gain(n):
        m = int(np.ceil(n / fs * rate)) + 2
        f = np.fft.fftfreq(m, 1 / rate)
        shape = np.exp(-0.5 * (f / (0.5 * spread_hz)) ** 2)
        g = np.fft.ifft(np.fft.fft(rng.standard_normal(m) + 1j * rng.standard_normal(m)) * shape)
        g /= np.sqrt((np.abs(g) ** 2).mean())
        if steady_db is not None:
            k = 10 ** (steady_db / 10)
            g = (np.sqrt(k) + g) / np.sqrt(k + 1)
        at = np.arange(n) / fs * rate
        return np.interp(at, np.arange(m), g.real) + 1j * np.interp(at, np.arange(m), g.imag)

    return gain


def static(n, fs, per_second, level_db, length=0.02, rng=None):
    """Crashes of static: bursts of white noise, `per_second` of them on
    average, each about `length` seconds long and about `level_db` above
    noise of unit power per sample (both vary from one to the next)."""
    rng = rng or np.random.default_rng(3)
    out = np.zeros(n)
    for at in np.flatnonzero(rng.random(n) < per_second / fs):
        m = max(2, int(rng.exponential(length) * fs))
        burst = rng.standard_normal(m) * np.hanning(m) * 10 ** ((level_db + 6 * rng.standard_normal()) / 20)
        out[at:at + m] += burst[:n - at]
    return out


def fade(signal, fs, depth_db, period, phase=0.0):
    """Apply periodic fading: the amplitude swings smoothly between full and
    `depth_db` below it, once every `period` seconds. A third of a second
    and 10 dB is what a strong station on 40 m does at night, within the
    length of a single dash."""
    t = np.arange(len(signal)) / fs
    return signal * 10 ** (-depth_db / 20 * (0.5 - 0.5 * np.cos(2 * np.pi * t / period + phase)))


def mix(signals, fs, snr_db=None, pad=0.5, rng=None, crashes=None):
    """Sum real signals and add white noise.

    `snr_db` is the SNR of a unit-amplitude signal in SNR_REF_BW. `crashes`
    adds static to the noise: (how many a second, dB above the noise).
    """
    rng = rng or np.random.default_rng(1)
    n = max(len(s) for s in signals) + int(pad * fs)
    out = np.zeros(n)
    for s in signals:
        out[:len(s)] += s
    if snr_db is not None:
        noise_power = 0.5 / 10 ** (snr_db / 10) * (fs / 2) / SNR_REF_BW
        out += rng.standard_normal(n) * np.sqrt(noise_power)
        if crashes is not None:
            out += static(n, fs, *crashes, rng=rng) * np.sqrt(noise_power)
    return out
