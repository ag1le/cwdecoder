"""WAV input helpers."""
import calendar
import os
import re
import struct

import numpy as np
from scipy.io import wavfile


KIWI_BLOCK = 2048          # bytes of samples between two GPS stamps in a kiwirecorder file


def read(path):
    """Sample rate and the samples of a WAV file as stored, mapped from disk.

    Besides ordinary WAV files this reads what kiwirecorder writes with GPS
    time stamps: a `kiwi` chunk of ten bytes before every 2048 bytes of
    samples, which other readers take for a file of 512 samples.
    """
    with open(path, "rb") as f:
        head = f.read(64)
    at = head.find(b"fmt ")
    if head[:4] == b"RIFF" and at > 0 and head[at + 24:at + 28] == b"kiwi":
        channels, fs = struct.unpack_from("<HI", head, at + 10)
        bits, = struct.unpack_from("<H", head, at + 22)
        stamp, = struct.unpack_from("<I", head, at + 28)
        start = at + 24
        if bits == 16 and head[start + 8 + stamp:start + 12 + stamp] == b"data":
            per = KIWI_BLOCK // (2 * channels)
            record = np.dtype([("skip", "V%d" % (16 + stamp)), ("d", "<i2", (per, channels))])
            n = (os.path.getsize(path) - start) // record.itemsize
            data = np.memmap(path, dtype=record, mode="r", offset=start, shape=(n,))["d"]
            return fs, data.reshape(n * per, channels)
    return wavfile.read(path, mmap=True)


def load(path, swap_iq=False, start=0.0, end=None):
    """Read a WAV file, or the part of it between `start` and `end` seconds.

    Mono is audio; stereo is I/Q (left = I, right = Q).
    Returns (samples scaled to +-1, sample rate).
    """
    fs, data = read(path)
    a = max(0, int(start * fs))
    b = len(data) if end is None else min(len(data), int(end * fs))
    data = np.asarray(data[a:b], dtype=np.float64)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    if data.ndim == 2:
        i, q = data[:, 0], data[:, 1]
        data = (q + 1j * i) if swap_iq else (i + 1j * q)
    return data / (np.abs(data).max() or 1.0), fs


def guess_lo(path):
    """Dial frequency in Hz from a KiwiSDR-style file name, or 0.

    Examples: SND.host_2026-12-21T00_27_28Z_7033.90_usb.wav -> 7033900.0
              20260624T000110Z_7047500_w1njc_40m_iq.wav     -> 7047500.0
    """
    name = os.path.basename(path)
    m = re.search(r"_(\d{2,6}\.\d+)_(usb|cw|cwn|iq)\b", name, re.I)
    if m:
        return float(m.group(1)) * 1000.0
    m = re.match(r"\d{8}T\d{6}Z_(\d{4,8})_", name)          # kiwirecorder: hertz
    return float(m.group(1)) if m else 0.0


def guess_start(path):
    """When a recording began, in seconds since 1970 (UTC), from a KiwiSDR-style file name, or None.

    Examples: w1aw80_2026-12-24T21_58_00Z_3580.50_iq.wav, 20260624T000110Z_7047500_w1njc_40m_iq.wav
    """
    m = re.search(r"(?<!\d)(\d{4})-?(\d{2})-?(\d{2})T(\d{2})_?(\d{2})_?(\d{2})Z", os.path.basename(path))
    if not m:
        return None
    try:
        return float(calendar.timegm(tuple(int(g) for g in m.groups()) + (0, 0, 0)))
    except (ValueError, OverflowError):
        return None
