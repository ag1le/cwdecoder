"""Build a self-contained HTML viewer for a decoded recording.

Usage: python -m cwdecoder.ui FILE.wav [-o OUT.html] [--lo HZ] [--no-open]

The page shows a waterfall with the decoded stations placed at their
frequencies, the text of every transmission, and plays the recording with a
cursor that follows along. Everything (image, audio, data) is embedded, so
the file can be opened directly in a browser.
"""
import argparse
import base64
import json
import os
import struct
import webbrowser
import zlib

import numpy as np

from . import wavio
from .callsign import LEVELS, Validator, elect
from .decoder import decode
from .lexicon import Lexicon

DISPLAY_BIN_HZ = 11.7     # waterfall frequency resolution
DISPLAY_FPS = 94.0        # waterfall columns per second
MAX_ROWS = 640
MAX_AUDIO_BYTES = 40 << 20
DEFAULT_DATA_DIR = "data"

# waterfall colours: night blue -> teal -> pale yellow
_STOPS = [(0.00, (6, 10, 18)), (0.30, (14, 44, 84)), (0.55, (24, 120, 140)),
          (0.78, (120, 200, 170)), (1.00, (255, 246, 196))]


def _lut():
    x = np.linspace(0, 1, 256)
    pos = [p for p, _ in _STOPS]
    return np.stack([np.interp(x, pos, [c[i] for _, c in _STOPS]) for i in range(3)], axis=1).astype(np.uint8)


def _png(rgb):
    """Encode an (h, w, 3) uint8 array as PNG."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def waterfall(x, fs):
    """Waterfall image of the receiver passband.

    Returns (png bytes, width, height, f_low, f_high, columns per second);
    the top row of the image is f_high.
    """
    nfft = 1 << int(round(np.log2(fs / DISPLAY_BIN_HZ)))
    hop = max(1, int(round(fs / DISPLAY_FPS)))
    win = np.hanning(nfft + 1)[:-1]
    is_iq = np.iscomplexobj(x)
    x = np.concatenate([np.zeros(nfft // 2, x.dtype), x, np.zeros(nfft // 2, x.dtype)])
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    cols = []
    for i in range(0, len(frames), 1024):
        blk = frames[i:i + 1024] * win
        s = np.fft.fftshift(np.fft.fft(blk, axis=1), axes=1) if is_iq else np.fft.rfft(blk, axis=1)
        cols.append((s.real ** 2 + s.imag ** 2).astype(np.float32))
    P = np.concatenate(cols)                                   # (time, freq)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)) if is_iq else np.fft.rfftfreq(nfft, 1 / fs)

    floor = np.median(P, axis=0)
    inband = np.flatnonzero(floor > 0.03 * np.percentile(floor, 90))
    lo, hi = int(inband[0]), int(inband[-1]) + 1
    P, freqs = P[:, lo:hi], freqs[lo:hi]
    pool = int(np.ceil(P.shape[1] / MAX_ROWS))
    if pool > 1:
        n = P.shape[1] // pool * pool
        P = P[:, :n].reshape(len(P), -1, pool).max(axis=2)
        freqs = freqs[:n].reshape(-1, pool).mean(axis=1)
    db = 10 * np.log10(np.maximum(P, 1e-30))
    ref = float(np.median(db))
    img = np.clip((db - (ref - 2)) / 34.0, 0, 1) ** 0.8      # 34 dB from just under the noise median
    rgb = _lut()[(img * 255).astype(np.uint8)]                 # (time, freq, 3)
    rgb = np.ascontiguousarray(rgb.transpose(1, 0, 2)[::-1])   # rows = freq, high on top
    step = float(freqs[1] - freqs[0])
    return _png(rgb), rgb.shape[1], rgb.shape[0], float(freqs[0] - step / 2), float(freqs[-1] + step / 2), fs / hop


def build(path, lo=None, validator=None, swap_iq=False):
    """HTML page (str) for the recording at `path`."""
    x, fs = wavio.load(path, swap_iq)
    lo = wavio.guess_lo(path) if lo is None else lo
    signals = decode(x, fs, Lexicon(validator.known if validator else ()))
    png, w, h, f_low, f_high, fps = waterfall(x, fs)

    sigs = []
    for s in sorted(signals, key=lambda s: -s.freq):
        calls = [{"call": e.call, "status": e.status.name.lower() if e.status is not None else "unchecked",
                  "count": e.count, "variants": list(e.variants), "suggest": e.suggest}
                 for e in elect(s.callsign_copies, validator)]
        sigs.append({
            "freq": round(s.freq, 1), "snr": round(s.snr_db, 1), "wpm": round(s.wpm),
            "calls": calls,
            "tx": [{"start": round(t.start, 2), "end": round(t.end, 2), "wpm": round(t.wpm),
                    "snr": round(t.snr_db, 1), "text": t.text} for t in s.transmissions],
        })
    audio = ""
    if os.path.getsize(path) <= MAX_AUDIO_BYTES:
        with open(path, "rb") as f:
            audio = "data:audio/wav;base64," + base64.b64encode(f.read()).decode()
    data = {
        "file": os.path.basename(path), "duration": round(len(x) / fs, 2), "lo": lo,
        "fLow": f_low, "fHigh": f_high, "fps": fps, "w": w, "h": h, "signals": sigs,
        "validated": validator is not None,
    }
    with open(os.path.join(os.path.dirname(__file__), "viewer.html"), encoding="utf-8") as f:
        page = f.read()
    return (page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
            .replace("__WATERFALL__", "data:image/png;base64," + base64.b64encode(png).decode())
            .replace("__AUDIO__", audio)
            .replace("__TITLE__", data["file"].replace("&", "&amp;").replace("<", "&lt;")))


def main():
    ap = argparse.ArgumentParser(prog="cwdecoder.ui", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("-o", "--output", help="HTML file to write (default: next to nothing, in ./views/)")
    ap.add_argument("--lo", type=float, help="dial frequency in Hz (default: taken from the file name)")
    ap.add_argument("--swap-iq", action="store_true")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else None)
    ap.add_argument("--level", choices=list(LEVELS), default="normal")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in a browser")
    args = ap.parse_args()

    validator = Validator(args.data_dir, level=args.level) if args.data_dir else None
    out = args.output or os.path.join("views", os.path.splitext(os.path.basename(args.wav))[0] + ".html")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(build(args.wav, args.lo, validator, args.swap_iq))
    print(os.path.abspath(out))
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
