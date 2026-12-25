"""Decode CW from audio on standard input, for use behind another SDR program.

    some-sdr-program | python -m cwdecoder.pipe -r 12000

Reads real audio samples (32-bit float by default) and prints one line for
each frequency with new text, as it settles:

    <audio frequency in Hz>:<signal-to-noise ratio in dB>:<text>

This is the line format of csdr-cwskimmer, the skimmer of OpenWebRX+, and
the options -r, -f and -i mean what they mean there, so the command can
stand in for it.

The decoder reads the last `--window` seconds again on every pass, and what
it makes of the latest seconds still changes as more of a transmission
arrives. A pipe cannot take a word back, so a word is printed only once it
is `--settle` seconds old. Input is read in step with decoding: if a pass
takes longer than `--every` seconds the next one simply covers more new
audio, and the program falls behind only if the audio arrives faster than
it can be decoded at all.
"""
import argparse
import sys
import time

import numpy as np

from .callsign import Validator
from .decoder import CALL_RE, Hint, decode
from .lexicon import Lexicon
from .live import _remember

SAME_FREQ_HZ = 40.0      # a signal this close to a frequency already printed is the same station
SAME_WORD_S = 0.15       # two passes do not put a word's start at exactly the same instant
FORGET_S = 600.0         # a frequency silent for this long is forgotten


class Skimmer:
    """Rolling decode of an audio stream that gives out each word once."""

    def __init__(self, fs, window_s=45.0, settle_s=8.0, lexicon=None, elements=None):
        self.fs, self.window_s, self.settle_s = fs, window_s, settle_s
        self.lexicon = lexicon if lexicon is not None else Lexicon()
        self.elements = elements
        self.buf = np.zeros(0, np.float32)
        self.total = 0                       # samples received so far
        self.tracks = []                     # {"freq", "label", "until", "last", "profiles", "calls"}

    def feed(self, samples):
        self.buf = np.concatenate([self.buf, np.asarray(samples, np.float32)])[-int(self.window_s * self.fs):]
        self.total += len(samples)

    def step(self, final=False):
        """Decode the window; returns [(frequency in Hz, dB, text)] for the words that have settled since last time."""
        if len(self.buf) < (0.5 if final else 3.0) * self.fs:
            return []
        now = self.total / self.fs
        t0 = now - len(self.buf) / self.fs
        ripe = now if final else now - self.settle_s
        hints = [Hint(tr["freq"], list(tr["profiles"]), frozenset(c for c, n in tr["calls"].items() if n >= 2))
                 for tr in self.tracks]
        out = []
        for s in decode(self.buf, self.fs, self.lexicon, hints, elements=self.elements):
            near = [tr for tr in self.tracks if abs(tr["freq"] - s.freq) < SAME_FREQ_HZ]
            if near:
                tr = min(near, key=lambda tr: abs(tr["freq"] - s.freq))
                tr["freq"] = s.freq
            else:
                # the label is what the reader sees, and stays as it is while the measured frequency wanders
                tr = {"freq": s.freq, "label": int(round(abs(s.freq) / 10.0)) * 10, "until": -1.0, "last": now,
                      "profiles": [], "calls": {}}
                self.tracks.append(tr)
            words, snr = [], None
            for t in s.transmissions:
                _remember(tr["profiles"], t.profile)
                starts = list(t.word_starts)
                # the last word of a transmission may be the first part of one, until the transmission is over
                over = final or t0 + t.end <= ripe
                for k, (word, start) in enumerate(zip(t.text.split(" "), starts)):
                    at = t0 + start
                    if k == len(starts) - 1 and not over:
                        break
                    # the window's first word may be the tail of one; it was given out whole when it was inside
                    if tr["until"] + SAME_WORD_S < at <= ripe and not (t0 > 0.0 and start < 0.5):
                        words.append(word)
                        tr["until"] = at
                        snr = t.snr_db if snr is None else max(snr, t.snr_db)
                        for c in CALL_RE.findall(word):
                            tr["calls"][c] = tr["calls"].get(c, 0) + 1
            if words:
                tr["last"] = now
                out.append((tr["label"], int(round(snr)), " ".join(words)))
        self.tracks = [tr for tr in self.tracks if now - tr["last"] < FORGET_S]
        return out


def run(source, sink, fs, int16=False, every_s=2.0, **options):
    """Read samples from the binary file `source` until it ends, writing lines to the text file `sink`."""
    sk = Skimmer(fs, **options)
    kind = np.dtype("<i2") if int16 else np.dtype("<f4")
    scale = 1 / 32768.0 if int16 else 1.0
    want = every_s
    while True:
        raw = source.read(int(want * fs) * kind.itemsize)
        if raw:
            sk.feed(np.frombuffer(raw[:len(raw) // kind.itemsize * kind.itemsize], kind).astype(np.float32) * scale)
        ended = len(raw) < int(want * fs) * kind.itemsize
        started = time.time()
        for freq, snr, text in sk.step(final=ended):
            sink.write("%d:%d:%s \n" % (freq, snr, text))
        sink.flush()
        if ended:
            return
        want = max(every_s, min(time.time() - started, sk.window_s / 4))


def main():
    ap = argparse.ArgumentParser(prog="cwdecoder.pipe", description=__doc__.split("\n\n")[0])
    ap.add_argument("-r", dest="rate", type=int, default=48000, help="sample rate of the input (default 48000)")
    ap.add_argument("-f", dest="int16", action="store_false", help="input is 32-bit float samples (the default)")
    ap.add_argument("-i", dest="int16", action="store_true", help="input is 16-bit signed integer samples")
    ap.add_argument("-n", dest="chars", type=int, default=0, help="accepted for csdr-cwskimmer's sake and ignored")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between decoding passes (default 2)")
    ap.add_argument("--settle", type=float, default=8.0, help="age in seconds at which a word is printed (default 8)")
    ap.add_argument("--window", type=float, default=45.0, help="seconds of audio read on each pass (default 45)")
    ap.add_argument("--data-dir", help="directory with the callsign data files; known callsigns settle doubtful copy")
    ap.add_argument("--nn", nargs="?", const="", metavar="NPZ", help="read machine-sent keying with the element network")
    args = ap.parse_args()
    if not 0 <= args.settle < args.window - 2 * args.every:
        ap.error("--settle must leave room in --window for two passes")
    lexicon = Lexicon(Validator(args.data_dir).known) if args.data_dir else Lexicon()
    elements = None
    if args.nn is not None:
        from .elements import Elements
        elements = Elements.load(args.nn or None)
    try:
        run(sys.stdin.buffer, sys.stdout, args.rate, args.int16, args.every,
            window_s=args.window, settle_s=args.settle, lexicon=lexicon, elements=elements)
    except (BrokenPipeError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
