"""Live CW traffic display.

Usage:
  python -m cwdecoder.live --host kiwisdr.local --freq 7033.82
  python -m cwdecoder.live --replay recording_iq.wav        (no receiver needed)

Takes an I/Q stream, keeps decoding the most recent stretch of it, and
serves a web page with a scrolling waterfall, the stations heard and their
text. The decoder itself works on whole recordings, so "live" is done by
re-decoding a sliding window every couple of seconds and merging the result
into what was copied before. What each pass learns about a frequency (speed,
spacing, callsigns) is handed to the next one, and a transmission longer
than the window keeps growing at its end. The page can also play the audio
of the frequency it is tuned to, and can move from the receiver it was
started on to any of the public KiwiSDRs.
"""
import argparse
import json
import os
import signal
import struct
import threading
import time
import wave
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import firwin

from . import receivers, wavio
from .callsign import LEVELS, Validator, elect
from .decoder import CALL_RE, HINT_UNIT, Hint, decode
from .lexicon import Lexicon

DEFAULT_DATA_DIR = "data"
COLS_PER_S = 30           # waterfall columns per second
WATERFALL_BIN_HZ = 11.7
KEEP_COLS_S = 180         # waterfall history kept for late-joining pages
SAME_FREQ_HZ = 45.0       # signals closer than this are one station frequency
EDGE_S = 0.5              # transmissions starting this close to the window start are cut off
RETUNE_SKIP_S = 0.5       # input dropped after a dial change: it still comes from the old frequency
DIAL_RANGE_KHZ = (10.0, 30000.0)
GAIN_RANGE_DB = (0, 120)  # what a KiwiSDR takes as manual gain
AUTO_TOP_DB = -3.0        # a peak this close to full scale: the gain comes down ...
AUTO_AIM_DB = -12.0       # ... by enough to put that peak here
AUTO_CLIPPED_DB = 24      # ... or by this much if it was cut off at full scale: how far over it went is not known
AUTO_LOW_DB = -30.0       # peaks that stayed below this for AUTO_WAIT_S: the gain goes up
AUTO_WAIT_S = 60.0
AUTO_UP_DB = 6            # by this much; small enough not to come down again at once
AUTO_SETTLE_S = 3.0       # samples sent at the old gain keep arriving for a moment after a change
SAVE_S = 300.0            # the last so many seconds of input are kept for the Save button
USABLE = 5 / 6            # part of the sample rate that is passband: 10 kHz of 12 kHz
CUT_START_S = 0.15        # a transmission this close to the start of the stream was already under way
STITCH_S = 2.0            # a long transmission is re-read from this far into the window
FINAL_S = 1.0             # a transmission that ended this long before the window is not changed any more
PROFILES = 4              # keying profiles remembered per frequency
RETRY_S, RETRY_MAX_S = 5.0, 60.0   # wait before connecting again, growing while a receiver keeps refusing

# Audio of the tuned frequency
AUDIO_PITCH_HZ = 600.0
AUDIO_HALF_BW_HZ = 200.0
AUDIO_MAX_S = 1.0         # most audio handed out per request
AUDIO_BEHIND_S = 0.25     # where a new listener starts, behind the newest input
AGC_HOLD_S = 1.0          # audio gain follows the loudest moment of the last second ...
AGC_SMOOTH_S = 0.1        # ... and moves no faster than this
AUDIO_LEVEL = 0.3         # peak level after gain control, full scale = 1


def passband(fs):
    """Lowest and highest offset from the dial frequency (Hz) that the stream carries."""
    half = fs * USABLE / 2
    return -half, half

# Anti-click: a strong signal hides weaker energy next to it, the further away the less.
# The figures follow the click skirts measured on KiwiSDR recordings.
CLICK_MASKER_DB = 12.0    # only signals this far above the noise hide anything
CLICK_BASE_DB = 1.5       # hidden when weaker than the signal by this ...
CLICK_DB_PER_HZ = 0.13    # ... plus this for every Hz of distance
CLICK_REACH_HZ = 240.0
CLICK_SPAN_COLS = 2       # a click is judged against the signal this many columns before and after


def anti_click(db, peak, floor, row_hz):
    """Waterfall column `db` with key clicks taken down to the noise `floor`.

    A key click is the short broadband burst at the start and end of every
    dot and dash; it shows as a vertical spike through the signal. `peak` is
    the strongest level each row reaches in the columns around this one: at
    the very edge of an element the signal's own row is still weak, so the
    click has to be compared with the signal at full strength. A row that is
    itself strong in one of those columns is a signal and is left alone.
    """
    masker = np.where(peak >= floor + CLICK_MASKER_DB, peak, -np.inf)
    limit = np.full(len(db), -np.inf)
    for d in range(1, int(CLICK_REACH_HZ / row_hz) + 1):
        m = masker - (CLICK_BASE_DB + CLICK_DB_PER_HZ * d * row_hz)
        limit[d:] = np.maximum(limit[d:], m[:-d])
        limit[:-d] = np.maximum(limit[:-d], m[d:])
    return np.where(peak < limit, np.minimum(db, floor), db)


class Engine:
    """Ring buffer, waterfall and merged decode results for one I/Q stream."""

    def __init__(self, fs, lo_hz, span_hz, validator=None, window_s=45.0, history_s=900.0):
        self.fs, self.lo, self.validator = fs, lo_hz, validator
        self.window_s, self.history_s = window_s, history_s
        self.lock = threading.Lock()
        self.buf = np.zeros(0, np.complex64)
        self.total = 0                       # samples received so far
        self.epoch = time.time()             # wall-clock time of sample 0
        self.tracks = []                     # [{"freq": Hz, "tx": [dict]}]
        self.decode_s = 0.0
        self.clip = 0.0                      # fraction of recent samples at full scale
        self.status = "starting"
        self.boot = self.epoch               # tells a retuned engine from a restarted program
        self.tuner = None                    # function(kHz) that moves the receiver's dial, if it has one
        self.lexicon = Lexicon(validator.known if validator else ())
        self.elements = None                 # a trained network to read the keying with (see elements.py)
        # audio filter: about 20 ms long whatever the sample rate, and applied centred
        self.fir = firwin(int(fs / 50) | 1, AUDIO_HALF_BW_HZ, fs=fs)
        self.generation = 0                  # goes up on every dial change
        self.tape = deque()                  # recent input as 16-bit I/Q blocks, for save()
        self.taped = 0                       # samples in it
        self.skip = 0                        # input samples still to drop
        self.db = None                       # a database that the copy is also written to (see db.py) ...
        self.receiver = None                 # ... the receiver's id in it, and the session's, once there is one
        self.session = None

        # waterfall
        self.nfft = 1 << int(round(np.log2(fs / WATERFALL_BIN_HZ)))
        self.hop = int(round(fs / COLS_PER_S))
        self.win = np.hanning(self.nfft + 1)[:-1].astype(np.float32)
        f = np.fft.fftshift(np.fft.fftfreq(self.nfft, 1 / fs))
        keep = np.flatnonzero((f >= span_hz[0]) & (f <= span_hz[1]))
        self.pool = max(1, int(np.ceil(len(keep) / 600)))
        keep = keep[:len(keep) // self.pool * self.pool]
        self.keep = keep
        step = f[1] - f[0]
        self.f_low, self.f_high = float(f[keep[0]] - step / 2), float(f[keep[-1]] + step / 2)
        self.rows = len(keep) // self.pool
        self.row_hz = float(step * self.pool)
        self.cols = deque(maxlen=KEEP_COLS_S * COLS_PER_S)   # (index, bytes, anti-click bytes), top row = f_high
        self.recent = deque(maxlen=2 * CLICK_SPAN_COLS + 1)  # dB columns waiting for the ones after them
        self.col_index = 0
        self.pending = np.zeros(0, np.complex64)
        self.ref_db = None

    # ----- input -----

    def feed(self, block):
        block = np.asarray(block, np.complex64)
        with self.lock:
            if self.skip:
                n = min(self.skip, len(block))
                self.skip -= n
                block = block[n:]
                if not len(block):
                    return
            new_cols = self._columns(block)
            clip = float(np.mean(np.maximum(np.abs(block.real), np.abs(block.imag)) >= 32700))
            keep = int(self.window_s * self.fs)
            self.buf = np.concatenate([self.buf, block])[-keep:]
            self.total += len(block)
            iq = np.empty(2 * len(block), dtype="<i2")
            iq[0::2], iq[1::2] = np.clip(block.real, -32768, 32767), np.clip(block.imag, -32768, 32767)
            self.tape.append(iq)
            self.taped += len(block)
            while self.taped - len(self.tape[0]) // 2 >= SAVE_S * self.fs:
                self.taped -= len(self.tape.popleft()) // 2
            self.clip = 0.95 * self.clip + 0.05 * clip
            for plain, clean in new_cols:
                self.cols.append((self.col_index, plain, clean))
                self.col_index += 1

    def _columns(self, block):
        self.pending = np.concatenate([self.pending, block])
        out = []
        while len(self.pending) >= self.nfft:
            s = np.fft.fftshift(np.fft.fft(self.pending[:self.nfft] * self.win))
            p = (s.real ** 2 + s.imag ** 2)[self.keep].reshape(-1, self.pool).max(axis=1)
            db = 10 * np.log10(np.maximum(p, 1e-30))
            ref = float(np.median(db))
            self.ref_db = ref if self.ref_db is None else 0.98 * self.ref_db + 0.02 * ref
            self.pending = self.pending[self.hop:]
            # anti-click looks at the columns on both sides, so the picture runs
            # CLICK_SPAN_COLS columns (a fifteenth of a second) behind the input
            self.recent.append(db)
            if len(self.recent) == self.recent.maxlen:
                mid = self.recent[CLICK_SPAN_COLS]
                clean = anti_click(mid, np.max(self.recent, axis=0), self.ref_db, self.row_hz)
                out.append((self._pixels(mid), self._pixels(clean)))
        return out

    def _pixels(self, db):
        img = np.clip((db - (self.ref_db - 2)) / 34.0, 0, 1) ** 0.8
        return (img[::-1] * 255).astype(np.uint8).tobytes()

    def tune(self, khz):
        """Move the receiver's dial to `khz` and start afresh there."""
        if self.tuner is None:
            raise ValueError("this input cannot be retuned")
        if not DIAL_RANGE_KHZ[0] <= khz <= DIAL_RANGE_KHZ[1]:
            raise ValueError("%.2f kHz is outside the receiver's range" % khz)
        self.tuner(khz)
        with self.lock:
            self.close_session()             # another dial frequency is another session
            self.lo = khz * 1000.0
            self.buf = np.zeros(0, np.complex64)
            self.pending = np.zeros(0, np.complex64)
            self.total = self.col_index = 0
            self.epoch = time.time()
            self.tracks = []
            self.tape.clear()
            self.taped = 0
            self.cols.clear()
            self.recent.clear()
            self.ref_db = None
            self.generation += 1
            self.skip = int(RETUNE_SKIP_S * self.fs)

    def save(self, directory, label=""):
        """Write the last minutes of input, and what was copied from them, where they can be studied.

        Returns (path of the I/Q recording, seconds in it). The name is one
        `wavio.guess_lo` reads the dial frequency from; beside it goes a
        .json file with the copy as the page showed it.
        """
        with self.lock:
            blocks, n = list(self.tape), self.taped
            begun = self.epoch + (self.total - n) / self.fs
        if not n:
            raise ValueError("nothing has been received yet")
        state = self.state()
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime("%Y-%m-%dT%H_%M_%SZ", time.gmtime(begun))
        path = os.path.join(directory, "live_%s_%.2f_iq.wav" % (stamp, self.lo / 1000))
        with wave.open(path, "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(int(self.fs))
            for iq in blocks:
                out.writeframesraw(iq.tobytes())
        first = state["now"] - n / self.fs               # the recording starts here on the page's clock
        note = {"receiver": label, "dial_khz": self.lo / 1000, "fs": self.fs, "seconds": round(n / self.fs, 1),
                "start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(begun)),
                "tracks": [{"freq": tr["freq"], "calls": [c["call"] for c in tr["calls"]],
                            "tx": [dict(t, start=round(t["start"] - first, 2), end=round(t["end"] - first, 2))
                                   for t in tr["tx"] if t["end"] > first]} for tr in state["tracks"]]}
        with open(path[:-4] + ".json", "w") as f:
            json.dump(note, f, indent=1)
        return path, n / self.fs

    # ----- decoding -----

    def decode_once(self):
        with self.lock:
            x = self.buf.copy()
            generation = self.generation
            t0 = (self.total - len(x)) / self.fs      # stream time of the window start
            hints = self._hints()
        if len(x) < 3 * self.fs:
            return
        started = time.time()
        signals = decode(x, self.fs, self.lexicon, hints, elements=self.elements)
        fresh = []
        for s in signals:
            txs = []
            for t in s.transmissions:
                words, times = t.text.split(" "), [t0 + w for w in t.word_starts]
                if t0 == 0.0 and t.start < CUT_START_S:
                    # under way when the stream began: its first word is the tail of one
                    words, times = words[1:], times[1:]
                    if not words:
                        continue
                txs.append({"start": t0 + t.start, "end": t0 + t.end, "wpm": round(t.wpm), "snr": round(t.snr_db, 1),
                            "text": " ".join(words), "times": times, "profile": t.profile, "cost": t.cost})
            fresh.append((s.freq, txs))
        with self.lock:
            if generation != self.generation:         # the dial moved while this was being decoded
                return
            self._merge(fresh, t0)
            if self.db is not None:
                try:
                    self._record(t0)
                except Exception as e:                # the page goes on without the database
                    print("database:", repr(e), flush=True)
            self.decode_s = time.time() - started

    def _hints(self):
        """What is known about each frequency, for the decoder's next pass."""
        hints = []
        for tr in self.tracks:
            seen = {}
            for t in tr["tx"]:
                for c in CALL_RE.findall(t["text"]):
                    seen[c] = seen.get(c, 0) + 1
            hints.append(Hint(tr["freq"], list(tr.get("profiles", ())), frozenset(c for c, n in seen.items() if n >= 2)))
        return hints

    def _merge(self, fresh, t0):
        """Replace everything inside the current window with the new decode.

        Transmissions that began before the window are frozen as last seen;
        the ones still inside it are re-read on every pass, so their text
        grows and corrects itself until they scroll out. A transmission that
        began before the window and is still going on is the exception: the
        decoder sees its later part, which is joined onto the frozen text.
        """
        for tr in self.tracks:
            tr["tx"] = [t for t in tr["tx"] if t["start"] < t0 + EDGE_S]
        for freq, txs in fresh:
            # at the window's edge the decoder sees a transmission from somewhere in its middle
            cut = [t for t in txs if t0 > 0.0 and t["start"] < t0 + EDGE_S]
            txs = [t for t in txs if not (t0 > 0.0 and t["start"] < t0 + EDGE_S)]
            near = [tr for tr in self.tracks if abs(tr["freq"] - freq) < SAME_FREQ_HZ]
            if near:
                tr = min(near, key=lambda tr: abs(tr["freq"] - freq))
            elif txs:
                tr = {"freq": freq, "tx": [], "profiles": []}
                self.tracks.append(tr)
            else:
                continue
            if txs or any(t["end"] > t0 + STITCH_S for t in cut):
                tr["freq"] = freq
            for t in cut:
                going = [old for old in tr["tx"] if old["end"] > t["start"] - EDGE_S]
                if going:
                    _stitch(going[-1], t, t0 + STITCH_S)
            # a frozen transmission that the window still partly covers must not be duplicated
            frozen_end = max((t["end"] for t in tr["tx"]), default=-1.0)
            tr["tx"] += [t for t in txs if t["start"] > frozen_end - 0.2]
            for t in txs + cut:
                _remember(tr.setdefault("profiles", []), t.get("profile"))
        now = self.total / self.fs
        for tr in self.tracks:
            tr["tx"] = [t for t in tr["tx"] if t["end"] > now - self.history_s]
        self.tracks = [tr for tr in self.tracks if tr["tx"]]

    def _record(self, t0):
        """Write what this pass copied to the database: called with the lock held.

        A transmission that ended before the window is not read again and
        is written once, as final. The others are written as they stand and
        replaced on the next pass.
        """
        if self.session is None:
            self.session = self.db.session(self.lo, self.fs, self.receiver, started=self.epoch,
                                           network=self.elements is not None)
        done, going = [], []
        for tr in self.tracks:
            freq = self.lo + tr["freq"]
            old = [t for t in tr["tx"] if t["end"] < t0 - FINAL_S and not t.get("written")]
            if old:
                done.append((freq, old))
            now = [t for t in tr["tx"] if t["end"] >= t0 - FINAL_S]
            if now:
                going.append((freq, now))
        self.db.write(self.session, done, final=True)
        for _, txs in done:
            for t in txs:
                t["written"] = True
        self.db.write(self.session, going, final=False)

    def close_session(self):
        """The listening that the database has as one session is over. Called with the lock held, or at the end."""
        if self.db is not None and self.session is not None:
            try:
                self.db.end(self.session, self.epoch + self.total / self.fs)
            except Exception as e:
                print("database:", repr(e), flush=True)
        self.session = None

    # ----- output -----

    def state(self):
        with self.lock:
            now = self.total / self.fs
            tracks = []
            for tr in sorted(self.tracks, key=lambda tr: -tr["freq"]):
                copies = [(c, t["snr"]) for t in tr["tx"] for c in CALL_RE.findall(t["text"])]
                calls = [{"call": e.call, "status": e.status.name.lower() if e.status is not None else "unchecked",
                          "count": e.count, "variants": list(e.variants), "suggest": e.suggest}
                         for e in elect(copies, self.validator)]
                tracks.append({"freq": round(tr["freq"], 1), "calls": calls, "last": tr["tx"][-1]["end"],
                               "tx": [{"start": round(t["start"], 2), "end": round(t["end"], 2), "wpm": t["wpm"],
                                       "snr": t["snr"], "text": t["text"]} for t in tr["tx"][-40:]]})
            return {"now": round(now, 2), "epoch": self.epoch, "lo": self.lo, "fLow": self.f_low, "fHigh": self.f_high,
                    "rows": self.rows, "colsPerS": COLS_PER_S, "col": self.col_index, "tracks": tracks,
                    "decodeS": round(self.decode_s, 2), "windowS": self.window_s, "clip": round(self.clip, 4),
                    "status": self.status, "validated": self.validator is not None,
                    "boot": self.boot, "canTune": self.tuner is not None, "fs": self.fs, "samples": self.total}

    def columns_since(self, since, anticlick=False):
        with self.lock:
            cols = [c[2 if anticlick else 1] for c in self.cols if c[0] >= since]
            first = self.col_index - len(cols)
        return first.to_bytes(4, "little") + len(cols).to_bytes(4, "little") + b"".join(cols)

    def audio(self, since, freq, pitch=AUDIO_PITCH_HZ):
        """Audio of the signal at `freq` (Hz from the dial), from sample `since` on.

        The page asks a few times a second for what has arrived since its
        last request. Nothing is kept between requests: the filter and the
        gain control are worked out from the input alone, with enough of it
        before `since` that consecutive pieces join without a step.
        Returns a 16-byte header (first sample as float64, sample count,
        sample rate) followed by 16-bit samples. A listener that is new, or
        has fallen out of the buffer, is started close to the newest input.
        """
        fs, half = self.fs, len(self.fir) // 2
        hold, smooth = int(AGC_HOLD_S * fs) | 1, int(AGC_SMOOTH_S * fs) | 1
        lead = hold + smooth
        with self.lock:
            end = self.total - half                   # the filter needs `half` samples after each output
            oldest = self.total - len(self.buf) + lead + half
            if not oldest <= since <= end + fs:
                since = end - int(AUDIO_BEHIND_S * fs)
            n = min(end - since, int(AUDIO_MAX_S * fs))
            if since < oldest or n <= 0:
                return struct.pack("<dII", max(since, 0), 0, int(fs))
            first = since - lead - half
            x = self.buf[first - (self.total - len(self.buf)):][:lead + n + 2 * half].copy()
        k = first + np.arange(len(x), dtype=np.float64)
        z = np.convolve(x * np.exp(-2j * np.pi * ((freq / fs * k) % 1.0)), self.fir, "valid")
        k = k[half:-half]
        # gain: the loudest moment of the last second comes out at AUDIO_LEVEL, noise included,
        # as a receiver's AGC would have it; the limiter catches the first instant of a strong signal
        peak = maximum_filter1d(np.abs(z), hold, origin=hold // 2)
        peak = uniform_filter1d(peak, smooth, origin=smooth // 2)
        out = (z * np.exp(2j * np.pi * ((pitch / fs * k) % 1.0))).real / np.maximum(peak, 1e-9) * AUDIO_LEVEL
        pcm = (np.tanh(out[lead:]) * 32767).astype("<i2")
        return struct.pack("<dII", since, len(pcm), int(fs)) + pcm.tobytes()


def _stitch(old, new, earliest):
    """Continue the frozen transmission `old` with the later part of `new`.

    Both are readings of the same transmission; `new` starts somewhere in
    its middle and is not used before the time `earliest`. The old reading
    had more of the transmission to go by, so it is kept up to its last
    word, which may have been cut off when it was read. A transmission that
    has ended is left as it was read while all of it was in the window.
    """
    words, times = old["text"].split(" "), old.get("times")
    if not times or len(times) != len(words) or not new.get("times") or new["end"] < old["end"] + 0.2:
        return
    cut = max(times[-1] - 0.15, earliest)      # the two do not put a word's start at exactly the same instant
    keep = [(t, w) for t, w in zip(times, words) if t < cut]
    keep += [(t, w) for t, w in zip(new["times"], new["text"].split(" ")) if t >= cut]
    old.update(text=" ".join(w for _, w in keep), times=[t for t, _ in keep], end=new["end"],
               wpm=new["wpm"], snr=max(old["snr"], new["snr"]))


def _remember(profiles, p):
    """Keep the keying profile `p` among the few remembered for a frequency."""
    if p is None:
        return
    for i, q in enumerate(profiles):
        if abs(np.log(p.unit / q.unit)) < HINT_UNIT:      # the same speed: keep the better measured
            if p.marks >= 0.7 * q.marks:
                profiles[i] = p
            return
    profiles.append(p)
    del profiles[:-PROFILES]


class WavReplay:
    """Plays an I/Q WAV file as if it were arriving live, looping forever."""

    def __init__(self, path, speed=1.0):
        x, self.fs = wavio.load(path)
        if not np.iscomplexobj(x):
            raise SystemExit("--replay needs a stereo I/Q recording")
        self.x = (x * 20000).astype(np.complex64)
        self.speed = speed
        self.description = "replay of " + os.path.basename(path)

    def blocks(self):
        n, start, sent = 512, time.time(), 0
        while True:
            for i in range(0, len(self.x) - n + 1, n):
                yield self.x[i:i + n]
                sent += n
                delay = sent / self.fs / self.speed - (time.time() - start)
                if delay > 0:
                    time.sleep(delay)


def run_input(hub, engine, source):
    """Feed `engine` from `source` until the hub has moved on to another receiver."""
    wait = RETRY_S
    while hub.engine is engine:
        try:
            engine.status = "connecting to " + source.description
            for block in source.blocks():
                if hub.engine is not engine:
                    return
                engine.status = source.description
                engine.feed(block)
                hub.level(block, source)
                wait = RETRY_S
        except Exception as e:                        # keep the page up and retry
            if hub.engine is not engine:
                return
            engine.status = "%s – %s; retrying" % (source.description, e)
            print(engine.status, flush=True)
            time.sleep(wait)
            wait = min(RETRY_MAX_S, 2 * wait)         # someone else's receiver is not to be hammered


def refusal(e):
    """Why a receiver could not be connected to, in a few words: what follows its name on the page."""
    code = getattr(e, "status_code", None)             # the web server in front of it answered, not the receiver
    if code in (401, 403):
        return "is behind a service that lets in web browsers only (answer %d)" % code
    if code:
        return "is not reachable as a receiver at that address (answer %d)" % code
    text = str(e)
    if isinstance(e, TimeoutError) or "timed out" in text or not text:
        return "does not answer; the channels it keeps for programs may all be in use"
    if isinstance(e, ConnectionRefusedError):
        return "refuses the connection"
    return "– " + (text if len(text) <= 120 else text[:117] + "…")


class Hub:
    """The engine in use and the receiver that feeds it. Choosing another receiver replaces both.

    Receivers differ in sample rate, and with it in the layout of the
    waterfall, so a new receiver gets a new engine; the page sees a new
    `boot` time and loads itself again.
    """

    def __init__(self, engine, source, validator=None, window_s=45.0, password="", gain=70, save_dir="captures", auto_gain=True,
                 db=None):
        self.engine, self.source, self.validator, self.window_s = engine, source, validator, window_s
        self.db = db                           # the copy also goes to this database (see db.py)
        if db is not None:
            engine.db, engine.receiver = db, db.receiver(source.description, getattr(source, "host", None), getattr(source, "port", None))
        self.save_dir = save_dir
        self.gain = gain
        self.auto = auto_gain                  # the gain follows the input; setting it by hand ends that
        self.most = gain                       # and it is never raised above what someone last chose
        self.gaining = threading.RLock()       # the input thread and the page both set the gain
        self._peak, self._since, self._changed = 0.0, None, None
        self.switching = threading.Lock()
        self.directory = receivers.Directory()
        # the receiver the program was started on: always offered, and the only one the password is for
        self.home = (source.host, source.port, password) if hasattr(source, "retune") else None
        self.name = None                       # of a receiver picked from the list
        self.position = None                   # of the home receiver, for distances
        engine.tuner = getattr(source, "retune", None)

    def start(self):
        threading.Thread(target=run_input, args=(self, self.engine, self.source), daemon=True).start()
        if self.home:
            threading.Thread(target=self._locate, daemon=True).start()

    def _locate(self):
        try:
            self.position = receivers._position(receivers.status(*self.home[:2]).get("gps"))
            if self.db is not None and self.position:
                self.db.receiver("KiwiSDR %s:%d" % self.home[:2], *self.home[:2], position=self.position)
        except Exception:
            pass                               # distances are then left out

    def info(self):
        src = self.source
        return {"canSwitch": self.home is not None, "gain": getattr(src, "gain", None), "autoGain": self.auto,
                "receiver": {"host": src.host, "port": src.port, "name": self.name} if self.home else None}

    def set_gain(self, db, by_hand=True):
        """Manual gain of the receiver in use, in dB. It is kept when the home receiver is returned to."""
        if not hasattr(self.source, "set_gain"):
            raise ValueError("a recording has no gain to set")
        if not GAIN_RANGE_DB[0] <= db <= GAIN_RANGE_DB[1]:
            raise ValueError("the gain goes from %d to %d dB" % GAIN_RANGE_DB)
        with self.gaining:
            if by_hand:
                self.auto, self.most = False, db   # a gain someone chose is left alone
            self.source.set_gain(db)
            if self.home and (self.source.host, self.source.port) == self.home[:2]:
                self.gain = db

    def set_auto(self, on):
        with self.gaining:
            self.auto = bool(on)
            self._peak, self._since, self._changed = 0.0, None, None

    def level(self, block, source=None, now=None):
        """Follow the input with the gain, if that is wanted: called with every block received.

        The gain is applied to numbers the receiver has already measured,
        so a peak's distance from full scale says how far the gain is off,
        unless the peak was cut off there. One that comes within AUTO_TOP_DB
        brings the gain down at once; it goes up again only in small steps,
        after a quiet minute, and never above what was last chosen by hand,
        so that the level the decoder sees changes seldom and a dead band
        does not wind it up. `source` is where the block came from: one
        from a receiver that has been left says nothing about this one.
        """
        if not len(block):
            return
        top = float(max(np.abs(block.real).max(), np.abs(block.imag).max()))
        now = time.time() if now is None else now
        with self.gaining:
            if not self.auto or not hasattr(self.source, "set_gain") or (source is not None and source is not self.source):
                return
            if self._changed is not None and now - self._changed < AUTO_SETTLE_S:
                return
            if self._since is None:
                self._since = now
            self._peak = max(self._peak, top)
            step = 0
            db = 20 * np.log10(max(top, 1.0) / 32767.0)
            if top >= 32700:
                step = -AUTO_CLIPPED_DB
            elif db > AUTO_TOP_DB:
                step = -int(np.ceil(db - AUTO_AIM_DB))
            elif now - self._since >= AUTO_WAIT_S:
                if 20 * np.log10(max(self._peak, 1.0) / 32767.0) < AUTO_LOW_DB:
                    step = AUTO_UP_DB
                self._peak, self._since = 0.0, now
            new = int(np.clip(self.source.gain + step, GAIN_RANGE_DB[0], max(self.most, self.source.gain + min(step, 0))))
            if new != self.source.gain:
                self.set_gain(new, by_hand=False)
                self._peak, self._since, self._changed = 0.0, now, now

    def listing(self, words="", nearest=False):
        """The receivers to choose from, for the page."""
        here = (self.source.host, self.source.port)
        shown, matched = receivers.search(self.directory.all(), words, self.engine.lo / 1000, self.position, nearest)
        for r in shown:
            r["current"] = (r["host"], r["port"]) == here
        home = {"host": self.home[0], "port": self.home[1], "current": self.home[:2] == here}
        return {"list": shown, "matched": matched, "home": home, "distances": self.position is not None}

    def switch(self, host, port):
        """Listen on another receiver, on the frequency the dial is at now."""
        from .kiwi import KiwiSource
        if self.home is None:
            raise ValueError("a recording is playing; start with --host to choose receivers")
        with self.switching:
            if (host, port) == self.home[:2]:
                name, password, entry = None, self.home[2], None
            else:
                entry = self.directory.find(host, port)   # only receivers that are on the public list
                if entry is None:
                    raise ValueError("that receiver is not on the list")
                name, password = entry["name"], ""
            if (host, port) == (self.source.host, self.source.port):
                return
            old = self.engine
            # another receiver starts at the gain of this one: a guess, to be set right on the page
            gain = self.gain if (host, port) == self.home[:2] else self.source.gain
            source = KiwiSource(host, old.lo / 1000, port, password, gain=gain)
            if name:
                source.description = "%s (%s)" % (name, host)
            try:
                fs = source.probe(keep=True)
            except Exception as e:
                raise ValueError("%s %s" % (name or host, refusal(e)))
            engine = Engine(fs, old.lo, passband(fs), self.validator, self.window_s)
            engine.elements = old.elements
            engine.tuner = source.retune
            if self.db is not None:
                entry = entry or {}
                engine.db, engine.receiver = self.db, self.db.receiver(
                    source.description, host, port, entry.get("loc"), entry.get("antenna"), entry.get("position"))
            previous, self.source, self.name, self.engine = self.source, source, name, engine
            with old.lock:
                old.close_session()
            previous.close()                             # frees its channel for other listeners
            threading.Thread(target=run_input, args=(self, engine, source), daemon=True).start()
            print("now listening on", source.description, flush=True)


def wait_for_rate(source):
    """Sample rate of a receiver, asking until it answers.

    A KiwiSDR runs at 12 kHz, or at 20.25 kHz when set up for three wide
    channels; the waterfall and the decoder are laid out for whichever it is.
    """
    while True:
        try:
            fs = source.probe()
            print("%s: %d samples per second, %.1f kHz decoded" % (source.description, fs, fs * USABLE / 1000), flush=True)
            return fs
        except Exception as e:
            print("%s – %s; retrying" % (source.description, e), flush=True)
            time.sleep(5)


def run_decoder(hub, interval):
    while True:
        started = time.time()
        try:
            hub.engine.decode_once()
        except Exception as e:
            print("decode failed:", repr(e), flush=True)
        time.sleep(max(0.3, interval - (time.time() - started)))


def make_handler(hub):
    with open(os.path.join(os.path.dirname(__file__), "live.html"), "rb") as f:
        page = f.read()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path, _, query = self.path.partition("?")
            engine = hub.engine
            if path == "/":
                self._reply(page, "text/html; charset=utf-8")
            elif path == "/state":
                self._reply(json.dumps(dict(engine.state(), **hub.info())).encode(), "application/json")
            elif path == "/receivers":
                q = parse_qs(query)
                try:
                    body = hub.listing(q.get("q", [""])[0], q.get("sort") == ["km"])
                except Exception as e:
                    body = {"error": "the list of receivers could not be fetched (%s)" % e}
                self._reply(json.dumps(body).encode(), "application/json")
            elif path == "/audio":
                q = parse_qs(query)
                try:
                    body = engine.audio(int(float(q.get("since", ["-1"])[0])), float(q["f"][0]))
                except (KeyError, ValueError):
                    self.send_error(400)
                    return
                self._reply(body, "application/octet-stream")
            elif path == "/cols":
                q = parse_qs(query)
                body = engine.columns_since(int(q.get("since", ["0"])[0]), q.get("anticlick") == ["1"])
                self._reply(body, "application/octet-stream")
            else:
                self.send_error(404)

        def do_POST(self):
            path, _, query = self.path.partition("?")
            origin = self.headers.get("Origin")
            if path not in ("/tune", "/receiver", "/gain", "/save") or (origin and origin.partition("://")[2] != self.headers.get("Host")):
                self.send_error(404)
                return
            q = parse_qs(query)
            if path == "/receiver":
                try:
                    hub.switch(q["host"][0], int(q["port"][0]))
                except (KeyError, ValueError) as e:
                    msg = str(e) if isinstance(e, ValueError) and "int()" not in str(e) else "not a receiver"
                    self._reply(json.dumps({"error": msg}).encode(), "application/json", 400)
                    return
                self._reply(json.dumps(hub.info()).encode(), "application/json")
                return
            if path == "/save":
                try:
                    saved, seconds = hub.engine.save(hub.save_dir, hub.engine.status)
                except (ValueError, OSError) as e:
                    self._reply(json.dumps({"error": str(e)}).encode(), "application/json", 400)
                    return
                print("saved %.0f s to %s" % (seconds, saved), flush=True)
                self._reply(json.dumps({"path": saved, "seconds": round(seconds)}).encode(), "application/json")
                return
            if path == "/gain":
                try:
                    if "auto" in q:
                        hub.set_auto(q["auto"][0] == "1")
                    else:
                        hub.set_gain(int(float(q["db"][0])))
                except (KeyError, ValueError) as e:
                    msg = str(e) if isinstance(e, ValueError) and "float" not in str(e) else "not a gain"
                    self._reply(json.dumps({"error": msg}).encode(), "application/json", 400)
                    return
                self._reply(json.dumps(hub.info()).encode(), "application/json")
                return
            try:
                hub.engine.tune(float(q["khz"][0]))
            except (KeyError, ValueError) as e:
                msg = str(e) if isinstance(e, ValueError) and "float" not in str(e) else "not a frequency"
                self._reply(json.dumps({"error": msg}).encode(), "application/json", 400)
                return
            self._reply(json.dumps(dict(hub.engine.state(), **hub.info())).encode(), "application/json")

        def _reply(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(prog="cwdecoder.live", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="KiwiSDR host name")
    ap.add_argument("--port", type=int, default=8073)
    ap.add_argument("--freq", type=float, help="dial frequency in kHz (centre of the I/Q passband)")
    ap.add_argument("--password", default="")
    ap.add_argument("--gain", type=int, default=70, help="gain in dB to start with; the receiver's own AGC is off")
    ap.add_argument("--fixed-gain", action="store_true", help="leave the gain where it is set, also when the input clips")
    ap.add_argument("--replay", help="I/Q WAV file to play instead of a receiver")
    ap.add_argument("--window", type=float, default=45.0, help="seconds of signal re-decoded on every pass")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between decode passes")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR if os.path.isdir(DEFAULT_DATA_DIR) else None)
    ap.add_argument("--level", choices=list(LEVELS), default="normal")
    ap.add_argument("--save-dir", default="captures", help="where the Save button writes recordings")
    ap.add_argument("--nn", nargs="?", const="", metavar="NPZ", help="read machine-sent code with the trained network "
                    "(better through fading and on weak signals, about twice the work); NPZ is another network than the one supplied")
    ap.add_argument("--db", metavar="FILE", help="also write what is copied to this SQLite database (see cwdecoder/db.py)")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    if args.replay:
        source = WavReplay(args.replay)
        fs, lo = source.fs, args.freq * 1000 if args.freq else wavio.guess_lo(args.replay)
    elif args.host and args.freq:
        from .kiwi import KiwiSource
        source = KiwiSource(args.host, args.freq, args.port, args.password, gain=args.gain)
        fs, lo = wait_for_rate(source), args.freq * 1000
    else:
        ap.error("give --host and --freq, or --replay")

    validator = Validator(args.data_dir, level=args.level) if args.data_dir else None
    engine = Engine(fs, lo, passband(fs), validator, args.window)
    if args.nn is not None:
        from .elements import Elements
        engine.elements = Elements.load(args.nn)
    db = None
    if args.db:
        from .db import Database
        db = Database(args.db, validator)
    hub = Hub(engine, source, validator, args.window, args.password, args.gain, args.save_dir, not args.fixed_gain, db)
    hub.start()
    threading.Thread(target=run_decoder, args=(hub, args.interval), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(hub))
    url = "http://127.0.0.1:%d/" % args.http_port
    print("live view at", url, "(Ctrl-C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)

    def stop(*_):                            # being told to end is handled as Ctrl-C is: the database is closed properly
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    if db is not None:
        with hub.engine.lock:
            hub.engine.close_session()
            hub.engine.db = None             # a pass that is still running writes no more
        db.close()


if __name__ == "__main__":
    main()
