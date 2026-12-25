"""Compare decoded text with what was actually sent.

A transcript is a text file in `truth/`. Lines that begin with `#` are
notes; those of the form `# key: value` say which recording the text
belongs to and where in it:

    # recording: w1aw_2026-12-21T20_58_00Z_3580.50_iq.wav
    # freq: 3581.5          the station's frequency in kHz (I/Q recordings)
    # from: 312             seconds into the recording where the text starts
    # to: 655               ... and where it ends
    # noise: none           a studio file: noise is added before decoding

Everything else is the text, in any layout. Without `recording`, the
recording is the file in `captures/` with the transcript's own name.
"""
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import synth, wavio
from .morse import CODE, PROSIGNS, symbols

MATCH_HZ = 60.0            # a decoded signal this close to `freq` is the station meant


@dataclass
class Transcript:
    path: str
    text: str                       # normalised: Morse characters, single spaces
    recording: str = ""            # file name, looked up in the captures directory
    freq_khz: float = None
    start: float = 0.0             # seconds
    end: float = None
    clean: bool = False            # no noise in the recording
    notes: dict = field(default_factory=dict)

    @property
    def name(self):
        return os.path.splitext(os.path.basename(self.path))[0]


def normalise(text):
    """Upper case, only characters the code table has, single spaces."""
    kept = "".join(c if c in CODE or c in PROSIGNS else " " for c in symbols(text.upper()))
    return " ".join(kept.split())


def _fold(text):
    """A text with every procedural sign as one character, so that it
    counts as one when it is missed; and where each character came from."""
    syms = symbols(text)
    at = np.concatenate([[0], np.cumsum([len(c) for c in syms])])
    return "".join(chr(1 + list(PROSIGNS).index(c)) if c in PROSIGNS else c for c in syms), at


def _unfold(c):
    return list(PROSIGNS)[ord(c) - 1] if c and ord(c) <= len(PROSIGNS) else c


def parse(raw, path=""):
    """Transcript from the contents of a transcript file."""
    notes, body = {}, []
    for line in raw.splitlines():
        if line.lstrip().startswith("#"):
            key, sep, value = line.lstrip()[1:].partition(":")
            if sep and key.strip().isidentifier():
                notes[key.strip().lower()] = value.strip()
        else:
            body.append(line)
    stem = os.path.splitext(os.path.basename(path))[0]
    return Transcript(
        path=path,
        text=normalise(" ".join(body)),
        recording=notes.get("recording") or stem + ".wav",
        freq_khz=float(notes["freq"].split()[0]) if "freq" in notes else None,
        start=float(notes.get("from", "0").split()[0]),
        end=float(notes["to"].split()[0]) if "to" in notes else None,
        clean=notes.get("noise", "").lower() == "none",
        notes=notes,
    )


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse(f.read(), path)


def load_segment(path, start=0.0, end=None):
    """Part of a recording: (samples, sample rate). The file is mapped, not
    read, so a few minutes can be taken out of a recording of an hour or two."""
    return wavio.load(path, start=start, end=end)


def add_noise(x, fs, snr_db, rng=None):
    """White noise under a real, noiseless recording of one keyed tone.

    `snr_db` is key-down power over noise in 2500 Hz, the scale used
    everywhere else. The key-down amplitude is taken from the loudest
    samples.
    """
    rng = rng or np.random.default_rng(0)
    amp = float(np.percentile(np.abs(x), 99.5))
    power = 0.5 * amp ** 2 / 10 ** (snr_db / 10) * (fs / 2) / synth.SNR_REF_BW
    return x + rng.standard_normal(len(x)) * np.sqrt(power)


@dataclass
class Score:
    ref_len: int
    subs: int = 0
    dels: int = 0          # sent, not copied
    ins: int = 0           # copied, not sent
    space_errors: int = 0  # how many of the above are a space lost, added or misread
    ops: list = field(default_factory=list)   # (kind, sent, copied) along the alignment
    hyp_start: int = 0     # the part of the copy the text was matched to
    hyp_end: int = 0

    @property
    def errors(self):
        return self.subs + self.dels + self.ins

    @property
    def cer(self):
        """Character error rate in percent, spaces counted as characters."""
        return 100.0 * self.errors / max(1, self.ref_len)


def _table(ref, hyp, free_start):
    """Edit distances between every beginning of `ref` and of `hyp`; with
    `free_start`, what precedes the match in `hyp` costs nothing."""
    n, m = len(ref), len(hyp)
    h = np.frombuffer(hyp.encode("latin-1", "replace"), dtype=np.uint8) if m else np.zeros(0, np.uint8)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[0] = 0 if free_start else np.arange(m + 1)
    cols = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        prev, cur = D[i - 1], D[i]
        cur[0] = i
        if m:
            sub = prev[:-1] + (h != ord(ref[i - 1]) if ord(ref[i - 1]) < 256 else 1)
            cur[1:] = np.minimum(sub, prev[1:] + 1)
        # insertions: cur[j] = min over k <= j of cur[k] + (j - k)
        cur[:] = np.minimum.accumulate(cur - cols) + cols
    return D


def covered(ref, hyp, cut_start=False, cut_end=False, spare=12):
    """The part of `ref` that a copy holds, as (start, end) indices into it.

    For a recording that began after the text did (`cut_start`) or stopped
    before it was over (`cut_end`): the text is cut where the copy begins
    or runs out, and `spare` characters further in, at a word, because the
    word a recording opens or closes on is seldom whole.
    """
    a, b = 0, len(ref)
    if not hyp or not (cut_start or cut_end):
        return (a, b)
    r = align(ref, hyp)
    if cut_end:
        rest = hyp[r.hyp_start:]                  # the copy from where the text begins, to its last character
        end = int(np.argmin(_table(ref, rest, False)[:, len(rest)]))
        if end < len(ref):
            b = max(0, ref.rfind(" ", 0, max(0, end - spare)))
    if cut_start:
        rest = hyp[:r.hyp_end][::-1]
        begin = len(ref) - int(np.argmin(_table(ref[::-1], rest, False)[:, len(rest)]))
        if begin > 0:
            at = ref.find(" ", begin + spare)
            a = len(ref) if at < 0 else at + 1
    return (a, max(a, b))


def align(ref, hyp, free_ends=True):
    """Score `hyp` (decoded) against `ref` (sent) by edit distance.

    With `free_ends`, text copied before the transcript begins and after it
    ends costs nothing: a recording usually holds more than its transcript.
    """
    (ref, _), (hyp, came_from) = _fold(ref), _fold(hyp)
    n, m = len(ref), len(hyp)
    D = _table(ref, hyp, free_ends)
    j = int(np.argmin(D[n])) if free_ends else m
    score, i, ops = Score(n, hyp_end=int(came_from[j])), n, []
    while i > 0:
        if j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            kind = "=" if ref[i - 1] == hyp[j - 1] else "sub"
            ops.append((kind, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    if free_ends:
        score.hyp_start = int(came_from[j])
    else:
        ops.extend(("ins", "", c) for c in reversed(hyp[:j]))
    ops.reverse()
    ops = [(kind, _unfold(a), _unfold(b)) for kind, a, b in ops]
    for kind, a, b in ops:
        if kind == "sub":
            score.subs += 1
        elif kind == "del":
            score.dels += 1
        elif kind == "ins":
            score.ins += 1
        else:
            continue
        score.space_errors += " " in (a, b)
    score.ops = ops
    return score


def differences(score, context=12):
    """The places where the copy departs from the text, as lines to print:
    sent on the left, copied on the right, the same stretch of each."""
    ops, out, i = score.ops, [], 0
    while i < len(ops):
        if ops[i][0] == "=":
            i += 1
            continue
        j = i
        while j < len(ops) and any(o[0] != "=" for o in ops[j:j + 4]):   # join errors a few characters apart
            j += 1
        while ops[j - 1][0] == "=":
            j -= 1
        lo, hi = max(0, i - context), min(len(ops), j + context)
        sent = "".join(o[1] for o in ops[lo:i]) + "[" + "".join(o[1] for o in ops[i:j]) + "]" + "".join(o[1] for o in ops[j:hi])
        got = "".join(o[2] for o in ops[lo:i]) + "[" + "".join(o[2] for o in ops[i:j]) + "]" + "".join(o[2] for o in ops[j:hi])
        out.append("%-*s  ->  %s" % (2 * context + 12, sent, got))
        i = j
    return out


# One change to the dots and dashes that turns what was sent into what was copied.
_ELEMENT_EDITS = (
    ("-", "..", "dash cut in two"), ("..", "-", "two dots run together"),
    ("-", ".", "dash shortened to a dot"), (".", "-", "dot lengthened to a dash"),
    (".", "", "dot lost"), ("-", "", "dash lost"), ("", ".", "dot added"), ("", "-", "dash added"),
)


def _elements(chars):
    """Dots and dashes of some characters, `/` between letters and `|`
    between words; None if one of them is not a Morse character."""
    out = []
    for c in chars:
        if c == " ":
            out.append("|")
        elif c in CODE or c in PROSIGNS:
            out.append(PROSIGNS.get(c) or CODE[c])
        else:
            return None
    return "/".join(out).replace("/|/", "|").replace("|/", "|").replace("/|", "|")


def kinds(score):
    """What went wrong at each place where the copy departs from the text.

    Returns a Counter: the errors of each kind. Text alone decides it: the
    dots and dashes of what was sent are compared with those of what was
    copied. `HIGH` copied as `EIIGH` is a dot lost, though it shows as a
    letter changed and a letter added; `CONDITION` as `CZNDITION` is a dash
    cut in two. A dot lost right after a dash cannot be told from one that
    ran into it, and is counted as lost.
    """
    out, ops, i = Counter(), score.ops, 0
    while i < len(ops):
        if ops[i][0] == "=":
            i += 1
            continue
        j = i
        while j < len(ops) and ops[j][0] != "=":
            j += 1
        a, b = _elements([o[1] for o in ops[i:j] if o[1]]), _elements([o[2] for o in ops[i:j] if o[2]])
        if a is None or b is None:
            kind = "not a Morse character"
        else:
            sa, sb = a.replace("/", "").replace("|", ""), b.replace("/", "").replace("|", "")
            if sa == sb:
                kind = "spacing only"
            else:
                kind = next((name for k in range(len(sa) + 1) for frm, to, name in _ELEMENT_EDITS
                             if sa[k:k + len(frm)] == frm and sa[:k] + to + sa[k + len(frm):] == sb), "several elements")
        out[kind] += j - i
        i = j
    return out


def pick(signals, offset_hz=None):
    """The decoded signal a transcript is about: the one at `offset_hz`
    (None if nothing was copied there), or the one with the most text."""
    if not signals:
        return None
    if offset_hz is None:
        return max(signals, key=lambda s: len(s.text))
    s = min(signals, key=lambda s: abs(s.freq - offset_hz))
    return s if abs(s.freq - offset_hz) <= MATCH_HZ else None


def offset_hz(transcript, recording_path):
    """Where in the recording the transcript's station is, in Hz from the dial."""
    if transcript.freq_khz is None:
        return None
    return transcript.freq_khz * 1000.0 - wavio.guess_lo(recording_path)


def word_times(signal):
    """(position in `signal.text`, start time in seconds) of every word."""
    out, at = [], 0
    for t in signal.transmissions:
        words = t.text.split()
        starts = list(t.word_starts) + [t.start] * (len(words) - len(t.word_starts))
        for w, when in zip(words, starts):
            out.append((at, float(when)))
            at += len(w) + 1
    return out


def locate(text, signal, margin=6.0):
    """Find `text` in what was copied from a signal.

    Returns (Score, from, to): the seconds of the recording that hold it,
    with `margin` to spare at each end so that a decoder starting there has
    settled before the text begins.
    """
    r = align(text, signal.text)
    times = word_times(signal)
    before = [when for at, when in times if at <= r.hyp_start]
    after = [when for at, when in times if at >= r.hyp_end]
    start = before[-1] if before else signal.transmissions[0].start
    end = after[0] if after else signal.transmissions[-1].end
    return r, max(0.0, start - margin), end + margin
