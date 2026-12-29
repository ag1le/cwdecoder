"""Multi-signal CW decoder.

Pipeline: STFT filter bank -> noise floor -> signal detection -> per-signal
envelope -> adaptive threshold -> element timing -> Morse text.

Input is real audio or complex I/Q; every CW signal in the passband is
decoded in parallel.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

from . import english
from . import lexicon as _lexicon
from .lexicon import CALL_RE  # noqa: F401  (also imported from here by other modules)
from . import elements as _elements
from .morse import DECODE, UNKNOWN

BIN_HZ = 46.875          # target filter-bank spacing (6000 Hz / 128)
OVERLAP = 8              # frames per window length
SNR_REF_BW = 2500.0
DETECT_BLOCK_S = 10.0    # detection is run independently on blocks this long
DETECT_RATIO = 4.5       # 90th-percentile power over noise floor
MIN_WPM, MAX_WPM = 8, 60
SPEED_LADDER = (10, 14, 20, 28, 40, 56)   # WPM candidates for the first pass
ENV_FS = 1000.0         # approximate sample rate of the per-signal baseband
FILTER_DOTS = 1.6        # coherent filter length, in dots
KEY_LEVEL = 0.46         # threshold position between noise and key-down level
SHORT_GAP_DOTS = 0.6     # a gap between elements as short as hand keying makes them
GAP_MARGIN = 1.5         # the lower threshold stays this far above what the filter leaves in such a gap
FINE_DOTS = 0.5          # length of the short filter a strong signal is looked at with, in dots
FINE_LEVEL = 0.06        # the lower threshold in that filter's envelope
FINE_NOISE = 3.5         # and the least it is above the noise there
FINE_LO, FINE_HI = 20.0, 40.0   # key-down amplitude over noise in the short filter where it comes into use
GAP_FLOOR_S, GAP_FLOOR_DOTS = 0.5, 12.0   # stretch within which the envelope reaches the bottom of a gap
GAP_FLOOR_MARGIN = 4.0   # the thresholds stay this far above that bottom
MEND_MIN_MARKS = 30      # marks needed before a sender's steadiness can be judged
MEND_STEADY = 0.10       # dots, and dashes, alike to within this (log) for lengths in between to be impossible
MEND_CLEAR = 0.22        # a mark this far (log) from both kinds is neither
MEND_FAINT = 2.5         # times the noise: above it there is still signal
MEND_ECHO = 0.10         # and this share of the strongest element nearby, which an echo of it can reach
MEND_SEEN = 0.6          # share of what a short dash lacks that must show as faint signal in the space beside it
MEND_FIT = 0.45          # a space counts as proper within this many units of the element or letter space
MEND_SLIVER = 0.75       # a space shorter than this share of the element space may be a dip inside a dash
LONE_DOTS = 0.5          # shortest element taken from the lower threshold alone, in dots
KEY_LEVEL_STRONG = 0.15  # the same for a signal far above the noise (see FADE_HI)
NOISE_FLOOR = 2.0        # lowest threshold, in units of RMS noise
LEVEL_SLOW_S = 2.0       # key-down level tracker window for weak signals
LEVEL_FAST_DOTS = 8      # ... and for strong ones, in dots
STRONG_LO, STRONG_HI = 5.0, 10.0   # amplitude over RMS noise: all-slow below, all-fast above
FADE_LO, FADE_HI = 7.0, 17.0   # key-down amplitude over noise where per-element levels take over
FADING_SPAN_S = 10.0     # how deep the fading is, is measured over stretches this long:
FADING_DASHES = 8        # from at least this many dashes,
FADING_DB = (5.0, 9.0)   # as the spread of their levels beyond what the noise alone gives them: none, and deep
FADING_FADE = (4.0, 10.0)   # FADE_LO and FADE_HI in deep fading
FADING_KEY_LEVEL = 0.38  # and KEY_LEVEL there
RESTORE_WORD = 1.5       # what a row of letters must be worth to count as a word or a known callsign
RESTORE_GAIN = (2.0, 1.0)   # what the words must gain for an element given back to a fade: the first, and each further one
RESTORE_EDITS = 2        # elements given back in one stretch between two word spaces, at most
RESTORE_SURE = 6.0       # a space this many units long is a word space whatever was lost
RESTORE_LONG = 1.2       # units by which a space must be too long for a dash to have lost an end in it
RESTORE_DOT = (2.3, 3.9) # length of a space, in units, that may hold a dot that faded away
RESTORE_MORE = (4.3, 5.9)   # ... a dash, or a dot beside a letter space
FADE_DOTS = 2.0          # neighbourhood (each side) whose peak sets an element's level
FADE_DEPTH = 0.2         # deepest fade followed, as a fraction of the average level
SPLIT_GAP = 1.35         # space, in element gaps, at which a non-character may be cut in two
WORD_REACH = 2.5         # pauses count as this many typical letter spaces at most
WORD_STRAYS_FROM = 60    # spaces between characters and words from which a few may fall between the groups
WORD_JUMP = 1.5          # ratio between letter and word spaces that counts as two groups
WORD_STRETCH = (1.35, 1.8)   # word space over letter space when there are no clear groups: normal, stretched
BURST_LEVEL = 3.0        # activity threshold, in units of RMS noise
BURST_GAP_S = 0.4        # silence that ends a burst of activity
MAX_COHERENT_S = 0.060   # longest coherent filter; limits sensitivity to drift
GAP_FILTER_S = 0.010     # filter short enough to empty the gaps of the fastest code
GAP_NOISE_SPAN_S = 6.0   # the noise with the key up is measured over stretches this long,
GAP_NOISE_STEP_S = 2.0   # this far apart,
GAP_NOISE_DOWN = 3.0     # and samples this many times above it are counted as key-down
GAP_NOISE_OVER = (4.0, 8.0)   # times the filter bank's noise figure: where it begins to count, and where it replaces it
TX_GAP_S = 1.0           # silence that separates two transmissions
SLOW_GAP_S = 6.5         # ... unless it is a pause inside slow code, which lasts up to this
SLOW_LETTER = 3.8        # units between the letters of slow code, or more; ordinary code has 3
SLOW_WORDS = 3           # pieces in a row that make slow code
SLOW_KNOWN = 12          # dots and dashes a piece must have for its speed and spacing to count
SLOW_UNIT = 0.10         # how far their dot lengths may differ (log), and
SLOW_SNR_DB = 12.0       # their strengths from one to the next, fading included: one sender
MIN_SNR_DB = -8.0        # transmissions weaker than this (in 2500 Hz) are not reported
NET_MIN_SNR_DB = -13.0   # ... or than this when the network of elements.py reads the keying
NET_MACHINE_COST = 0.07  # the network's reading is taken where its marks fit this well: it has learned machine
                         # sending, and makes worse of a hand key, of noise and of other stations than the thresholds do
NET_FILLED = 0.3         # a space it finds inside what is one dash long is none if the signal stays this high (of the marks beside it)
NET_WEAK_COST = 0.06     # ... and tighter still for a signal below MIN_SNR_DB, where much of what it reads is noise
NET_STRAY = (2.8, 0.35)  # a dot it finds standing alone is noise if it is weaker than this many times the noise and this share of the marks around it
NET_LONE = 16            # steps of space on both sides that make a dot stand alone: two units
NET_CLASSIC_GAIN = 1.0    # where the thresholds' reading of some words is this much more plausible, it is taken
NET_UNIT = 0.05          # the network is run again if its runs put the dot length further off than this (log)
WEAK_SNR_DB = -5.0       # ... and below this only if they are at least 6 characters long
MAX_UNKNOWN_FRACTION = 0.2   # share of patterns that are not Morse characters
OTHER_CARRIER_HZ = (8.0, 35.0)   # a second station on a frequency is looked for this far from the first,
OTHER_CARRIER_OVER = 8.0         # where a carrier stands this far above the rest of the spectrum for 10 s,
OTHER_CARRIER_BLOCKS = 2         # that often, to within 4 Hz
SAME_SIGNAL_HZ = 45.0    # detections closer than this are one signal
JUNK_ET_FRACTION = 0.6   # signals that decode to more E/T than this are dropped
JUNK_DOTS = (0.8, 10)    # ... or, from this many characters, to more letters made of dots alone than this
MAX_FIT_COST = 0.22      # timing-fit error above which a transmission is discarded

SOFT_SIGMA = (0.06, 0.10)   # least spread assumed in an operator's marks and spaces (log seconds)
SOFT_MAX_COST = 2.0      # elements further than this from a boundary (in spreads) are not in doubt
SOFT_ITEMS = 6           # doubtful elements considered per group of words ...
SOFT_FLIPS = 2           # ... and how many of them may be read the other way at once
SOFT_MIN_GAIN = 0.5      # a different reading must be this much more plausible
WORDS_REACH = (6.0, 3.0) # spaces within this many spreads below and above the word boundary may be read either way by what the words are
WORDS_FLIP = (0.5, 0.3)  # what a reading must gain for each space it reads against the timing: at least, and per spread
WORDS_LONG = (1.2, 0.1)  # letter spaces run long where this share of them is this many times the usual one or more
WORDS_OVER = 0.7         # elsewhere a space read as a word space is this many spreads longer than the usual letter space
WORDS_LETTERS = 8        # letter spaces needed to know what is usual
WORDS_PIECE = (3.0, 1.5) # ... and for each piece it cuts off that is no word: a single letter, and a longer piece
WORDS_LONGEST = 40       # characters in a word, at most
HINT_UNIT = 0.14         # a remembered speed applies within this (log ratio) of the measured one
HINT_COST = 0.10         # ... and is taken without trying other speeds if the timing fits this well
BORROW_BELOW = 20        # transmissions with fewer marks borrow their spacing from a longer one
BORROW_FROM = 30


@dataclass
class Transmission:
    start: float           # seconds from the beginning of the input
    wpm: float
    text: str
    cost: float            # timing-fit error, 0 = perfect machine keying
    snr_db: float = 0.0    # key-down SNR in 2500 Hz
    end: float = 0.0       # seconds from the beginning of the input
    word_starts: list = field(default_factory=list)   # start time of every word of the text
    profile: object = None  # Profile of the keying, for decoding later transmissions


@dataclass
class Profile:
    """How a transmission was keyed, in seconds. Kept by a live decoder
    between passes and handed back as a hint for the same frequency."""
    unit: float
    char_gap: float
    word_gap: float
    marks: int             # number of dots and dashes it was measured from
    letter: float = 0.0    # typical space between letters, 0 if there was none to measure


@dataclass
class Hint:
    """What is already known about a frequency (see `decode`)."""
    freq: float            # Hz, same scale as Signal.freq
    profiles: list = field(default_factory=list)
    words: frozenset = frozenset()    # callsigns and words copied there before


@dataclass
class Signal:
    freq: float            # Hz (audio frequency, or offset from LO for I/Q)
    transmissions: list = field(default_factory=list)

    @property
    def snr_db(self):
        """Key-down SNR in 2500 Hz of the strongest transmission."""
        return max(t.snr_db for t in self.transmissions)

    @property
    def text(self):
        return " ".join(t.text for t in self.transmissions)

    @property
    def wpm(self):
        return float(np.median([t.wpm for t in self.transmissions]))

    @property
    def callsign_copies(self):
        """Every callsign-shaped word in the text, repeats included, as
        (callsign, SNR of its transmission)."""
        return [(c, t.snr_db) for t in self.transmissions for c in CALL_RE.findall(t.text)]

    @property
    def callsigns(self):
        """The distinct callsign-shaped words, in order of appearance."""
        return list(dict.fromkeys(c for c, _ in self.callsign_copies))


# ---------- filter bank ----------

def stft_power(x, fs):
    """Power spectrogram, shape (frames, bins).

    Returns (P, freqs, frame_dt, wss) where wss is the sum of squared window
    weights, needed to turn bin noise power into a noise density.
    """
    nfft = 1 << int(round(np.log2(fs / BIN_HZ)))
    hop = nfft // OVERLAP
    win = np.hanning(nfft + 1)[:-1]
    win /= win.sum()
    is_iq = np.iscomplexobj(x)
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    nbins = nfft if is_iq else nfft // 2 + 1
    P = np.empty((len(frames), nbins), dtype=np.float32)
    for i in range(0, len(frames), 2048):
        blk = frames[i:i + 2048] * win
        if is_iq:
            s = np.fft.fftshift(np.fft.fft(blk, axis=1), axes=1)
        else:
            s = np.fft.rfft(blk, axis=1)
        P[i:i + 2048] = s.real ** 2 + s.imag ** 2
    if is_iq:
        freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    else:
        freqs = np.fft.rfftfreq(nfft, 1 / fs)
    return P, freqs, hop / fs, float((win ** 2).sum())


def noise_floor(P):
    """Mean noise power per bin, robust to keyed and continuous signals."""
    # 25th percentile over time sits in the key-up gaps of a CW signal;
    # for exponentially distributed noise power it is 0.2877 x the mean.
    q25 = np.percentile(P, 25, axis=0) / 0.2877
    return np.maximum(median_filter(q25, size=31, mode="nearest"), 1e-30)


def noise_gain(P):
    """Relative noise level per frame, and the part of the band it applies to.

    A receiver's AGC turns the gain up whenever a strong signal stops, and
    the noise comes up with it by tens of dB. The broadband noise level is
    measured frame by frame; the median across frequency ignores the few
    bins that hold signals. Returns (gain per frame with median 1, mask of
    bins inside the receiver passband).
    """
    shape = noise_floor(P)
    band = shape > 0.03 * shape.max()          # skip filtered-out parts of the band
    gain = np.median(P[:, band] / shape[band], axis=1)
    gain = uniform_filter1d(gain, 15)
    return np.maximum(gain / np.median(gain), 1e-4).astype(np.float32), band


def detect(P, N, freqs, dt, is_iq, band):
    """Find bins holding keyed signals. Returns sorted fractional bin indices."""
    nb = P.shape[1]
    usable = band.copy()
    usable[:2] = usable[-2:] = False
    # The centre of an I/Q stream is not skipped: that is where a station
    # sits when the receiver is tuned to it. A receiver's DC offset would be
    # detected there, but it is not keyed, so it decodes to nothing.
    blk = max(1, int(DETECT_BLOCK_S / dt))
    peaks = []
    for i in range(0, len(P), blk):
        seg = P[i:i + blk]
        if len(seg) < blk // 4 and i > 0:
            break
        S = np.percentile(uniform_filter1d(seg, 4, axis=0), 90, axis=0) / N
        is_peak = (S >= maximum_filter1d(S, 5)) & (S > DETECT_RATIO) & usable
        for k in np.flatnonzero(is_peak):
            a, b, c = np.log(S[k - 1]), np.log(S[k]), np.log(S[k + 1])
            den = a - 2 * b + c
            peaks.append(k + (0.5 * (a - c) / den if den < 0 else 0.0))
    peaks.sort()
    tracks, group = [], []
    for p in peaks:
        if group and p - group[-1] > 1.0:
            tracks.append(float(np.median(group)))
            group = []
        group.append(p)
    if group:
        tracks.append(float(np.median(group)))
    return tracks


# ---------- per-signal decoding ----------

def rle(b):
    """Run-length encode a boolean array -> (starts, lengths, values)."""
    edges = np.flatnonzero(np.diff(b.astype(np.int8))) + 1
    starts = np.r_[0, edges]
    lens = np.diff(np.r_[starts, len(b)])
    return starts, lens, b[starts]


def despeckle(b, n):
    """Fill key-up gaps, then drop key-down blips, shorter than n samples."""
    b = b.copy()
    for target in (False, True):
        starts, lens, vals = rle(b)
        for s, l, v in zip(starts, lens, vals):
            if v == target and l < n and s > 0 and s + l < len(b):
                b[s:s + l] = not target
    return b


def baseband(x, fs, f0):
    """Complex baseband of the signal at f0, decimated to about ENV_FS.

    Returns (y, fs_y). The carrier is re-centred using the spectrum of the
    result, because the filter-bank estimate of f0 is only good to a few Hz.
    """
    q = max(1, int(round(fs / ENV_FS)))
    fs_y = fs / q
    t = np.arange(len(x)) / fs
    y = resample_poly(x * np.exp(-2j * np.pi * f0 * t), 1, q)
    # averaged spectrum, 0.5 Hz grid, searched within +-35 Hz
    seg = int(fs_y)
    nfft = 1 << int(np.ceil(np.log2(2 * fs_y)))
    if len(y) >= seg:
        frames = np.lib.stride_tricks.sliding_window_view(y, seg)[::seg // 2]
        S = (np.abs(np.fft.fft(frames * np.hanning(seg), nfft, axis=1)) ** 2).mean(axis=0)
        f = np.fft.fftfreq(nfft, 1 / fs_y)
        ok = np.abs(f) <= 35       # reaches the carrier from either neighbouring channel
        df = float(f[ok][np.argmax(S[ok])])
        y = y * np.exp(-2j * np.pi * df * np.arange(len(y)) / fs_y)
        f0 += df
    return y, fs_y, f0


def other_carrier(y, fs_y):
    """Offset (Hz) of a second station in the baseband of a signal, or None.

    The two sides of a contact are seldom on exactly the same frequency.
    Tens of hertz apart they are one signal to the filter bank, the
    stronger one sets the carrier, and the other falls outside the narrow
    filter its keying is read with. It shows where the first is silent:
    the carrier of each 10 s is found on its own, and those that agree
    with each other and not with the first are the second station.
    """
    seg = int(fs_y)
    if len(y) < 4 * seg:
        return None
    nfft = 1 << int(np.ceil(np.log2(2 * fs_y)))
    frames = np.lib.stride_tricks.sliding_window_view(y, seg)[::seg // 2]
    f = np.fft.fftfreq(nfft, 1 / fs_y)
    ok = np.abs(f) <= OTHER_CARRIER_HZ[1]
    f = f[ok]
    per = int(2 * DETECT_BLOCK_S)                       # frames in 10 s
    found = []
    for i in range(0, len(frames), per):
        S = (np.abs(np.fft.fft(frames[i:i + per] * np.hanning(seg), nfft, axis=1)[:, ok]) ** 2).mean(axis=0)
        k = int(np.argmax(S))
        if abs(f[k]) >= OTHER_CARRIER_HZ[0] and S[k] > OTHER_CARRIER_OVER * np.median(S):
            found.append(float(f[k]))
    if not found:
        return None
    found = np.array(found)
    centre = max(found, key=lambda c: (np.abs(found - c) <= 4.0).sum())
    group = found[np.abs(found - centre) <= 4.0]
    return float(np.median(group)) if len(group) >= OTHER_CARRIER_BLOCKS else None


def _one_at_a_time(txs):
    """Transmissions in order of time, and of those that overlap only one: the stronger, since a
    transmission is strongest read at its own carrier, or if they are alike the fuller, better fitting one."""
    worth = lambda t: len(t.text.replace(" ", "")) * max(0.05, 1 - t.cost / MAX_FIT_COST)
    kept = []
    for t in sorted(txs, key=lambda t: (round(t.snr_db / 3.0), worth(t)), reverse=True):
        if all(min(t.end, k.end) - max(t.start, k.start) <= 0.25 * min(t.end - t.start, k.end - k.start) for k in kept):
            kept.append(t)
    return sorted(kept, key=lambda t: t.start)


def gap_noise(y, fs_y):
    """Noise power in the full baseband, from what is on the frequency while the key is up.

    The filter bank's noise figure is one number for the whole recording,
    taken from the channels around. Interference that passes through the
    frequency for a while is not in it, and would be keyed in every pause
    of the signal. Here the noise is measured on the frequency itself, a
    few seconds at a time.

    The quietest tenth of the samples is noise, whether or not somebody is
    sending. Which part of the noise it is depends on how much of the time
    the key is down, and that is counted from the samples far above it.
    """
    n = int(GAP_FILTER_S * fs_y) | 1
    h = np.hanning(n + 2)[1:-1]
    h /= h.sum()
    p = np.abs(np.convolve(y, h, mode="same")) ** 2

    def mean(seg):
        tenth = np.percentile(seg, 10)
        noise = tenth / -np.log(0.9)                # if nobody is sending
        for _ in range(3):
            down = min(float((seg > GAP_NOISE_DOWN * noise).mean()), 0.6)
            noise = tenth / -np.log(1 - 0.1 / (1 - down))
        return noise

    step, half = max(1, int(GAP_NOISE_STEP_S * fs_y)), max(1, int(0.5 * GAP_NOISE_SPAN_S * fs_y))
    if len(p) <= 2 * half:
        q = np.full(len(p), mean(p))
    else:
        at = np.unique(np.arange(half, len(p) - half + step, step).clip(max=len(p) - half))
        q = np.interp(np.arange(len(p)), at, [mean(p[c - half:c + half]) for c in at])
    return q / float((h ** 2).sum())


def _envelope_filter(fs_y, dot, dots=FILTER_DOTS):
    """The coherent filter for a dot length, and the length of the
    incoherent average that finishes the integration for slow signals."""
    n = int(round(min(dots * dot, MAX_COHERENT_S) * fs_y)) | 1
    h = np.hanning(n + 2)[1:-1]
    return h / h.sum(), int(round((0.6 * dot - 0.5 * n / fs_y) * fs_y))


def envelope(y, fs_y, dot):
    """Amplitude envelope filtered for a given dot length.

    Returns (A, noise_gain) where noise_gain is the factor from noise power in
    the full baseband to noise power after the coherent filter.
    """
    h, extra = _envelope_filter(fs_y, dot)
    A = np.abs(np.convolve(y, h, mode="same"))
    if extra > 1:
        A = uniform_filter1d(A, extra)
    return A, float((h ** 2).sum())


def gap_floor(fs_y, dot, gap_dots=SHORT_GAP_DOTS):
    """How far the envelope can fall in a short gap between two elements,
    as a fraction of the key-down level: what the filter lets through from
    both sides to the middle of a gap `gap_dots` long."""
    h, extra = _envelope_filter(fs_y, dot)
    if extra > 1:
        h = np.convolve(h, np.ones(extra) / extra)
    half = int(round(0.5 * gap_dots * dot * fs_y))
    mid = len(h) // 2
    return float(1.0 - h[max(0, mid - half):mid + half + 1].sum())


def key_state(A, noise_amp, dt, dot, strong_level=KEY_LEVEL, fine=None):
    """Boolean key-down sequence from amplitude A.

    `strong_level` is where the threshold sits for a signal far above the
    noise, between the noise (0) and the key-down level (1).

    noise_amp is the RMS noise at every sample. The envelope is cut into bursts of activity separated by silence, and the
    key-down level is worked out for each burst on its own. Stations taking
    turns on one frequency often differ a lot in strength; a level carried
    over from the previous station would clip the start of the next one.
    """
    pad = int(BURST_GAP_S / dt)
    active = maximum_filter1d(A > BURST_LEVEL * noise_amp, 2 * pad + 1)
    key = np.zeros(len(A), dtype=bool)
    starts, lens, vals = rle(active)
    for s, l, v in zip(starts, lens, vals):
        if v:
            near = None if fine is None else (fine[0][s:s + l], fine[1][s:s + l])
            key[s:s + l] = _burst_key_state(A[s:s + l], noise_amp[s:s + l], dt, dot, strong_level, near)
    return key


def _burst_key_state(A, noise_amp, dt, dot, strong_level=KEY_LEVEL, fine=None):
    """Key-down sequence within one burst of activity."""
    lo = 0.886 * noise_amp           # mean amplitude of noise alone
    floor = NOISE_FLOOR * noise_amp
    span = min(len(A), max(3, int(1.0 / dt)))
    hi = 0.85 * uniform_filter1d(maximum_filter1d(A, span), span)
    key = A > np.maximum(lo + KEY_LEVEL * (hi - lo), floor)
    # Refine the key-down level from the signal itself; a running maximum
    # reads too high in noise and would drop the dots. The level is read off
    # the flat middle of the dashes, found by shrinking every key-down run.
    # Where there are no dashes nearby, a 4th-power mean of all key-down
    # samples is used instead, corrected for the sloping edges it includes.
    shrink = 2 * int(0.8 * dot / dt) + 1
    A4 = A ** 4
    idx = np.arange(len(A))

    def level(key, seconds, min_duty):
        span = min(len(A), max(3, int(seconds / dt)))
        den = uniform_filter1d(key.astype(np.float64), span)
        num = uniform_filter1d(A4 * key, span)
        lev = (np.maximum(num, 0) / np.maximum(den, 1e-9)) ** 0.25 / 0.9
        known = den > min_duty
        core = minimum_filter1d(key, shrink)
        cden = uniform_filter1d(core.astype(np.float64), span)
        cnum = uniform_filter1d(A * core, span)
        lev = np.where(cden > 0.01, cnum / np.maximum(cden, 1e-9), lev)
        if not known.any():
            return None
        # in silences, hold the level of the nearest keying so that noise
        # blips next to a transmission are not taken for elements
        return np.interp(idx, idx[known], lev[known])

    slow = None
    for _ in range(2):
        slow = level(key, LEVEL_SLOW_S, 0.03)
        if slow is None:
            break
        hi = slow
        # A strong signal can afford a fast tracker, which follows fading and
        # transmitter power ramps; a weak one needs the long average.
        fast = level(key, max(0.3, LEVEL_FAST_DOTS * dot), 0.15)   # a lone blip must not set its own level
        if fast is not None:
            w = np.clip((slow / noise_amp - STRONG_LO) / (STRONG_HI - STRONG_LO), 0, 1)
            hi = w * fast + (1 - w) * slow
        key = A > np.maximum(lo + KEY_LEVEL * (hi - lo), floor)
    if slow is not None:
        # Fast, deep fading (common on the low bands at night) changes the
        # strength from one element to the next, faster than any average can
        # follow. A strong signal is far above the noise, so each element can
        # be judged against the peak of its own neighbourhood instead.
        # Where the dashes show such fading, that is done for a weaker signal
        # too, and the threshold sits lower: there an element lost costs more
        # than the noise that a lower threshold lets through. A steady signal
        # keeps the higher ones, which noise and interference seldom reach.
        f = fading(A, noise_amp, key, dt, dot)
        fade_lo = FADE_LO + f * (FADING_FADE[0] - FADE_LO)
        fade_hi = FADE_HI + f * (FADING_FADE[1] - FADE_HI)
        key_level = KEY_LEVEL + f * (FADING_KEY_LEVEL - KEY_LEVEL)
        w = np.clip((slow / noise_amp - fade_lo) / (fade_hi - fade_lo), 0, 1)
        if w.max() > 0:
            span = 2 * int(FADE_DOTS * dot / dt) + 1
            near = uniform_filter1d(maximum_filter1d(A, span), max(3, int(dot / dt)))
            local = np.minimum(hi, np.maximum(near, FADE_DEPTH * hi))
            deepest = lo + key_level * FADE_DEPTH * (hi - lo)      # the lowest the threshold gets, in a long gap
            average = hi
            hi = w * local + (1 - w) * hi
            # A steady carrier under the keying, or anything else that keeps
            # the gaps from emptying, shows in the least the envelope gets
            # down to within a second or so. A threshold that follows the
            # level down into a long gap would key it; so would the lower
            # thresholds below. All of them stay clear of it.
            reach = 2 * int(max(GAP_FLOOR_S, GAP_FLOOR_DOTS * dot) / dt / 2) + 1
            floor = np.maximum(floor, w * GAP_FLOOR_MARGIN * minimum_filter1d(A, reach))
            key = A > np.maximum(lo + key_level * (hi - lo), floor)
            if strong_level < KEY_LEVEL:
                # A signal this far above the noise has empty gaps, 35 to 50 dB
                # down off the air, while fading takes 10 dB and more off part
                # of a dash. Whatever stays above a second, lower threshold
                # next to a key-down stretch belongs to the same element.
                # The filter sets how empty a gap can be: at 18 WPM next to
                # nothing passes into a short one, above 30 WPM a third of
                # the level does, and there the second threshold is no use.
                least = min(KEY_LEVEL, GAP_MARGIN * gap_floor(1.0 / dt, dot))
                level_at = key_level + w * (np.minimum(max(strong_level, least), key_level) - key_level)
                low = np.maximum(lo + level_at * (hi - lo), np.minimum(deepest, lo + key_level * (hi - lo)))
                low = A > np.maximum(low, floor)
                if fine is not None:
                    # Stronger still, and a shorter filter will do. It leaves
                    # nothing of an element in the gap beside it, so the
                    # threshold can go far lower: an element 20 dB down in a
                    # fade is kept, and a gap, 35 dB down and more, stays one.
                    Af, nf = fine
                    wf = np.clip((average / nf - FINE_LO) / (FINE_HI - FINE_LO), 0, 1)
                    lof = 0.886 * nf
                    level_at = key_level + wf * (FINE_LEVEL - key_level)
                    top = maximum_filter1d(Af, span)
                    least = np.maximum(FINE_NOISE * nf, floor)
                    low = low | (wf > 0) & (Af > np.maximum(lof + level_at * (top - lof), least))
                key = _extend(key, low, int(LONE_DOTS * dot / dt))
    return key


def fading(A, noise_amp, key, dt, dot):
    """How deep the fading is at every sample, from 0 (none) to 1.

    The dashes of a steady signal are all of one level, give or take the
    noise. In fading they are not: within ten seconds they lie 10 dB and
    more apart. What the noise alone does to them is taken off first, so
    that a weak steady signal does not pass for a fading one.
    """
    starts, lens, vals = rle(key)
    dash = vals & (lens * dt >= 2.0 * dot)
    out = np.zeros(len(A))
    if dash.sum() < FADING_DASHES:
        return out
    at = starts[dash] + lens[dash] // 2
    lev = np.array([np.median(A[s:s + l]) for s, l in zip(starts[dash], lens[dash])])
    db = 20 * np.log10(np.maximum(lev, 1e-30))
    own = 8.69 * 0.707 * noise_amp[at] / np.maximum(lev, 1e-30)      # what the noise adds to a level, in dB
    half = int(0.5 * FADING_SPAN_S / dt)
    centres, depth = [], []
    for c in range(half, max(half + 1, len(A)), half):
        near = np.abs(at - c) <= half
        if near.sum() >= FADING_DASHES:
            spread = float(np.subtract(*np.percentile(db[near], [90, 10])))
            noise = 2.56 * float(np.median(own[near]))
            centres.append(c)
            depth.append(np.sqrt(max(spread ** 2 - noise ** 2, 0.0)))
    if not centres:
        return out
    d = np.interp(np.arange(len(A)), centres, depth)
    return np.clip((d - FADING_DB[0]) / (FADING_DB[1] - FADING_DB[0]), 0, 1)


def _extend(key, low, lone):
    """Grow key-down runs over what a lower threshold still holds.

    `low` is the key-down sequence at the lower threshold; every run of
    `key` lies inside one of its runs. A sound element crosses the lower
    threshold a little before and after the upper one, by an amount that is
    the same for all elements and is measured here. Only what goes beyond
    that is added, so sound elements keep their length and their gaps:
    the faded end of a dash is restored, and a dash that a dip had cut in
    two becomes one again. An element that faded as a whole never reached
    the upper threshold; it is taken from the lower one if what is left of
    it after the same correction is at least `lone` samples long.
    """
    starts, lens, vals = rle(low)
    spans = []
    for a, l in zip(starts[vals], lens[vals]):
        inside = np.flatnonzero(key[a:a + l])
        spans.append((a, a + l, a + inside[0], a + inside[-1] + 1) if len(inside) else (a, a + l, -1, -1))
    spans = np.array(spans).reshape(-1, 4)
    seeded = spans[spans[:, 2] >= 0]
    if not len(seeded):
        return key
    lead = int(np.median(seeded[:, 2] - seeded[:, 0]))
    tail = int(np.median(seeded[:, 1] - seeded[:, 3]))
    out = np.zeros_like(key)
    for a, b, first, last in spans:
        if first >= 0:
            out[min(first, a + lead):max(last, b - tail)] = True
        elif b - tail - (a + lead) >= lone:
            out[a + lead:b - tail] = True
    return out


def fit_dot(marks):
    """Dot length (s) that best explains mark durations as 1 or 3 units."""
    lm = np.log(marks)
    grid = np.log(np.geomspace(1.2 / MAX_WPM, 1.2 / MIN_WPM, 120))
    d = lm[None, :] - grid[:, None]
    err = np.minimum(np.abs(d), np.abs(d - np.log(3)))
    cost = err.mean(axis=1)
    best = grid[np.argmin(cost)]
    d = lm - best
    is_dash = np.abs(d - np.log(3)) < np.abs(d)
    best += np.median(d - is_dash * np.log(3))  # refine off the grid
    d = lm - best
    return float(np.exp(best)), float(np.minimum(np.abs(d), np.abs(d - np.log(3))).mean())


class Timing:
    """How one operator keys: element lengths measured, not assumed.

    Machine keying is 1 unit dots and gaps and 3 unit dashes, but hand keys
    are not. A bug gives short, light dots and long manual dashes (1:5 is
    common), and a slowly rising signal loses some of every mark to the
    following gap. So dots and dashes are measured as two separate groups,
    and the unit comes from dot plus element gap, which does not change
    when the keying threshold moves the edges.
    """

    def __init__(self, marks, spaces):
        dot, _ = fit_dot(marks)
        lm = np.log(marks)
        lo, hi = np.log(dot), np.log(3 * dot)
        for _ in range(6):
            dash = np.abs(lm - hi) < np.abs(lm - lo)
            if dash.sum() < 3 or (~dash).sum() < 3:
                break                       # one kind only: nothing to measure the ratio from
            lo, hi = np.median(lm[~dash]), np.median(lm[dash])
            if not np.log(2.2) <= hi - lo <= np.log(6.0):
                lo, hi = np.log(dot), np.log(3 * dot)
                break
        self.dot, self.dash = float(np.exp(lo)), float(np.exp(hi))
        self.split = float(np.exp(lo + 0.63 * (hi - lo)))    # shortest dash (2 units when dashes are 3)
        dash = lm > np.log(self.split)
        self.cost = float(np.abs(lm - np.where(dash, hi, lo)).mean())
        # element gaps are the bulk of the short spaces
        short = spaces[(spaces > 0.3 * self.dot) & (spaces < self.split)]
        gap = float(np.median(short)) if len(short) >= 3 else self.dot
        unit = max(0.5 * (self.dot + gap), self.dash / 3)      # a bug's dots are short of a unit, its dashes are not
        self.unit = float(np.clip(unit, 0.7 * self.dot, 1.8 * self.dot))
        ref = max(self.unit, self.dot)
        self.char_gap = char_gap(spaces, ref)
        self.word_gap = word_gap(spaces, self.char_gap, ref)


def word_gap(spaces, char_gap, unit):
    """Shortest space (s) that separates two words.

    Nominally letters are 3 units apart and words 7, but operators passing
    traffic stretch the space between letters to 5 units and more, and
    others run their words close together. If the spaces fall into two
    groups, the boundary goes between them. Otherwise it is set from the
    shorter letter spaces, with no upper limit.
    """
    g = np.sort(spaces[spaces >= char_gap])
    if len(g) < 3:
        return 5 * unit
    # Pauses are all one length here, so that a few long ones do not spread the top out. Code sent
    # for learners has its letters far apart, seven units and more, and its words further still.
    g = np.minimum(g, max(10 * unit, WORD_REACH * float(np.median(g))))
    # Among hundreds of spaces a few always land between the groups, cut
    # short or stretched by fading. In a long transmission a break is
    # therefore looked for across one space in twenty, not only between
    # neighbours; the first such break wins, so a few long pauses at the
    # top do not pass for the gap. A short transmission has too few spaces
    # to call any of them a stray.
    k = 1 + len(g) // 20 if len(g) >= WORD_STRAYS_FROM else 1
    ratio = g[k:] / g[:-k]
    ratio[g[k:] < 4 * unit] = 0                 # a word gap is at least 4 units
    jumps = np.flatnonzero(ratio >= WORD_JUMP)
    # Letter spaces outnumber word spaces several times over. A break with almost nothing below it
    # is not the one between them: what lies below are strays themselves.
    jumps = jumps[jumps + 1 > max(k if k > 1 else 0, len(g) // 10)]
    if len(jumps):
        # the first break above the letter spaces, taken where it is widest
        run = jumps[:int(np.argmax(np.diff(jumps) > 1)) + 1] if (np.diff(jumps) > 1).any() else jumps
        i = int(run[np.argmax(ratio[run])])
        return float(np.sqrt(g[i] * g[i + k]))
    # The wider an operator spaces letters, the less regular that spacing is.
    letter = float(np.percentile(g, 25))
    stretch = np.clip(WORD_STRETCH[0] + 0.35 * (letter / unit - 3.5), *WORD_STRETCH)
    return float(max(4.5 * unit, stretch * letter))


def char_gap(spaces, dot):
    """Shortest space (s) that separates two characters.

    Nominally element gaps are 1 dot and character gaps 3, but many operators
    send characters closer together. The boundary is placed in the widest
    empty stretch of the observed gaps, searched between 1.4 and 2.4 dots.
    """
    s = np.sort(spaces[(spaces > 0.4 * dot) & (spaces < 5 * dot)]) / dot
    if len(s) < 8:
        return 2.0 * dot
    inner = s[(s >= 1.4) & (s <= 2.4)]
    edges = np.r_[max(1.4, s[s < 1.4].max(initial=1.4)), inner, min(2.4, s[s > 2.4].min(initial=2.4))]
    i = int(np.argmax(np.diff(edges)))
    return float(0.5 * (edges[i] + edges[i + 1]) * dot)


def _character(sym, gaps, element_gap):
    """Text for one group of elements; `gaps` are the spaces inside it.

    An operator who runs two letters together produces a group that is not
    a Morse character. Such a group is cut at its widest space, provided
    that space stands out from ordinary element gaps and both parts read.
    """
    if sym in DECODE:
        return DECODE[sym]
    if len(sym) > 1:
        for i in np.argsort(gaps)[::-1][:2]:
            if gaps[i] < SPLIT_GAP * element_gap:
                break
            left = _character(sym[:i + 1], gaps[:i], element_gap)
            right = _character(sym[i + 1:], gaps[i + 1:], element_gap)
            if UNKNOWN not in left + right:
                return left + right
    return UNKNOWN


def _classes(lens, vals, timing):
    """Dot (0) or dash (1) for marks; element (0), letter (1) or word space (2)."""
    space = (lens >= timing.char_gap).astype(np.int8) + (lens >= timing.word_gap)
    return np.where(vals, lens >= timing.split, space).astype(np.int8)


def _read(lens, vals, cls, element_gap):
    """Text from runs that have been classified."""
    out, sym, gaps = [], "", []
    for l, v, c in zip(lens, vals, cls):
        if v:
            sym += "-" if c else "."
        elif not sym:
            continue
        elif c:
            out.append(_character(sym, gaps, element_gap))
            sym, gaps = "", []
            if c == 2:
                out.append(" ")
        else:
            gaps.append(l)
    if sym:
        out.append(_character(sym, gaps[:len(sym) - 1], element_gap))
    return "".join(out).strip()


def _soften(lens, vals, cls, timing, element_gap, lex, heard):
    """Re-read doubtful elements where the text gains from it. Changes `cls`.

    A mark close to the dot/dash boundary, or a space close to the letter or
    word boundary, could be either. Each has a cost for being read the other
    way: its distance from the boundary, in units of how unevenly this
    operator keys. Between two certain word spaces the few cheapest of them
    are tried the other way round, and a reading is taken when it is more
    plausible as text (see lexicon.py) by more than the timing it goes
    against. Clean keying has no doubtful elements and is left as it is.
    """
    on = np.flatnonzero(vals)
    if len(on) < 2:
        return
    first, last = on[0], on[-1]
    lm = np.log(np.maximum(lens, 1e-6))
    inner = lm[~vals & (cls == 0)]
    sig_m = max(SOFT_SIGMA[0], 1.25 * timing.cost)
    sig_s = max(SOFT_SIGMA[1], 1.25 * float(np.abs(inner - np.median(inner)).mean()) if len(inner) else 0)
    d_char = np.abs(lm - np.log(timing.char_gap)) / sig_s
    d_word = np.abs(lm - np.log(timing.word_gap)) / sig_s
    cost = np.where(vals, np.abs(lm - np.log(timing.split)) / sig_m,
                    np.where(cls == 0, d_char, np.where(cls == 2, d_word, np.minimum(d_char, d_word))))
    other = np.where(vals, 1 - cls, np.where(cls == 1, np.where(d_char <= d_word, 0, 2), 1)).astype(np.int8)
    cost[:first] = cost[last + 1:] = np.inf

    hard = Counter(w for w in _read(lens, vals, cls, element_gap).split() if len(w) >= 3)
    sure = np.flatnonzero(~vals & (cls == 2) & (cost >= SOFT_MAX_COST))
    bounds = [first] + [int(i) for i in sure if first < i < last] + [last + 1]
    for a, b in zip(bounds[:-1], bounds[1:]):
        doubt = a + np.flatnonzero(cost[a:b] < SOFT_MAX_COST)
        if not len(doubt):
            continue
        doubt = doubt[np.argsort(cost[doubt])][:SOFT_ITEMS]
        part = cls[a:b].copy()
        words = _read(lens[a:b], vals[a:b], part, element_gap).split()
        outside = hard - Counter(words)

        def score(words):
            # a word counts as heard when it is sent twice in this transmission
            # (callsigns nearly always are), or was copied on this frequency before
            n = Counter(words)
            return lex.score(words, heard | {w for w in n if n[w] + outside[w] >= 2})

        best, best_score = None, score(words) + SOFT_MIN_GAIN
        for n in range(1, SOFT_FLIPS + 1):
            for flip in combinations(doubt, n):
                penalty = float(sum(cost[i] for i in flip))
                if penalty >= SOFT_MAX_COST * 1.5:
                    continue
                trial = part.copy()
                for i in flip:
                    trial[i - a] = other[i]
                trial_score = score(_read(lens[a:b], vals[a:b], trial, element_gap).split()) - penalty
                if trial_score > best_score:
                    best, best_score = trial, trial_score
        if best is not None:
            cls[a:b] = best


def _restore(lens, vals, cls, timing, element_gap, lex, heard, deep):
    """Give back elements that a fade took whole, where words come of it. Returns (lens, vals, cls).

    In fast, deep fading half of what is lost is down in the noise: no
    threshold finds it. What is left still says where to look. A dot gone
    from inside a letter leaves a space as long as a letter space, and two
    letters where one was sent; a dash that lost an end leaves a dot beside
    a space two units too long; a dash cut in two leaves two dots. Each is
    tried, alone and in pairs, in every stretch between two certain word
    spaces that does not read as words, and the reading is taken that does:
    by more, for each element given back, than a chance word is worth.

    Only where fading was measured is this done (`deep`, for every run,
    see `fading`): elsewhere a space of three units is a letter space.
    Elements are only ever given back, never taken away.
    """
    if deep is None or not deep.any() or vals.sum() < MEND_MIN_MARKS:
        return lens, vals, cls
    u = timing.unit

    def worth(words):
        # A word of the lists as it stands there, not one made from it by an ending: the dots of
        # an S make a dash as well, and `MASS`, which is in no list, would come out as `MANS`.
        total = 0.0
        for w in words:
            v = lex.worth(w, heard)
            bare = w.rstrip(",.?")
            if v < 0 or v >= RESTORE_WORD and (bare in lex.words or bare in english.WORDS or bare in heard or lex.is_call(bare)):
                total += v
        return total

    reads = lambda runs: _read(np.array([r[0] for r in runs]), np.array([r[1] for r in runs]),
                               np.array([r[2] for r in runs], dtype=np.int8), element_gap).split()

    def edits(runs):
        """Every single repair of a stretch: the runs with one element given back."""
        for i, (l, v, c) in enumerate(runs):
            before = runs[i - 1] if i else None
            after = runs[i + 1] if i + 1 < len(runs) else None
            if v and not c:
                # a dash that lost an end: the space on that side is too long
                for j, sp in ((i - 1, before), (i + 1, after)):
                    if sp is not None and sp[0] / u - (3.0 if sp[2] else 1.0) >= RESTORE_LONG:
                        new = list(runs)
                        new[i] = (l + 2 * u, True, 1)
                        new[j] = (sp[0] - 2 * u, False, 1 if sp[0] / u - 2.0 >= 2.3 else 0)
                        yield new
                # a dash cut in two
                if after is not None and not after[2] and i + 2 < len(runs) and not runs[i + 2][2]:
                    yield runs[:i] + [(l + after[0] + runs[i + 2][0], True, 1)] + runs[i + 3:]
            elif not v and 0 < i < len(runs) - 1:
                n = l / u
                if c and RESTORE_DOT[0] <= n <= RESTORE_DOT[1]:
                    g = 0.5 * (l - u)
                    yield runs[:i] + [(g, False, 0), (u, True, 0), (g, False, 0)] + runs[i + 1:]
                if c and RESTORE_MORE[0] <= n <= RESTORE_MORE[1]:
                    yield runs[:i] + [(u, False, 0), (l - 2 * u, True, 1), (u, False, 0)] + runs[i + 1:]
                    yield runs[:i] + [(u, False, 0), (u, True, 0), (l - 2 * u, False, 1)] + runs[i + 1:]
                    yield runs[:i] + [(l - 2 * u, False, 1), (u, True, 0), (u, False, 0)] + runs[i + 1:]

    on = np.flatnonzero(vals)
    first, last = on[0], on[-1]
    sure = [int(i) for i in np.flatnonzero(~vals & (lens >= RESTORE_SURE * u)) if first < i < last]
    out = [(float(l), bool(v), int(c)) for l, v, c in zip(lens[:first], vals[:first], cls[:first])]
    for a, b in zip([first] + [i + 1 for i in sure], sure + [last + 1]):
        runs = [(float(l), bool(v), int(c)) for l, v, c in zip(lens[a:b], vals[a:b], cls[a:b])]
        words = reads(runs)
        if deep[a:b].max() > 0 and any(len(w) >= 3 and lex.worth(w, heard) < RESTORE_WORD for w in words):
            base = worth(words)
            best, best_gain, tie = None, 0.0, False
            level = [runs]
            for n in range(1, RESTORE_EDITS + 1):
                need = RESTORE_GAIN[0] + (n - 1) * RESTORE_GAIN[1]
                nxt = []
                for r in level:
                    for new in edits(r):
                        nxt.append(new)
                        got = reads(new)
                        if UNKNOWN in "".join(got):
                            continue
                        gain = worth(got) - base - need
                        if gain > best_gain + 1e-9:
                            best, best_gain, tie = new, gain, False
                        elif best is not None and abs(gain - best_gain) <= 1e-9 and got != reads(best):
                            tie = True
                if best is not None or len(nxt) > 400:
                    break
                level = nxt
            if best is not None and not tie:
                runs = best
        out += runs
        if b < len(lens):
            out.append((float(lens[b]), bool(vals[b]), int(cls[b])))
    out += [(float(l), bool(v), int(c)) for l, v, c in zip(lens[last + 2:], vals[last + 2:], cls[last + 2:])] if last + 1 < len(lens) else []
    return (np.array([r[0] for r in out]), np.array([r[1] for r in out], dtype=bool), np.array([r[2] for r in out], dtype=np.int8))


_WORDS_ALONE = frozenset("AIUKR=?")      # what stands alone in ordinary traffic


def _words(lens, vals, cls, timing, element_gap, lex, heard):
    """Put the word spaces where the words are. Changes `cls`.

    Many operators leave little more between words than between letters,
    and the two kinds of space overlap: no boundary separates them, and
    HOPE U HAVE comes out as HOPEU HAVE. What was sent settles it. Every
    space near the boundary may be read either way, at a price that grows
    with its distance from the boundary, and of all the ways to divide the
    characters into words the one that reads best after paying is taken.
    Spaces far from the boundary stay as they are, so clean sending is not
    touched. A cut that leaves a piece which is no word costs extra.
    """
    chars, between, sym, gaps = [], [], "", []
    for i, (l, v, c) in enumerate(zip(lens, vals, cls)):
        if v:
            sym += "-" if c else "."
        elif not sym:
            continue
        elif c:
            chars.append(_character(sym, gaps, element_gap))
            between.append(i)
            sym, gaps = "", []
        else:
            gaps.append(l)
    if sym:
        chars.append(_character(sym, gaps[:len(sym) - 1], element_gap))
    else:
        between = between[:-1]                       # the space after the last character separates nothing
    n = len(chars)
    if n < 2 or len(between) != n - 1:
        return
    between = np.array(between)
    inner = np.log(np.maximum(lens[~vals & (cls == 0)], 1e-6))
    sig = max(SOFT_SIGMA[1], 1.25 * float(np.abs(inner - np.median(inner)).mean()) if len(inner) else 0)
    away = np.abs(np.log(np.maximum(lens[between], 1e-6) / timing.word_gap)) / sig
    is_word = cls[between] == 2
    flip = np.where(away < np.where(is_word, WORDS_REACH[1], WORDS_REACH[0]), WORDS_FLIP[0] + WORDS_FLIP[1] * away, 1e6)
    # Machine sending and a careful fist keep their letter spaces alike, and there a
    # letter space of ordinary length is not a word space. Only an operator whose
    # letter spaces often run long may have sent a word space with any of them.
    letters, every = np.log(np.maximum(lens[between[~is_word]], 1e-6)), np.log(np.maximum(lens[between], 1e-6))
    if len(letters) < WORDS_LETTERS:
        flip[~is_word] = 1e6
    else:
        mid = float(np.median(letters))
        if np.mean(letters > mid + np.log(WORDS_LONG[0])) < WORDS_LONG[1]:
            wide = max(SOFT_SIGMA[0], 1.48 * float(np.median(np.abs(letters - mid))))
            flip[~is_word & (every < mid + WORDS_OVER * wide)] = 1e6
    if not (flip < 1e6).any():
        return
    as_letter, as_word = np.where(is_word, flip, 0.0), np.where(is_word, 0.0, flip)
    worth = {}

    def word(a, b):
        """What the characters a to b are worth as a word, less the price of a new cut at either end if they are none."""
        w = "".join(chars[a:b])
        if w not in worth:
            worth[w] = lex.worth(w, heard)
        cut = (a > 0 and as_word[a - 1] > 0) or (b < n and as_word[b - 1] > 0)
        if not cut or worth[w] > 0 or w in _WORDS_ALONE or w.isdigit() or UNKNOWN in w:
            return worth[w]
        return worth[w] - WORDS_PIECE[b - a > 1]

    a = 0
    for b in [k + 1 for k in np.flatnonzero(is_word)] + [n]:
        if word(a, b) > 0:                           # a word as it stands is not cut up
            as_word[a:b - 1] = 1e6
        a = b
    inside = np.r_[0.0, np.cumsum(as_letter)]        # price of reading the first k spaces as letter spaces
    best, came = np.full(n + 1, -np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for j in range(1, n + 1):
        end = as_word[j - 1] if j < n else 0.0
        for i in range(max(0, j - WORDS_LONGEST), j):
            v = best[i] + word(i, j) - (inside[j - 1] - inside[i]) - end
            if v > best[j]:
                best[j], came[j] = v, i
    j, ends = n, set()
    while j > 0:
        j = came[j]
        ends.add(j - 1)
    for k in range(n - 1):
        cls[between[k]] = 2 if k in ends else 1


def _mend(lens, vals, timing, element_gap, faint):
    """Give back to dashes what fading took from them. Returns (lens, vals).

    A fade removes part of a dash: its beginning, its end, or a piece from
    the middle. What is left is a mark of a length that a steady sender
    never makes, one and a half or two units, beside a space that is too
    long by what is missing, or two such marks with a sliver of a space
    between them. Read as they stand they give `EE` for `A` and `Z` for
    `O`.

    Timing alone does not settle it: a dot and a letter space are as long
    together as a dash and an element space, and a dot that an echo has
    stretched looks the same as a dash that lost its end. The signal
    does. In a fade it is weak, not absent: `faint` says for how long, from
    either end of each space, there was still something well above the
    noise and above any echo. Where that covers what a mark of an impossible length is short
    of a dash, and the space that remains is a proper one, a dash was sent.

    Only keying steady enough to have impossible lengths is touched: the
    dots, and the dashes, must each be nearly all alike.
    """
    marks = lens[vals]
    if faint is None or len(marks) < MEND_MIN_MARKS:
        return lens, vals
    lm = np.log(marks)
    is_dash = marks >= timing.split
    if is_dash.sum() < 5 or (~is_dash).sum() < 5:
        return lens, vals
    spread = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) / 1.35    # of the sound ones: the middle half
    s_dot, s_dash = spread(lm[~is_dash]), spread(lm[is_dash])
    if max(s_dot, s_dash) > MEND_STEADY:
        return lens, vals
    dot, dash = timing.dot, timing.dash
    least = dot * np.exp(max(4 * s_dot, MEND_CLEAR))        # longer than any dot
    most = dash * np.exp(-max(4 * s_dash, MEND_CLEAR))      # shorter than any dash
    longest = dash * np.exp(max(4 * s_dash, MEND_CLEAR))
    if least >= most:
        return lens, vals
    lens, vals = lens.copy(), vals.copy()
    lead, tail = faint[0].copy(), faint[1].copy()
    proper = (element_gap, timing.unit * 3)                 # spaces inside a word; a word space and up is proper too
    tol = MEND_FIT * timing.unit

    def fits(space):
        return space >= timing.word_gap or min(abs(space - g) for g in proper) <= tol

    # a dash in two pieces: a sliver of a space, never empty, inside what is one dash long
    keep = np.ones(len(lens), dtype=bool)
    for i in range(1, len(lens) - 1):
        if (not vals[i] and keep[i - 1] and lens[i] < MEND_SLIVER * element_gap and lead[i] >= lens[i]
                and most <= lens[i - 1] + lens[i] + lens[i + 1] <= longest):
            lens[i + 1] += lens[i - 1] + lens[i]
            keep[i - 1] = keep[i] = False
    lens, vals, lead, tail = lens[keep], vals[keep], lead[keep], tail[keep]
    # a dash that lost one end: the space on that side is too long by as much
    for i in np.flatnonzero(vals):
        m = lens[i]
        if not least < m < most:
            continue
        need = dash - m
        best = None
        for j, seen in ((i - 1, tail), (i + 1, lead)):
            if 0 <= j < len(lens) and seen[j] >= MEND_SEEN * need:
                after = lens[j] - need
                if after >= 0.6 * element_gap and fits(after) and (best is None or seen[j] > best[0]):
                    best = (seen[j], j)
        if best is not None:
            j = best[1]
            lens[j] -= need
            lens[i] = dash
            lead[j] = tail[j] = 0.0
    return lens, vals


def decode_runs(lens, vals, timing, lex=None, heard=frozenset(), with_times=False, faint=None, deep=None):
    """Text from alternating run lengths (seconds) given the measured timing.

    With a lexicon, doubtful elements are settled by what reads best. With
    `with_times`, returns (text, start time of every word).
    """
    if not isinstance(timing, Timing):                       # a plain dot length
        timing = Timing(lens[vals], lens[~vals]) if vals.sum() >= 3 else None
    spaces = lens[~vals]
    inner = spaces[spaces < timing.char_gap]
    element_gap = float(np.median(inner)) if len(inner) else timing.unit
    lens, vals = _mend(lens, vals, timing, element_gap, faint)
    cls = _classes(lens, vals, timing)
    if lex is not None:
        _soften(lens, vals, cls, timing, element_gap, lex, heard)
        if deep is not None:
            at = np.cumsum(lens) - 0.5 * lens                    # mending may have joined runs: the fading is given by time
            lens, vals, cls = _restore(lens, vals, cls, timing, element_gap, lex, heard, np.interp(at, *deep))
        _words(lens, vals, cls, timing, element_gap, lex, heard)
    text = _read(lens, vals, cls, element_gap)
    if not with_times:
        return text
    # a word starts at the first mark, and at the mark after every word space
    t = np.r_[0.0, np.cumsum(lens)]
    on = np.flatnonzero(vals)
    gaps = np.flatnonzero(~vals & (cls == 2))
    gaps = gaps[(gaps > on[0]) & (gaps < on[-1])] if len(on) else gaps[:0]
    times = [float(t[on[0]])] + [float(t[i + 1]) for i in gaps] if len(on) else []
    return text, times


def decode_track(y, fs_y, band_noise, lex=None, hint=None, elements=None):
    """Decode one baseband signal into a list of Transmission.

    band_noise is the noise power in the full baseband at every sample. The signal is cut
    into transmissions at silences, and each one is decoded on its own:
    stations sharing a frequency differ in speed as well as in strength.
    """
    dt = 1.0 / fs_y
    A, g = envelope(y, fs_y, 1.2 / 25)
    pad = int(0.5 * TX_GAP_S / dt)
    active = maximum_filter1d(A > BURST_LEVEL * np.sqrt(band_noise * g), 2 * pad + 1)
    starts, lens, vals = rle(active)
    pieces = []                              # [first sample, length, Transmission or None]
    for s, l, v in zip(starts, lens, vals):
        if v:
            tx = decode_transmission(y[s:s + l], fs_y, band_noise[s:s + l], lex, hint, elements) if l * dt >= 0.3 else None
            pieces.append([s, l, tx])
    out = []
    for s, l, tx in _join_slow(pieces, 2 * pad, dt, lambda s, l: decode_transmission(y[s:s + l], fs_y, band_noise[s:s + l], lex, hint, elements)):
        if tx:
            tx.start += s * dt
            tx.end += s * dt
            tx.word_starts = [t + s * dt for t in tx.word_starts]
            out.append(tx)
    return out


def _join_slow(pieces, widened, dt, decode_span):
    """Put back together slow code that the silences inside it cut apart.

    Code for learners is sent with its letters at a fair speed and long
    pauses between them. At ten words a minute the pause between words is
    over a second, so every word arrives as a transmission of its own, and
    the short ones (`I`, `A`, a lone figure) are too little to be accepted
    as a transmission at all; at five, the letters come one by one. A row
    of pieces that each have their letters far apart, or are too short to
    tell, close together, alike in speed and in strength, is one sender:
    it is decoded again as a whole, and the whole is kept if it reads at
    least as much as the pieces did.

    Two stations taking turns are not joined: their letters are spaced
    as usual, or they differ in speed or strength.
    """
    def known(tx):
        # A few elements are too little to measure a sender by: a fade that splits one dash
        # makes two letters of it, close together and at some other speed.
        return tx if tx is not None and tx.profile.marks >= SLOW_KNOWN else None

    def slow(tx):
        return tx is None or tx.profile.letter == 0 or tx.profile.letter >= SLOW_LETTER * tx.profile.unit

    def joined(group):
        if len(group) < SLOW_WORDS:
            return group
        read = [p[2] for p in group if p[2] is not None]
        s = group[0][0]
        whole = decode_span(s, group[-1][0] + group[-1][1] - s)
        if whole and len(whole.text.replace(" ", "")) >= sum(len(t.text.replace(" ", "")) for t in read):
            return [[s, 0, whole]]
        # A long row can fail as a whole for what is wrong with one part of it, interference
        # for instance. Its two halves, parted at the longest pause, are then tried on their own.
        if len(group) < 2 * SLOW_WORDS:
            return group
        gaps = [group[k][0] - group[k - 1][0] - group[k - 1][1] for k in range(SLOW_WORDS, len(group) - SLOW_WORDS + 1)]
        k = SLOW_WORDS + int(np.argmax(gaps))
        return joined(group[:k]) + joined(group[k:])

    out, i = [], 0
    while i < len(pieces):
        ref = known(pieces[i][2])
        j = i + 1
        if slow(ref):
            while j < len(pieces):
                s, l, tx = pieces[j]
                tx = known(tx)
                silence = (s - pieces[j - 1][0] - pieces[j - 1][1] + widened) * dt
                if silence > SLOW_GAP_S or not slow(tx):
                    break
                if tx is not None and ref is not None and (
                        abs(np.log(tx.profile.unit / ref.profile.unit)) > SLOW_UNIT
                        or abs(tx.snr_db - ref.snr_db) > SLOW_SNR_DB):
                    break
                ref = tx or ref              # compared with the piece before: a fading signal drifts
                j += 1
        out.extend(joined(pieces[i:j]))
        i = j
    return out


def is_junk(chars):
    """Isolated dots and dashes (noise, clicks, splatter, other modes) read as E and T,
    and long runs of short marks with no dash among them, which read as E, I, S, H and 5
    at 50 WPM. Plain text has such letters for a third of its characters, and in the
    bulletins no ten characters in a row have more than eight."""
    if sum(c in "ET" for c in chars) > JUNK_ET_FRACTION * len(chars):
        return True
    return len(chars) >= JUNK_DOTS[1] and sum(c in "EISH5" for c in chars) > JUNK_DOTS[0] * len(chars)


def is_readable(text, cost, snr_db, unknown=None, min_snr_db=MIN_SNR_DB):
    """False for a transmission that was probably not copied correctly.

    A fading or buried signal still produces dots and dashes, and they still
    spell letters; the result just is not what was sent. Its marks are a
    ragged fit to Morse timing, lost elements leave holes that break the text
    into one-letter words, and patterns that are not characters turn up.
    `unknown` is the number of those patterns before doubtful elements were
    settled, which would otherwise hide them.
    """
    chars = text.replace(" ", "")
    words = text.split()
    if len(chars) < 2 or is_junk(chars):
        return False
    if cost > MAX_FIT_COST or snr_db < min_snr_db:
        return False
    if snr_db < WEAK_SNR_DB and len(chars) < 6:
        return False
    if snr_db < 6.0 and len(chars) < 4:
        return False                       # a few stray elements, not a message
    if max(chars.count(UNKNOWN), unknown or 0) >= MAX_UNKNOWN_FRACTION * len(chars):
        return False
    if len(words) >= 4 and sum(len(w) == 1 for w in words) > 0.5 * len(words):
        return False
    return True


_GLUE_PREFIXES = ("CQ", "DE", "TU")
_GLUE_ENDS = ("TU", "BT", "BK", "ES", "73", "CQ")       # what often stands right before a callsign
_REPORTS = ("5NN", "599")
_GLUE_WORDS = {"CQ", "DE", "TEST", "SST", "SES", "DX", "POTA", "SOTA", "SKCC", "CWT", "FD", "RAC", "NA", "WW", "WPX",
               "SS", "QRP", "MST"}
_TWICE_RE = re.compile(r"(.{3,}?)\1(K?)")


def _twice(word):
    """The parts of a callsign sent twice as one word, with the K that may end it (K8YK8YK), or None."""
    m = _TWICE_RE.fullmatch(word)
    if m and CALL_RE.fullmatch(m[1]) and any(c.isalpha() for c in m[1]) and m[1][:3] not in _REPORTS:
        return [m[1], m[1]] + ([m[2]] if m[2] else [])
    return None


def _cq_run(rest, calls=()):
    """The parts of what follows a CQ sent as one word with it (RACKA8JBK of CQRACKA8JBK), or None.

    That is what the CQ is for (RAC, TEST), a DE or both, and then the
    callsign, once or twice. A word that is not known as such is taken for
    what the CQ is for only where the callsign is known or is there twice.
    """
    for n in sorted(range(0, 5), key=lambda n: (rest[:n] not in _GLUE_WORDS, -n)):
        name, tail = rest[:n], rest[n:]
        if n == 1 or not (name.isalpha() or not name):
            continue
        lead = [name] if name else []
        if tail[:2] == "DE" and len(tail) > 5:
            lead, tail = lead + ["DE"], tail[2:]
        if not lead:
            continue
        twice = _twice(tail)
        if twice:
            return lead + twice
        if CALL_RE.fullmatch(tail) and (name in _GLUE_WORDS or tail in calls or (not name and lead)):
            return lead + [tail]
    return None


def _sign_off(word, calls=()):
    """The parts of a word that ends in a sign-off sent as one (WB0GKHDEK4UX), or None.

    DE with a callsign after it to the end of the word is cut off, and so
    is a callsign in front of it. Several endings can be shaped like a
    callsign (B0GKH, WB0GKH): one that is in `calls` is taken, or else one
    that leaves a word such as TU or BT whole in front of it, or else the
    longest. A callsign from `calls` after DE may have more text behind it.
    """
    for i in range(len(word) - 5, 0, -1):
        if word[i:i + 2] != "DE":
            continue
        rest, tail = word[i + 2:], []
        if not CALL_RE.fullmatch(rest):
            known = [n for n in range(min(len(rest) - 1, 8), 3, -1) if rest[:n] in calls]
            if not known:
                continue
            rest, tail = rest[:known[0]], [rest[known[0]:]]
        before = word[:i]
        ends = [j for j in range(len(before) - 2) if CALL_RE.fullmatch(before[j:])]
        j = next((j for j in ends if before[j:] in calls),
                 next((j for j in ends if not j or before[max(0, j - 2):j] in _GLUE_ENDS), ends[0] if ends else len(before)))
        return [p for p in (before[:j], before[j:]) if p] + ["DE", rest] + tail
    return None


_CALL_AREA_RE = re.compile(r"(.+/\d)([A-Z]{2})")
_STATES = frozenset("""
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA
RI SC SD TN TX UT VT VA WA WV WI WY DC AB BC MB NB NL NS NT NU ON PE QC SK YT
""".split())


def split_glued(text, times=None, calls=()):
    """Separate procedural words that were sent without a word gap.

    Many operators run CQ, DE and the callsign together (CQCQ DEK2P). A
    leading CQ, DE or TU is split off when what follows is another such
    word or is shaped like a callsign, and so is a sign-off at the end of
    a word (see _sign_off; `calls` are the callsigns known). A CQ sent as
    one word with what it is for and the callsign is taken apart
    (CQRACKA8JBK is CQ RAC KA8JBK), and so is a callsign sent twice as
    one word (DEK8YK8YK is DE K8Y K8Y K). A state or
    province sent straight after a call area is split off too (W1AW/5LA
    is W1AW/5 in Louisiana), or straight after a report, with the TU in
    front of that (TU5NNON is TU 5NN ON). With `times`
    (one per word), returns (text, times) with the parts of a split word
    sharing its time.
    """
    out, when = [], []
    for n, word in enumerate(text.split(" ")):
        first = len(out)
        while len(word) > 2 and word[:2] in _GLUE_PREFIXES:
            rest = word[2:]
            run = _cq_run(rest, calls) if word[:2] == "CQ" else _twice(rest) if word[:2] == "DE" else None
            if run and not CALL_RE.fullmatch(rest):
                out += [word[:2]] + run[:-1]
                word = run[-1]
                break
            if not (rest in _GLUE_WORDS or CALL_RE.fullmatch(rest)
                    or (rest[:2] in _GLUE_PREFIXES and len(rest) > 2)
                    or (word[:2] == "TU" and rest[:3] in _REPORTS)):
                break
            out.append(word[:2])
            word = rest
        for part in _sign_off(word, calls) or [word]:
            m = _CALL_AREA_RE.fullmatch(part)
            if m and m[2] in _STATES and CALL_RE.fullmatch(m[1]):
                out += [m[1], m[2]]
            elif part[:3] in _REPORTS and part[3:] in _STATES:
                out += [part[:3], part[3:]]
            elif _twice(part):
                out += _twice(part)
            else:
                out.append(part)
        if times is not None:
            when += [times[n] if n < len(times) else 0.0] * (len(out) - first)
    return " ".join(out) if times is None else (" ".join(out), when)


def _sent(found, peak, noise):
    """Which of the network's marks were sent: a list of True and False.

    In a pause the network now and then takes a bump of the noise for a
    dot, and an E stands where nothing was sent: `= WEEKLY` comes out as
    `=E WEEKLY`. A dot that was sent is as strong as the marks around it,
    give or take the fading. One that stands alone, barely out of the
    noise and far below its neighbours, was not. `found` is the marks as
    `elements.marks` gives them, `peak` the most the signal reaches in
    each, and `noise` the RMS noise there.
    """
    out = []
    for k, (a, n, dash) in enumerate(found):
        lone = ((k == 0 or a - found[k - 1][0] - found[k - 1][1] >= NET_LONE)
                and (k + 1 == len(found) or found[k + 1][0] - a - n >= NET_LONE))
        around = peak[max(0, k - 6):k] + peak[k + 1:k + 7]
        out.append(not (not dash and lone and around and peak[k] < NET_STRAY[0] * noise[k]
                        and peak[k] < NET_STRAY[1] * float(np.median(around))))
    return out


def decode_transmission(y, fs_y, band_noise, lex=None, hint=None, elements=None):
    """Decode one transmission, or return None if it does not read as CW.

    `hint` carries what earlier passes learned about this frequency: speeds
    to try first, letter and word spacing for a transmission too short to
    show its own, and words already copied there. With `elements` (see
    elements.py), a trained network says where the key was down once the
    speed is known, in place of the thresholds, where what it finds is as
    regular as machine sending.
    """
    dt = 1.0 / fs_y

    def keyed(dot, strong_level=KEY_LEVEL):
        A, g = envelope(y, fs_y, dot)
        fine = None
        if strong_level < KEY_LEVEL and FINE_LEVEL < KEY_LEVEL:
            h, _ = _envelope_filter(fs_y, dot, FINE_DOTS)
            fine = (np.abs(np.convolve(y, h, mode="same")), np.sqrt(band_noise * float((h ** 2).sum())))
        key = despeckle(key_state(A, np.sqrt(band_noise * g), dt, dot, strong_level, fine), max(2, int(0.35 * dot / dt)))
        if fine is not None:
            # faint, not gone: well above the noise, and above the echo that trails a strong element
            span = 2 * int(FADE_DOTS * dot / dt) + 1
            echo = max(MEND_ECHO, GAP_MARGIN * gap_floor(fs_y, dot))     # or what the filter itself leaves in a gap
            keyed.faint = A > np.maximum(MEND_FAINT * np.sqrt(band_noise * g), echo * maximum_filter1d(A, span))
        return key, A, band_noise * g

    # The filter has to match the dot length, which is not known yet. Try a
    # ladder of speeds and keep the one whose timing fits best.
    best = None
    profiles = sorted(hint.profiles, key=lambda p: -p.marks) if hint else []
    for p in profiles[:2]:                     # a speed heard here before, if it still fits
        starts, lens, vals = rle(keyed(p.unit)[0])
        if vals.sum() < 3:
            continue
        tm = Timing(lens[vals] * dt, lens[~vals] * dt)
        if abs(np.log(tm.unit / p.unit)) < HINT_UNIT and tm.cost < HINT_COST:
            best = (tm.cost, tm.unit)
            break
    for wpm in SPEED_LADDER if best is None else ():
        cand = 1.2 / wpm
        key = keyed(cand)[0]
        starts, lens, vals = rle(key)
        if vals.sum() < 3:
            continue
        tm = Timing(lens[vals] * dt, lens[~vals] * dt)
        if cand / 1.5 < tm.unit < cand * 1.5 and (best is None or tm.cost < best[0]):
            best = (tm.cost, tm.unit)
    if best is None:
        return None
    # The speed is chosen with the threshold halfway up: a low one lets the
    # long filter of a slower speed close the gaps between elements, and the
    # result passes for clean code at that speed. Once the filter is right,
    # the low threshold is what holds fading elements together.
    keyed.faint = None
    key, A, n2 = keyed(best[1], KEY_LEVEL_STRONG)
    deep = fading(A, np.sqrt(n2), key, dt, best[1]) if lex is not None else None
    net = False
    if elements is not None:
        classic = key
        # The network needs the dot length to a few per cent. The ladder's is only the filter that
        # fitted best; the keying it found says more, and the network's own runs more still.
        unit = best[1]
        for attempt in range(3):
            l, v = rle(key)[1:]
            if v.sum() >= 3:
                seen = Timing(l[v] * dt, l[~v] * dt).unit
                if attempt and abs(np.log(seen / unit)) < NET_UNIT:
                    break
                unit = float(np.clip(seen, 1.2 / MAX_WPM, 1.2 / MIN_WPM))
            elif attempt:
                break
            prob, step = elements.read(y, fs_y, band_noise, unit)
            found = _elements.marks(prob)
            at = lambda i: int(round(i * step / dt))
            key = np.zeros(len(y), bool)
            for a, n, _ in found:
                key[at(a):at(a + n)] = True
        # A strong dash that sags by 10 dB half way and stays there it reads as two dots, taking the
        # step for a space; but in a real space there is next to nothing left of the signal.
        h, _ = _envelope_filter(fs_y, unit, FINE_DOTS)
        fine = np.abs(np.convolve(y, h, mode="same"))
        fine_noise = np.sqrt(band_noise * float((h ** 2).sum()))
        peak = [float(fine[at(a):max(at(a) + 1, at(a + n))].max()) for a, n, _ in found]
        sent = _sent(found, peak, [float(fine_noise[min(at(a), len(y) - 1)]) for a, _, _ in found])
        for (a, n, _), ok in zip(found, sent):
            if not ok:
                key[at(a):at(a + n)] = False
        found = [m for m, ok in zip(found, sent) if ok]
        joined = False
        for (a, n, dash), (b, m, dash2) in zip(found, found[1:]):
            if joined or dash or dash2 or not _elements.DASH_STEPS[0] <= b + m - a <= _elements.DASH_STEPS[1]:
                joined = False
                continue
            level = min(fine[at(a):at(a + n)].max(), fine[at(b):at(b + m)].max())
            joined = bool(fine[at(a + n):at(b)].min() >= NET_FILLED * level)
            if joined:
                key[at(a + n):at(b)] = True
        l, v = rle(key)[1:]
        net = v.sum() >= 3 and Timing(l[v] * dt, l[~v] * dt).cost <= NET_MACHINE_COST
        if not net:
            key = classic

    def read(key, faint_mask):
        """Text, word times and what else is reported, from where the key was down."""
        return _read_key(key, faint_mask, dt, profiles, lex, hint, A, n2, band_noise, fs_y, deep)

    got = read(key, None if net else keyed.faint)   # what the thresholds left faint says nothing about the network's runs
    if got is None:
        return None
    text, times, tm, unknown, snr, first, last = got
    second = None
    if net and lex is not None:
        # The network has learned exact machine timing. A paddle at speed is close enough to pass for
        # that and still off enough to cost it a dot here and there, where the thresholds read plain words.
        second = read(classic, keyed.faint)
        if second is not None:
            text, times = _best_of(text, times, second[0], second[1], lex, hint.words if hint else frozenset(), tm.unit)
    if not is_readable(text, tm.cost, snr, unknown, NET_MIN_SNR_DB if net and tm.cost <= NET_WEAK_COST else MIN_SNR_DB):
        if not (net and second is not None):
            return None
        # what the network made of it does not read; what the thresholds made of it may
        text, times, tm, unknown, snr, first, last = second
        if not is_readable(text, tm.cost, snr, unknown, MIN_SNR_DB):
            return None
    return Transmission(first, 1.2 / tm.unit, text, tm.cost, snr, last, times, tm.profile)


def _best_of(text, times, other, other_times, lex, heard, unit):
    """`text` with those stretches replaced from `other` that read clearly better there.

    The two are readings of the same transmission. Where a word begins at
    the same moment in both they are in step, and between two such moments
    each has its own words for the same piece of signal.
    """
    def worth(words):
        return sum(lex.worth(w, heard) for w in words)

    a, b = text.split(" "), other.split(" ")
    if len(a) != len(times) or len(b) != len(other_times):
        return text, times
    pairs, j = [], 0
    for i, t in enumerate(times):
        while j < len(b) and other_times[j] < t - unit:
            j += 1
        if j < len(b) and abs(other_times[j] - t) <= unit:
            pairs.append((i, j))
            j += 1
    words, when = [], []
    for (i, j), (i2, j2) in zip([(0, 0)] + pairs, pairs + [(len(a), len(b))]):
        mine, theirs = a[i:i2], b[j:j2]
        if theirs and theirs != mine and worth(theirs) >= worth(mine) + NET_CLASSIC_GAIN:
            words += theirs
            when += other_times[j:j2]
        else:
            words += mine
            when += times[i:i2]
    return " ".join(words), when


def _read_key(key, faint_mask, dt, profiles, lex, hint, A, n2, band_noise, fs_y, deep=None):
    """See `read` in decode_transmission. Returns None if there is too little, or no speed fits."""
    starts, lens, vals = rle(key)
    if vals.sum() < 3:
        return None
    faint = None
    if faint_mask is not None:
        # for how long, from either end of every space, the signal was faint and not gone
        lead, tail = np.zeros(len(lens)), np.zeros(len(lens))
        for i in np.flatnonzero(~vals):
            f = faint_mask[starts[i]:starts[i] + lens[i]]
            gone = np.flatnonzero(~f)
            lead[i], tail[i] = (gone[0], len(f) - 1 - gone[-1]) if len(gone) else (len(f), len(f))
        faint = (lead * dt, tail * dt)
    # The silence before the first element and after the last is as long as the piece was cut
    # wide, and says nothing about the sender: among the few pauses of a short piece it would
    # pass for a spacing of its own.
    on = np.flatnonzero(vals)
    inner = np.zeros(len(lens), bool)
    inner[on[0]:on[-1]] = ~vals[on[0]:on[-1]]
    tm = Timing(lens[vals] * dt, lens[inner] * dt)
    if not MIN_WPM <= 1.2 / tm.unit <= MAX_WPM:
        return None
    marks = int(vals.sum())
    between = lens[inner] * dt
    between = between[between >= tm.char_gap]
    tm.profile = Profile(tm.unit, tm.char_gap, tm.word_gap, marks, float(np.median(between)) if len(between) else 0.0)
    if marks < BORROW_BELOW:
        # too little to tell this operator's letter spaces from word spaces:
        # use what a longer transmission at the same speed showed
        for p in profiles:
            if p.marks >= BORROW_FROM and abs(np.log(tm.unit / p.unit)) < HINT_UNIT:
                tm.char_gap, tm.word_gap = p.char_gap * tm.unit / p.unit, p.word_gap * tm.unit / p.unit
                break
    if deep is not None:
        deep = ((starts + 0.5 * lens) * dt, deep[np.minimum(starts + lens // 2, len(deep) - 1)]) if deep.any() else None
    text, times = decode_runs(lens * dt, vals, tm, lex, hint.words if hint else frozenset(), with_times=True, faint=faint, deep=deep)
    text, times = split_glued(text, times, lex.calls if lex is not None else ())
    unknown = decode_runs(lens * dt, vals, tm, faint=faint).count(UNKNOWN) if lex is not None else None
    mark = float(np.median(A[key])) ** 2
    n2 = float(np.median(n2[key]))             # noise while the key is down
    snr = max(mark - n2, 1e-30) / (float(np.median(band_noise[key])) / fs_y * SNR_REF_BW)
    return (text, times, tm, unknown, 10 * np.log10(snr), float(starts[on[0]] * dt),
            float((starts[on[-1]] + lens[on[-1]]) * dt))


def fit_cost(marks, dot):
    d = np.log(marks) - np.log(dot)
    return float(np.minimum(np.abs(d), np.abs(d - np.log(3))).mean())


def decode(x, fs, lexicon=_lexicon.DEFAULT, hints=(), elements=None):
    """Decode every CW signal in `x` (real audio or complex I/Q).

    `lexicon` settles doubtful elements by what reads best (None turns that
    off). `hints` is a list of Hint: what a live decoder already knows about
    some of the frequencies from its earlier passes. `elements` is the
    optional network of elements.py, used in place of the keying thresholds.
    """
    x = np.asarray(x)
    P, freqs, dt, wss = stft_power(x, fs)
    gain, band = noise_gain(P)
    P /= gain[:, None]                   # steady noise floor, for detection
    N = noise_floor(P)
    bin_hz = freqs[1] - freqs[0]
    nfft = 1 << int(round(np.log2(fs / BIN_HZ)))
    frame_t = np.arange(len(gain)) * dt + 0.5 * nfft / fs
    signals = []
    for p in detect(P, N, freqs, dt, np.iscomplexobj(x), band):
        density = float(N[int(round(p))]) / (fs * wss)      # noise power per Hz
        y, fs_y, f0 = baseband(x, fs, float(freqs[0] + p * bin_hz))
        band_noise = density * fs_y * np.interp(np.arange(len(y)) / fs_y, frame_t, gain)
        # Without interference the two figures agree to a few decibels (a strong signal leaves
        # a little in its own gaps), and the filter bank's is the steadier one: the other is
        # used only where it is far higher.
        over = gap_noise(y, fs_y) / band_noise
        band_noise *= 1 + np.clip((over - GAP_NOISE_OVER[0]) / (GAP_NOISE_OVER[1] - GAP_NOISE_OVER[0]), 0, 1) * (over - 1)
        near = [h for h in hints if abs(h.freq - f0) < SAME_SIGNAL_HZ]
        hint = min(near, key=lambda h: abs(h.freq - f0)) if near else None
        txs = decode_track(y, fs_y, band_noise, lexicon, hint, elements)
        other = other_carrier(y, fs_y)
        if other is not None:                # the other side of the contact, a little off this frequency
            turned = y * np.exp(-2j * np.pi * other * np.arange(len(y)) / fs_y)
            txs = _one_at_a_time(txs + decode_track(turned, fs_y, band_noise, lexicon, hint, elements))
        chars = "".join(t.text for t in txs).replace(" ", "")
        if len(chars) < 3 or is_junk(chars):
            continue
        signals.append(Signal(f0, txs))
    # A signal lying between two filter-bank channels can be detected in both
    # and ends up at the same carrier twice; keep the fuller copy.
    signals.sort(key=lambda s: -len(s.text))
    kept = []
    for s in signals:
        if all(abs(s.freq - k.freq) >= SAME_SIGNAL_HZ for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.freq)
