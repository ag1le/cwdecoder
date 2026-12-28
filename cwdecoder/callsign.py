"""Callsign validation against Master.dta and the pattern lists.

Data files (all optional, read from one directory):

  MASTER.DTA    Super Check Partial database: a table of 4-byte offsets
                followed by zero-terminated callsigns.
  Patt3Ch.lst   One pattern per line, "<flag> <pattern>". In a pattern '@'
                is any letter and '#' any digit. Flag '+' marks a typical
                pattern, ' ' an unusual one, and 'x' a two-character prefix
                block that is not allocated by the ITU.
  PortPref.lst  Prefixes used as portable designators (KH6/W1AW), same
                flags, with [..] character classes.

Patt3Ch.lst is published by the Reverse Beacon Network, and its format is
described in "How Skimmer Server Decides What to Spot" (N4ZR, 2021) on
reversebeacon.blogspot.com. How the four validation levels map to
accept/reject decisions is this module's own rule (see LEVELS).
"""
import bisect
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum

from .morse import CODE


class Status(IntEnum):
    UNALLOCATED = 0   # prefix block not allocated by the ITU
    SUSPICIOUS = 1    # matches no listed pattern
    UNUSUAL = 2       # matches a pattern listed as unusual
    TYPICAL = 3       # matches a pattern listed as typical
    KNOWN = 4         # present in Master.dta or the watch list


# lowest status accepted at each validation level
LEVELS = {
    "minimal": Status.SUSPICIOUS,
    "normal": Status.UNUSUAL,
    "aggressive": Status.TYPICAL,
    "paranoid": Status.KNOWN,
}

# designators that say nothing about the callsign itself
NEUTRAL_SUFFIXES = {"P", "M", "MM", "AM", "QRP", "A", "B"}

_FLAGS = {"+": Status.TYPICAL, " ": Status.UNUSUAL}

# What operators run together in passing: ES 73 DE, UR 5NN, TU 73. Such a run has the
# shape of a callsign (letters, figures, letters) without being one.
_RUN_WORDS = frozenset("""CQ DE TU ES UR R K BK KN SK GM GA GE GN GL GB FB OM HR HW VY DR NR TNX TKS PSE AGN
                          RST HI CU CUL QSL QRZ TEST SRI MNI DX OP NAME""".split())
_RUN_FIGURES = frozenset("73 88 5NN 599 589 579 569 559 449 55N 57N 59N".split())


_REPORTS = frozenset(f for f in _RUN_FIGURES if len(f) == 3)
_RUN_TAIL = 3           # longest exchange taken after a report: a province, a zone, a serial number


def run_together(word):
    """True if `word` is traffic words sent without a gap, a greeting or a report among them.

    Either all of it is such words (ES73DE, UR5NN, TU73), or it is a report
    with the exchange run on behind it, which can be anything: at the
    start of the word (5NN4B), or after a word of two letters or more
    and then short (TU5NNON). A single letter in front is not enough, since K5NNA is the
    shape of a callsign.
    """
    def rest(i, figures, end):
        if i == end:
            return figures
        return any(word[i:j] in _RUN_FIGURES and rest(j, True, end) or word[i:j] in _RUN_WORDS and rest(j, figures, end)
                   for j in range(i + 1, min(i + 4, end) + 1))
    if "/" in word:
        return False
    if rest(0, False, len(word)):
        return True
    return word[:3] in _REPORTS or any(word[i:i + 3] in _REPORTS and rest(0, True, i)
                                       for i in range(max(2, len(word) - 3 - _RUN_TAIL), len(word) - 2))


def read_master(path):
    """Set of callsigns in a Master.dta (SCP) file."""
    with open(path, "rb") as f:
        data = f.read()
    start, = struct.unpack_from("<I", data, 0)
    return {s.decode("latin-1") for s in data[start:].split(b"\0") if s}


def _lines(path):
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if len(line) >= 3 and line[1] == " ":
                yield line[0], line[2:].strip()


def _pattern_regex(pattern):
    out = []
    for ch in pattern:
        out.append("[A-Z]" if ch == "@" else "[0-9]" if ch == "#" else re.escape(ch))
    return re.compile("".join(out))


class Validator:
    def __init__(self, data_dir=None, master=None, watch=(), level="normal"):
        self.level = level
        self.known = {c.upper() for c in watch}
        self.patterns = {}       # first two characters -> [(regex, Status)]
        self.unallocated = set()  # two-character prefixes
        self.portable = []       # [(regex, Status)]
        self.has_patterns = False
        self._by_morse = self._sorted = None   # indexes for suggest(), built on first use

        def find(name):
            if not data_dir:
                return None
            for n in os.listdir(data_dir):
                if n.lower() == name.lower():
                    return os.path.join(data_dir, n)
            return None

        master = master or find("MASTER.DTA")
        if master:
            self.known |= read_master(master)
        path = find("Patt3Ch.lst")
        if path:
            self.has_patterns = True
            for flag, pat in _lines(path):
                if flag == "x":
                    self.unallocated.add(pat)
                elif flag in _FLAGS:
                    self.patterns.setdefault(pat[:2], []).append((_pattern_regex(pat), _FLAGS[flag]))
        path = find("PortPref.lst")
        if path:
            for flag, pat in _lines(path):
                if flag in _FLAGS:
                    self.portable.append((re.compile(pat.replace(" ", "")), _FLAGS[flag]))

    # ----- classification -----

    def _base_status(self, call):
        if call in self.known:
            return Status.KNOWN
        if call[:2] in self.unallocated:
            return Status.UNALLOCATED
        if not self.has_patterns:
            return Status.SUSPICIOUS
        best = Status.SUSPICIOUS
        for rx, status in self.patterns.get(call[:2], ()):
            if status > best and rx.fullmatch(call):
                best = status
        return best

    def _designator_status(self, part):
        if part in NEUTRAL_SUFFIXES or (len(part) == 1 and part.isdigit()):
            return Status.KNOWN
        best = Status.SUSPICIOUS
        for rx, status in self.portable:
            if status > best and rx.fullmatch(part):
                best = status
        return best

    def classify(self, call):
        """Status of a callsign, which may carry portable designators."""
        call = call.upper()
        if call in self.known:
            return Status.KNOWN
        parts = call.split("/")
        if not all(parts):
            return Status.SUSPICIOUS
        # the home callsign is the longest part; on a tie, the last one
        base = max(reversed(parts), key=len)
        status = self._base_status(base)
        for part in parts:
            if part is not base:
                status = min(status, self._designator_status(part))
        return status

    # ----- near misses -----

    def suggest(self, call):
        """The known callsign that `call` is probably a miscopy of, or None.

        A copying error is usually one element: a dot taken for a dash, an
        element lost or added, or a letter space missed or imagined. If
        exactly one known callsign is one such step away, that is the
        suggestion. Failing that, a call that is the beginning of exactly
        one known callsign (N7U for N7US) suggests that one. With several
        candidates there is nothing to choose between them, and with a call
        that is known already there is nothing to suggest.
        """
        call = call.upper()
        if "/" in call or len(call) < 3 or call in self.known or not self.known:
            return None
        if self._by_morse is None:
            self._by_morse = {_morse(c): c for c in self.known}
            self._sorted = sorted(self.known)
        m = _morse(call)
        found = set()
        for i in range(len(m) + 1):
            for ch in ".- ":
                found.add(self._by_morse.get(m[:i] + ch + m[i:]))            # element or space added
                if i < len(m) and ch != m[i]:
                    found.add(self._by_morse.get(m[:i] + ch + m[i + 1:]))    # dot for dash, or the reverse
            if i < len(m):
                found.add(self._by_morse.get(m[:i] + m[i + 1:]))             # element or space lost
        found -= {None, call}
        if len(found) == 1:
            return found.pop()
        if found:
            return None
        i = bisect.bisect_left(self._sorted, call)
        longer = []
        while i < len(self._sorted) and self._sorted[i].startswith(call):
            if len(self._sorted[i]) <= len(call) + 2 and "/" not in self._sorted[i]:
                longer.append(self._sorted[i])
            i += 1
        return longer[0] if len(longer) == 1 else None

    def accept(self, call, level=None):
        return self.classify(call) >= LEVELS[level or self.level]

    def filter(self, calls, level=None):
        """[(call, Status)] for the calls that pass the validation level."""
        out = []
        for c in calls:
            s = self.classify(c)
            if s >= LEVELS[level or self.level]:
                out.append((c, s))
        return out


# ---------- voting across repeats ----------

# how much a validation result is worth, in votes
_STATUS_VOTES = {Status.KNOWN: 1.5, Status.TYPICAL: 0.5, Status.UNUSUAL: 0.0,
                 Status.SUSPICIOUS: -0.5, Status.UNALLOCATED: -2.0}
SAME_CALL_RATIO = 0.2    # Morse edit distance, as a fraction of the shorter call


@dataclass
class Elected:
    call: str
    status: object               # Status, or None without a validator
    count: int                   # times this call or a variant of it was copied
    variants: dict = field(default_factory=dict)   # other readings -> times seen
    suggest: object = None       # a known callsign one copying error away, if there is exactly one


def _morse(call):
    return " ".join(CODE.get(c, "") for c in call)


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def same_station(a, b):
    """True if two copied callsigns are plausibly one callsign read twice.

    Decoding errors happen to dots, dashes and gaps, not to letters: S and V
    are one element apart although they look unrelated. So the comparison is
    made on the Morse, and a call cut short by the end of a transmission
    counts as its longer form.
    """
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if long_.startswith(short) and len(long_) - len(short) <= 2:
        return True
    ma, mb = _morse(a), _morse(b)
    return _edit_distance(ma, mb) <= SAME_CALL_RATIO * min(len(ma), len(mb))


AKIN_RATIO = 0.3         # Morse edit distance of a loose misreading, as a fraction of the shorter call:
                         # one pair in 25 of unrelated callsigns is this close, and one in four at 0.45
AKIN_SHARED = 2          # characters that a piece of a callsign has in common with it, at either end


def akin(reading, call):
    """True if `reading` may be a poor copy of `call`: too far for same_station, and not by chance.

    Either it is a piece of it, shorter and beginning or ending as it does
    (W9E or 9RNY of W9RNY), or the two are loosely alike in Morse (VE3FZ and
    VE3MM). Some callsigns are akin to each other by chance, so this says something
    only where there is another reason to expect `call`: on the frequency
    where that station has been calling over and over.
    """
    if same_station(reading, call):
        return True
    if len(reading) < len(call) and (reading[:AKIN_SHARED] == call[:AKIN_SHARED] or reading[-AKIN_SHARED:] == call[-AKIN_SHARED:]):
        return True
    ma, mb = _morse(reading), _morse(call)
    return _edit_distance(ma, mb) <= AKIN_RATIO * min(len(ma), len(mb))


def elect(calls, validator=None, level=None, min_count=1):
    """Merge different readings of the same callsign and pick the best one.

    `calls` lists every callsign copied on one frequency, repeats included,
    each optionally paired with the strength of the transmission it came from.
    Readings that are close in Morse are pooled; the winner of each pool is
    the reading with the most votes, where being a known or typical callsign
    counts as extra votes. Two different known callsigns are never merged.
    A reading that is traffic words run together (ES73DE, see run_together)
    is not counted at all, unless it is a known callsign.
    With a validator, winners below the validation level are dropped, and a
    winner that is not a known callsign carries the known callsign it may
    be a miscopy of (see Validator.suggest), unless it was copied that way
    more than once; the suggestion is offered, not substituted.
    Returns [Elected], most-copied first.
    """
    # each copy is a callsign, or (callsign, signal strength in dB)
    copies = [(c, 0.0) if isinstance(c, str) else c for c in calls]
    copies = [(c, q) for c, q in copies
              if not run_together(c) or (validator and validator.classify(c) is Status.KNOWN)]
    calls = [c for c, _ in copies]
    counts = Counter(calls)
    first = {c: i for i, c in reversed(list(enumerate(calls)))}
    best = {}
    for c, q in copies:
        best[c] = max(q, best.get(c, q))
    status = {c: validator.classify(c) for c in counts} if validator else {}
    votes = {c: n + _STATUS_VOTES[status[c]] if validator else n for c, n in counts.items()}
    pools = []
    # on equal votes the stronger copy wins, then the earlier one
    for c in sorted(counts, key=lambda c: (-votes[c], -best[c], first[c])):
        for pool in pools:
            both_known = validator and status[c] is Status.KNOWN and status[pool.call] is Status.KNOWN
            if not both_known and same_station(c, pool.call):
                pool.count += counts[c]
                pool.variants[c] = counts[c]
                break
        else:
            pools.append(Elected(c, status.get(c), counts[c]))
    if validator:
        floor = LEVELS[level or validator.level]
        pools = [p for p in pools if p.status >= floor]
        for p in pools:
            # A call copied the same way twice is most likely right as it is: about one
            # unlisted callsign in five has a single listed neighbour by chance.
            if p.status is not Status.KNOWN and counts[p.call] < 2:
                p.suggest = validator.suggest(p.call)
    pools = [p for p in pools if p.count >= min_count]
    return sorted(pools, key=lambda p: -p.count)
