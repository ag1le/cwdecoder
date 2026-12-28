"""What was copied, kept in an SQLite database.

  python -m cwdecoder recording.wav --db log.sqlite
  python -m cwdecoder.live --host kiwisdr.local --freq 7033.82 --db log.sqlite

Six tables. Three say where the copy came from and what it was:

  receiver       a KiwiSDR, or whatever else the samples came from
  session        one stretch of listening on one dial frequency: a recording,
                 or a live run until the dial or the receiver changes
  transmission   one key-down stretch of one station: frequency, start and
                 end, speed, strength and text

and three are read out of the text, and can be thrown away and made again
when the rules for reading it change (`Database.reread`):

  token          each word of a transmission, and what kind of word it is
  callsign       each callsign ever copied, with its validation result
  sighting       a callsign in a transmission: who, and in what role

Times in `transmission` and `token` are seconds from the start of their
session, which is also the place in the recording. `session.started` is the
time of that start (seconds since 1970, UTC) where it is known. The view
`heard` puts the two together: one line for each sighting, with its time,
frequency, callsign and the text around it.

A live decoder reads its latest transmissions again on every pass. Those are
written with `final` = 0 and replaced by the next pass; a transmission is
final once it has left the stretch that is still being read.
"""
import os
import re
import sqlite3
import threading
from collections import Counter

from . import english
from .callsign import Status, akin, elect, run_together, same_station
from .lexicon import CALL_RE, DEFAULT

VERSION = 1

SCHEMA = """
CREATE TABLE receiver (
    id        INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,      -- as the program describes it
    host      TEXT,               -- of a receiver on the network
    port      INTEGER,
    location  TEXT,
    antenna   TEXT,
    latitude  REAL,
    longitude REAL
);

CREATE TABLE session (
    id          INTEGER PRIMARY KEY,
    receiver_id INTEGER REFERENCES receiver(id),
    source      TEXT,             -- the recording that was decoded, if it was one
    dial_hz     REAL NOT NULL,    -- 0 for audio whose dial frequency is not known
    sample_rate REAL NOT NULL,
    started     REAL,             -- seconds since 1970 (UTC) of the first sample, where known
    ended       REAL,             -- seconds since 1970 (UTC), once the session is over
    network     INTEGER NOT NULL DEFAULT 0,   -- 1 if the keying was read with the trained network
    level       TEXT              -- callsign validation level, if callsigns were validated
);

CREATE TABLE transmission (
    id         INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    freq_hz    REAL NOT NULL,     -- of the carrier: dial frequency plus offset
    start_s    REAL NOT NULL,     -- seconds from the start of the session
    end_s      REAL NOT NULL,
    wpm        REAL,
    snr_db     REAL,              -- key down, in 2500 Hz
    cost       REAL,              -- how far the keying is from exact machine timing, 0 = exact
    text       TEXT NOT NULL,
    final      INTEGER NOT NULL DEFAULT 1   -- 0 while a live decoder may still change it
);
CREATE INDEX transmission_time ON transmission(session_id, start_s);
CREATE INDEX transmission_freq ON transmission(freq_hz, start_s);
CREATE INDEX transmission_open ON transmission(session_id) WHERE final = 0;

CREATE TABLE token (
    transmission_id INTEGER NOT NULL REFERENCES transmission(id) ON DELETE CASCADE,
    position        INTEGER NOT NULL,   -- 0 for the first word
    text            TEXT NOT NULL,
    kind            TEXT NOT NULL,      -- call, cq, report, prosign, word, number or other
    start_s         REAL,               -- seconds from the start of the session
    PRIMARY KEY (transmission_id, position)
) WITHOUT ROWID;

CREATE TABLE callsign (
    id     INTEGER PRIMARY KEY,
    call   TEXT NOT NULL UNIQUE,
    status TEXT                   -- known, typical, unusual, suspicious or unallocated
);

CREATE TABLE sighting (
    id              INTEGER PRIMARY KEY,
    transmission_id INTEGER NOT NULL REFERENCES transmission(id) ON DELETE CASCADE,
    position        INTEGER NOT NULL,   -- of the word in the transmission
    callsign_id     INTEGER NOT NULL REFERENCES callsign(id),   -- as it was copied
    taken_as        INTEGER REFERENCES callsign(id),   -- what it counts as on its frequency, if not itself
    role            TEXT NOT NULL       -- cq: in a general call; de: after DE; other
);
CREATE INDEX sighting_call ON sighting(callsign_id);
CREATE INDEX sighting_taken ON sighting(taken_as) WHERE taken_as IS NOT NULL;
CREATE INDEX sighting_transmission ON sighting(transmission_id);

CREATE VIEW heard AS
SELECT datetime(s.started + coalesce(k.start_s, t.start_s), 'unixepoch') AS utc,
       round(t.freq_hz / 1000, 2) AS khz,
       coalesce(a.call, c.call) AS call,
       c.call AS copied,
       coalesce(a.status, c.status) AS status,
       g.role AS role,
       CAST(round(t.wpm) AS INTEGER) AS wpm,
       round(t.snr_db, 1) AS snr_db,
       t.text AS text,
       t.final AS final,
       r.name AS receiver,
       t.session_id AS session_id,
       t.id AS transmission_id
FROM sighting g
JOIN transmission t ON t.id = g.transmission_id
JOIN session s ON s.id = t.session_id
JOIN callsign c ON c.id = g.callsign_id
LEFT JOIN callsign a ON a.id = g.taken_as
LEFT JOIN token k ON k.transmission_id = g.transmission_id AND k.position = g.position
LEFT JOIN receiver r ON r.id = s.receiver_id;
"""

# Words that make a transmission a general call: what the Reverse Beacon Network takes for one.
CQ_WORDS = frozenset("CQ TEST QRZ CWT SST".split())
AFTER = frozenset("TEST CWT SST".split())      # the ones that are also sent after the callsign
PROSIGNS = frozenset("DE K KN BK SK AR BT AS CL R".split())
REACH = 3               # words between a CQ and the callsign it is for: CQ RAC DE W8MET
REPORT_RE = re.compile(r"[1-5][1-9N][9N]")
SAME_FREQ_HZ = 45.0      # callsigns are counted together on frequencies closer than this ...
VOTE_S = 900.0           # ... and no further apart in time than this
OWNER_MIN = 5            # CQs of one station in that time make the frequency its own ...
OWNER_SHARE = 0.8        # ... if they are this part of the CQs of all that call there more than a few times
OWNER_FEW = 2            # a callsign with no more CQs than this there may be a misreading of the owner's


def kind(word, validator=None):
    """What kind of word `word` is: call, cq, report, prosign, word, number or other."""
    if is_cq(word):
        return "cq"
    if word in PROSIGNS or (word.startswith("<") and word.endswith(">")):
        return "prosign"
    if REPORT_RE.fullmatch(word):
        return "report"
    if is_call(word, validator):
        return "call"
    bare = word.rstrip(",.?") or word
    if DEFAULT.is_word(bare) or bare in english.SHORT or (len(bare) >= 3 and DEFAULT.is_word(bare, english.WORDS)):
        return "word"
    if bare.isdigit():
        return "number"
    return "other"


def is_call(word, validator=None):
    """True for a word with the shape of a callsign that is not traffic words run together (ES73DE)."""
    if not CALL_RE.fullmatch(word):
        return False
    return not run_together(word) or bool(validator and validator.classify(word) is Status.KNOWN)


def is_cq(word):
    """True for a word that calls for answers, also with what follows it run on: CQRAC, CQTEST."""
    return word in CQ_WORDS or (word.startswith("CQ") and len(word) <= 8 and word[2:].isalpha())


def roles(words, validator=None):
    """{position: role} for the callsigns among the words of one transmission.

    A station that runs and the ones that answer it are often copied as one
    transmission, so a CQ somewhere in it says nothing: the role goes by the
    words around each callsign.
    """
    calls = [i for i, w in enumerate(words) if is_call(w, validator)]
    return {i: "cq" if _calls_cq(words, i, calls) else "de" if i and words[i - 1] == "DE" else "other" for i in calls}


def _calls_cq(words, i, calls):
    """True if the callsign at `i` is the one a CQ beside it is for.

    The CQ is up to REACH words before it (CQ RAC DE W8MET, QRZ W8MET), with
    no report or other callsign between, or TEST straight after it (W8MET
    TEST). The callsign said again does not count as a word between. A TEST
    that closes the CQ of another station is not for the callsign that comes
    next: in W8MET TEST VE3MM the second one answers.
    """
    call, between = words[i], 0
    for j in range(i - 1, -1, -1):
        w = words[j]
        if j in calls:
            if not same_station(w, call):
                break
            continue
        if is_cq(w):
            if not (w in AFTER and j - 1 in calls and not same_station(words[j - 1], call)):
                return True
            break
        between += 1
        if between > REACH - 1 or REPORT_RE.fullmatch(w):
            break
    j = i + 1
    while j in calls and same_station(words[j], call):
        j += 1
    return j < len(words) and words[j] in AFTER


class Database:
    """The database in the file `path`, made if it is not there.

    `validator` is the callsign validator of callsign.py, if there is one:
    it gives each callsign its status, and settles which of several readings
    of a callsign on one frequency is the one they all count as.
    """

    def __init__(self, path, validator=None):
        self.path, self.validator = path, validator
        self.lock = threading.RLock()          # a live decoder writes from its own thread
        new = path == ":memory:" or not os.path.exists(path) or os.path.getsize(path) == 0
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("PRAGMA foreign_keys = ON")
        if new:
            self.con.executescript(SCHEMA)
            self.con.execute("PRAGMA user_version = %d" % VERSION)
            self.con.commit()
        else:
            found, = self.con.execute("PRAGMA user_version").fetchone()
            if found != VERSION:
                self.con.close()
                raise ValueError("%s is not a database of this program (version %d, not %d)" % (path, found, VERSION))
        if path != ":memory:":
            self.con.execute("PRAGMA journal_mode = WAL")      # others can read while this writes
            self.con.execute("PRAGMA synchronous = NORMAL")
        self._calls = {}                       # callsign -> (id, status), as far as looked up

    def close(self):
        with self.lock:
            self.con.commit()
            self.con.close()

    # ----- where the copy comes from -----

    def receiver(self, name, host=None, port=None, location=None, antenna=None, position=None):
        """Id of a receiver, which is added if it is new. What is given of its particulars is kept."""
        with self.lock, self.con:
            if host is not None:
                row = self.con.execute("SELECT id FROM receiver WHERE host = ? AND port IS ?", (host, port)).fetchone()
            else:
                row = self.con.execute("SELECT id FROM receiver WHERE name = ? AND host IS NULL", (name,)).fetchone()
            rid = row[0] if row else self.con.execute("INSERT INTO receiver (name, host, port) VALUES (?, ?, ?)",
                                                      (name, host, port)).lastrowid
            lat, lon = position if position else (None, None)
            self.con.execute("UPDATE receiver SET name = ?, location = coalesce(?, location), antenna = coalesce(?, antenna), "
                             "latitude = coalesce(?, latitude), longitude = coalesce(?, longitude) WHERE id = ?",
                             (name, location, antenna, lat, lon, rid))
            return rid

    def session(self, dial_hz, sample_rate, receiver=None, source=None, started=None, network=False):
        """Id of a new session."""
        with self.lock, self.con:
            return self.con.execute(
                "INSERT INTO session (receiver_id, source, dial_hz, sample_rate, started, network, level) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (receiver, source, dial_hz, sample_rate, started, int(bool(network)),
                 self.validator.level if self.validator else None)).lastrowid

    def end(self, session, ended=None):
        """The session is over: what it still held open is final."""
        with self.lock, self.con:
            self.con.execute("UPDATE transmission SET final = 1 WHERE session_id = ? AND final = 0", (session,))
            self.con.execute("UPDATE session SET ended = ? WHERE id = ?", (ended, session))

    # ----- the copy -----

    def write(self, session, tracks, final=True):
        """Add transmissions to a session.

        `tracks` is a list of (carrier frequency in Hz, transmissions) with
        each transmission a dict of start, end, wpm, snr, text and optionally
        cost and times (the start of each word), times in seconds from the
        start of the session. Transmissions written with `final` false stand
        for everything of the session that is not final: those written so
        before are taken out first.
        """
        with self.lock, self.con:
            if not final:
                self.con.execute("DELETE FROM transmission WHERE session_id = ? AND final = 0", (session,))
            for freq, txs in tracks:
                taken = self._taken(session, freq, txs)
                for t in txs:
                    tid = self.con.execute(
                        "INSERT INTO transmission (session_id, freq_hz, start_s, end_s, wpm, snr_db, cost, text, final) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (session, freq, t["start"], t["end"], t.get("wpm"), t.get("snr"), t.get("cost"), t["text"], int(final))).lastrowid
                    self._read(tid, t["text"], t.get("times"), taken)

    def _taken(self, session, freq, txs, settled=True):
        """What the callsigns in `txs`, transmissions on one frequency, count as: ({reading: callsign}, {reading: callsign}).

        Readings of a callsign differ: N7US is copied as N7UEE once in a
        while. Every reading in `txs`, and those of the session's earlier
        transmissions on the frequency, go to the vote of callsign.py, and a
        reading that lost counts as the one that won: that is the first of
        the two. `settled` leaves out earlier transmissions that are not
        final: when a live decoder writes, those are older readings of the
        very transmissions in `txs`.

        The second is for a callsign where it is copied calling CQ. A
        station that has the frequency calls CQ there over and over, and a
        callsign copied calling CQ there once or twice among those is a poor
        copy of its callsign far more often than another station: it counts
        as the owner's if it may be one (see callsign.akin), which is looser
        than the vote and holds between two known callsigns too. A station
        that answers is not touched: it has every right to be there.

        Earlier sightings on the frequency are set right by what is known
        now: a reading that has lost since, or a callsign that has turned out
        to be the owner's.
        """
        copies = []
        for t in txs:
            words = t["text"].split(" ") if t["text"] else []
            copies += [(words[i], t.get("snr") or 0.0, role) for i, role in roles(words, self.validator).items()]
        if not copies:
            return {}, {}
        window = (session, freq - SAME_FREQ_HZ, freq + SAME_FREQ_HZ, min(t["start"] for t in txs) - VOTE_S, int(settled))
        inside = "SELECT id FROM transmission WHERE session_id = ? AND freq_hz BETWEEN ? AND ? AND start_s > ? AND final >= ?"
        copies += self.con.execute(
            "SELECT c.call, coalesce(t.snr_db, 0), g.role FROM sighting g JOIN transmission t ON t.id = g.transmission_id "
            "JOIN callsign c ON c.id = g.callsign_id WHERE t.session_id = ? AND t.freq_hz BETWEEN ? AND ? "
            "AND t.start_s > ? AND t.final >= ?", window).fetchall()
        elected = elect([(c, q) for c, q, _ in copies], self.validator, level="minimal")
        taken = {reading: e.call for e in elected for reading in e.variants}
        cqs = Counter(taken.get(c, c) for c, _, role in copies if role == "cq")
        owned = {}
        if cqs:
            owner, n = cqs.most_common(1)[0]
            # callsigns with a few CQs are the ones in question: they do not make the owner less of one
            if n >= OWNER_MIN and n >= OWNER_SHARE * sum(m for m in cqs.values() if m > OWNER_FEW):
                poor = {c for c, m in cqs.items() if c != owner and m <= OWNER_FEW and akin(c, owner)}
                owned = {c: owner for c, _, role in copies if role == "cq" and taken.get(c, c) in poor}
        # a callsign that has no row yet has no earlier sightings either
        for e in elected:
            if e.call in self._calls:
                self.con.execute("UPDATE sighting SET taken_as = NULL WHERE callsign_id = ? AND taken_as IS NOT NULL "
                                 "AND transmission_id IN (%s)" % inside, (self._calls[e.call],) + window)
        for role, counts in (("", taken), ("AND role = 'cq' ", owned)):
            for reading, call in counts.items():
                if reading in self._calls:
                    self.con.execute("UPDATE sighting SET taken_as = ? WHERE callsign_id = ? %sAND taken_as IS NOT ? "
                                     "AND transmission_id IN (%s)" % (role, inside),
                                     (self._call(call), self._calls[reading], self._call(call)) + window)
        return taken, owned

    def _read(self, tid, text, times, taken):
        """Fill in the words and the callsigns of the transmission `tid`; `taken` is what _taken gave."""
        taken, owned = taken
        words = text.split(" ") if text else []
        if not times or len(times) != len(words):
            times = [None] * len(words)
        self.con.executemany("INSERT INTO token (transmission_id, position, text, kind, start_s) VALUES (?, ?, ?, ?, ?)",
                             [(tid, i, w, kind(w, self.validator), s) for i, (w, s) in enumerate(zip(words, times))])
        rows = []
        for i, role in roles(words, self.validator).items():
            call = owned[words[i]] if role == "cq" and words[i] in owned else taken.get(words[i])
            rows.append((tid, i, self._call(words[i]), self._call(call) if call and call != words[i] else None, role))
        self.con.executemany(
            "INSERT INTO sighting (transmission_id, position, callsign_id, taken_as, role) VALUES (?, ?, ?, ?, ?)", rows)

    def _call(self, call):
        """Id of a callsign, which is added if it is new."""
        if call not in self._calls:
            status = self.validator.classify(call).name.lower() if self.validator else None
            self.con.execute("INSERT INTO callsign (call, status) VALUES (?, ?) ON CONFLICT(call) DO UPDATE SET "
                             "status = coalesce(excluded.status, status)", (call, status))
            self._calls[call] = self.con.execute("SELECT id FROM callsign WHERE call = ?", (call,)).fetchone()[0]
        return self._calls[call]

    def reread(self):
        """Make the words, callsigns and sightings again from the text of every transmission.

        For after a change to the rules that read them, or to the callsign
        data. Of the transmissions themselves only the division into words
        can change, where words that were sent as one are now taken apart
        (see decoder.split_glued). Returns how many there are. The vote on a callsign is then among the readings up
        to each transmission, not the later ones that were written with it.
        The callsigns keep their rows, so that a live decoder that is writing
        to the same file can go on using the ids it knows.
        """
        from .decoder import split_glued
        with self.lock, self.con:
            times = {}
            for tid, s in self.con.execute("SELECT transmission_id, start_s FROM token ORDER BY transmission_id, position"):
                times.setdefault(tid, []).append(s)
            self.con.execute("DELETE FROM sighting")
            self.con.execute("DELETE FROM token")
            self._calls = {}
            rows = self.con.execute("SELECT id, session_id, freq_hz, start_s, snr_db, text FROM transmission "
                                    "ORDER BY session_id, start_s").fetchall()
            for tid, session, freq, start, snr, text in rows:
                n = len(text.split(" "))
                when = times.get(tid) or []
                apart, when = split_glued(text, when if len(when) == n else [None] * n)
                if apart != text:
                    text = apart
                    self.con.execute("UPDATE transmission SET text = ? WHERE id = ?", (text, tid))
                t = {"start": start, "snr": snr, "text": text}
                self._read(tid, text, when, self._taken(session, freq, [t], settled=False))
        return len(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="cwdecoder.db", description="Say what a database of copy holds.")
    ap.add_argument("db")
    ap.add_argument("--reread", action="store_true", help="make the words, callsigns and sightings again from the text, "
                    "after a change to the rules or to the callsign data")
    ap.add_argument("--data-dir", default="data" if os.path.isdir("data") else None,
                    help="directory with the callsign data files, for --reread (default: %(default)s)")
    ap.add_argument("--level", default="normal", help="callsign validation level, for --reread")
    args = ap.parse_args()
    if not os.path.exists(args.db):
        ap.error("no such file: " + args.db)
    validator = None
    if args.reread and args.data_dir:
        from .callsign import Validator
        validator = Validator(args.data_dir, level=args.level)
    db = Database(args.db, validator)
    if args.reread:
        print("read %d transmissions again" % db.reread())
    for table in ("receiver", "session", "transmission", "token", "callsign", "sighting"):
        print("%-13s %7d" % (table, db.con.execute("SELECT count(*) FROM " + table).fetchone()[0]))
    query = ("SELECT s.id, coalesce(datetime(s.started, 'unixepoch'), '-'), s.dial_hz / 1000, coalesce(s.source, r.name, '-'), "
             "count(t.id), coalesce(max(t.end_s), 0) FROM session s LEFT JOIN receiver r ON r.id = s.receiver_id "
             "LEFT JOIN transmission t ON t.session_id = s.id GROUP BY s.id ORDER BY s.id")
    for sid, started, khz, where, n, last in db.con.execute(query):
        print("session %-4d %-19s %9.2f kHz  %5d transmissions in %5.0f s  %s" % (sid, started, khz, n, last, where))
    db.close()


if __name__ == "__main__":
    main()
