"""Check a database of copy against the spots of the Reverse Beacon Network.

  tools/rbn.py log.sqlite 20261227.zip [20261228.zip ...]

The network's skimmers report every station they hear calling CQ, and the
spots of each day can be had as one file from reversebeacon.net (raw data).
A spot is a callsign, a frequency, a time and a speed, from a receiver
somewhere else: enough to say two things about a database written with --db.

  Are the callsigns right?  Each callsign of the database is looked for
  among the spots of any skimmer, on its frequency and around its time.

  What was missed?  Each station that chosen skimmers spotted inside the
  passband while the database was listening is looked for in the database.
  By default those are the skimmers whose stations are most nearly the
  ones copied here, which are the ones with ears most like this
  receiver's: one far away spots many stations that could not be heard
  here, and they would be counted as missed. --spotters names others.

Neither is exact. A skimmer spots only stations calling CQ, repeats a spot
only every few minutes, hears another band than this receiver does, and
misreads callsigns too.
"""
import argparse
import calendar
import csv
import io
import sqlite3
import sys
import time
import zipfile
from collections import Counter, defaultdict

USABLE = 5 / 6           # part of the sample rate that is passband (see live.py)
SAME_KHZ = 0.3           # a spot and a sighting this close in frequency are one station
AROUND_S = 600.0         # ... if no further apart in time than this: a skimmer repeats a spot every ten minutes or so
SPOTTERS = 3             # skimmers the misses are counted against


def read_spots(paths):
    """CW spots of the daily files as dicts: spotter, dx, khz, db, wpm, t (seconds since 1970), kind."""
    spots = []
    for path in paths:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                texts = [z.read(n).decode("utf-8", "replace") for n in z.namelist() if n.lower().endswith(".csv")]
        else:
            with open(path, encoding="utf-8", errors="replace") as f:
                texts = [f.read()]
        for text in texts:
            for row in csv.DictReader(io.StringIO(text)):
                try:
                    if (row.get("tx_mode") or row.get("mode") or "CW").upper() != "CW":
                        continue
                    when = calendar.timegm(time.strptime(row["date"], "%Y-%m-%d %H:%M:%S"))
                    spots.append({"spotter": row["callsign"], "dx": row["dx"].upper(), "khz": float(row["freq"]),
                                  "db": float(row["db"] or 0), "wpm": float(row["speed"] or 0), "t": float(when),
                                  "kind": row.get("mode", "")})
                except (KeyError, ValueError, TypeError):
                    continue                          # the last line of a file is a count, not a spot
    return spots


def read_log(path):
    """(sessions, sightings, transmissions) of a database, with times in seconds since 1970."""
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    sessions = []
    for sid, dial, fs, started, ended, last in con.execute(
            "SELECT s.id, s.dial_hz, s.sample_rate, s.started, s.ended, max(t.end_s) FROM session s "
            "JOIN transmission t ON t.session_id = s.id WHERE s.started IS NOT NULL AND s.dial_hz > 0 GROUP BY s.id"):
        half = fs * USABLE / 2 / 1000
        sessions.append({"id": sid, "low": dial / 1000 - half, "high": dial / 1000 + half, "start": started,
                         "end": ended if ended is not None else started + last})
    seen = [dict(zip(("session", "call", "copied", "status", "role", "khz", "t", "wpm"), row)) for row in con.execute(
        "SELECT t.session_id, coalesce(a.call, c.call), c.call, coalesce(a.status, c.status), g.role, t.freq_hz / 1000, "
        "s.started + coalesce(k.start_s, t.start_s), t.wpm FROM sighting g JOIN transmission t ON t.id = g.transmission_id "
        "JOIN session s ON s.id = t.session_id JOIN callsign c ON c.id = g.callsign_id LEFT JOIN callsign a ON a.id = g.taken_as "
        "LEFT JOIN token k ON k.transmission_id = g.transmission_id AND k.position = g.position WHERE s.started IS NOT NULL")]
    sent = [dict(zip(("session", "khz", "t", "text"), row)) for row in con.execute(
        "SELECT t.session_id, t.freq_hz / 1000, s.started + t.start_s, t.text FROM transmission t "
        "JOIN session s ON s.id = t.session_id WHERE s.started IS NOT NULL")]
    con.close()
    return sessions, seen, sent


def base(call):
    """The callsign without what follows a stroke: W1AW of W1AW/4FL."""
    return call.split("/", 1)[0]


def one_station(a, b):
    """Are two callsigns one station, written out to different lengths?

    A station signing W1AW/4 FL is spotted as W1AW/4FL, as W1AW/4 or as
    plain W1AW, and is in the database as W1AW/4: one callsign is the
    other with more or less of what follows the stroke. W1AW/4 and W1AW/8
    are two stations.
    """
    if a == b:
        return True
    (a, _, more_a), (b, _, more_b) = a.partition("/"), b.partition("/")
    return a == b and (more_a.startswith(more_b) or more_b.startswith(more_a))


def near(a_khz, a_t, b_khz, b_t, seconds=AROUND_S):
    return abs(a_khz - b_khz) <= SAME_KHZ and abs(a_t - b_t) <= seconds


def check_calls(seen, spots):
    """One entry for each callsign of each session: how the spots bear it out.

    'confirmed': spotted under that callsign on the frequency around the
    time. 'other call': it was copied calling CQ where a skimmer had another
    callsign then, which is given. 'on the air': the callsign was spotted
    in those hours, elsewhere. 'unknown': the network did not have it.
    """
    by_dx, by_khz = defaultdict(list), defaultdict(list)
    for s in spots:
        by_dx[base(s["dx"])].append(s)
        by_khz[int(s["khz"])].append(s)
    groups = defaultdict(list)
    for g in seen:
        groups[(g["session"], g["call"])].append(g)
    out = []
    for (session, call), gs in sorted(groups.items()):
        entry = {"session": session, "call": call, "status": gs[0]["status"] or "-", "n": len(gs),
                 "roles": sorted({g["role"] for g in gs}), "khz": gs[0]["khz"], "t": gs[0]["t"],
                 "wpm": sorted(g["wpm"] or 0 for g in gs)[len(gs) // 2], "said": None, "rbn_wpm": None}
        known = [s for s in by_dx.get(base(call), ()) if one_station(s["dx"], call)]
        same = [s for s in known if any(near(g["khz"], g["t"], s["khz"], s["t"]) for g in gs)]
        if same:
            entry["verdict"] = "confirmed"
            entry["rbn_wpm"] = sorted(s["wpm"] for s in same)[len(same) // 2]
        else:
            around = {id(s): s for g in gs for k in (-1, 0, 1) for s in by_khz.get(int(g["khz"]) + k, ())}
            there = Counter(s["dx"] for s in around.values() if any(near(g["khz"], g["t"], s["khz"], s["t"], 180.0) for g in gs))
            if there and "cq" in entry["roles"]:      # a station that answers is on the frequency of the one it answers
                entry["verdict"], entry["said"] = "other call", there.most_common(1)[0][0]
            else:
                entry["verdict"] = "on the air" if known else "unknown"
        out.append(entry)
    return out


def inside(spots, sessions):
    """The spots made inside a passband while its session was listening, each with that session's id."""
    out = []
    for s in spots:
        for ses in sessions:
            if ses["low"] <= s["khz"] <= ses["high"] and ses["start"] <= s["t"] <= ses["end"]:
                out.append(dict(s, session=ses["id"]))
                break
    return out


def like_ears(heard, calls, count=SPOTTERS):
    """The skimmers whose stations are most nearly the ones the database has confirmed.

    Each is scored by the stations it shares with the database, as a part
    of all that either has. A skimmer far away shares many stations and
    spots many more that could not be heard here, which would be counted
    as missed: it scores lower than one nearby that spots fewer.
    """
    mine = {(c["session"], base(c["call"])) for c in calls if c["verdict"] == "confirmed"}
    score = {}
    for spotter, pairs in _by_spotter(heard).items():
        both = len(pairs & mine)
        if both:
            score[spotter] = both / len(pairs | mine)
    return sorted(score, key=lambda s: (-score[s], s))[:count]


def _by_spotter(heard):
    pairs = defaultdict(set)
    for s in heard:
        pairs[s["spotter"]].add((s["session"], base(s["dx"])))
    return pairs


def check_misses(heard, spotters, seen, sent):
    """One entry for each station the skimmers spotted in a session: was it copied?

    'copied': the database has the callsign there, or the same one written
    shorter or longer after a stroke (see one_station). 'no call': it has a
    transmission on the frequency around the time, without that callsign.
    'nothing': it has nothing there.
    """
    stations = defaultdict(list)
    for s in heard:
        if s["spotter"] in spotters:
            stations[(s["session"], s["dx"], round(s["khz"] / SAME_KHZ))].append(s)
    out = []
    for (session, dx, _), ss in sorted(stations.items(), key=lambda kv: (kv[0][0], kv[1][0]["khz"])):
        best = max(ss, key=lambda s: s["db"])
        entry = {"session": session, "call": dx, "khz": best["khz"], "t": min(s["t"] for s in ss), "db": best["db"],
                 "wpm": best["wpm"], "spotters": len({s["spotter"] for s in ss}), "text": ""}
        if any(g["session"] == session and one_station(g["call"], dx) and any(abs(g["khz"] - s["khz"]) <= SAME_KHZ for s in ss) for g in seen):
            entry["verdict"] = "copied"
        else:
            texts = [t["text"] for t in sent if t["session"] == session and any(near(t["khz"], t["t"], s["khz"], s["t"], 180.0) for s in ss)]
            entry["verdict"], entry["text"] = ("no call", max(texts, key=len)) if texts else ("nothing", "")
        out.append(entry)
    return out


def utc(t):
    return time.strftime("%H:%M", time.gmtime(t))


def report(sessions, calls, misses, spotters, n_spots, out=sys.stdout):
    def p(text=""):
        print(text, file=out)

    p("%d sessions, %d spots inside their passbands while they listened" % (len(sessions), n_spots))
    p()
    p("Callsigns of the database")
    for role, title in (("cq", "calling CQ"), (None, "not calling CQ")):
        rows = [c for c in calls if ("cq" in c["roles"]) == (role == "cq")]
        tally = Counter(c["verdict"] for c in rows)
        p("  %-15s %4d: " % (title, len(rows)) + ", ".join("%d %s" % (tally[v], v) for v in ("confirmed", "other call", "on the air", "unknown")))
    p()
    p("  %-3s %-11s %-11s %3s %-9s %8s %5s  %-10s %s" % ("ses", "call", "status", "n", "roles", "kHz", "UTC", "verdict", ""))
    for c in sorted(calls, key=lambda c: (c["session"], c["khz"])):
        note = "the network had %s there" % c["said"] if c["said"] else ""
        if c["rbn_wpm"]:
            note = "%.0f WPM here, %.0f there" % (c["wpm"], c["rbn_wpm"])
        p("  %-3d %-11s %-11s %3d %-9s %8.1f %5s  %-10s %s" % (c["session"], c["call"], c["status"], c["n"], ",".join(c["roles"]),
                                                             c["khz"], utc(c["t"]), c["verdict"], note))
    speeds = sorted(c["wpm"] - c["rbn_wpm"] for c in calls if c["rbn_wpm"])
    if speeds:
        p()
        p("  speed here less speed there, over %d confirmed callsigns: median %+.1f WPM" % (len(speeds), speeds[len(speeds) // 2]))
    p()
    p("Stations spotted by %s" % (", ".join(sorted(spotters)) or "no skimmer"))
    tally = Counter(m["verdict"] for m in misses)
    p("  %d stations: %d copied, %d on the frequency without the callsign, %d not at all" % (
        len(misses), tally["copied"], tally["no call"], tally["nothing"]))
    for low, high in ((-99, 10), (10, 20), (20, 30), (30, 99)):
        rows = [m for m in misses if low <= m["db"] < high]
        if rows:
            p("  %s dB at the best of them: %d of %d copied" % (
                "under %d" % high if low < 0 else "%d and over" % low if high > 90 else "%d to %d" % (low, high),
                sum(m["verdict"] == "copied" for m in rows), len(rows)))
    p()
    p("  %-3s %-11s %8s %5s %4s %3s  %-8s %s" % ("ses", "call", "kHz", "UTC", "dB", "WPM", "verdict", ""))
    for m in misses:
        p("  %-3d %-11s %8.1f %5s %4.0f %3.0f  %-8s %s" % (m["session"], m["call"], m["khz"], utc(m["t"]), m["db"], m["wpm"],
                                                         m["verdict"], m["text"][:60]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", help="database written with --db")
    ap.add_argument("spots", nargs="+", help="daily spot files of the Reverse Beacon Network (.zip or .csv)")
    ap.add_argument("--spotters", default="", help="comma-separated skimmers to count the misses against "
                    "(default: the %d whose stations are most nearly the ones copied here)" % SPOTTERS)
    args = ap.parse_args()
    sessions, seen, sent = read_log(args.db)
    spots = read_spots(args.spots)
    if not spots:
        raise SystemExit("no CW spots in " + ", ".join(args.spots))
    low, high = min(s["start"] for s in sessions) - AROUND_S, max(s["end"] for s in sessions) + AROUND_S
    spots = [s for s in spots if low <= s["t"] <= high]
    calls = check_calls(seen, spots)
    heard = inside(spots, sessions)
    spotters = {c for c in args.spotters.upper().split(",") if c} or set(like_ears(heard, calls))
    report(sessions, calls, check_misses(heard, spotters, seen, sent), spotters, len(heard))


if __name__ == "__main__":
    main()
