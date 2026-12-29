import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import rbn  # noqa: E402
from cwdecoder.db import Database  # noqa: E402

T0 = 1798754400.0        # 2026-12-31 22:00:00 UTC
HEAD = "callsign,de_pfx,de_cont,freq,band,dx,dx_pfx,dx_cont,mode,db,date,speed,tx_mode\n"


def tx(start, text, snr=5.0):
    words = text.split(" ")
    return {"start": start, "end": start + 5, "wpm": 24, "snr": snr, "text": text, "times": [start + i for i in range(len(words))]}


def spot(spotter, khz, dx, db, clock, wpm=25, mode="CW"):
    return "%s,K,NA,%.1f,40m,%s,K,NA,CQ,%d,2026-12-31 %s,%d,%s\n" % (spotter, khz, dx, db, clock, wpm, mode)


def test_a_database_is_checked_against_the_spots_of_the_network(tmp_path):
    path = str(tmp_path / "log.sqlite")
    db = Database(path)
    ses = db.session(7030000.0, 12000, started=T0)           # hears 7025 to 7035 kHz, for five minutes
    db.write(ses, [(7030700.0, [tx(10, "CQ TEST K1ABC K1ABC"), tx(20, "W1XYZ 5NN")]),
                   (7032000.0, [tx(30, "CQ TEST N7UX")]),     # the network has N7US there
                   (7033000.0, [tx(40, "CQ CQ DE Q9ZZZ")]),   # nobody else ever heard of it
                   (7034000.0, [tx(50, "TEST 5NN TU")])])     # a station without its callsign
    db.end(ses, T0 + 300)
    db.close()
    spots = tmp_path / "20261231.csv"
    spots.write_text(HEAD
                     + spot("W1NT-6", 7030.7, "K1ABC", 30, "22:01:00")
                     + spot("KM3T-2", 7030.8, "K1ABC", 12, "22:02:00", 26)
                     + spot("W1NT-6", 7032.0, "N7US", 14, "22:01:00")
                     + spot("W1NT-6", 7034.1, "K5ZD", 8, "22:01:00")       # on the frequency of the station without a callsign
                     + spot("W1NT-6", 7028.0, "DL1AA", 5, "22:03:00")      # nothing copied there at all
                     + spot("W1NT-6", 7020.0, "W1XYZ", 20, "22:02:00")     # outside the passband: W1XYZ is on the air
                     + spot("W1NT-6", 7031.0, "K9LATE", 20, "22:20:00")    # after the session ended
                     + spot("W1NT-6", 7030.7, "K1RTTY", 20, "22:01:00", mode="RTTY")
                     + "8\n")
    sessions, seen, sent = rbn.read_log(path)
    found = rbn.read_spots([str(spots)])
    assert len(found) == 7                                    # the RTTY spot and the count at the end are left out
    calls = {c["call"]: c for c in rbn.check_calls(seen, found)}
    assert {k: c["verdict"] for k, c in calls.items()} == {
        "K1ABC": "confirmed", "W1XYZ": "on the air", "N7UX": "other call", "Q9ZZZ": "unknown"}
    assert calls["N7UX"]["said"] == "N7US" and calls["K1ABC"]["rbn_wpm"] == 26
    heard = rbn.inside(found, sessions)
    assert sorted(s["dx"] for s in heard) == ["DL1AA", "K1ABC", "K1ABC", "K5ZD", "N7US"]
    # KM3T-2 spotted only what was copied; W1NT-6 spotted three stations more
    assert rbn.like_ears(heard, calls.values()) == ["KM3T-2", "W1NT-6"]
    misses = {m["call"]: m["verdict"] for m in rbn.check_misses(heard, {"W1NT-6"}, seen, sent)}
    assert misses == {"K1ABC": "copied", "N7US": "no call", "K5ZD": "no call", "DL1AA": "nothing"}
    out = io.StringIO()
    rbn.report(sessions, calls.values(), rbn.check_misses(heard, {"W1NT-6"}, seen, sent), {"W1NT-6"}, len(heard), out)
    text = out.getvalue()
    assert "calling CQ         3: 1 confirmed, 1 other call, 0 on the air, 1 unknown" in text
    assert "4 stations: 1 copied, 2 on the frequency without the callsign, 1 not at all" in text
    assert "the network had N7US there" in text


def test_a_portable_callsign_written_to_another_length_is_the_same_station(tmp_path):
    path = str(tmp_path / "log.sqlite")
    db = Database(path)
    ses = db.session(7030000.0, 12000, started=T0)
    db.write(ses, [(7030000.0, [tx(10, "CQ DE W1AW/4 FL")]),      # the state is a word of its own here
                   (7032000.0, [tx(20, "CQ DE W1AW/8 OH")]),
                   (7034000.0, [tx(30, "CQ DE K1ABC/5")])])
    db.close()
    spots = tmp_path / "spots.csv"
    spots.write_text(HEAD + spot("W1NT-6", 7030.0, "W1AW/4FL", 20, "22:00:20")   # the skimmer runs them together
                     + spot("W1NT-6", 7032.0, "W1AW", 20, "22:00:20")            # ... or leaves the stroke out
                     + spot("W1NT-6", 7034.0, "K1ABC/7", 20, "22:00:20"))        # another station than K1ABC/5
    sessions, seen, sent = rbn.read_log(path)
    found = rbn.read_spots([str(spots)])
    assert rbn.one_station("W1AW/4", "W1AW/4FL") and rbn.one_station("W1AW", "W1AW/8")
    assert not rbn.one_station("W1AW/4", "W1AW/8") and not rbn.one_station("W1AW", "W1AWX")
    calls = {c["call"]: c["verdict"] for c in rbn.check_calls(seen, found)}
    assert calls["W1AW/4"] == calls["W1AW/8"] == "confirmed"
    assert calls["K1ABC/5"] != "confirmed"
    misses = {m["call"]: m["verdict"] for m in rbn.check_misses(rbn.inside(found, sessions), {"W1NT-6"}, seen, sent)}
    assert misses == {"W1AW/4FL": "copied", "W1AW": "copied", "K1ABC/7": "no call"}
