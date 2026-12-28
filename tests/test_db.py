import os
import sqlite3
import sys

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import __main__ as cli  # noqa: E402
from cwdecoder import synth, wavio  # noqa: E402
from cwdecoder.callsign import Validator  # noqa: E402
from cwdecoder.db import Database, kind, roles  # noqa: E402
from cwdecoder.live import Engine  # noqa: E402

FS = 12000


def tx(start, end, text, snr=10.0):
    words = text.split(" ")
    return {"start": start, "end": end, "wpm": 20, "snr": snr, "cost": 0.03, "text": text,
            "times": [start + i * (end - start) / len(words) for i in range(len(words))]}


def rows(db, sql, *args):
    return db.con.execute(sql, args).fetchall()


def test_words_are_sorted_into_kinds():
    assert [kind(w) for w in "CQ TEST DE K1ABC 5NN 599 TU 73 <AS> NAME 0042 XQZV ES73DE".split()] == [
        "cq", "cq", "prosign", "call", "report", "report", "word", "word", "prosign", "word", "number", "other", "other"]


def test_a_callsign_has_a_role_in_its_transmission():
    assert roles("CQ CQ DE K1ABC K1ABC K".split()) == {3: "cq", 4: "cq"}
    assert roles("W1XYZ DE K1ABC 5NN".split()) == {0: "other", 2: "de"}
    assert roles("TU ES73DE".split()) == {}             # traffic words run together are not a callsign


def test_a_station_that_answers_is_not_taken_to_call_cq():
    def cq(text):
        words = text.split()
        return [words[i] for i, role in roles(words).items() if role == "cq"]

    # a run and its callers copied as one transmission
    assert cq("CQ RAC DE W8MET VE3MM VE3MM 5NN ON TU QRZ CQ RAC DE W8MET") == ["W8MET", "W8MET"]
    assert cq("TEST NP3D NP3D TEST") == ["NP3D", "NP3D"]
    assert cq("W8MET TEST VE3MM 5NN") == ["W8MET"]      # that TEST closes the CQ of W8MET
    assert cq("NP3D TEST NP3D") == ["NP3D", "NP3D"]
    assert cq("TU QRZ W8MET") == ["W8MET"]
    assert cq("K1ABC 5NN TU CQ") == []
    assert cq("CQ DE W8MET W8WET") == ["W8MET", "W8WET"]    # one callsign read two ways


def test_a_cq_with_the_next_word_run_on_is_still_a_cq():
    assert [kind(w) for w in "CQRAC CQTEST CQCQ CQ CQUENCHING".split()] == ["cq", "cq", "cq", "cq", "other"]
    assert roles("CQRAC DE W8MET".split()) == {2: "cq"}


def test_a_recording_goes_in_as_a_session_with_its_words_and_callsigns():
    db = Database(":memory:")
    session = db.session(7030000.0, FS, db.receiver("test receiver"), source="a.wav", started=1798754400.0)
    db.write(session, [(7030700.0, [tx(2.0, 8.0, "CQ CQ DE K1ABC K1ABC K"), tx(10.0, 13.0, "K1ABC DE W1XYZ")])])
    db.end(session, None)
    assert rows(db, "SELECT freq_hz, start_s, end_s, text, final FROM transmission ORDER BY start_s") == [
        (7030700.0, 2.0, 8.0, "CQ CQ DE K1ABC K1ABC K", 1), (7030700.0, 10.0, 13.0, "K1ABC DE W1XYZ", 1)]
    assert rows(db, "SELECT position, text, kind, start_s FROM token WHERE transmission_id = 1 ORDER BY position") == [
        (0, "CQ", "cq", 2.0), (1, "CQ", "cq", 3.0), (2, "DE", "prosign", 4.0),
        (3, "K1ABC", "call", 5.0), (4, "K1ABC", "call", 6.0), (5, "K", "prosign", 7.0)]
    assert rows(db, "SELECT call FROM callsign ORDER BY call") == [("K1ABC",), ("W1XYZ",)]
    # the view: when, where and who, with the time of the word and not of the transmission
    assert rows(db, "SELECT utc, khz, call, role, receiver FROM heard ORDER BY utc") == [
        ("2026-12-31 22:00:05", 7030.7, "K1ABC", "cq", "test receiver"),
        ("2026-12-31 22:00:06", 7030.7, "K1ABC", "cq", "test receiver"),
        ("2026-12-31 22:00:10", 7030.7, "K1ABC", "other", "test receiver"),
        ("2026-12-31 22:00:12", 7030.7, "W1XYZ", "de", "test receiver")]


def test_a_misread_callsign_counts_as_the_one_copied_more_often():
    db = Database(":memory:")
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "CQ DE N7US N7US"), tx(8, 12, "CQ DE N7UEE N7US")]),
                       (2000.0, [tx(0, 5, "CQ DE N7UEE")])])
    assert rows(db, "SELECT khz, copied, call FROM heard ORDER BY khz, utc IS NULL, transmission_id, copied") == [
        (0.7, "N7US", "N7US"), (0.7, "N7US", "N7US"), (0.7, "N7UEE", "N7US"), (0.7, "N7US", "N7US"),
        (2.0, "N7UEE", "N7UEE")]                       # on another frequency there is nothing to say it is wrong
    # a later transmission is judged with the earlier ones of its frequency
    db.write(session, [(710.0, [tx(20, 24, "N7UEE TU")])])
    assert rows(db, "SELECT copied, call FROM heard WHERE transmission_id = 4") == [("N7UEE", "N7US")]


def test_what_is_not_final_is_replaced_by_the_next_writing():
    db = Database(":memory:")
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "CQ DE K1AB")])], final=False)
    db.write(session, [(700.0, [tx(0, 8, "CQ DE K1ABC K")])], final=False)
    assert rows(db, "SELECT text, final FROM transmission") == [("CQ DE K1ABC K", 0)]
    assert rows(db, "SELECT call FROM heard") == [("K1ABC",)]         # the words and sightings went with it
    assert rows(db, "SELECT count(*) FROM token") == [(4,)]
    db.write(session, [(700.0, [tx(0, 8, "CQ DE K1ABC K")])], final=True)
    db.write(session, [(700.0, [tx(20, 23, "TU 73")])], final=False)
    assert rows(db, "SELECT text, final FROM transmission ORDER BY start_s") == [("CQ DE K1ABC K", 1), ("TU 73", 0)]
    db.end(session, 1798754500.0)
    assert rows(db, "SELECT DISTINCT final FROM transmission") == [(1,)]
    assert rows(db, "SELECT ended FROM session") == [(1798754500.0,)]


def test_callsigns_carry_their_validation_result(tmp_path):
    (tmp_path / "Patt3Ch.lst").write_text("+ K1@@@\n  W1@@@\n")
    db = Database(":memory:", Validator(str(tmp_path), watch=["N1MM"]))
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "N1MM K1ABC W1XYZ Q1ABC ES73DE")])])
    assert rows(db, "SELECT call, status FROM callsign ORDER BY id") == [
        ("N1MM", "known"), ("K1ABC", "typical"), ("W1XYZ", "unusual"), ("Q1ABC", "suspicious")]
    assert rows(db, "SELECT level FROM session") == [("normal",)]


def test_a_receiver_is_entered_once_and_keeps_what_is_learnt_about_it():
    db = Database(":memory:")
    a = db.receiver("KiwiSDR kiwi.example:8073", "kiwi.example", 8073)
    assert db.receiver("KiwiSDR kiwi.example:8073", "kiwi.example", 8073, position=(42.4, -71.2)) == a
    assert db.receiver("Somewhere (kiwi.example)", "kiwi.example", 8073, "Somewhere", "dipole") == a
    assert db.receiver("replay of a.wav") != a
    assert rows(db, "SELECT name, location, antenna, latitude, longitude FROM receiver WHERE id = ?", a) == [
        ("Somewhere (kiwi.example)", "Somewhere", "dipole", 42.4, -71.2)]


def test_the_reading_can_be_made_again_from_the_text(tmp_path):
    path = str(tmp_path / "log.sqlite")
    db = Database(path)
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "CQ DE K1ABC"), tx(8, 12, "K1ABC DE W1XYZ")])])
    before = rows(db, "SELECT utc, khz, call, role FROM heard ORDER BY transmission_id, call")
    times = rows(db, "SELECT transmission_id, position, start_s FROM token ORDER BY 1, 2")
    db.con.execute("UPDATE token SET kind = 'other'")
    db.con.execute("DELETE FROM sighting")
    db.con.commit()
    assert db.reread() == 2
    assert rows(db, "SELECT utc, khz, call, role FROM heard ORDER BY transmission_id, call") == before
    assert rows(db, "SELECT transmission_id, position, start_s FROM token ORDER BY 1, 2") == times
    assert rows(db, "SELECT DISTINCT kind FROM token ORDER BY kind") == [("call",), ("cq",), ("prosign",)]
    db.close()
    # the file is opened again as it is, and a file that is something else is refused
    again = Database(path)
    assert rows(again, "SELECT count(*) FROM transmission") == [(2,)]
    again.close()
    other = str(tmp_path / "other.sqlite")
    con = sqlite3.connect(other)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        Database(other)


def test_a_poor_copy_of_the_callsign_that_has_the_frequency_counts_as_it():
    db = Database(":memory:")
    session = db.session(0.0, FS)
    cqs = [tx(10 * i, 10 * i + 5, "CQ TEST W9RNY") for i in range(6)]
    db.write(session, [(700.0, cqs)])
    db.write(session, [(700.0, [tx(60, 65, "CQ TEST W9E"), tx(70, 75, "W9E 5NN"), tx(80, 85, "CQ TEST D6T")])])
    assert rows(db, "SELECT copied, call, role FROM heard WHERE transmission_id > 6 ORDER BY transmission_id") == [
        ("W9E", "W9RNY", "cq"),         # a piece of the callsign, calling CQ where W9RNY does
        ("W9E", "W9E", "other"),        # a station that answers is left as it is
        ("D6T", "D6T", "cq")]           # nothing like the callsign
    # another station on another frequency is not touched, nor one that calls CQ as often
    db.write(session, [(1700.0, [tx(90, 95, "CQ TEST W9E")])])
    assert rows(db, "SELECT call FROM heard WHERE khz = 1.7") == [("W9E",)]
    db.write(session, [(700.0, [tx(100 + 10 * i, 105 + 10 * i, "CQ TEST W9E") for i in range(3)])])
    assert rows(db, "SELECT DISTINCT call FROM heard WHERE copied = 'W9E' AND role = 'cq' AND khz = 0.7") == [("W9E",)]


def test_an_earlier_sighting_is_set_right_by_what_is_copied_later():
    db = Database(":memory:")
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "CQ DE KD2HI")])])
    assert rows(db, "SELECT call FROM heard") == [("KD2HI",)]
    db.write(session, [(700.0, [tx(10 * i, 10 * i + 5, "CQ DE KD2HE") for i in range(1, 4)])])
    assert rows(db, "SELECT copied, call FROM heard ORDER BY transmission_id") == [("KD2HI", "KD2HE")] + [("KD2HE", "KD2HE")] * 3


def test_reading_again_takes_apart_words_that_were_sent_as_one():
    db = Database(":memory:")
    session = db.session(0.0, FS)
    db.write(session, [(700.0, [tx(0, 5, "CQRACKA8JBK"), tx(8, 12, "K2NV TU 5NN")])])
    assert rows(db, "SELECT call FROM heard") == [("K2NV",)]
    assert db.reread() == 2
    assert rows(db, "SELECT text FROM transmission ORDER BY id") == [("CQ RAC KA8JBK",), ("K2NV TU 5NN",)]
    assert rows(db, "SELECT call, role FROM heard ORDER BY transmission_id") == [("KA8JBK", "cq"), ("K2NV", "other")]
    assert rows(db, "SELECT position, text FROM token WHERE transmission_id = 1 ORDER BY 1") == [(0, "CQ"), (1, "RAC"), (2, "KA8JBK")]


def test_the_start_of_a_recording_is_read_from_its_name():
    assert wavio.guess_start("captures/w1aw80_2026-12-31T22_00_05Z_3580.50_iq.wav") == 1798754405.0
    assert wavio.guess_start("20261231T220005Z_7047500_w1njc_40m_iq.wav") == 1798754405.0
    assert wavio.guess_start("recording.wav") is None


def test_the_live_engine_writes_each_transmission_once_it_is_settled():
    db = Database(":memory:")
    e = Engine(FS, 7030000, (-5000, 5000), window_s=45)
    e.db, e.receiver, e.epoch = db, db.receiver("test receiver"), 1798754400.0
    e.total = 20 * FS
    e._merge([(700.0, [tx(2, 6, "CQ DE K1AB")])], t0=0.0)
    e._record(0.0)
    e._merge([(704.0, [tx(2, 9, "CQ DE K1ABC K")])], t0=0.0)
    e._record(0.0)
    assert rows(db, "SELECT freq_hz, text, final FROM transmission") == [(7030704.0, "CQ DE K1ABC K", 0)]
    # the window has moved past it: it is written for good, once, and what is new is open
    e.total = 70 * FS
    e._merge([(702.0, [tx(60, 64, "TU 73")])], t0=25.0)
    e._record(25.0)
    e._merge([(702.0, [tx(60, 66, "TU 73 K1ABC")])], t0=27.0)
    e._record(27.0)
    assert rows(db, "SELECT start_s, text, final FROM transmission ORDER BY start_s") == [
        (2.0, "CQ DE K1ABC K", 1), (60.0, "TU 73 K1ABC", 0)]
    assert rows(db, "SELECT utc, call FROM heard ORDER BY utc") == [
        ("2026-12-31 22:00:05", "K1ABC"), ("2026-12-31 22:01:04", "K1ABC")]
    # moving the dial ends the session, and the next copy starts another
    e.tuner = lambda khz: None
    e.tune(7040.0)
    assert rows(db, "SELECT dial_hz, ended, (SELECT min(final) FROM transmission) FROM session") == [
        (7030000.0, 1798754470.0, 1)]
    e.total = 20 * FS
    e._merge([(500.0, [tx(3, 6, "CQ DE W1XYZ")])], t0=0.0)
    e._record(0.0)
    assert rows(db, "SELECT dial_hz FROM session ORDER BY id") == [(7030000.0,), (7040000.0,)]
    assert rows(db, "SELECT session_id, freq_hz FROM transmission WHERE final = 0") == [(2, 7040500.0)]


def test_the_command_for_recordings_fills_a_database(tmp_path, monkeypatch, capsys):
    x = synth.mix([synth.tone("CQ CQ DE N1MM N1MM K", 800, 22, FS, start=1.0)], FS, snr_db=20, rng=np.random.default_rng(1))
    wav = str(tmp_path / "rec_2026-12-31T22_00_00Z_7030.00_usb.wav")
    wavfile.write(wav, FS, (x / np.abs(x).max() * 20000).astype(np.int16))
    path = str(tmp_path / "log.sqlite")
    monkeypatch.setattr(sys, "argv", ["cwdecoder", wav, "--db", path, "--no-validation"])
    cli.main()
    capsys.readouterr()
    db = Database(path)
    assert rows(db, "SELECT source, dial_hz, sample_rate, started, network FROM session") == [(wav, 7030000.0, FS, 1798754400.0, 0)]
    (freq, text, final), = rows(db, "SELECT freq_hz, text, final FROM transmission")
    assert abs(freq - 7030800.0) < 5 and text == "CQ CQ DE N1MM N1MM K" and final == 1
    assert rows(db, "SELECT DISTINCT call, role, khz FROM heard") == [("N1MM", "cq", 7030.8)]
    db.close()
