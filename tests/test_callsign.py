import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from cwdecoder import Status, Validator, decode, synth  # noqa: E402
from cwdecoder.decoder import CALL_RE  # noqa: E402

DATA = os.path.join(ROOT, "data")
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "Patt3Ch.lst")),
                                reason="data files not present")


def test_extraction_ignores_reports_and_keeps_portables():
    text = "CQ DE KH6/W1AW W1AW/P 5NN 599 TU 9A1A 2E0AOZ UR 5NN TEST OH2XYZ K"
    assert CALL_RE.findall(text) == ["KH6/W1AW", "W1AW/P", "9A1A", "2E0AOZ", "OH2XYZ"]


def test_watch_list_without_data_files():
    v = Validator(watch=["zz9zzz"])
    assert v.classify("ZZ9ZZZ") is Status.KNOWN
    assert v.classify("OH2XYZ") is Status.SUSPICIOUS
    assert v.accept("OH2XYZ", "minimal") and not v.accept("OH2XYZ", "normal")


@needs_data
@pytest.mark.parametrize("call,status", [
    ("VE3NEA", Status.KNOWN),         # in Master.dta
    ("OH2XYZ", Status.TYPICAL),
    ("OH2ABCD", Status.UNUSUAL),
    ("OH21A", Status.SUSPICIOUS),     # no such pattern
    ("QX1AA", Status.UNALLOCATED),
    ("KH6/W1AW", Status.TYPICAL),     # known call, typical portable prefix
    ("W1AW/KH6", Status.TYPICAL),
    ("W1AW/P", Status.KNOWN),
    ("OH2XYZ/P", Status.TYPICAL),
    ("OH2XYZ/ZZZ", Status.SUSPICIOUS),
])
def test_classification(call, status):
    assert Validator(DATA).classify(call) is status


@needs_data
def test_levels_reject_progressively_more():
    v = Validator(DATA)
    calls = ["VE3NEA", "OH2XYZ", "OH2ABCD", "OH21A", "QX1AA"]
    passed = {lvl: [c for c, _ in v.filter(calls, lvl)] for lvl in ("minimal", "normal", "aggressive", "paranoid")}
    assert passed == {
        "minimal": calls[:4],
        "normal": calls[:3],
        "aggressive": calls[:2],
        "paranoid": calls[:1],
    }


@needs_data
def test_decoded_signal_through_validator():
    x = synth.mix([synth.tone("CQ DE VE3NEA VE3NEA UR 5NN QX1AA K", 700, 25, 6000, start=0.3)], 6000, snr_db=10)
    sig, = decode(x, 6000)
    assert sig.callsigns == ["VE3NEA", "QX1AA"]
    assert Validator(DATA).filter(sig.callsigns) == [("VE3NEA", Status.KNOWN)]


# ----- voting across repeats -----

from cwdecoder import elect  # noqa: E402
from cwdecoder.callsign import same_station  # noqa: E402


def test_a_poor_copy_is_akin_to_the_callsign():
    from cwdecoder.callsign import akin
    assert akin("W9E", "W9RNY") and akin("9RNY", "W9RNY")       # a piece of it, from either end
    assert akin("VE3FZ", "VE3MM") and not same_station("VE3FZ", "VE3MM")     # loosely alike in Morse
    assert not akin("D6T", "WN4AFP") and not akin("K1ABC", "W9RNY")
    assert not akin("W9RNY", "W9E")                             # the longer one is not a piece of the shorter


def test_same_station_compares_morse_not_letters():
    assert same_station("WG4S", "WG4V")          # one extra dash
    assert same_station("N7US", "N7UEE")         # S split into E E
    assert same_station("N7U", "N7US")           # cut short
    assert same_station("HB0HUR", "WB0RUR")
    assert not same_station("N7US", "KC3M")
    assert not same_station("W6SX", "W4DM")


def test_elect_by_count_without_validator():
    got = elect(["WG4S", "WG4V", "KC3M", "WG4V"])
    assert [(e.call, e.count) for e in got] == [("WG4V", 3), ("KC3M", 1)]
    assert got[0].variants == {"WG4S": 1} and got[0].status is None


def test_elect_keeps_order_of_first_copy_on_a_tie():
    assert elect(["WG4S", "WG4V"])[0].call == "WG4S"


def test_two_known_calls_are_never_merged():
    v = Validator(watch=["N0TT", "N0TA"], level="minimal")
    assert same_station("N0TT", "N0TA")
    assert sorted(e.call for e in elect(["N0TT", "N0TA", "N0TT"], v)) == ["N0TA", "N0TT"]


@needs_data
def test_known_call_wins_over_misreading():
    v = Validator(DATA)
    got = elect(["HB0HUR", "WB0RUR"], v)
    assert [(e.call, e.status, e.count) for e in got] == [("WB0RUR", Status.KNOWN, 2)]
    got = elect(["N7US", "N7UEE", "N7U", "N7US"], v)
    assert [(e.call, e.count) for e in got] == [("N7US", 4)]
    assert set(got[0].variants) == {"N7UEE", "N7U"}


@needs_data
def test_elect_applies_validation_level_and_min_count():
    v = Validator(DATA)
    assert elect(["QX1AA", "QX1AA"], v) == []                       # unallocated prefix
    assert [e.call for e in elect(["N7US", "N7US", "KC3M"], v, min_count=2)] == ["N7US"]
    assert [e.call for e in elect(["OH2XYZ"], v, level="paranoid")] == []


def test_stronger_copy_breaks_a_tie():
    assert elect([("TC3M", 3.6), ("KC3M", 8.6)])[0].call == "KC3M"
    assert elect([("TC3M", 3.6), ("KC3M", 8.6), ("TC3M", 2.0)])[0].call == "TC3M"   # count still comes first


def test_suggest_finds_the_known_callsign_one_element_away():
    v = Validator(watch=["N7US", "K8KD", "WB3FT", "VE1EM", "K1AB", "K1AD"])
    assert v.suggest("N7UU") == "N7US"          # a dot read as a dash
    assert v.suggest("N7AEE") is None           # two errors away
    assert v.suggest("VE1IM") == "VE1EM"        # an element too many
    assert v.suggest("VE1TTM") is None
    assert v.suggest("WB3FA") == "WB3FT"        # a stray dot in front of the last dash
    assert v.suggest("K8K") == "K8KD"           # cut short: the only known callsign that begins so
    assert v.suggest("K1") is None
    assert v.suggest("K1A") is None             # K1AB or K1AD: nothing to choose between them
    assert v.suggest("K1AX") is None            # X (-..-) is one element from both B (-...) and D (-..)
    assert v.suggest("N7US") is None            # known already


def test_elect_offers_a_suggestion_only_for_a_single_copy():
    v = Validator(watch=["N7US"])
    once = elect(["N7UU"], v, level="minimal")
    assert [(e.call, e.suggest) for e in once] == [("N7UU", "N7US")]
    twice = elect(["N7UU", "N7UU"], v, level="minimal")
    assert [(e.call, e.suggest) for e in twice] == [("N7UU", None)]
    assert elect(["N7US"], v)[0].suggest is None


def test_traffic_words_run_together_are_not_a_callsign():
    from cwdecoder.callsign import elect, run_together
    for word in ["ES73DE", "UR5NN", "TU73", "ES5NN", "R5NN", "TU5NNTU", "GM73ES"]:
        assert run_together(word), word
    for word in ["K1ES", "DR1A", "UR5ABC", "W1AW", "ES1TU", "OH73A", "KH6/UR5NN", "DE1TU"]:
        assert not run_together(word), word
    assert [e.call for e in elect(["ES73DE", "W1AW", "ES73DE", "UR5NN"])] == ["W1AW"]
    # a report with the exchange run on behind it
    for word in ["TU5NNON", "TU5NNT", "TU5NNN", "5NN4B", "5NN90BK", "UR599001"]:
        assert run_together(word), word
    for word in ["K5NNA", "N5NN", "W5NNX", "N5NME", "W1AW/5NN", "KD5NNA"]:
        assert not run_together(word), word
    # a callsign in the database stays one, whatever it could be read as
    assert [e.call for e in elect(["UR5NN"], Validator(watch=["UR5NN"]))] == ["UR5NN"]
