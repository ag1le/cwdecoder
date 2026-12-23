import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import synth  # noqa: E402
from cwdecoder.live import Engine  # noqa: E402

FS = 12000


def tx(start, end, text):
    return {"start": start, "end": end, "wpm": 20, "snr": 10.0, "text": text}


def texts(engine):
    return [[t["text"] for t in tr["tx"]] for tr in engine.tracks]


def test_merge_rereads_the_window_and_freezes_what_left_it():
    e = Engine(FS, 7030000, (-5000, 5000), window_s=45)
    e.total = 20 * FS
    e._merge([(700.0, [tx(2, 6, "CQ DE K1AB")])], t0=0.0)
    # same transmission read again, longer, at a slightly different frequency
    e._merge([(704.0, [tx(2, 9, "CQ DE K1ABC K")])], t0=0.0)
    assert texts(e) == [["CQ DE K1ABC K"]]
    # the window has moved past it: the new pass no longer contains it
    e.total = 70 * FS
    e._merge([(702.0, [tx(60, 64, "TU 73")])], t0=25.0)
    assert texts(e) == [["CQ DE K1ABC K", "TU 73"]]
    # a transmission the decoder no longer finds inside the window is dropped
    e._merge([], t0=25.0)
    assert texts(e) == [["CQ DE K1ABC K"]]


def test_merge_keeps_frequencies_apart_and_forgets_old_traffic():
    e = Engine(FS, 0, (-5000, 5000), window_s=45, history_s=100)
    e.total = 30 * FS
    e._merge([(700.0, [tx(5, 8, "A1")]), (900.0, [tx(6, 9, "B1")])], t0=0.0)
    assert len(e.tracks) == 2
    e.total = 300 * FS
    e._merge([(900.0, [tx(280, 285, "B2")])], t0=255.0)
    assert texts(e) == [["B2"]]


def test_engine_end_to_end_with_synthetic_iq():
    rng = np.random.default_rng(3)
    env = synth.keying("CQ CQ DE VE3NEA VE3NEA K", 22, FS)
    n = len(env) + FS
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05
    x[FS // 2:FS // 2 + len(env)] += env * np.exp(2j * np.pi * -2500.0 * np.arange(len(env)) / FS)
    e = Engine(FS, 7030000, (-5000, 5000))
    for i in range(0, n, 512):
        e.feed(x[i:i + 512] * 8000)
    e.decode_once()
    s = e.state()
    assert [t["text"] for t in s["tracks"][0]["tx"]] == ["CQ CQ DE VE3NEA VE3NEA K"]
    assert abs(s["tracks"][0]["freq"] + 2500) < 15
    assert s["tracks"][0]["calls"][0]["call"] == "VE3NEA" and s["tracks"][0]["calls"][0]["count"] == 2
    assert s["col"] > 0 and s["clip"] == 0
    body = e.columns_since(0)
    assert len(body) == 8 + s["col"] * s["rows"]


def test_anti_click_removes_the_clicks_and_nothing_else():
    rng = np.random.default_rng(5)
    env = synth.keying("PARIS PARIS", 25, FS, rise=0.0005)          # hard keying: strong clicks
    n = len(env) + FS
    t = np.arange(len(env)) / FS
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05
    x[FS // 2:FS // 2 + len(env)] += env * np.exp(2j * np.pi * 1000.0 * t)
    x[FS // 2:FS // 2 + len(env)] += 0.1 * env * np.exp(2j * np.pi * 1300.0 * t)   # 20 dB weaker neighbour
    e = Engine(FS, 0, (-5000, 5000))
    e.feed(x * 8000)

    def image(anticlick):
        body = e.columns_since(0, anticlick)
        return np.frombuffer(body, np.uint8, offset=8).reshape(-1, e.rows)[:, ::-1].astype(int)   # (column, row), low first

    plain, clean = image(False), image(True)
    row = lambda f: int((f - e.f_low) / e.row_hz)
    sig, weak = row(1000.0), row(1300.0)
    near = [r for r in range(sig - 6, sig + 7) if abs(r - sig) >= 3]
    far = np.r_[0:row(0.0), row(2000.0):e.rows]
    assert plain[:, near].max() > 120                                # the clicks are there ...
    assert clean[:, near].max() <= plain[:, far].max()               # ... and gone: no brighter than noise
    for r in (sig, weak):                                            # key-down columns keep their signal
        level = plain[:, r - 1:r + 2].max(axis=1)
        down = level > 0.7 * level.max()
        assert (clean[down, r - 1:r + 2].max(axis=1) >= level[down] - 8).all()
    assert (clean[:, far] == plain[:, far]).all()                    # noise is left alone


def test_tune_moves_the_dial_and_starts_afresh():
    e = Engine(FS, 7030000, (-5000, 5000))
    with pytest.raises(ValueError):
        e.tune(7040.0)                                   # a recording has no dial
    asked = []
    e.tuner = asked.append
    e.feed(np.ones(FS, np.complex64))
    e._merge([(700.0, [tx(0.2, 0.8, "CQ")])], t0=0.0)
    before = e.state()
    assert before["col"] > 0 and before["canTune"]
    with pytest.raises(ValueError):
        e.tune(99999.0)
    assert asked == []
    e.tune(14025.5)
    s = e.state()
    assert asked == [14025.5] and s["lo"] == 14025500.0
    assert s["col"] == 0 and s["tracks"] == [] and s["now"] == 0
    assert s["boot"] == before["boot"] and s["epoch"] != before["epoch"]
    e.feed(np.ones(FS, np.complex64))                    # the first half second still comes from the old frequency
    assert e.state()["now"] == 0.5


def test_kiwi_retune_sends_the_new_frequency():
    from cwdecoder.kiwi import KiwiSource
    k = KiwiSource("example.invalid", 7030.0)
    k.retune(7040.0)                                     # not connected: used by the next connection
    assert k.freq_khz == 7040.0
    sent = []
    k._ws, k.fs, k._send = object(), 12000, lambda ws, msg: sent.append(msg)
    k.retune(14025.5)
    assert sent == ["SET mod=iq low_cut=-5000 high_cut=5000 freq=14025.500"]


def stream(text, wpm, offset_hz, fs=FS, lead=1.0, tail=1.0, noise=0.05, seed=3):
    """I/Q samples, scaled like a receiver's, of `text` keyed at `offset_hz` from the dial."""
    rng = np.random.default_rng(seed)
    env = synth.keying(text, wpm, fs)
    n = len(env) + int((lead + tail) * fs)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * noise
    a = int(lead * fs)
    x[a:a + len(env)] += env * np.exp(2j * np.pi * offset_hz * np.arange(len(env)) / fs)
    return (x * 8000).astype(np.complex64)


def test_a_transmission_longer_than_the_window_keeps_growing():
    text = " ".join(["CQ CQ DE VE3NEA VE3NEA", "NAME HR IS BOB ES QTH TORONTO", "WX COLD ES SNOW TEMP 25",
                     "RIG IS K3 ES ANT DIPOLE", "TNX FER CALL ES HPE CUAGN", "73 ES GL DE VE3NEA SK"])
    x = stream(text, 25, 1500.0)
    assert len(x) / FS > 60
    e = Engine(FS, 7030000, (-5000, 5000), window_s=20)
    step = 2 * FS
    for i in range(0, len(x), step):
        e.feed(x[i:i + step])
        e.decode_once()
    assert texts(e) == [[text]]
    t = e.tracks[0]["tx"][0]
    assert t["start"] < 1.5 and t["end"] > len(x) / FS - 2.5


def test_a_finished_transmission_is_not_rewritten_from_its_tail():
    e = Engine(FS, 7030000, (-5000, 5000), window_s=45)
    e.total = 40 * FS
    whole = dict(tx(4, 30, "CQ DE K1ABC K1ABC K"), times=[4.0, 6.0, 8.0, 15.0, 28.0])
    e._merge([(700.0, [whole])], t0=0.0)
    # the window has moved into it; what the decoder sees now is its second half, read worse
    tail = dict(tx(10.0, 30.05, "E1ABC K"), times=[15.2, 28.0])
    e.total = 55 * FS
    e._merge([(700.0, [tail])], t0=10.0)
    assert texts(e) == [["CQ DE K1ABC K1ABC K"]]
    # had it still been going on, the later part would have been joined on at a word of the old reading
    more = dict(tx(10.0, 36.0, "E1ABC K QRZ?"), times=[15.2, 28.0, 33.0])
    e._merge([(700.0, [more])], t0=10.0)
    assert texts(e) == [["CQ DE K1ABC K1ABC K QRZ?"]] and e.tracks[0]["tx"][0]["end"] == 36.0


def test_hints_carry_speed_and_repeated_callsigns_to_the_next_pass():
    x = stream("CQ CQ DE VE3NEA VE3NEA K", 22, -2500.0)
    e = Engine(FS, 7030000, (-5000, 5000))
    assert e._hints() == []
    e.feed(x)
    e.decode_once()
    (h,) = e._hints()
    assert abs(h.freq + 2500) < 15 and h.words == {"VE3NEA"}
    assert len(h.profiles) == 1 and abs(1.2 / h.profiles[0].unit - 22) < 2
    e.decode_once()                                  # the same again, now with the hint
    assert texts(e) == [["CQ CQ DE VE3NEA VE3NEA K"]] and len(e._hints()[0].profiles) == 1


def test_a_transmission_under_way_at_the_start_loses_its_cut_word():
    x = stream("VE3NEA VE3NEA DE K1ABC K1ABC K", 22, 800.0, lead=0.0)
    cut = int(0.75 * FS)                             # the stream begins in the middle of the first callsign
    e = Engine(FS, 7030000, (-5000, 5000))
    e.feed(x[cut:])
    e.decode_once()
    assert texts(e) == [["VE3NEA DE K1ABC K1ABC K"]]


def audio(engine, since, freq):
    import struct
    body = engine.audio(since, freq)
    start, n, fs = struct.unpack_from("<dII", body)
    return int(start), np.frombuffer(body, "<i2", offset=16).astype(float) / 32767, fs


@pytest.mark.parametrize("fs", [12000, 20250])
def test_audio_of_the_tuned_frequency(fs):
    from cwdecoder.live import AUDIO_LEVEL, passband
    x = stream("PARIS PARIS PARIS PARIS", 20, 1234.0, fs=fs, lead=2.0)
    e = Engine(fs, 7030000, passband(fs))
    assert audio(e, -1, 1234.0)[1].size == 0          # nothing received yet
    e.feed(x[:3 * fs])
    start, first, rate = audio(e, -1, 1234.0)
    assert rate == fs and 0.2 * fs < len(first) <= 0.25 * fs      # a new listener starts a quarter second back
    assert audio(e, start + len(first), 1234.0)[1].size == 0      # nothing new yet
    e.feed(x[3 * fs:5 * fs])
    nxt, second, _ = audio(e, start + len(first), 1234.0)
    assert nxt == start + len(first) and len(second) == fs        # at most a second per request
    # the two pieces are exactly what one request over the same samples gives: no step where they join
    _, whole, _ = audio(e, start, 1234.0)
    assert np.allclose(np.r_[first, second][:len(whole)], whole, atol=2e-4)
    # the signal comes out at the 600 Hz pitch, at a steady level whatever the receiver's gain
    spectrum = np.abs(np.fft.rfft(second * np.hanning(len(second))))
    assert abs(np.argmax(spectrum) * fs / len(second) - 600) < 3
    assert 0.5 * AUDIO_LEVEL < np.abs(second).max() <= 1.05 * AUDIO_LEVEL
    off = audio(e, start + len(first), 3000.0)[1]                 # tuned elsewhere: noise only, same loudness
    assert spectrum.max() > 5 * np.abs(np.fft.rfft(off * np.hanning(len(off)))).max()
    assert audio(e, 10 ** 9, 1234.0)[0] < e.total                 # a listener from before a dial change starts again


def test_layout_follows_the_sample_rate():
    from cwdecoder.kiwi import KiwiSource
    from cwdecoder.live import passband
    assert passband(12000) == (-5000.0, 5000.0)
    low, high = passband(20250)
    assert round(high) == 8438 and low == -high
    e = Engine(20250, 14030000, passband(20250))
    s = e.state()
    assert s["fs"] == 20250 and s["fHigh"] > 8400 and s["rows"] <= 600
    k = KiwiSource("example.invalid", 14030.0)
    sent = []
    k._ws, k.fs, k._send = object(), 20250, lambda ws, msg: sent.append(msg)
    k.retune(14040.0)
    assert sent == ["SET mod=iq low_cut=-8437 high_cut=8437 freq=14040.000"]


def test_kiwi_probe_reads_the_sample_rate_without_starting_a_stream():
    from cwdecoder.kiwi import KiwiError, KiwiSource

    class Socket:
        def __init__(self, frames):
            self.frames, self.sent, self.closed = list(frames), [], False

        def recv(self):
            return self.frames.pop(0)

        def send(self, msg):
            self.sent.append(msg)

        def close(self):
            self.closed = True

    k = KiwiSource("example.invalid", 7030.0)
    ws = Socket([b"MSG version_maj=1 version_min=700", b"MSG audio_rate=20250", b"MSG sample_rate=20249.61"])
    k._connect = lambda: ws
    assert k.probe() == 20250 and ws.closed
    assert ws.sent == ["SET AR OK in=20250 out=44100"]            # asked for the rate, set nothing up
    # the receiver is switched to another mode later: the stream is refused rather than misread
    ws = Socket([b"MSG audio_rate=12000", b"MSG sample_rate=11999.020338"])     # what a receiver really reports
    k._connect = lambda: ws
    with pytest.raises(KiwiError):
        next(k.blocks())
    assert ws.closed and k.fs == 12000


def test_the_last_minutes_can_be_saved_with_their_copy(tmp_path):
    from cwdecoder import wavio
    x = synth.mix([synth.tone("CQ DE N1MM N1MM K", 800, 22, FS, start=1.0)], FS, snr_db=20)
    iq = (x * 8000 * np.exp(0j)).astype(np.complex64)
    e = Engine(FS, 7030000, (-5000, 5000))
    for i in range(0, len(iq), 512):
        e.feed(iq[i:i + 512])
    e.decode_once()
    path, seconds = e.save(str(tmp_path), "test receiver")
    assert abs(seconds - len(iq) / FS) < 0.1 and wavio.guess_lo(path) == 7030000
    back, fs = wavio.load(path)
    assert fs == FS and len(back) == len(iq) and np.iscomplexobj(back)
    import json
    note = json.load(open(path[:-4] + ".json"))
    assert note["receiver"] == "test receiver" and any("N1MM" in t["text"] for tr in note["tracks"] for t in tr["tx"])


def test_public_receiver_list_is_read_and_searched():
    from cwdecoder import receivers
    entry = lambda name, url, gps, snr, users="1", offline="no", bands="0-30000000": (
        '{"name":"%s","url":"%s","gps":"%s","snr":"%s","users":"%s","users_max":"4","offline":"%s","status":"active",'
        '"bands":"%s","freq_offset":"0.000","loc":"x","antenna":"dipole"},' % (name, url, gps, snr, users, offline, bands))
    text = "// comment\nvar kiwisdr_com =\n[\n" + "\n".join([
        entry("Far <b>and</b> &lt;i&gt;strong&lt;/i&gt;", "http://far.example:8073", "(49.25, 6.55)", "44,41"),
        entry("Near and weak", "http://near.example:8074", "(42.3, -71.4)", "20,12", users="4"),
        entry("Switched off", "http://off.example:8073", "(42.3, -71.4)", "30,30", offline="yes"),
        entry("Web page only", "http://web.example:8073", "(42.3, -71.4)", "30,30").replace('"loc"', '"ext_api":"0","loc"'),
        entry("Long wave only", "http://lw.example:8073", "(42.3, -71.4)", "30,30", bands="0-500000"),
        entry("Proxied", "http://1234.proxy.kiwisdr.com", "(0, 0)", "25,25"),
        entry("No port", "http://plain.example", "(0, 0)", "1,1")]) + "\n]\n;\n"
    rs = [r for r in map(receivers.receiver, receivers.parse_list(text)) if r]
    assert [r["host"] for r in rs] == ["far.example", "near.example", "lw.example", "1234.proxy.kiwisdr.com", "plain.example"]
    assert rs[3]["port"] == 8073 and rs[3]["position"] is None and rs[4]["port"] == 80
    home = (42.4812, -71.2503)
    shown, matched = receivers.search(rs, khz=7030, home=home)
    assert matched == 4 and [r["name"] for r in shown] == ["Far and strong", "Proxied", "Near and weak", "No port"]   # by signal
    assert shown[2]["full"] and not shown[0]["full"] and shown[0]["snr"] == 41
    shown, _ = receivers.search(rs, khz=7030, home=home, nearest=True)
    assert [r["name"] for r in shown] == ["Near and weak", "Far and strong", "Proxied", "No port"] and shown[0]["km"] < 30
    assert receivers.search(rs, "STRONG far")[1] == 1


def test_another_receiver_replaces_the_engine_and_only_listed_ones_are_accepted(monkeypatch):
    from cwdecoder import kiwi, live

    class Source:
        def __init__(self, host, freq, port=8073, password="", gain=70):
            self.host, self.port, self.freq, self.password, self.closed = host, port, freq, password, False
            self.gain = gain
            self.description = host

        def probe(self, keep=False):
            return 20250 if self.host == "wide.example" else FS

        def blocks(self):
            while not self.closed:
                yield np.zeros(512, np.complex64)
            raise OSError("closed")

        def retune(self, khz):
            self.freq = khz

        def close(self):
            self.closed = True

        def set_gain(self, db):
            self.gain = db

    monkeypatch.setattr(kiwi, "KiwiSource", Source)
    first = Source("home.local", 7030.0)
    hub = live.Hub(Engine(FS, 7030000, (-5000, 5000)), first, password="secret")
    hub.directory.receivers = [{"name": "Wide", "host": "wide.example", "port": 8073}]
    hub.directory.fetched = time.time()
    with pytest.raises(ValueError):
        hub.switch("elsewhere.example", 8073)                # not on the list: no connection is made
    old = hub.engine
    hub.switch("wide.example", 8073)
    assert hub.engine is not old and hub.engine.fs == 20250 and hub.engine.lo == 7030000
    assert first.closed and hub.source.password == "" and hub.info()["receiver"]["name"] == "Wide"
    hub.set_gain(40)                                         # for this receiver; home keeps its own
    assert hub.source.gain == 40 and hub.info()["gain"] == 40
    with pytest.raises(ValueError):
        hub.set_gain(500)

    class Forbidden(Exception):
        status_code = 403
    assert "browsers only" in live.refusal(Forbidden("Handshake status 403 Forbidden " + "x" * 5000))
    assert len(live.refusal(OSError("y" * 5000))) < 130 and "does not answer" in live.refusal(TimeoutError())
    hub.switch("home.local", 8073)                           # the way back, with its password
    assert hub.source.gain == 70
    assert hub.source.password == "secret" and hub.engine.fs == FS and hub.info()["receiver"]["name"] is None
    hub.source.close()


def test_gain_follows_the_input_until_it_is_set_by_hand():
    class Source:
        host, port, gain = "home.local", 8073, 70

        def retune(self, khz):
            pass

        def set_gain(self, db):
            self.gain = db

    def block(db):                                           # a second of signal peaking `db` below full scale
        return np.full(FS, 32767 * 10 ** (db / 20) + 0j, np.complex64)

    from cwdecoder import live
    hub = live.Hub(Engine(FS, 7030000, (-5000, 5000)), Source())
    assert hub.info()["autoGain"]
    hub.level(block(-20), now=0)
    assert hub.source.gain == 70                             # room enough
    hub.level(block(-2), now=1)
    assert hub.source.gain == 59                             # near full scale: down at once, to 12 dB below
    hub.level(block(0), now=2)
    assert hub.source.gain == 59                             # still what was sent at the old gain
    hub.level(block(0), now=5)
    assert hub.source.gain == 35                             # cut off at full scale: a large step
    hub.level(block(-1), object(), now=10)
    assert hub.source.gain == 35                             # a block from a receiver that has been left
    for t in range(10, 600):
        hub.level(block(-70 + hub.source.gain - 35), now=t)  # the level follows the gain
    assert hub.source.gain == 70                             # quiet: up 6 dB a minute, to where it was set and no further
    hub.set_gain(30)                                         # chosen by someone: left alone from here on
    hub.level(block(-60), now=1000)
    hub.level(block(-60), now=2000)
    assert hub.source.gain == 30 and not hub.info()["autoGain"]
    hub.set_auto(True)
    hub.level(block(-1), now=3000)
    assert hub.source.gain == 19
    for t in range(3010, 4000):
        hub.level(block(-80), now=t)
    assert hub.source.gain == 30                             # not above the gain that was typed
