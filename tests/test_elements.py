import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cwdecoder import decode, elements, synth  # noqa: E402

FS = 6000
WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "cwdecoder", "elements.npz")
needs_weights = pytest.mark.skipif(not os.path.exists(WEIGHTS), reason="no trained network")


def _said(spans, n=160):
    """Probabilities that say `spans` [(first step, steps, kind)] and space elsewhere."""
    p = np.full((5, n), 0.01)
    p[elements.WORD] = 0.96
    for a, m, kind in spans:
        p[:, a:a + m] = 0.01
        p[kind, a:a + m] = 0.96
    return p


def test_features_are_eight_steps_to_the_unit_and_in_decibels_over_the_noise():
    fs, unit = 1000.0, 0.06
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(6000) + 1j * rng.standard_normal(6000)) / np.sqrt(2)
    y[2000:4000] += 30.0
    f = elements.features(y, fs, 1.0, unit)
    assert f.shape == (len(elements.CHANNELS), 800)
    assert abs(20 * f[0, 100:200].mean()) < 3                         # noise alone: about 0 dB
    assert 40 < 20 * f[0, 350:450].mean() < 50                        # the carrier, in a filter a unit long
    assert np.abs(f[3, 350:450]).max() < 0.05 < np.abs(f[3, 100:200]).mean()   # its phase holds still


def test_a_dash_with_a_dip_in_it_is_read_as_one_dash():
    whole = elements.marks(_said([(20, 24, elements.DASH), (52, 8, elements.DOT)]))
    assert [(int(a), n, d) for a, n, d in whole] == [(20, 24, True), (52, 8, False)]
    dipped = elements.marks(_said([(20, 10, elements.DASH), (30, 3, elements.ELEMENT), (33, 11, elements.DASH), (52, 8, elements.DOT)]))
    assert [(int(a), n, d) for a, n, d in dipped] == [(20, 24, True), (52, 8, False)]
    two_dots = elements.marks(_said([(20, 8, elements.DOT), (28, 8, elements.ELEMENT), (36, 8, elements.DOT)]))
    assert [(n, d) for _, n, d in two_dots] == [(8, False), (8, False)]


@needs_weights
def test_the_network_reads_clean_and_weak_signals_inside_the_decoder():
    net = elements.Elements.load(WEIGHTS)
    text = "CQ CQ TEST DE OH2XYZ OH2XYZ K N1MM 5NN 042 TU"
    for wpm, snr in ((18, 20), (32, 20), (18, -6)):
        x = synth.mix([synth.tone(text, 700, wpm, FS, start=0.5)], FS, snr_db=snr, rng=np.random.default_rng(1))
        got = decode(x, FS, elements=net)
        assert len(got) == 1 and got[0].text == text, (wpm, snr, [s.text for s in got])


@needs_weights
def test_the_network_holds_a_rippling_signal_together_at_the_right_speed():
    net = elements.Elements.load(WEIGHTS)
    text = "SPECIAL EVENT STATION WILL BE QRV FROM JUNE"
    sig = synth.fade(synth.tone(text, 700, 18, FS, start=0.5), FS, 15, 0.25)
    got = decode(synth.mix([sig], FS, snr_db=35, rng=np.random.default_rng(0)), FS, elements=net)
    assert [s.text for s in got] == [text] and abs(got[0].wpm - 18) < 1


@needs_weights
def test_the_network_finds_nothing_in_noise():
    net = elements.Elements.load(WEIGHTS)
    assert decode(np.random.default_rng(0).standard_normal(FS * 60) * 0.1, FS, elements=net) == []


@needs_weights
def test_a_dash_that_sags_half_way_is_not_two_dots():
    from scipy.ndimage import uniform_filter1d
    from cwdecoder import decoder
    net = elements.Elements.load(WEIGHTS)
    text = "SPECIAL EVENT STATION WILL BE QRV FROM JUNE TO MOTOR TOM"

    def sagging(n):                                 # 10 dB down for half of every 0.21 s
        t = np.arange(n) / FS
        return uniform_filter1d(np.where((t / 0.21) % 1 < 0.5, 1.0, 0.3), int(0.012 * FS)).astype(complex)

    x = synth.mix([synth.tone(text, 700, 18, FS, start=0.5, path=sagging)], FS, snr_db=35, rng=np.random.default_rng(1))
    assert [s.text for s in decode(x, FS, elements=net)] == [text]
    kept, decoder.NET_FILLED = decoder.NET_FILLED, np.inf
    try:
        # the network alone takes the step for a space (with a word list the thresholds' words would cover for it)
        assert [s.text for s in decode(x, FS, lexicon=None, elements=net)] != [text]
    finally:
        decoder.NET_FILLED = kept


@needs_weights
def test_a_hand_key_is_left_to_the_thresholds():
    net = elements.Elements.load(WEIGHTS)
    text = "CQ CQ DE OH2XYZ OH2XYZ K THE RIG HERE IS A KX3 AND THE ANT IS A DIPOLE"
    for wpm, snr in ((20, 0), (30, 5)):
        sig = synth.tone(text, 700, wpm, FS, start=0.5, jitter=0.15, rng=np.random.default_rng(3))
        x = synth.mix([sig], FS, snr_db=snr, rng=np.random.default_rng(1))
        assert [s.text for s in decode(x, FS, elements=net)] == [s.text for s in decode(x, FS)]


def test_the_plainer_words_of_two_readings_are_taken_stretch_by_stretch():
    from cwdecoder.decoder import _best_of
    from cwdecoder.lexicon import Lexicon
    lex = Lexicon(calls={"K4WJ"})
    mine, when = "HE WASU PILOT K4WJ DE K6XK", [0.0, 1.0, 3.0, 5.0, 6.0, 7.0]
    other, then = "HE WAS A PILOT K4RJ DE K6XK", [0.0, 1.02, 2.1, 3.01, 5.0, 6.01, 7.0]
    text, times = _best_of(mine, when, other, then, lex, frozenset(), 0.06)
    assert text == "HE WAS A PILOT K4WJ DE K6XK"          # plain words from the other, the known callsign kept
    assert times == [0.0, 1.02, 2.1, 3.0, 5.0, 6.0, 7.0]
    assert _best_of("VIF 5NN", [0.0, 1.0], "VXF 5NN", [0.0, 1.0], lex, frozenset(), 0.06)[0] == "VIF 5NN"
