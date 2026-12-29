import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, decoder, synth  # noqa: E402

FS = 6000


def nearest(signals, freq):
    return min(signals, key=lambda s: abs(s.freq - freq))


@pytest.mark.parametrize("wpm", [12, 20, 30, 40])
def test_clean_single_signal(wpm):
    text = "CQ TEST DE OH2XYZ OH2XYZ K"
    x = synth.mix([synth.tone(text, 650, wpm, FS, start=0.3)], FS, snr_db=15)
    got = decode(x, FS)
    assert len(got) == 1
    s = got[0]
    assert s.text == text
    assert abs(s.freq - 650) < 15
    assert abs(s.wpm - wpm) < 0.1 * wpm
    assert abs(s.snr_db - 15) < 3
    assert s.callsigns == ["OH2XYZ"]


def test_noise_only_gives_nothing():
    x = np.random.default_rng(5).standard_normal(FS * 30)
    assert decode(x, FS) == []


def test_several_signals_at_once():
    stations = [
        (400, 18, "CQ CQ DE DL1ABC DL1ABC K", 0.2, 1.0),
        (750, 32, "TEST N1MM N1MM TEST N1MM", 1.0, 0.3),
        (1300, 25, "W7RN/6 599 042 TU W7RN/6", 0.0, 0.1),
        (2100, 22, "VE3NEA DE JA1ZZZ 5NN 73", 2.0, 0.5),
    ]
    sigs = [synth.tone(t, f, w, FS, start=st, amp=a) for f, w, t, st, a in stations]
    x = synth.mix(sigs, FS, snr_db=30)
    got = decode(x, FS)
    assert len(got) == len(stations)
    for f, w, t, st, a in stations:
        s = nearest(got, f)
        assert s.text == t
        assert abs(s.wpm - w) < 0.1 * w


def test_two_transmissions_at_different_speeds():
    a = synth.tone("CQ DE OH2XYZ K", 700, 18, FS)
    b = synth.tone("OH2XYZ DE SM5ABC 599", 700, 30, FS, start=len(a) / FS + 2.0)
    got = decode(synth.mix([a, b], FS, snr_db=15), FS)
    assert len(got) == 1
    txs = got[0].transmissions
    assert [t.text for t in txs] == ["CQ DE OH2XYZ K", "OH2XYZ DE SM5ABC 599"]
    assert abs(txs[0].wpm - 18) < 2 and abs(txs[1].wpm - 30) < 3
    assert got[0].callsigns == ["OH2XYZ", "SM5ABC"]


def test_iq_input_resolves_both_sides_of_lo():
    fs = 48000
    rng = np.random.default_rng(2)
    n = fs * 12
    t = np.arange(n) / fs
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05
    for f, text in ((-9000.0, "CQ DE K1ABC K1ABC"), (14500.0, "TEST G4XYZ G4XYZ")):
        env = synth.keying(text, 24, fs)
        x[:len(env)] += env * np.exp(2j * np.pi * f * t[:len(env)])
    got = decode(x, fs)
    assert len(got) == 2
    assert nearest(got, -9000).text == "CQ DE K1ABC K1ABC"
    assert nearest(got, 14500).text == "TEST G4XYZ G4XYZ"
    assert abs(nearest(got, -9000).freq + 9000) < 15


@pytest.mark.parametrize("wpm,snr", [(20, -6), (34, -4), (40, -3), (50, -3)])
def test_weak_signal(wpm, snr):
    text = "CQ TEST DE OH2XYZ OH2XYZ N1MM 599 K"
    x = synth.mix([synth.tone(text, 1500, wpm, FS, start=0.5)], FS, snr_db=snr)
    got = decode(x, FS)
    assert len(got) == 1
    assert got[0].text == text
    assert abs(got[0].wpm - wpm) < 0.1 * wpm


def test_glued_procedural_words_are_split():
    from cwdecoder.decoder import split_glued
    assert split_glued("CQCQSES DEK2P BK") == "CQ CQ SES DE K2P BK"
    assert split_glued("RRRTUKI0ER") == "RRRTUKI0ER"            # only a leading word is split off
    assert split_glued("TUKI0ER 5NN") == "TU KI0ER 5NN"
    assert split_glued("VE3MM TU5NNON") == "VE3MM TU 5NN ON"        # a report with the province run on
    assert split_glued("5NNQC TU5NN 5NNT TU5NNT") == "5NN QC TU 5NN 5NNT TU 5NNT"
    assert split_glued("DE1 CQD DEAR TUNE") == "DE1 CQD DEAR TUNE"   # ordinary words are left alone
    # a CQ sent as one word with what it is for and the callsign
    assert split_glued("CQRACKA8JBK CQSSTW0GAS") == "CQ RAC KA8JBK CQ SST W0GAS"
    assert split_glued("CQRACDEVE3RHQVE3RHQK") == "CQ RAC DE VE3RHQ VE3RHQ K"
    assert split_glued("CQNSTWA8RCNWA8RCNK DEK8YK8YK") == "CQ NST WA8RCN WA8RCN K DE K8Y K8Y K"   # a callsign sent twice
    assert split_glued("CQRAXKA8JBK CQRACK") == "CQRAXKA8JBK CQRACK"            # RAX is not known, nor is the callsign,
    assert split_glued("CQRAXKA8JBK", calls={"KA8JBK"}) == "CQ RAX KA8JBK"      # unless it is
    assert split_glued("5NN5NN TUTU 599599 HIHI") == "5NN5NN TUTU 599599 HIHI"
    # a sign-off sent as one word
    assert split_glued("INA LILWHILEHEEBTUWB0GKHDEK4UX") == "INA LILWHILEHEEBTU WB0GKH DE K4UX"
    assert split_glued("TUK6XKDEK4WJ K") == "TU K6XK DE K4WJ K"
    # a state sent straight after the call area
    assert split_glued("CQ W1AW/5LA W1AW/7WA K") == "CQ W1AW/5 LA W1AW/7 WA K"
    assert split_glued("W1AW/5LA", times=[1.5]) == ("W1AW/5 LA", [1.5, 1.5])
    assert split_glued("OH2XYZ/4XZ W1AW/P W1AW/QRP") == "OH2XYZ/4XZ W1AW/P W1AW/QRP"
    assert split_glued("RRDEK4UXSOLIDZTCH") == "RRDEK4UXSOLIDZTCH"         # where the callsign ends is not known,
    assert split_glued("RRDEK4UXSOLIDZTCH", calls={"K4UX"}) == "RR DE K4UX SOLIDZTCH"     # unless the callsign is
    assert split_glued("MADE CODE5NN INSIDE3A") == "MADE CODE5NN INSIDE3A"
    assert split_glued("A BDEK4UX", [1.0, 2.0]) == ("A B DE K4UX", [1.0, 2.0, 2.0, 2.0])


def test_unreadable_transmissions_are_rejected():
    from cwdecoder.decoder import is_readable
    assert is_readable("CQ SST N7US", 0.05, 17.0)
    assert is_readable("TU J*HN WI 73", 0.13, 0.7)
    assert not is_readable("TST TIM S M T T E TT T O U", 0.05, -0.8)    # broken into single letters
    assert not is_readable("E EI CIK SST NEA", 0.24, -1.9)             # ragged timing
    assert not is_readable("T*4WW", 0.10, 3.0)                         # too many non-characters
    assert not is_readable("73 EE", 0.10, -7.8)                        # short and weak
    assert not is_readable("ES SR DOING FB", 0.10, -9.0)               # below the floor
    assert not is_readable("EHSEIHE SIEEHS SIESIIIEEHS", 0.07, 5.0)    # no dash among them      
    assert is_readable("THIS SEEMS HIGH", 0.07, 5.0)                   # plain words that happen to be nearly all dots
    assert is_readable("HI HI", 0.07, 5.0)


def test_signal_at_the_centre_of_an_iq_stream():
    """Tuning the receiver onto a station puts it at 0 Hz."""
    import numpy as np
    from cwdecoder import decode
    from cwdecoder.synth import keying
    fs = 12000
    rng = np.random.default_rng(3)
    k = keying("CQ CQ DE K2P K2P K", 20, fs)
    x = np.r_[np.zeros(fs), k, np.zeros(fs)].astype(np.complex64) * np.exp(2j * np.pi * 12 / fs * np.arange(len(k) + 2 * fs))
    x += 0.05 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    sigs = decode(x, fs)
    assert any("K2P" in s.text for s in sigs), [s.text for s in sigs]


def test_letters_run_together_are_separated():
    """VE1EM sent with V and E too close: `...-.` is not a character."""
    import numpy as np
    from cwdecoder.decoder import decode_runs
    u = 0.07
    seq = []                                   # (mark, following space) in units
    def letter(code, after):
        for n, c in enumerate(code):
            seq.append((1 if c == "." else 3, 1 if n < len(code) - 1 else after))
    for word in (("...-", 1.7), (".", 2.8), (".----", 3), (".", 3), ("--", 7)) * 3:
        letter(*word)
    lens = np.array([v for pair in seq for v in pair]) * u
    vals = np.array([True, False] * len(seq))
    assert decode_runs(lens, vals, None) == "VE1EM VE1EM VE1EM"


def test_word_gap_follows_the_operator():
    import numpy as np
    from cwdecoder.decoder import word_gap
    u = 0.055
    # stretched letter spacing of a traffic handler: WB3FT, no word gap inside
    stretched = np.array([1, 1, 1, 1, 5.6, 1, 1, 1, 8.1, 1, 1, 1, 7.5, 1, 1, 7.8, 5.8]) * u
    assert word_gap(stretched, 2 * u, u) > stretched.max()
    # ordinary sending: letters near 3 units, words near 7
    plain = np.array([1] * 20 + [3, 3.2, 2.8, 3.1, 3.4, 2.9, 3, 7, 6.5, 7.4]) * u
    assert 3.4 * u < word_gap(plain, 2 * u, u) < 6.5 * u


def _runs(words, u, letter=3.0, word=7.0, tweak=None):
    """Run lengths for `words` keyed with unit `u`.

    `tweak` maps (word, letter) to the space after that letter, in units.
    Returns (lengths, key-down flags, {(word, letter): index of its first mark}).
    """
    import numpy as np
    from cwdecoder.morse import CODE
    lens, at = [], {}
    for w, text in enumerate(words):
        for n, ch in enumerate(text):
            at[w, n] = len(lens)
            for k, c in enumerate(CODE[ch]):
                lens += [1 if c == "." else 3, 1]
            lens[-1] = (tweak or {}).get((w, n), word if n == len(text) - 1 else letter)
    return np.array(lens) * u, np.array([True, False] * (len(lens) // 2)), at


def test_doubtful_spaces_are_settled_by_what_reads_best():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    words = "HAPPY HOLIDAYS ES HAPPY NEW YEAR DE K2P K2P BK".split()
    # a hesitation inside HOLIDAYS, and K2P BK run nearly together: both spaces sit near the word boundary
    lens, vals, _ = _runs(words, 0.055, tweak={(1, 2): 5.2, (8, 2): 4.2})
    assert decode_runs(lens, vals, None) == "HAPPY HOL IDAYS ES HAPPY NEW YEAR DE K2P K2PBK"
    assert decode_runs(lens, vals, None, Lexicon()) == " ".join(words)
    # the word times follow the final reading
    text, times = decode_runs(lens, vals, None, Lexicon(), with_times=True)
    assert len(times) == len(words) and times == sorted(times) and times[0] == 0.0


def test_words_run_together_are_divided_where_the_words_are():
    import numpy as np
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    words = "HOPE U HAVE A GREAT FAMILY VISIT BT WE GOT THE YARD WORK DONE THIS WEEK ES NOW RELAX MOST OF THE DAY".split()
    # letter spaces from 2.5 to 3.7 units, and word spaces of 3.9 to 4.3: no boundary separates them
    rng = np.random.default_rng(3)
    tweak = {}
    for w, word in enumerate(words):
        for n in range(len(word)):
            tweak[w, n] = rng.uniform(3.9, 4.3) if n == len(word) - 1 else rng.uniform(2.5, 3.7)
    lens, vals, _ = _runs(words, 0.055, tweak=tweak)
    assert len(decode_runs(lens, vals, None).split()) < len(words) / 2
    assert decode_runs(lens, vals, None, Lexicon()) == " ".join(words)
    text, times = decode_runs(lens, vals, None, Lexicon(), with_times=True)
    assert len(times) == len(words) and times == sorted(times)


def test_even_sending_is_not_divided_inside_its_words():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    # NOTABLE, BEGONE and CARPET are not in the word lists; NOT ABLE, BE GONE and CAR PET are
    words = "A NOTABLE DAY ES THE CARPET IS BEGONE NOW SO WE HAVE A NOTABLE CARPET ES A FINE DAY".split()
    lens, vals, _ = _runs(words, 0.055)
    assert decode_runs(lens, vals, None, Lexicon()) == " ".join(words)
    # nor where the word spaces are short but the letter spaces are all alike
    lens, vals, _ = _runs(words, 0.055, word=5.0)
    assert decode_runs(lens, vals, None, Lexicon()) == " ".join(words)


def test_doubtful_marks_are_settled_by_known_callsigns_and_repeats():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    words = "CQ CQ DE N7US N7US N7US K".split()
    lens, vals, at = _runs(words, 0.06)
    lens[at[5, 3] + 4] = 0.125                  # the last dot of the last S dragged out: just a dash
    assert decode_runs(lens, vals, None).split()[5] == "N7UU"
    assert decode_runs(lens, vals, None, Lexicon()).split()[5] == "N7US"           # the call is repeated
    lens, vals, at = _runs(["TU", "WB3FT", "5NN"], 0.06)
    lens[at[1, 1] + 6] = 0.125                  # B (-...) with its last dot dragged out: X
    assert decode_runs(lens, vals, None).split()[1] == "WX3FT"
    assert decode_runs(lens, vals, None, Lexicon()).split()[1] == "WX3FT"          # nothing to go by
    assert decode_runs(lens, vals, None, Lexicon({"WB3FT"})).split()[1] == "WB3FT"  # a known callsign


def test_clean_keying_is_never_reinterpreted():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    # NER and HOL are not words, NEW and the callsign N1MM are: nothing is in doubt, so nothing changes
    words = "NER HOL N1MN K8KDE".split()
    lens, vals, _ = _runs(words, 0.05)
    assert decode_runs(lens, vals, None, Lexicon({"N1MM", "K8KD"})) == " ".join(words)


def test_short_transmission_borrows_spacing_from_a_longer_one():
    import numpy as np
    from cwdecoder import decode, synth
    from cwdecoder.decoder import Hint
    fs = 6000
    # this operator leaves more than 6 units between letters and 12 between words
    def keyed(text, start):
        lens, vals, _ = _runs(text.split(), 1.2 / 22, letter=6.5, word=12.0)
        env = np.concatenate([np.full(int(round(l * fs)), float(v)) for l, v in zip(lens, vals)])
        t = np.arange(len(env)) / fs
        return np.r_[np.zeros(int(start * fs)), env * np.cos(2 * np.pi * 700 * t)]
    long_ = synth.mix([keyed("CQ CQ CQ DE WB3FT WB3FT WB3FT K", 0.5)], fs, snr_db=20)
    first = decode(long_, fs)[0]
    assert first.text == "CQ CQ CQ DE WB3FT WB3FT WB3FT K"
    short = synth.mix([keyed("TU K", 0.5)], fs, snr_db=20)
    assert decode(short, fs, lexicon=None)[0].text != "TU K"       # by its timing alone: too few spaces to tell them apart
    hint = Hint(first.freq, [t.profile for t in first.transmissions])
    assert decode(short, fs, hints=[hint])[0].text == "TU K"


@pytest.mark.parametrize("fs", [20250, 48000])
def test_wider_iq_streams(fs):
    """A KiwiSDR in its three-channel mode delivers 20.25 kHz; other receivers more."""
    rng = np.random.default_rng(3)
    stations = [(-0.4 * fs, 18, "CQ CQ DE DL1ABC DL1ABC K"), (40.0, 24, "CQ SST K8KD K8KD"),
                (0.38 * fs, 28, "VE3NEA DE JA1ZZZ 5NN 73")]
    n = 25 * fs
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05 * np.sqrt(fs / 12000)
    for f, wpm, text in stations:
        env = synth.keying(text, wpm, fs)
        x[fs:fs + len(env)] += env * np.exp(2j * np.pi * f * np.arange(len(env)) / fs)
    got = decode(x, fs)
    assert len(got) == len(stations)
    for f, wpm, text in stations:
        s = nearest(got, f)
        assert s.text == text and abs(s.freq - f) < 15 and abs(s.wpm - wpm) < 0.1 * wpm


def test_elements_that_fade_along_their_length_hold_together():
    # 10 dB down and back three times a second: part of every dash is well
    # below the rest of it, while the gaps stay empty
    text = "THE LARGEST SOLAR FLARE OF THE PERIOD CAME FROM JUST BEYOND THE WEST LIMB"
    for seed in range(2):
        sig = synth.fade(synth.tone(text, 650, 18, FS, start=0.5), FS, 10, 0.31, phase=seed)
        got = decode(synth.mix([sig], FS, snr_db=30, rng=np.random.default_rng(seed)), FS)
        assert len(got) == 1 and got[0].text == text


def test_lower_threshold_stays_above_what_the_filter_leaves_in_a_gap():
    from cwdecoder.decoder import GAP_MARGIN, KEY_LEVEL, KEY_LEVEL_STRONG, gap_floor
    slow, fast = gap_floor(1000.0, 1.2 / 18), gap_floor(1000.0, 1.2 / 40)
    assert GAP_MARGIN * slow < KEY_LEVEL_STRONG          # at 18 WPM the gaps are empty: the low threshold applies in full
    assert GAP_MARGIN * fast > KEY_LEVEL                 # at 40 WPM they are not: it is not used at all
    assert slow < gap_floor(1000.0, 1.2 / 25) < fast


def test_word_gap_is_found_despite_stray_spaces():
    from cwdecoder.decoder import word_gap
    rng = np.random.default_rng(4)
    u = 0.067
    letters, words = 2.8 * u * (1 + 0.02 * rng.standard_normal(800)), 6.3 * u * (1 + 0.015 * rng.standard_normal(180))
    strays = u * rng.uniform(3.4, 5.8, 25)                # fading stretched a few letter spaces, cut a few word spaces
    pauses = np.full(30, 14 * u)                           # and the sender pauses after every sentence
    gap = word_gap(np.concatenate([letters, words, strays, pauses]), 2 * u, u)
    assert 3.4 * u < gap < 5.8 * u                         # not between the words and the pauses


def test_wait_sign_is_copied():
    text = "MODELING IS ONGOING. <AS> QST DE W1AW = THERE WAS"
    got = decode(synth.mix([synth.tone(text, 700, 18, FS, start=0.5)], FS, snr_db=20, rng=np.random.default_rng(1)), FS)
    assert got[0].text == text


def test_fading_elements_hold_together_at_speed():
    # at 30 WPM the usual filter leaves a third of the level in a gap; the
    # short filter a strong signal gets leaves nothing, and a low threshold with it
    text = "THE LARGEST SOLAR FLARE OF THE PERIOD CAME FROM JUST BEYOND THE WEST LIMB"
    for seed in range(2):
        sig = synth.fade(synth.tone(text, 650, 30, FS, start=0.5), FS, 10, 0.31, phase=seed)
        got = decode(synth.mix([sig], FS, snr_db=30, rng=np.random.default_rng(seed)), FS)
        assert len(got) == 1 and got[0].text == text


def test_a_carrier_in_the_gaps_is_not_keyed():
    # something steady on the frequency, 16 dB below the signal, which comes and goes
    text = "NCCC SPRINT, WEEKLY RTTY TEST, K1USN SLOW SPEED TEST, UFT QRP CONTEST"
    sig = synth.tone(text, 650, 18, FS, start=0.5)
    t = np.arange(len(sig)) / FS
    swell = np.clip(1.5 - np.abs(t - t[-1] / 2) / (t[-1] / 4), 0, 1)         # absent at both ends
    carrier = 0.16 * swell * np.cos(2 * np.pi * 650.6 * t + 1.0)
    got = decode(synth.mix([sig, carrier], FS, snr_db=30, rng=np.random.default_rng(2)), FS)
    assert len(got) == 1 and got[0].text == text


from cwdecoder.decoder import decode_runs  # noqa: E402


def _steady_runs(text, u=0.06):
    from cwdecoder.morse import CODE
    lens, vals = [], []
    for word in text.split():
        for ch in word:
            for el in CODE[ch]:
                lens += [u if el == "." else 3 * u, u]; vals += [True, False]
            lens[-1] = 3 * u
        lens[-1] = 7 * u
    return np.array(lens[:-1]), np.array(vals[:-1])


def test_a_dash_that_lost_its_end_in_a_fade_is_given_it_back():
    text = "SOLAR ACTIVITY WAS AT LOW LEVELS WITH A CHANCE FOR AN ISOLATED FLARE"
    lens, vals = _steady_runs(text)
    u, at = 0.06, int(np.flatnonzero(vals & (lens > 0.15))[7])     # a dash: its last 1.5 units fade
    lens[at] -= 1.5 * u; lens[at + 1] += 1.5 * u
    nothing = (np.zeros(len(lens)), np.zeros(len(lens)))
    assert decode_runs(lens, vals, None, faint=nothing) != text      # timing alone: could be a stretched dot
    lead = np.zeros(len(lens)); lead[at + 1] = 1.4 * u               # the signal was still there, faintly
    assert decode_runs(lens, vals, None, faint=(lead, np.zeros(len(lens)))) == text


def test_a_dash_cut_in_two_by_a_dip_is_joined():
    text = "SOLAR ACTIVITY WAS AT LOW LEVELS WITH A CHANCE FOR AN ISOLATED FLARE"
    lens, vals = _steady_runs(text)
    u, at = 0.06, int(np.flatnonzero(vals & (lens > 0.15))[4])
    cut = lambda dip: (np.r_[lens[:at], 1.3 * u, dip, 1.7 * u - dip, lens[at + 1:]], np.r_[vals[:at], True, False, True, vals[at + 1:]])
    l2, v2 = cut(0.4 * u)
    lead = np.zeros(len(l2)); lead[at + 1] = l2[at + 1]              # never empty
    assert decode_runs(l2, v2, None, faint=(lead, lead)) == text
    assert decode_runs(l2, v2, None, faint=(np.zeros(len(l2)), np.zeros(len(l2)))) != text   # an empty gap stays a gap


def _spaced(text, fs, wpm=15, letter_s=0.55, word_s=1.3, freq=700.0):
    """Code for learners: letters at `wpm`, with long pauses between them and longer ones between words."""
    parts, at = [], 0.5
    for word in text.split():
        for ch in word:
            parts.append(synth.tone(ch, freq, wpm, fs, start=at))
            at = len(parts[-1]) / fs + letter_s
        at += word_s - letter_s
    return parts


def test_slow_code_is_not_cut_into_words_and_its_short_words_are_kept():
    fs = 8000
    text = "FOR STATIONS USING WIRE ANTENNAS I SUGGEST HALF OF A MILE UP TO 1 MILE"
    signals = decode(synth.mix(_spaced(text, fs), fs, snr_db=20), fs)
    assert len(signals) == 1 and [t.text for t in signals[0].transmissions] == [text]
    # every letter on its own, as at five words a minute
    signals = decode(synth.mix(_spaced("THE LETTER K MEANS END OF MY MESSAGE", fs, letter_s=1.46, word_s=3.46), fs, snr_db=20), fs)
    assert [t.text for t in signals[0].transmissions] == ["THE LETTER K MEANS END OF MY MESSAGE"]
    # a line of a few words: the silence around it is not one of its pauses
    signals = decode(synth.mix(_spaced("NOW 5 WPM", fs, letter_s=1.46, word_s=3.46), fs, snr_db=20), fs)
    assert [t.text for t in signals[0].transmissions] == ["NOW 5 WPM"]


def _band_noise(n, fs, lo, hi, seed=1):
    """Noise between two frequencies, of unit RMS."""
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spectrum[(f < lo) | (f > hi)] = 0
    noise = np.fft.irfft(spectrum, n)
    return noise / noise.std()


def test_slow_code_stays_one_row_through_interference():
    fs = 8000
    text = ("THE FINAL RUN OF THE YEAR WILL BE SENT ON MONDAY AT TEN IN THE EVENING "
            "AND THE SPEEDS WILL RUN FROM TEN TO FORTY")
    x = synth.mix(_spaced(text, fs), fs, snr_db=20)
    n = 10 * fs                      # ten seconds of noise around the signal's frequency, as strong as it
    x[30 * fs:30 * fs + n] += 0.7 * _band_noise(n, fs, 500, 900)
    texts = [t.text for s in decode(x, fs) for t in s.transmissions]
    assert len(texts) == 1
    assert texts[0].startswith("THE FINAL RUN OF THE ")
    assert texts[0].endswith(" BE SENT ON MONDAY AT TEN IN THE EVENING AND THE SPEEDS WILL RUN FROM TEN TO FORTY")


def test_slow_code_is_joined_in_halves_when_it_cannot_be_read_as_a_whole():
    words = "THE FINAL RUN OF THE YEAR WILL BE SENT ON MONDAY".split()
    profile = decoder.Profile(unit=0.08, char_gap=0.5, word_gap=1.2, marks=20, letter=0.55)
    pieces = [[3000 * i + (500 if i >= 5 else 0), 1500, decoder.Transmission(0.0, 15.0, w, 0.05, 20.0, 1.5, [], profile)]
              for i, w in enumerate(words)]

    def decode_span(s, l):           # nothing can be read across the long pause after the fifth word
        inside = [p[2].text for p in pieces if s <= p[0] and p[0] + p[1] <= s + l]
        if "THE" in inside[1:] and "YEAR" in inside:
            return None
        return decoder.Transmission(0.0, 15.0, " ".join(inside), 0.05, 20.0, l / 1000, [], profile)

    out = decoder._join_slow(pieces, 1000, 0.001, decode_span)
    assert [tx.text for _, _, tx in out] == ["THE FINAL RUN OF THE", "YEAR WILL BE SENT ON MONDAY"]


def test_interference_in_the_pauses_of_a_strong_signal_is_not_keyed():
    fs = 8000
    call = "CQ CQ DE W1AW W1AW"
    parts, at = [], 0.5
    for _ in range(6):
        parts.append(synth.tone(call, 700.0, 18, fs, start=at))
        at = len(parts[-1]) / fs + 3.0
    x = synth.mix(parts, fs, snr_db=30)
    n = len(x) - 20 * fs             # noise 20 dB below the signal, from ten seconds in to ten from the end
    x[10 * fs:10 * fs + n] += 0.07 * _band_noise(n, fs, 450, 950)
    signals = decode(x, fs)
    assert [t.text for s in signals for t in s.transmissions] == [call] * 6


def test_two_stations_taking_turns_are_not_joined():
    fs = 8000
    a = synth.tone("W1AW", 700, 25, fs, start=0.5)
    b = synth.tone("K2EAG", 700, 25, fs, start=len(a) / fs + 1.6)
    c = synth.tone("N4XYZ", 700, 25, fs, start=len(b) / fs + 1.6)
    signals = decode(synth.mix([a, b, c], fs, snr_db=20), fs)
    assert [t.text for t in signals[0].transmissions] == ["W1AW", "K2EAG", "N4XYZ"]


def test_a_fading_path_has_unit_power_and_rayleigh_nulls():
    fs = 200.0
    p = np.abs(synth.fading(fs, 1.0, rng=np.random.default_rng(0))(int(600 * fs))) ** 2
    assert abs(p.mean() - 1) < 0.01
    assert 0.07 < (p < 0.1).mean() < 0.13          # 10 dB down a tenth of the time
    steady = np.abs(synth.fading(fs, 1.0, steady_db=6, rng=np.random.default_rng(0))(int(600 * fs))) ** 2
    assert abs(steady.mean() - 1) < 0.1 and (steady < 0.1).mean() < 0.02


def test_a_faded_tone_follows_the_path_and_static_comes_in_bursts():
    path = synth.fading(FS, 2.0, rng=np.random.default_rng(1))
    sig = synth.tone("TEST TEST", 700, 20, FS, path=path)
    plain = synth.tone("TEST TEST", 700, 20, FS)
    assert len(sig) == len(plain) and not np.allclose(sig, plain)
    assert not synth.static(FS, FS, 0.0, 20).any()
    s = synth.static(60 * FS, FS, 2.0, 20, rng=np.random.default_rng(2))
    assert 0.005 < (s != 0).mean() < 0.2 and np.abs(s).max() > 5


def test_both_sides_of_a_contact_are_read_when_they_are_30_hz_apart():
    # the weaker one answers 30 Hz off: one signal to the filter bank, and the stronger one sets the carrier
    first = "W1ABC DE K2XYZ GM OM TNX FER CALL UR RST 579 579 NAME BOB BOB HW? BK"
    second = "K2XYZ DE W1ABC R R TNX BOB UR 559 559 NAME JIM JIM QTH BOSTON BK"
    a = synth.tone(first, 700, 22, FS, start=0.5)
    b = synth.tone(second, 730, 22, FS, start=len(a) / FS + 1.5, amp=0.25)
    a = np.r_[a, np.zeros(len(b) - len(a))]
    got = decode(synth.mix([a, b], FS, snr_db=20, rng=np.random.default_rng(4)), FS)
    assert len(got) == 1
    assert [t.text for t in got[0].transmissions] == [first, second]


def _errors_in_fading(monkeypatch, fading_db, path):
    from cwdecoder import score
    monkeypatch.setattr(decoder, "FADING_DB", fading_db)
    text = ("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG AND RUNS BACK HOME BEFORE SUNSET ON THE EIGHTY METER BAND " * 2).strip()
    errors = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        sig = synth.tone(text, 650, 18, FS, start=0.5, path=path(rng))
        got = decode(synth.mix([sig], FS, snr_db=10, rng=rng), FS)
        errors += score.align(text, " ".join(t.text for t in got[0].transmissions) if got else "").errors
    return errors


def test_fading_that_the_dashes_show_lowers_the_thresholds(monkeypatch):
    # a path that fades at random, a few times a second: single elements drop 20 dB between sound
    # ones, on a signal not strong enough for each element to be judged by its neighbours as it is
    scattered = lambda rng: synth.fading(FS, 1.0, rng=rng)
    with_it = _errors_in_fading(monkeypatch, (5.0, 9.0), scattered)
    without = _errors_in_fading(monkeypatch, (99.0, 100.0), scattered)
    assert with_it < 0.85 * without


def test_a_steady_signal_is_read_as_before(monkeypatch):
    steady = lambda rng: None
    assert _errors_in_fading(monkeypatch, (5.0, 9.0), steady) == _errors_in_fading(monkeypatch, (99.0, 100.0), steady) == 0


def _faded(words, u, damage):
    """`_runs` with elements lost as in a fade. `damage` maps (word, letter, element) to what
    happened to it: "gone", "start" (a dash that lost two units at its start) or "cut" (in two)."""
    lens, vals, at = _runs(words, u)
    lens, vals = list(lens), list(vals)
    for (w, n, k), what in sorted(damage.items(), reverse=True):
        i = at[w, n] + 2 * k
        if what == "gone":
            lens[i - 1:i + 2] = [lens[i - 1] + lens[i] + lens[i + 1]]
            vals[i - 1:i + 2] = [False]
        elif what == "start":
            lens[i - 1], lens[i] = lens[i - 1] + 2 * u, u
        else:
            lens[i:i + 1] = [u, u, u]
            vals[i:i + 1] = [True, False, True]
    lens = np.array(lens)
    return lens, np.array(vals), (np.array([0.0, lens.sum()]), np.array([1.0, 1.0]))


def test_elements_that_a_fade_took_are_given_back_where_words_come_of_it():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    words = "THE WEATHER WAS GOOD BEFORE THE EVENING ABOUT AN HOUR AGO".split()
    # the second dot of the F, the start of the first dash of the O in ABOUT, the middle dash of the first O in GOOD
    lens, vals, deep = _faded(words, 0.067, {(4, 2, 1): "gone", (7, 2, 0): "start", (3, 1, 1): "cut"})
    assert decode_runs(lens, vals, None, Lexicon()) == "THE WEATHER WAS GXOD BEENORE THE EVENING AB WUT AN HOUR AGO"
    assert decode_runs(lens, vals, None, Lexicon(), deep=deep) == " ".join(words)
    text, times = decode_runs(lens, vals, None, Lexicon(), with_times=True, deep=deep)
    sound = decode_runs(*_runs(words, 0.067)[:2], None, Lexicon(), with_times=True)[1]
    assert text == " ".join(words) and np.allclose(times, sound, atol=0.2)      # a word begins where it began


def test_sound_words_that_are_in_no_list_are_left_alone_in_fading():
    from cwdecoder.decoder import decode_runs
    from cwdecoder.lexicon import Lexicon
    # MASS is one dash cut in two away from MANS, QTHR a dot lost away from nothing: neither is touched
    words = "THE WEATHER WAS GOOD A CORONAL MASS EJECTION CAME BEFORE THE EVENING GPS QTHR".split()
    lens, vals, deep = _faded(words, 0.067, {})
    assert decode_runs(lens, vals, None, Lexicon(), deep=deep) == " ".join(words)


def test_a_faint_dot_that_the_network_finds_alone_in_a_pause_is_not_taken():
    from cwdecoder.decoder import _sent
    # steps: a dash, a dot, then a dot alone in a pause, then a dot and a dash; 8 steps to the unit
    found = [(0, 24, True), (32, 8, False), (120, 8, False), (200, 8, False), (216, 24, True)]
    noise = [1.0] * 5
    assert _sent(found, [20.0, 18.0, 2.0, 19.0, 21.0], noise) == [True, True, False, True, True]
    # as strong as the rest, or with everything around it as weak, it stays
    assert all(_sent(found, [20.0, 18.0, 15.0, 19.0, 21.0], noise))
    assert all(_sent(found, [3.0, 2.5, 2.0, 2.6, 3.1], noise))
    # and so does a faint dot that is part of a letter: only what stands alone is in doubt
    inside = [(0, 24, True), (32, 8, False), (48, 8, False), (64, 8, False), (80, 24, True)]
    assert all(_sent(inside, [20.0, 18.0, 2.0, 19.0, 21.0], noise))
