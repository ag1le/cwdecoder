import os
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder import decode, score, synth  # noqa: E402

FS = 6000


def test_normalise_keeps_only_what_morse_can_send():
    assert score.normalise("Frank's  signal,\r\n20 m; w1aw/1 <\x1a") == "FRANK S SIGNAL, 20 M W1AW/1"


def test_parse_reads_notes_and_text():
    t = score.parse("# recording: a_3580.50_iq.wav\n# freq: 3581.5 kHz\n# from: 12.5\n# to: 80\n"
                    "# a remark: with a colon\nCQ CQ\nde w1aw\n", "truth/x.txt")
    assert (t.recording, t.freq_khz, t.start, t.end, t.clean) == ("a_3580.50_iq.wav", 3581.5, 12.5, 80.0, False)
    assert t.text == "CQ CQ DE W1AW"
    assert t.name == "x"
    assert score.offset_hz(t, "captures/a_3580.50_iq.wav") == 1000.0


def test_parse_defaults_to_the_recording_of_the_same_name():
    t = score.parse("# noise: none\nTEST\n", "truth/arrl_1.txt")
    assert t.recording == "arrl_1.wav" and t.clean and t.freq_khz is None and t.end is None


def test_align_counts_each_kind_of_error():
    r = score.align("CQ TEST DE W1AW", "CQ TEAT DEW1AWW", free_ends=False)
    assert (r.subs, r.dels, r.ins, r.errors) == (1, 1, 1, 3)
    assert r.space_errors == 1
    assert abs(r.cer - 100 * 3 / 15) < 1e-9


def test_align_identical_and_empty():
    assert score.align("ABC DEF", "ABC DEF").errors == 0
    r = score.align("ABC", "")
    assert (r.dels, r.cer) == (3, 100.0)
    assert score.align("", "ABC").errors == 0


def test_free_ends_ignore_text_around_the_transcript():
    hyp = "QRL? QRL? THE QUICK BROWN FOX 73 TU"
    assert score.align("THE QUICK BROWN FOX", hyp).errors == 0
    assert score.align("THE QUICK BROWN FOX", hyp, free_ends=False).errors == len(hyp) - 19
    r = score.align("THE QUICK BROWN FOX", "QRL? THE QUICK BRWN FOX 73")
    assert (r.subs, r.dels, r.ins) == (0, 1, 0)


def test_align_matches_plain_edit_distance():
    rng = np.random.default_rng(3)
    letters = np.array(list("ETAN 5"))
    for _ in range(30):
        a = "".join(rng.choice(letters, rng.integers(0, 25)))
        b = "".join(rng.choice(letters, rng.integers(0, 25)))
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        r = score.align(a, b, free_ends=False)
        assert r.errors == prev[-1]
        assert "".join(o[1] for o in r.ops) == a and "".join(o[2] for o in r.ops) == b


def test_differences_show_both_sides():
    lines = score.differences(score.align("HAPPY NEW YEAR TO ALL", "HAPPY NER YEAR TO ALL"))
    assert len(lines) == 1
    assert "NE[W] YEAR" in lines[0] and "NE[R] YEAR" in lines[0]


def test_pick_by_frequency_or_by_length():
    class S:
        def __init__(self, freq, text):
            self.freq, self.text = freq, text
    a, b = S(400.0, "LONG TEXT HERE"), S(1010.0, "SHORT")
    assert score.pick([a, b]) is a
    assert score.pick([a, b], 1000.0) is b
    assert score.pick([a, b], 2000.0) is None
    assert score.pick([]) is None


def test_segment_of_a_recording_scores_clean(tmp_path):
    text = "CQ TEST DE OH2XYZ OH2XYZ K"
    x = synth.mix([synth.tone(text, 650, 20, FS, start=4.0)], FS, snr_db=15)
    path = str(tmp_path / "rec.wav")
    wavfile.write(path, FS, (x / np.abs(x).max() * 20000).astype(np.int16))
    whole, fs = score.load_segment(path)
    part, _ = score.load_segment(path, 3.0)
    assert fs == FS and len(whole) - len(part) == 3 * FS
    assert score.align(text, score.pick(decode(part, fs)).text).errors == 0


def test_noise_makes_a_studio_file_readable_at_the_stated_level():
    text = "CQ TEST DE OH2XYZ OH2XYZ K " * 3
    x = synth.mix([synth.tone(text, 750, 20, FS, start=0.5, amp=0.3)], FS)   # no noise at all
    got = decode(score.add_noise(x, FS, 10), FS)
    assert len(got) == 1
    assert score.align(score.normalise(text), got[0].text).errors == 0
    assert abs(got[0].snr_db - 10) < 3


def test_locate_finds_a_text_inside_a_longer_copy():
    sent = "QRL? QRL? DE W1AW = THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG = END OF TEXT"
    x = synth.mix([synth.tone(sent, 650, 20, FS, start=3.0)], FS, snr_db=15)
    s = score.pick(decode(x, FS))
    r, start, end = score.locate("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", s, margin=0.0)
    assert r.errors == 0
    assert s.text[r.hyp_start:r.hyp_end] == "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
    unit = 1.2 / 20
    before = sum(len(w) for w in "QRL? QRL? DE W1AW =".split())      # rough: the text starts well into the signal
    assert 3.0 + before * 4 * unit < start < end < len(x) / FS
    part = decode(x[int((start - 1.5) * FS):int((end + 0.5) * FS)], FS)
    assert score.align("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", part[0].text).errors == 0


def test_covered_cuts_the_text_to_what_a_recording_holds():
    ref = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG AND THEN GOES HOME TO SLEEP ALL DAY LONG"
    hyp = "X JUMPS OVER THE LASY DOG AND THEN GOES HO"          # began late, stopped early, one error
    a, b = score.covered(ref, hyp, cut_start=True, cut_end=True, spare=3)
    assert ref[a:b] == "OVER THE LAZY DOG AND THEN"
    assert score.align(ref[a:b], hyp).errors == 1
    assert score.covered(ref, hyp) == (0, len(ref))
    assert score.covered(ref, "QRL? " + ref + " K", True, True) == (0, len(ref))


def test_a_procedural_sign_counts_as_one_character():
    assert score.normalise("ongoing. <as> qst de w1aw") == "ONGOING. <AS> QST DE W1AW"
    r = score.align("ONGOING. <AS> QST", "ONGOING. QST")
    assert (r.ref_len, r.errors) == (14, 2)                # the sign and its space
    assert ("del", "<AS>", "") in r.ops
    r = score.align("<AS> QST DE W1AW", "CQ CQ <AS> QST DE W1AW K")
    assert r.errors == 0 and "CQ CQ <AS> QST DE W1AW K"[r.hyp_start:r.hyp_end] == "<AS> QST DE W1AW"


def test_kinds_name_what_happened_to_the_dots_and_dashes():
    assert score.kinds(score.align("HIGH", "EIIGH", free_ends=False)) == {"dot lost": 2}
    assert score.kinds(score.align("CONDITION", "CZNDITION", free_ends=False)) == {"dash cut in two": 1}
    assert score.kinds(score.align("DID", "MID", free_ends=False)) == {"two dots run together": 1}
    assert score.kinds(score.align("AN END", "A NEND", free_ends=False)) == {"spacing only": 2}
    assert score.kinds(score.align("ONE", "O*E", free_ends=False)) == {"not a Morse character": 1}
    assert not score.kinds(score.align("SAME", "SAME"))
