import io
import re

import numpy as np

from cwdecoder import pipe, synth

FS = 12000


def _audio():
    """Two stations: one sending for a minute and a half, one calling half way through."""
    long_ = "CQ CQ DE OH2XYZ OH2XYZ K " + "THE WEATHER HERE IS COLD AND WINDY TODAY BUT THE RADIO IS WARM " * 4 + "73 DE OH2XYZ SK"
    a = synth.tone(long_, 700, 22, FS, start=1.0)
    b = synth.tone("CQ CQ DE W1ABC W1ABC K", 1500, 25, FS, start=40.0)
    return long_, synth.mix([a, b], FS, snr_db=15, pad=10.0, rng=np.random.default_rng(2))


def _lines(x, int16=False, **options):
    raw = (x * 8000).astype("<i2").tobytes() if int16 else x.astype("<f4").tobytes()
    out = io.StringIO()
    pipe.run(io.BytesIO(raw), out, FS, int16, **options)
    return out.getvalue().splitlines()


def test_every_word_is_printed_once_and_in_order():
    long_, x = _audio()
    lines = _lines(x)
    assert all(re.fullmatch(r"[0-9]+:-?[0-9]+:.+ ", line) for line in lines)      # what OpenWebRX+ reads
    by_freq = {}
    for line in lines:
        freq, snr, text = line.split(":", 2)
        by_freq[int(freq)] = by_freq.get(int(freq), "") + text
    assert sorted(by_freq) == [700, 1500]
    assert by_freq[700].strip() == long_
    assert by_freq[1500].strip() == "CQ CQ DE W1ABC W1ABC K"
    assert len([line for line in lines if line.startswith("700:")]) > 10         # as it arrives, not all at the end


def test_integer_input_and_other_settings_read_the_same():
    long_, x = _audio()
    for lines in (_lines(x, int16=True), _lines(x, every_s=5.0, settle_s=15.0, window_s=30.0)):
        assert "".join(l.split(":", 2)[2] for l in lines if l.startswith("700:")).strip() == long_
