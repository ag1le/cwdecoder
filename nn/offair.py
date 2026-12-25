"""The trained networks on recordings with transcripts, beside the decoder as it is.

    python -m nn.offair C D truth/w1aw_06*.txt

The decoder finds the signal and its speed; the network is then given
the whole stretch and its output is read as it stands (no word list).
"""
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from cwdecoder import decode, score

from .data import CHANNELS, SETS, features, front, spectrogram
from .model import Net, run, to_text


def prepare(path):
    t = score.read(path)
    rec = os.path.join("captures", t.recording)
    x, fs = score.load_segment(rec, t.start, t.end)
    s = score.pick(decode(x, fs), score.offset_hz(t, rec))
    y, fs_y, noise = front(x, fs, s.freq)
    return t.name, t.text, s.text, s.snr_db, features(y, fs_y, noise, 1.2 / s.wpm), spectrogram(y[::max(1, int(round(fs_y / 1000)))], 1000.0)


def main():
    sets = [a for a in sys.argv[1:] if a in "ABCDE"]
    paths = [a for a in sys.argv[1:] if a not in "ABCDE"]
    device = "cpu"                # a whole recording at once is more than the GPU takes
    nets = {}
    for name in sets:
        nets[name] = Net(7 if name == "A" else len(SETS[name])).to(device)
        nets[name].load_state_dict(torch.load("nn/runs/net_%s.pt" % name, map_location=device))
    with ProcessPoolExecutor(6) as pool:
        prepared = list(pool.map(prepare, paths))
    tot = {n: [0, 0, Counter()] for n in ["classic"] + sets}
    print("%-32s %4s %8s" % ("recording", "dB", "classic") + "".join("%8s" % n for n in sets))
    for name, text, classic, snr, feat, spec in prepared:
        row = {"classic": score.align(text, classic)}
        for n, net in nets.items():
            x = spec if n == "A" else feat[[CHANNELS.index(c) for c in SETS[n]]]
            row[n] = score.align(text, to_text(run(net, x, device), 4 if n == "A" else 3))
        for n, r in row.items():
            tot[n][0] += r.errors
            tot[n][1] += r.ref_len
            tot[n][2].update(score.kinds(r))
        print("%-32s %4.0f" % (name[:32], snr) + "".join("%8.2f" % row[n].cer for n in tot), flush=True)
    print("%-32s %4s" % ("all", "") + "".join("%8.2f" % (100.0 * tot[n][0] / tot[n][1]) for n in tot))
    print("\nerrors by kind")
    for kind in sorted(set().union(*[tot[n][2] for n in tot]), key=lambda k: -tot["classic"][2][k]):
        print("%-32s %4s" % (kind, "") + "".join("%8d" % tot[n][2][kind] for n in tot))


if __name__ == "__main__":
    main()
