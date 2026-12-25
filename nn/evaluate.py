"""Character error rate of the trained networks on the test set, beside the decoder as it is.

    python -m nn.evaluate [A B C D E]
"""
import pickle
import sys

import numpy as np
import torch

from cwdecoder import score

from .data import TEST_CELLS
from .model import Net, run, to_text
from .train import pick


def main():
    sets = sys.argv[1:] or ["A", "B", "C", "D", "E"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with open("nn/runs/test.pkl", "rb") as f:
        data = pickle.load(f)
    err = {name: {c: [0, 0] for c in TEST_CELLS} for name in ["classic"] + sets}
    for d in data:
        r = score.align(d["text"], d["classic"], free_ends=False)
        err["classic"][d["cell"]][0] += min(r.errors, r.ref_len)
        err["classic"][d["cell"]][1] += r.ref_len
    for name in sets:
        x0 = pick(data[0], name)[0]
        net = Net(x0.shape[0]).to(device)
        net.load_state_dict(torch.load("nn/runs/net_%s.pt" % name, map_location=device))
        for d in data:
            r = score.align(d["text"], to_text(run(net, pick(d, name)[0], device), 4 if name == "A" else 3), free_ends=False)
            err[name][d["cell"]][0] += min(r.errors, r.ref_len)
            err[name][d["cell"]][1] += r.ref_len
    snrs = sorted({c[2] for c in TEST_CELLS}, reverse=True)
    for wpm in sorted({c[0] for c in TEST_CELLS}):
        for fading in (False, True):
            print("\n%d WPM, %s: CER %% by strength (dB in 2500 Hz)" % (wpm, "fading path" if fading else "steady"))
            print("%-8s" % "" + "".join("%7d" % s for s in snrs))
            for name in err:
                print("%-8s" % name + "".join("%7.1f" % (100.0 * err[name][(wpm, fading, s)][0] / err[name][(wpm, fading, s)][1]) for s in snrs))
    print("\nall cells")
    for name in err:
        e = sum(v[0] for v in err[name].values())
        n = sum(v[1] for v in err[name].values())
        print("%-8s %6.2f%%" % (name, 100.0 * e / n))


if __name__ == "__main__":
    main()
