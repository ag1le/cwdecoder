"""Train the element network on one of the inputs.

    python -m nn.train C [steps [width [blocks]]]    A: plain spectrogram; B to E: see data.SETS

A network of another size than the usual one is saved as net_<input>_<width>x<blocks>.pt.
"""
import pickle
import sys
import time

import numpy as np
import torch

from cwdecoder import score

from .data import CHANNELS, SETS
from .model import DILATIONS, WIDTH, Net, run, to_text

CROP, BATCH = 1024, 64


def pick(example, which):
    """Input and labels of an example for input `which`."""
    if which == "A":
        return example["spec"], example.get("lab_a")
    rows = [CHANNELS.index(c) for c in SETS[which]]
    return example["feat"][rows], example.get("lab")


def batch(data, which, rng):
    xs, ys = [], []
    for i in rng.integers(0, len(data), BATCH):
        x, y = pick(data[i], which)
        n = x.shape[1]
        if n >= CROP:
            a = int(rng.integers(0, n - CROP + 1))
            x, y = x[:, a:a + CROP], y[a:a + CROP]
        else:
            x = np.pad(x, ((0, 0), (0, CROP - n)), mode="edge")
            y = np.pad(y, (0, CROP - n), mode="edge")
        xs.append(x)
        ys.append(y)
    return torch.from_numpy(np.stack(xs).astype(np.float32)), torch.from_numpy(np.stack(ys).astype(np.int64))


def cer(net, data, which, device, min_run):
    e = n = 0
    for d in data:
        r = score.align(d["text"], to_text(run(net, pick(d, which)[0], device), min_run), free_ends=False)
        e, n = e + r.errors, n + r.ref_len
    return 100.0 * e / n


def main():
    which = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with open("nn/runs/train.pkl", "rb") as f:
        data = pickle.load(f)
    held, data = data[:200], data[200:]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    width = int(sys.argv[3]) if len(sys.argv) > 3 else WIDTH
    blocks = int(sys.argv[4]) if len(sys.argv) > 4 else len(DILATIONS)
    dilations = tuple((1, 2, 4, 8, 16, 32)[i % 6] for i in range(blocks))
    usual = (width, dilations) == (WIDTH, DILATIONS)
    net = Net(pick(data[0], which)[0].shape[0], width, dilations).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.1)
    print("input %s, %d parameters, %s" % (which, sum(p.numel() for p in net.parameters()), device), flush=True)
    t0, run_loss = time.time(), 0.0
    for step in range(1, steps + 1):
        net.train()
        x, y = batch(data, which, rng)
        loss = torch.nn.functional.cross_entropy(net(x.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % 500 == 0:
            print("step %5d  loss %.4f  held-out CER %.2f%%  %.0f s" % (step, run_loss / 500, cer(net, held, which, device, 4 if which == "A" else 3), time.time() - t0), flush=True)
            run_loss = 0.0
    torch.save(net.state_dict(), "nn/runs/net_%s.pt" % which if usual else "nn/runs/net_%s_%dx%d.pt" % (which, width, blocks))


if __name__ == "__main__":
    main()
