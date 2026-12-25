"""Write a trained network as plain arrays for cwdecoder/elements.py.

    python -m nn.export E cwdecoder/elements.npz [nn/runs/net_E_64x12.pt]
"""
import sys

import numpy as np
import torch

from .data import SETS
from .model import Net


def fold(conv, bn):
    """A convolution and the normalisation after it, as one convolution."""
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    return (conv.weight.detach() * s[:, None, None]).numpy(), ((conv.bias.detach() - bn.running_mean) * s + bn.bias.detach()).numpy()


def main():
    which, out = sys.argv[1], sys.argv[2]
    state = torch.load(sys.argv[3] if len(sys.argv) > 3 else "nn/runs/net_%s.pt" % which, map_location="cpu")
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    net = Net(len(SETS[which]), state["inp.weight"].shape[0], tuple((1, 2, 4, 8, 16, 32)[i % 6] for i in range(blocks)))
    net.load_state_dict(state)
    net.eval()
    arrays = {"channels": np.array(SETS[which]), "dilations": np.array(net.dilations),
              "in.w": net.inp.weight.detach().numpy(), "in.b": net.inp.bias.detach().numpy(),
              "out.w": net.out.weight.detach().numpy(), "out.b": net.out.bias.detach().numpy()}
    for i, block in enumerate(net.blocks):
        arrays["%d.a.w" % i], arrays["%d.a.b" % i] = fold(block.body[0], block.body[1])
        arrays["%d.b.w" % i], arrays["%d.b.b" % i] = fold(block.body[3], block.body[4])
    np.savez(out, **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in arrays.items()})
    # the same answer from both
    from cwdecoder.elements import Elements
    x = np.random.default_rng(0).standard_normal((5, 3000)).astype(np.float32)
    rows = [("long", "fine", "level", "phase", "beside").index(c) for c in SETS[which]]
    with torch.no_grad():
        want = torch.softmax(net(torch.from_numpy(x[rows])[None])[0], 0).numpy()
    got = Elements.load(out).probabilities(x)
    print("written %s; largest difference from the trained network %.4f" % (out, float(np.abs(want - got).max())))


if __name__ == "__main__":
    main()
