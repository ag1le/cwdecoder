"""The element network, and reading text off what it says."""
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn

from cwdecoder import decoder as D
from cwdecoder.morse import DECODE, UNKNOWN

from .data import DASH, DOT, LETTER, WORD

DILATIONS = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)
WIDTH = 40


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        pad = 2 * dilation
        self.body = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=pad, dilation=dilation), nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=pad, dilation=dilation), nn.BatchNorm1d(width))

    def forward(self, x):
        return nn.functional.gelu(x + self.body(x))


class Net(nn.Module):
    """Convolutions over time, looking both ways: for every step, what the
    key was doing there (element, letter or word space, dot, dash)."""

    def __init__(self, channels, width=WIDTH, dilations=DILATIONS):
        super().__init__()
        self.dilations = tuple(dilations)
        self.inp = nn.Conv1d(channels, width, 5, padding=2)
        self.blocks = nn.Sequential(*[Block(width, d) for d in self.dilations])
        self.out = nn.Conv1d(width, 5, 1)

    def forward(self, x):
        return self.out(self.blocks(nn.functional.gelu(self.inp(x))))


def to_text(prob, min_run=3):
    """Text from the probabilities (5, steps): marks where dot and dash
    together are the likelier, each read as whichever of the two has
    more of it, and the spaces between them likewise."""
    p = uniform_filter1d(prob.astype(np.float64), 3, axis=1)
    mark = D.despeckle(p[DOT] + p[DASH] > 0.5, min_run)
    starts, lens, vals = D.rle(mark)
    out, sym = [], ""
    for a, n, v in zip(starts, lens, vals):
        if v:
            sym += "-" if p[DASH, a:a + n].sum() > p[DOT, a:a + n].sum() else "."
        elif sym:
            k = int(np.argmax(p[:3, a:a + n].sum(axis=1)))
            if k >= LETTER:
                out.append(DECODE.get(sym, UNKNOWN))
                sym = ""
                if k == WORD:
                    out.append(" ")
    if sym:
        out.append(DECODE.get(sym, UNKNOWN))
    return "".join(out).strip()


def run(net, x, device):
    """Probabilities (5, steps) for one input (channels, steps)."""
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(np.asarray(x, np.float32))[None].to(device))
    return torch.softmax(logits[0], 0).cpu().numpy()
