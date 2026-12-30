"""Offline, critically sampled local cosine bases for onset-aligned hits."""

from itertools import groupby

import numpy as np
from scipy.fft import dct
from scipy.special import expit

from drumform import RATE
from . import lapped_hit as lh

BELLS = ("sine", "cubic", "quintic", "flat")
UNIFORM = (lh.HOP,) * lh.T


# The instrument selects the block lengths for the whole hit.
FAMILY = {
    "kick": (32,) * 8 + (128,) * 70 + (2048,) * 3 + (4096,) * 3 + (5120,),
    "snare": (32,) * 8 + (128,) * 9 + (256,) + (128,) * 7 + (256,) * 12 + (512,) * 53,
    "clap": (32,) * 8 + (128,) * 46 + (256,) * 6 + (512,) * 49,
    "hat": (32,) * 8
    + (64,) * 2
    + (256,) * 2
    + (128,)
    + (512,) * 2
    + (1024,) * 2
    + (2048,)
    + (4096,) * 5
    + (6144,),
    "cymbal": (32,) * 12 + (128,) + (512,) + (8192,) + (16384,) + (7168,),
    "perc": (32,) * 8
    + (128,) * 3
    + (256,) * 2
    + (128,)
    + (256,)
    + (1024,)
    + (256,) * 2
    + (512,)
    + (2048,)
    + (512,) * 53,
}


def transition(x, kind):
    t = np.asarray(x, dtype=np.float64)
    if not np.all((t >= 0) & (t <= 1)):
        raise ValueError("Transition coordinates outside [0,1]")
    if kind == "sine":
        return t
    if kind == "cubic":
        return t * t * (3 - 2 * t)
    if kind == "quintic":
        return t**3 * (10 + t * (6 * t - 15))
    if kind == "flat":
        # exp(-1/t) / (exp(-1/t) + exp(-1/(1-t))) in log odds.
        with np.errstate(divide="ignore"):
            return expit(1 / (1 - t) - 1 / t)
    raise ValueError("Unknown transition")


def rotations(half, kind):
    t = (np.arange(half) + 0.5) / (2 * half)
    angle = (np.pi * 0.5) * transition(t, kind)
    return np.cos(angle), np.sin(angle)


class Grid:
    """Use one mirrored rotation per sample pair and one DCT-IV per interval.

    All arrays have samples or coefficients on the last axis, with blocks in
    time order and increasing frequency within each block. The exterior of
    the first and last intervals and unpaired interiors are unchanged by folding.
    """

    def __init__(self, widths=UNIFORM, bell="sine"):
        w = np.asarray(widths)
        if (
            w.ndim != 1
            or not w.size
            or w.dtype.kind not in "iu"
            or np.any(w < 2)
            or np.any(w % 2)
        ):
            raise ValueError("Expected positive even block widths")
        if bell not in BELLS:
            raise ValueError("Unknown transition")
        self.widths = tuple(map(int, w))
        self.bell = bell
        self.n = sum(self.widths)
        stops = np.cumsum(self.widths)
        self.offsets = np.r_[0, stops[:-1]]
        self.freq = np.concatenate(
            [(np.arange(k) + 0.5) * (RATE * 0.5 / k) for k in self.widths]
        )
        self.center = np.repeat(self.offsets + 0.5 * w - 0.5, self.widths)
        self.runs = []
        start = 0
        for width, group in groupby(self.widths):
            stop = start + width * len(tuple(group))
            self.runs.append((slice(start, stop), width))
            start = stop
        left = []
        right = []
        cos = []
        sin = []
        for idx, edge in enumerate(self.offsets[1:]):
            half = min(self.widths[idx : idx + 2]) // 2
            step = np.arange(half)
            left.extend(edge - half + step)
            right.extend(edge + half - 1 - step)
            c, s = rotations(half, bell)
            cos.extend(c)
            sin.extend(s)
        self.left = np.array(left, dtype=np.intp)
        self.right = np.array(right, dtype=np.intp)
        self.cos = np.asarray(cos)
        self.sin = np.asarray(sin)

    def _fold(self, x, sign):
        left, right = self.left, self.right
        a, b = x[..., left], x[..., right]
        x[..., left] = self.cos * a - sign * self.sin * b
        x[..., right] = self.cos * b + sign * self.sin * a

    def _dct(self, x):
        for region, width in self.runs:
            block = x[..., region].reshape(*x.shape[:-1], -1, width)
            block[...] = dct(block, type=4, norm="ortho", axis=-1)

    def _copy(self, x):
        a = np.array(x, copy=True, dtype=np.float64, order="C")
        if (
            not a.ndim
            or not a.size
            or a.shape[-1] != self.n
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected complete finite signals")
        return a

    def forward(self, x):
        v = self._copy(x)
        self._fold(v, 1)
        self._dct(v)
        return v

    def inverse(self, x):
        v = self._copy(x)
        self._dct(v)
        self._fold(v, -1)
        return v
