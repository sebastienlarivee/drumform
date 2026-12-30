"""A conditional control flow and the bounded starting patch for each seed."""

from functools import lru_cache
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import CLASSES, FRAMES, RATE, PREROLL
from ..dsp.controls import NAMES
from ..model import sincos

MAX_MS = (32768 - 1024 - PREROLL) * 1000 / RATE
D = len(NAMES)
ROLES = {
    "open hat": ("hat", "open"),
    "closed hat": ("hat", "closed"),
    "ride cymbal": ("cymbal", "ride"),
    "crash cymbal": ("cymbal", "crash"),
}

LIMITS = (0.0, np.log2((FRAMES - PREROLL - 1) * 1000 / RATE))


def compatible(t):
    # Round trips through the float32 class normalization can put a measured
    # 1 ms attack just below the boundary or move two equal timings apart.
    # This tolerance in log2 milliseconds is <0.07 sample even at two seconds.
    eps = 1e-6
    return bool(
        np.all(np.diff(t) >= -eps)
        and t.min() >= LIMITS[0] - eps
        and t.max() <= LIMITS[1] + eps
    )


def order_times(result, fixed, center, scale, *, limits=None):
    """Repair crossed timing requests where the locks and control ranges allow it."""
    m, s = center[:3], scale[:3]
    raw = m + result[:, :3] * s
    bad = (np.diff(raw, axis=1) <= 0).any(axis=1)
    low, high = m - 3 * s, m + 3 * s
    if limits is not None:
        lower, upper = limits
        # Stay inside the log-millisecond measurement range after float32 rounding.
        low = np.maximum(low, lower + 1e-5)
        high = np.minimum(high, upper - 1e-5)
        bad |= ((raw < lower) | (raw > upper)).any(axis=1)
    if not bad.any():
        return
    # Work in log milliseconds. A small offset enforces strict order after rounding.
    offset = np.arange(3) * 0.01
    lo = np.where(fixed[:3], raw, low) - offset
    hi = np.where(fixed[:3], raw, high) - offset
    limit = np.minimum.accumulate(hi[:, ::-1], axis=1)[:, ::-1]
    feasible = bad & (lo <= limit).all(axis=1)
    times = np.maximum.accumulate(np.clip(raw - offset, lo, limit), axis=1)
    corrected = np.clip((times + offset - m) / s, -3, 3)
    change = feasible[:, None] & ~fixed[None, :3]
    np.copyto(result[:, :3], corrected, where=change)


BOUNDS = {
    "width": 10 * np.log10(np.array([0.0002, 0.5002])),
    "pitch": np.log2(np.array([6, 278]) * RATE / 8192),
}


def check(x):
    if x.ndim != 2 or x.shape[1] != len(NAMES) or not np.all(np.abs(x) <= 3):
        raise ValueError("Expected a matrix of clipped finite controls")


def guard(x, center, scale, fixed=None):
    """Keep explicitly fixed coordinates and repair free timing, width and peak targets."""
    check(x)
    if fixed is None:
        fixed = np.zeros(len(NAMES), bool)
    result = x.copy()
    order_times(result, fixed, center, scale, limits=LIMITS)
    for name, (low, high) in BOUNDS.items():
        j = NAMES.index(name)
        if not fixed[j]:
            # Leave a small margin when a float32 value is projected onto a limit.
            lo = (low + 1e-5 - float(center[j])) / float(scale[j])
            hi = (high - 1e-5 - float(center[j])) / float(scale[j])
            result[:, j] = np.clip(x[:, j], max(-3, lo), min(3, hi))
    return result


class Layer(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.aff = nn.Linear(256, w * 2)
        self.fc = nn.Sequential(nn.Linear(w, w * 2), nn.SiLU(), nn.Linear(w * 2, w))

    def forward(self, h, c):
        gain, bias = self.aff(c).chunk(2, -1)
        return h + self.fc((1.0 + gain) * self.norm(h) + bias)


class ControlFlow(nn.Module):
    """A conditional angular flow using the original drum prompts."""

    def __init__(self, w=128):
        super().__init__()
        self.classes = nn.Embedding(len(CLASSES), 256)
        self.attr = nn.Sequential(
            nn.Linear(2 * D, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, 256, bias=False),
        )
        self.time = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        length = D
        self.first = nn.Linear(length, w)
        self.blocks = nn.ModuleList(Layer(w) for _ in range(4))
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, length))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, cond):
        y, a = cond
        c = F.silu(self.attr(a) + self.classes(y) + self.time(sincos(t * 80.0, 128)))
        h = self.first(x.flatten(1))
        for block in self.blocks:
            h = block(h, c)
        return self.out(h).reshape(x.shape)


class Prior:
    """Predict unedited controls on CPU. A fixed kick target conditions the draw."""

    def __init__(self, core, tensors, stats):
        self.stats = stats
        self.center, self.scale = core.center, core.scale
        self.net = ControlFlow()
        self.net.load_state_dict(tensors, strict=True)
        self.net.eval().requires_grad_(False)

        # One bounded cache per worker. Family matching can draw up to 96
        # starting shapes, unchanged as the user moves a fine control.
        self._draw = lru_cache(maxsize=16)(self._sample)

    def clear(self):
        self._draw.cache_clear()

    def propose(self, name, seeds, hz=None):
        k, rows = self._draw(name, tuple(seeds), hz)
        # A caller may replace the first candidate or adjust time ordering.
        return k, rows.copy()

    @torch.inference_mode()
    def _sample(self, name, seeds, hz):
        label, kind = ROLES.get(name, (name, None))
        k = CLASSES.index(label)
        a = np.zeros((len(seeds), D), dtype="f")
        fixed = np.zeros(D, bool)
        if hz is not None:
            if k != 0 or not 32 <= hz <= 146:
                raise ValueError("Expected a kick target from 32 to 146 Hz")
            j = NAMES.index("pitch")
            a[:, j] = np.clip(
                (np.log2(hz) - self.center[k, j]) / self.scale[k, j], -3, 3
            )
            fixed[j] = True
        mask = torch.as_tensor(np.broadcast_to(fixed, a.shape).copy())
        inputs = torch.cat((torch.as_tensor(a) * mask, mask.float()), 1)
        cond = (torch.full((len(seeds),), k, dtype=torch.long), inputs)
        x = torch.stack(
            [
                torch.randn(
                    (D, 1), generator=torch.Generator().manual_seed(int(seed) + 128771)
                )
                for seed in seeds
            ]
        )
        h = math.pi / 64
        for step in range(32):
            t = torch.full((len(seeds),), step / 32)
            v = self.net(x, t, cond)
            x = math.cos(h) * x + math.sin(h) * v
        drawn = np.clip(x.numpy()[:, :, 0], -3.0, 3.0)
        z = np.where(fixed, a, a + 0.85 * (drawn - a)).astype("f")
        if kind:
            # All four subtype requests have no pitch lock.
            mean = self.stats[label + ".mean"]
            target = self.stats[kind + ".mean"]
            ratio = np.clip(
                self.stats[kind + ".spread"] / self.stats[label + ".spread"], 0.55, 1.0
            )
            z = np.clip(target + (z - 0.85 * mean) * ratio, -3, 3).astype("f")
            order_times(z, fixed, self.center[k], self.scale[k])
        return k, guard(z, self.center[k], self.scale[k], fixed)

    def initial(self, instrument, seed, hz=None):
        k, rows = self.propose(instrument, [seed], hz=hz)
        mu, sd = self.center[k, :3].astype(float), self.scale[k, :3].astype(float)
        z = rows[0].copy()
        z[NAMES.index("width")] = 0
        lo = np.maximum(-3.0, (1e-5 - mu) / sd)
        hi = np.minimum(3.0, (np.log2(MAX_MS) - 1e-5 - mu) / sd)
        times = mu + sd * np.clip(z[:3], lo, hi)
        floor, cap = mu + sd * lo, mu + sd * hi
        for i in range(3):
            top = min([*cap[i:], *times[i + 1 :]])
            bottom = max(floor[i], times[i - 1] if i else 0.0)
            t = min(top, max(bottom, times[i]))
            if abs(t - times[i]) > 1e-9 or not lo[i] <= z[i] <= hi[i]:
                z[i] = np.clip((t - mu[i]) / sd[i], -3, 3)
                times[i] = t
        if not compatible(mu + sd * z[:3]):
            raise ValueError("Inconsistent attack, body and decay")
        return z
