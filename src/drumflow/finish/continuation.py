"""Conditional flow for the second part of a two-second hit."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scipy.fft import dct, irfft, rfft
from scipy.ndimage import gaussian_filter1d
from .. import CLASSES, FRAMES
from ..model import AttentionBlock, DilatedBlock, sincos
from . import texture as ext

HOP = 1024

N = 32768

PAST = N // HOP

FUTURE = (FRAMES - N + HOP - 1) // HOP

BINS = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        6,
        8,
        10,
        14,
        20,
        28,
        40,
        56,
        80,
        112,
        144,
        192,
        256,
        320,
        400,
        480,
        592,
        720,
        864,
        HOP,
    ]
)

DIM = len(BINS)


def powers(x):
    """Absolute dB power in each disjoint 23 ms cell, including total energy.

    Each tile is independent. Slicing after a prefix yields exactly the same
    conditioning features as computing them with no continuation in memory.
    """
    a = np.asarray(x)
    if a.ndim != 2 or not len(a) or a.shape[1] % HOP or not np.isfinite(a).all():
        raise ValueError("Expected complete mono hops")
    f = dct(a.reshape(len(a), -1, HOP), type=2, norm="ortho", axis=-1)
    p = np.add.reduceat(f**2, BINS[:-1], axis=-1) / HOP
    joined = np.concatenate([p.sum(-1, keepdims=True), p], axis=-1)
    return 10 * np.log10(np.maximum(joined, 1.0e-20))


DILS = (1, 2, 0, 1, 4, 0, 1, 0)


def normalize(x, anchor):
    return ((x - anchor[:, None, None]).clamp(-84, 36) + 42.0) / 27.0


def denormalize(sample, anchor):
    return (sample * 27.0 - 42.0).clamp(-84, 36) + anchor[:, None, None]


def history(past, pivot):
    """Encode [B,32,25] right-aligned cells and return the absolute dB anchor."""
    anchor = 10.0 * torch.log10(
        (10.0 ** (past[:, -4:, 0] / 10.0)).mean(1).clamp_min(1e-20)
    )
    x = normalize(past, anchor)
    live = torch.arange(-PAST, 0, device=past.device)[None, :] >= -pivot[:, None]
    return torch.cat(
        (torch.where(live[..., None], x, 0.0), live[..., None].float()), -1
    ), anchor


class Tail(nn.Module):
    def __init__(self):
        super().__init__()
        w = 128
        j = torch.arange(-PAST, FUTURE, dtype=torch.float32)
        pos = torch.cat(
            [
                sincos(j, 16),
                (j[:, None] >= 0).float(),
                (j[:, None] / PAST),
                torch.exp(-j[:, None].abs() / 5),
            ],
            -1,
        )
        self.register_buffer("pos", pos[None])
        a = 1.0 + torch.exp(-torch.arange(FUTURE) / 8.0)
        c = torch.ones(DIM)
        c[0] = 5.0
        weight = a[:, None] * c[None, :]
        self.register_buffer("weights", (weight / weight.mean())[None])
        self.tag = nn.Embedding(len(CLASSES), w)
        self.context = nn.Sequential(
            nn.Linear(64 + 16 + 2 * DIM, w), nn.SiLU(), nn.Linear(w, w)
        )
        self.project = nn.Linear(DIM + 1 + pos.shape[-1], w)
        self.blocks = nn.ModuleList(
            [DilatedBlock(w, d) if d else AttentionBlock(w) for d in DILS]
        )
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, DIM))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, cond):
        y, past, pivot = cond
        f = torch.cat(
            [
                sincos(t * 100, 64),
                sincos(pivot, 16),
                past[:, -1, :-1],
                past[:, -4:, :-1].mean(1),
            ],
            -1,
        )
        c = F.silu(self.tag(y) + self.context(f))
        state = torch.cat((past, F.pad(x, (0, 1))), dim=1)
        v = self.project(torch.cat((state, self.pos.expand(len(x), -1, -1)), dim=2))
        for block in self.blocks:
            v = block(v, c)
        return self.out(v[:, PAST:])


def draw_noise(seeds):
    return np.stack(
        [
            np.random.default_rng([93204, int(s)]).standard_normal(
                (FUTURE, DIM), dtype=np.float32
            )
            for s in seeds
        ]
    )


@torch.inference_mode()
def draw(net, past, labels, seeds, steps=24):
    if (
        len(past) != len(labels)
        or len(seeds) != len(past)
        or np.shape(past)[1:] != (PAST, DIM)
        or not np.isfinite(past).all()
    ):
        raise ValueError("Expected aligned finite prefix histories")
    device = net.pos.device
    obs = torch.as_tensor(past, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    pivot = torch.full_like(y, PAST)
    a, level = history(obs, pivot)
    noise = torch.as_tensor(draw_noise(seeds), device=device)
    path = noise
    h = math.pi / (2 * steps)
    for i in range(steps):
        t = torch.full((len(path),), i / steps, device=device)
        v = net(path, t, (y, a, pivot)).float()
        path = math.cos(h) * path + math.sin(h) * v
    if not torch.isfinite(path).all():
        raise ValueError("Invalid tail")

    return denormalize(path, level).cpu().numpy()


DURATION = FRAMES - N

SOUND = 4 * HOP

WINDOW = np.sin((np.arange(SOUND) + 0.5) * np.pi / SOUND) ** 2

FREQ = np.searchsorted(
    BINS[1:-1] * SOUND / (2 * HOP), np.arange(SOUND // 2 + 1), side="right"
)

CENTERS = HOP * (np.arange(FUTURE) + 0.5) - 0.5

RAMP = 0.5 - 0.5 * np.cos(np.pi * np.arange(2 * HOP) / (2 * HOP - 1))

RETRY_GAIN = 10 ** (6.0 / 10)

PAST_VARIANCE = 1e-4


def table(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (DURATION,):
        raise ValueError("Unexpected suffix")
    return powers(np.pad(x, (0, FUTURE * HOP - len(x)))[None])[0]


def relative(db):
    return db[:, 1:] - db[:, :1]


def recolor(raw, adjustment):
    """Overlap-add real even gains. A zero log gain returns the input."""
    if adjustment.shape != (FUTURE, DIM - 1) or len(raw) != DURATION:
        raise ValueError("Expected matching band trajectory")
    x = np.pad(raw, (3 * HOP, (FUTURE + 3) * HOP - len(raw)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, SOUND)[::HOP]
    gains = np.pad(adjustment, ((2, 2), (0, 0)), mode="edge")
    g = 0.5 * (gains[:-1] + gains[1:])
    delta = irfft(rfft(frames * WINDOW) * (10.0 ** (g[:, FREQ] / 20.0) - 1.0), n=SOUND)
    # Two Hann windows per direction. A squared Hann at quarter stride sums to 1.5.
    delta *= WINDOW / 1.5
    for j in range(4):
        sl = slice(j * HOP, (j + len(delta)) * HOP)
        x[sl] += delta[:, j * HOP : (j + 1) * HOP].reshape(-1)
    return x[3 * HOP : 3 * HOP + DURATION]


def reshape(prefix, raw, target, *, color=0.7, mix=1.0):
    """Transfer a multiband dB trajectory, preserving the join and fine structure."""
    if (
        not (0.0 <= color <= 1.0 and 0.0 <= mix <= 1.0)
        or np.shape(target) != (FUTURE, DIM)
        or not np.isfinite(target).all()
    ):
        raise ValueError("Bad adjustment")
    if len(prefix) != N or len(raw) != DURATION:
        raise ValueError("Unexpected length")
    if mix == 0:
        return raw.copy()
    original = table(raw)
    z = np.array(target, float)
    # Ignore padding in the trajectory's last cell, held until the external fade.
    z[-1] = z[-2]
    original[-1] = original[-2]
    if color:
        # Follow slower changes in timbre. Never turn an empty band into a whistle.
        a = relative(z) - relative(original)
        tilt = gaussian_filter1d(a, 2.0, axis=0, mode="nearest").clip(-15.0, 9.0)
        corrected = recolor(raw, color * tilt)
    else:
        corrected = raw
    actual = table(corrected)[:, 0].copy()
    actual[-1] = actual[-2]
    anchor = 10 * np.log10(max(1e-20, np.mean(prefix[-4 * HOP :] ** 2)))
    # A continuation can fluctuate, with an upper bound set by the last 93 ms.
    wanted = np.minimum(z[:, 0], anchor + 3.0)
    diff = gaussian_filter1d(wanted - actual, 1.15, mode="nearest")
    # Bound relative amplification, especially after the fallback has died away.
    level = 10.0 ** (np.interp(np.arange(DURATION), CENTERS, diff.clip(-60, 42)) / 20)
    shaped = corrected * level
    shaped[: len(RAMP)] = raw[: len(RAMP)] + RAMP * (
        shaped[: len(RAMP)] - raw[: len(RAMP)]
    )
    return (1.0 - mix) * raw + mix * shaped


def forecasts(net, prefixes, labels, seeds, n=5, steps=24):
    """Different seeds for the stochastic paths of each hit, first path stable in n."""
    if (
        not 1 <= n <= 16
        or np.shape(prefixes) != (len(seeds), N)
        or len(labels) != len(seeds)
    ):
        raise ValueError("Expected aligned inputs")
    if np.any(np.asarray(labels) < 0) or np.any(np.asarray(labels) >= len(CLASSES)):
        raise ValueError("Invalid class")
    past = powers(np.asarray(prefixes, float)).astype("f")
    idx = (np.asarray(seeds, dtype=np.int64)[:, None] * 31 + np.arange(n)).ravel()
    repeat = past.repeat(n, axis=0)
    k = np.repeat(labels, n)
    chunks = []
    for j in range(0, len(idx), 64):
        s = slice(j, j + 64)
        chunks.append(draw(net, repeat[s], k[s], idx[s], steps))
    return np.concatenate(chunks).reshape(len(seeds), n, FUTURE, DIM).astype(float)


def finish(prefix, tail, frames=FRAMES):
    if not isinstance(frames, (int, np.integer)) or not ext.HALF <= frames <= FRAMES:
        raise ValueError("Expected 1.5 to 2 seconds")
    raw = np.concatenate([prefix, tail[: frames - N]]).astype(float)
    if not np.isfinite(raw).all() or len(raw) != frames:
        raise ValueError("Invalid continuation")
    raw[-ext.BLEND :] *= ext.FADE
    return raw


def join_gain(prefix, source):
    def peaks(x):
        power = x**2
        return np.array(
            [power.max(), *(power.reshape(-1, n).mean(1).max() for n in (64, 256))]
        )

    before = peaks(prefix[-2048:])
    after = peaks(source[:1024])
    return np.max(after / np.maximum(before, ext.EPS))


def stable_texture(prefix, seed, source):
    """Discount mismatched boundary samples without whitening the future."""
    cost = join_gain(prefix, source)
    if cost < RETRY_GAIN:
        return source
    _, alternative, _ = ext.conditional(
        prefix, seed, N, local=True, past_variance=PAST_VARIANCE
    )
    return alternative if join_gain(prefix, alternative) < cost else source


def complete(
    prefix, label, seed, net, frames=FRAMES, *, n=5, color=0.7, mix=1.0, stabilize=False
):
    """Use a median decay over n draws and one independent texture realization."""
    p = np.asarray(prefix, dtype=float)
    k = CLASSES.index(label) if isinstance(label, str) else label
    if k not in range(len(CLASSES)):
        raise ValueError("Bad instrument")
    kernel = ext.conditional(p, seed, N, local=True)
    result = np.zeros(DURATION)
    if kernel is not None:
        target = np.median(forecasts(net, p[None], [k], [seed], n)[0], axis=0)
        source = kernel[1]
        if stabilize and CLASSES[k] == "cymbal":
            source = stable_texture(p, seed, source)
        result = reshape(p, source, target, color=color, mix=mix)
    return finish(p, result, frames)


def guard(wave):
    """Constrain extreme predicted differences at the first join.

    Equal upper/lower Lipschitz envelopes minimize maximum correction.
    The 32-step region uses both endpoints as hard anchors.
    """
    a = np.asarray(wave)
    if (
        a.ndim != 1
        or len(a) < N + 32
        or a.dtype not in (np.float32, np.float64)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid waveform for early join guard")
    y = a.copy()
    v = y[N - 1 : N + 32].astype(float)
    rms = np.sqrt(np.mean(np.diff(y[N - 1024 : N].astype(float)) ** 2))
    if not rms or not np.any(y[N : N + 32]):
        return y
    # Only enforce a strict ceiling immediately at the join. Open up the
    # allowed slope toward the right anchor, keeping its sample unchanged.
    budget = rms * np.interp(np.arange(32), [0, 7, 31], [3.25, 3.25, 10])
    if np.all(abs(np.diff(v)) <= budget):
        return y
    budget *= max(1, abs(v[-1] - v[0]) / budget.sum())
    q = np.r_[0, budget.cumsum()]
    distance = abs(q[:, None] - q)
    low = np.max(v - distance, axis=1)
    high = np.min(v + distance, axis=1)
    floor = np.maximum(v[0] - q, v[-1] - (q[-1] - q))
    ceil = np.minimum(v[0] + q, v[-1] + (q[-1] - q))
    y[N : N + 31] = np.clip((low + high) * 0.5, floor, ceil)[1:-1]
    return y
