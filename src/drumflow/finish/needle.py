"""Synthesize the first 16 hops using a learned high-frequency direction."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dsp import attack as mic
from .filament import Layer

HOPS = 16

SIZE = HOPS * 128

LABELS = (0, 1, 2, 5)

LOW = (0, 1, 2, 2, 3, 3, 3, 3)


def inverse(frames):
    """First 16 hops of the uniform lapped transform with a right halo."""
    if frames.ndim != 3 or frames.shape[1:] != (HOPS + 1, 128):
        raise ValueError("Expected attack with right halo")
    t = torch.arange(128, dtype=torch.float64, device=frames.device) + 0.5
    cosine = (torch.cos(math.pi / 128 * torch.outer(t, t)) / 8).float()
    a = t[:64] * (0.25 * math.pi / 64)
    c, s = a.cos().float(), a.sin().float()
    v = frames.float() @ cosine
    front = v[:, :-1, 64:]
    r = v[:, 1:, :64].flip(-1)
    left = torch.cat([v[:, :1, :64], (r * c - front * s).flip(-1)[:, :-1]], 1)
    right = front * c + r * s
    return torch.cat([left, right], 2).reshape(len(v), SIZE)


def amplitude(db):
    return (db.float().clamp(-100, 70) * (math.log(10) / 20)).exp()


def bass(body):
    sign = body[:, : HOPS + 1, :8]
    low = sign * amplitude(body[:, : HOPS + 1, 8:12])[:, :, list(LOW)]
    return inverse(F.pad(low, (0, 120)))


def cells(x):
    z = x.reshape(len(x), -1, 16).float()
    return (z / (z.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt())).reshape(
        len(x), -1, 4
    )


def conditions(body, y):
    if (
        body.ndim != 3
        or body.shape[1] < HOPS + 1
        or body.shape[2] < 40
        or y.shape != (len(body),)
    ):
        raise ValueError("Invalid maps")
    n, dev = len(body), body.device
    t = torch.arange(0, SIZE, 4, device=dev)
    x = body[:, :HOPS, 30:40].float().clamp(-100, 60)
    neutral = (
        torch.logsumexp(x * (math.log(10) / 10), -1, keepdim=True) - math.log(10)
    ) * (10 / math.log(10))
    micro = (
        body[:, :HOPS, 22:30].reshape(n, -1).float().clamp(-100, 60)[:, t // 16, None]
    )
    when = (t.float() - 256 + 2) / 128
    trig = when * (2 * math.pi)
    clock = torch.stack([when / 14, when.tanh(), trig.cos(), trig.sin()], 1)
    offset = F.one_hot(t // 4 % 4, 4).float()
    kind = F.one_hot(y, 6).float()
    # Last sixteen conditions all flip with a change of polarity.
    low = bass(body)
    history = F.pad(low[:, None], (16, 0), mode="replicate")[:, 0]
    prev = history[:, 15:-1]
    d = low - prev
    dd = d - prev + history[:, 14:-2]
    scale = amplitude(micro) + 0.002
    motion = [
        (w.reshape(n, -1, 4) / scale).asinh() / 3
        for w in (d, dd, low - history[:, :-16])
    ]
    return torch.cat(
        [
            x[:, t // 128] / 40,
            ((x - neutral) / 24).clamp(-3, 3)[:, t // 128],
            micro / 40,
            ((micro - neutral[:, t // 128]) / 20).clamp(-3, 3),
            clock.expand(n, -1, -1),
            offset.expand(n, -1, -1),
            kind[:, None].expand(-1, len(t), -1),
            low.reshape(n, -1, 4).asinh() / 2,
            *motion,
        ],
        -1,
    )


class Needle(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.inp = nn.Linear(64, width)
        self.blocks = nn.Sequential(
            *(Layer(width, d) for d in (1, 1, 2, 4, 8, 4, 2, 1, 1, 1))
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer(
            "clock",
            torch.arange(1, 5, dtype=torch.float32)[None] * math.pi,
            persistent=False,
        )

    def forward(self, x, t, c):
        w = t[:, None] * self.clock
        clk = torch.cat([w.sin(), w.cos()], 1)[:, None].expand(-1, x.shape[1], -1)
        return self.out(self.blocks(self.inp(torch.cat([x, c, clk], -1)))).float()


@torch.inference_mode()
def generate(net, body, y, seeds, steps=20):
    """Predict unit directions within 16-sample cells using generated fields."""
    n = len(y)
    if (
        not n
        or np.ndim(body) != 3
        or np.shape(body)[0] != n
        or np.shape(body)[1] < HOPS + 1
        or np.shape(body)[2] < 40
        or np.shape(y) != (n,)
        or not np.isin(y, LABELS).all()
        or np.shape(seeds) != (n,)
        or type(steps) is not int
        or steps < 1
        or not np.isfinite(body).all()
    ):
        raise ValueError("Unaligned attack maps")
    dev = next(net.parameters()).device
    c = conditions(
        torch.as_tensor(body[:, : HOPS + 1, :40], device=dev, dtype=torch.float32),
        torch.as_tensor(y, device=dev, dtype=torch.long),
    )
    z = torch.stack(
        [
            torch.randn((SIZE // 4, 4), generator=torch.Generator().manual_seed(int(s)))
            for s in seeds
        ]
    ).to(dev)
    angle = math.pi / 2 / steps
    for j in range(steps):
        v = net(z, z.new_full((n,), j / steps), c)
        z = math.cos(angle) * z + math.sin(angle) * v
    if not z.isfinite().all():
        raise ValueError("Nonfinite draw")
    return cells(z).reshape(n, SIZE).cpu().numpy()


def render(x, body, directions, *, strength=1.0):
    """Change only signed high detail, before the onset gate.

    All inputs use 44.1 kHz. The host supplies 32,768-sample mono hits
    in any gain and their generated maps. The attack generator supplies
    directions in contiguous time order. Project once onto the host's
    ten high-band radii at each hop, preserving signed bass and decay.
    """
    dry = np.asarray(x, float)
    b = np.asarray(body)
    z = np.asarray(directions, float)
    if (
        dry.ndim != 2
        or not len(dry)
        or dry.shape[1] != 32768
        or b.ndim != 3
        or b.shape[:2] != (len(dry), 256)
        or b.shape[2] < 40
        or z.shape != (len(dry), SIZE)
        or not np.isfinite(z).all()
        or not np.isfinite(dry).all()
        or not np.isfinite(b).all()
        or not 0 <= strength <= 1
    ):
        raise ValueError("Expected finite aligned attacks")
    out = dry.copy()
    if strength == 0:
        return out
    cells = z.reshape(len(dry), -1, 16)
    rms = np.sqrt((cells * cells).mean(2))
    if (rms <= 0).any():
        raise ValueError("Silent cell")
    db = b[:, :HOPS, 22:30].reshape(len(dry), -1).astype(float)
    high = cells * (10 ** (db.clip(-100, 60) / 20) / rms)[..., None]
    attack = mic.ATTACK
    assert attack.n == SIZE

    def forward(w):
        return attack.forward(w).reshape(len(w), HOPS, 128)

    base = forward(dry[:, :SIZE])
    candidate = mic.restore(base, forward(high.reshape(len(dry), SIZE)))
    # Only use predictions with trained context. The first nominal attack
    # sample is 256. Fade back through hops 11 to 13 and leave 14 and 15 alone.
    a = np.full(HOPS, float(strength))
    a[0] = 0
    a[-5:] *= [0.85, 0.5, 0.15, 0, 0]
    v = mic.restore(base, base + (candidate - base) * a[None, :, None])
    v[:, [0, -2, -1]] = base[:, [0, -2, -1]]
    wave = attack.inverse(v.reshape(len(dry), SIZE))
    out[:, 64 : SIZE - 192] = wave[:, 64 : SIZE - 192]
    return out
