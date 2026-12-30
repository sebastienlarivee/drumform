"""Seeded timbre sampling, separate from the hit seed."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 3628437

OFFSET = 20000013

WIDTH = 256


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.normalize = nn.LayerNorm(width)
        self.cond = nn.Linear(width, width * 2)
        self.proj = nn.Linear(width, width * 2)
        self.out = nn.Linear(width * 2, width)

    def forward(self, x, c):
        shift, scale = self.cond(c).chunk(2, 1)
        h = self.normalize(x) * (1 + scale * 0.5) + shift
        return x + 0.5 * self.out(F.silu(self.proj(h)))


class Prior(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.tag = nn.Embedding(6, width)
        self.net = nn.Sequential(
            nn.Linear(11 + 33, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.x = nn.Linear(64, width)
        self.hidden = nn.ModuleList(Layer(width) for _ in range(4))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("freq", torch.linspace(math.pi, 16 * math.pi, 16)[None])

    def forward(self, x, t, y, z):
        phase = self.freq * t[:, None]
        h = torch.cat((z[:, :3], z[:, 4:], t[:, None], phase.cos(), phase.sin()), 1)
        c = F.silu(self.tag(y) + self.net(h))
        v = self.x(x)
        for layer in self.hidden:
            v = layer(v, c)
        return self.out(v)


def noise(seeds):
    out = []
    for seed in seeds:
        if int(seed) < 0:
            raise ValueError("Negative seed")
        out.append(
            np.random.default_rng([SEED, int(seed), OFFSET]).standard_normal(
                64, dtype=np.float32
            )
        )
    return np.array(out)


@torch.inference_mode()
def sample(net, y, z, seeds, steps=24):
    if (
        np.shape(z) != (len(y), 12)
        or np.shape(seeds) != (len(y),)
        or not np.isin(y, range(6)).all()
        or not np.isfinite(z).all()
        or steps < 1
    ):
        raise ValueError("Provide a class, controls and seed per hit")
    device = net.freq.device
    x = torch.as_tensor(noise(seeds), device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    controls = torch.as_tensor(z, dtype=torch.float32, device=device).clip(-3, 3)
    delta = math.pi / (2 * steps)
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=device)
        v = net(x, t, labels, controls)
        x = math.cos(delta) * x + math.sin(delta) * v
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite output")
    return x.clip(-3, 3).cpu().numpy()
