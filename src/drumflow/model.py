"""Tonal704. Coupled temporal and spectral streams with a joint timbre prediction."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DILATIONS = (1, 1, 2, 4, 0, 8, 16, 32, 0, 16, 8, 4, 0, 2, 1, 1)


def sincos(t, width):
    freq = torch.exp(
        torch.arange(0, width, 2, device=t.device, dtype=torch.float32)
        * (-math.log(10000) / width)
    )
    angle = t[..., None] * freq
    return torch.cat([angle.cos(), angle.sin()], dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mod = nn.Linear(d, 6 * d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d)
        )
        self.norm = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, x, c):
        B, L, D = x.shape
        s, b, g, r, a, h = self.mod(c)[:, None].chunk(6, dim=-1)
        z = self.norm(x) * (1 + s) + b
        q, k, v = (
            self.qkv(z).reshape(B, L, 3, D // 64, 64).permute(2, 0, 3, 1, 4).unbind()
        )
        z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
        x = x + g * self.proj(z)
        return x + h * self.ff(self.norm(x) * (1 + r) + a)


class Filter(nn.Conv2d):
    """A 1-D convolution using the same channels-last GPU kernels as the 2-D model."""

    def __init__(self, a, b, k, stride=1, padding=0, dilation=1):
        super().__init__(
            a,
            b,
            (1, k),
            stride=(1, stride),
            padding=(0, padding),
            dilation=(1, dilation),
        )
        self.to(memory_format=torch.channels_last)

    def forward(self, x):
        return (
            super()
            .forward(x.unsqueeze(-2).contiguous(memory_format=torch.channels_last))
            .squeeze(-2)
        )


class DilatedBlock(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.cond = nn.Linear(w, 2 * w)
        self.a = Filter(w, 2 * w, 3, padding=d, dilation=d)
        self.b = nn.Linear(w, w)
        nn.init.zeros_(self.cond.bias)

    def forward(self, x, c):
        scale, shift = self.cond(c)[:, None].chunk(2, -1)
        h = (1 + scale) * self.norm(x) + shift
        h = self.a(h.transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, -1)
        return x + self.b(a * torch.sigmoid(b))


class Exchange(nn.Module):
    """Cross-attend in both directions without assuming shared positions."""

    def __init__(self, w, r):
        super().__init__()
        self.heads = r // 64
        self.temporal = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 3 * r))
        self.spectral = nn.Sequential(nn.LayerNorm(r), nn.Linear(r, 3 * r))
        self.to_time = nn.Linear(r, w, bias=False)
        self.to_freq = nn.Linear(r, r, bias=False)
        nn.init.zeros_(self.to_time.weight)
        nn.init.zeros_(self.to_freq.weight)

    def forward(self, t, f):
        n = len(t)
        b = torch.cat((self.temporal(t), self.spectral(f)))
        q, k, v = (
            b.reshape(2 * n, t.shape[1], 3, self.heads, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

        def flip(x):
            a, b = x.chunk(2)
            return torch.cat((b, a))

        bridge = F.scaled_dot_product_attention(q, flip(k), flip(v)).transpose(1, 2)
        u, v = bridge.reshape(2 * n, t.shape[1], -1).chunk(2)
        return t + self.to_time(u), f + self.to_freq(v)


def physical():
    # Synthesize the same 256 frames with hop eight. This gives 2,048
    # real samples at 1/16 rate, representing the same 743 ms. Rotate
    # into 1,024 pairs. DC and Nyquist share the first pair.
    m = 8
    v = np.arange(m, dtype=np.float64) + 0.5
    dct = np.cos(np.pi / m * v[:, None] * v) * np.sqrt(2.0 / m)
    a = np.eye(256 * m).reshape(-1, 256, m) @ dct
    p = v[:4] * (np.pi / 16)
    c, s = np.cos(p), np.sin(p)
    u, w = a[:, :-1, 4:].copy(), a[:, 1:, 3::-1].copy()
    a[:, :-1, 4:] = c * u + s * w
    a[:, 1:, 3::-1] = c * w - s * u
    z = np.fft.rfft(a.reshape(len(a), -1), norm="ortho")
    pair = np.stack([z[:, :1024].real, z[:, :1024].imag], -1)
    pair[:, 1:] *= np.sqrt(2)
    pair[:, 0, 1] = z[:, -1].real
    return torch.tensor(pair.reshape(len(a), -1), dtype=torch.float32)


def stack(width):
    return nn.ModuleList(
        DilatedBlock(width, d) if d else AttentionBlock(width) for d in DILATIONS
    )


class Tonal704(nn.Module):
    """256 frames and 52 channels. Load the 64k EMA before sampling."""

    def __init__(self):
        super().__init__()
        w, r = 704, 320
        # Channel 3 is stereo width and is applied after mono synthesis.
        self.register_buffer(
            "columns",
            torch.tensor([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]),
            persistent=False,
        )
        self.register_buffer("table", torch.zeros(6, 2, 256, 50))
        self.register_buffer("position", torch.zeros(6, 256, 29))
        self.register_buffer("weights", torch.zeros(1, 256, 50))
        self.register_buffer("physical", physical(), persistent=False)
        self.project = nn.Linear(30 + 29, w)
        self.time = nn.Sequential(nn.Linear(64, w), nn.SiLU(), nn.Linear(w, w))
        self.tag = nn.Embedding(6, w)
        self.attrs = nn.Sequential(
            nn.Linear(len(self.columns), w), nn.SiLU(), nn.Linear(w, w)
        )
        self.blocks = stack(w)
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 30))
        self.local = nn.Linear(10, w, bias=False)
        self.extra = nn.Linear(w, 10)
        self.freq_input = nn.Linear(26, r)
        self.freq_condition = nn.Linear(w, r)
        self.fblocks = stack(r)
        self.links = nn.ModuleList(Exchange(w, r) for _ in range(3))
        self.freq_out = nn.Sequential(nn.LayerNorm(r), nn.Linear(r, 10))
        self.style = nn.Sequential(
            nn.Linear(65, w), nn.SiLU(), nn.Linear(w, w, bias=False)
        )
        self.readout = nn.Sequential(
            nn.Linear(65 + 2 * w + r, w),
            nn.SiLU(),
            nn.Linear(w, w),
            nn.SiLU(),
            nn.Linear(w, 64),
        )
        self.hear = nn.Linear(1, r, bias=False)
        self.level = nn.Linear(r, 1)
        self.pair_in = nn.Linear(9, r, bias=False)
        self.pair_out = nn.Linear(r, 8, bias=False)

    def forward(self, x, t, cond, *, offset=None, shift=None):
        # Apply the text shift to what the model sees, never to the solver state.
        if shift is not None:
            x = x.clone()
            x[:, :64, 50].add_(shift)
        y, z = cond
        known = z[:, 12:13]
        code = known * z[:, 13:] + (1 - known) * x[:, :64, 50]
        spec = torch.cat([known, code], -1)
        style = self.style(spec)
        if offset is not None:
            style = style + offset.to(style.dtype)
        c = F.silu(
            self.time(sincos(t * 100, 64))
            + self.tag(y)
            + self.attrs(z[:, self.columns])
            + style
        )
        d = self.freq_condition(c)
        pos = self.position[y]
        a = self.project(torch.cat((x[..., :30], pos), -1)) + self.local(x[..., 30:40])
        b = self.freq_input(torch.cat((x[..., 40:50], pos[..., :16]), -1)) + self.hear(
            x[..., 51:52]
        )
        with torch.autocast(x.device.type, enabled=False):
            v = x[..., :8].float().flatten(1) @ self.physical
            pair = v.reshape(-1, 256, 8)
            level = (pair.square().mean(-1, keepdim=True) + 1e-5).log()
        b = b + self.pair_in(torch.cat([pair, level], -1))
        for i, (m, n) in enumerate(zip(self.blocks, self.fblocks, strict=True)):
            a = m(a, c)
            b = n(b, d)
            if i in (3, 7, 11):
                a, b = self.links[i // 4](a, b)
        a = self.out[0](a)
        b = self.freq_out[0](b)
        h = self.out[1](a)
        residual = self.pair_out(b)
        with torch.autocast(x.device.type, enabled=False):
            add = residual.float().flatten(1) @ self.physical.T
            h = torch.cat([h[..., :8] + add.reshape(-1, 256, 8), h[..., 8:]], -1)
        v = self.readout(torch.cat([spec, c, a.mean(1), b.mean(1)], 1))
        return torch.cat(
            (
                h,
                self.extra(a),
                self.freq_out[1](b),
                F.pad(v, (0, 192)).unsqueeze(-1),
                self.level(b),
            ),
            dim=2,
        )
