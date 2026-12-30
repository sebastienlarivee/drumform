"""Two time scales of learned, phase-aware filtering for metallic hits."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dsp import bass, basis_timing as timing
from .filament import guarded
from . import resonance

N = 32768

SCALES = (256, 1024, 4096)


class Frame(nn.Module):
    def __init__(self, n):
        super().__init__()
        if n not in SCALES:
            raise ValueError("Unsupported frame length")
        self.h = n // 2
        self.register_buffer("bell", torch.sin(torch.pi * (torch.arange(n) + 0.5) / n))
        self.register_buffer("freq", torch.linspace(-1.0, 1.0, self.h + 1)[None, None])

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != N:
            raise ValueError("Full 32768 sample prefix required")
        # Make the half-hop edge frames explicit. No reflection or wrap.
        a = x.float().reshape(len(x), -1, self.h)
        b = torch.zeros_like(a[:, :1])
        z = torch.cat((torch.cat((b, a), 1), torch.cat((a, b), 1)), 2)
        return torch.fft.rfft(z * self.bell, norm="ortho")

    def inverse(self, z):
        x = torch.fft.irfft(z, norm="ortho") * self.bell
        return (x[:, :-1, self.h :] + x[:, 1:, : self.h]).flatten(1)

    def describe(self, z):
        power = z.real.square() + z.imag.square()
        # Relative phase of adjacent times and frequencies. Suppress angle
        # information in cells much quieter than their own frequency band.
        row = power.mean(-1, keepdim=True)
        col = power.mean(1, keepdim=True)
        floor = 1e-7 + 2e-4 * col + 2e-5 * row
        mag = torch.sqrt(power + floor)
        u = z / mag
        dt = u[:, 1:] * u[:, :-1].conj()
        df = u[:, :, 1:] * u[:, :, :-1].conj()
        dt = torch.cat([torch.zeros_like(dt[:, :1]), dt], 1)
        df = torch.cat([torch.zeros_like(df[:, :, :1]), df], 2)
        logp = 0.5 * torch.log(power + 1e-7)
        logt = 0.5 * torch.log(row + 1e-7)
        logf = 0.5 * torch.log(col + 1e-7)
        a = torch.stack(
            (
                logp * 0.25,
                (logp - logt) * 0.5,
                (logp - logf) * 0.5,
                torch.tanh(logp - logt),
                torch.tanh(logp - logf),
                dt.real,
                dt.imag,
                df.real,
                df.imag,
                self.freq.expand_as(power),
            ),
            dim=-1,
        )
        return a.permute(0, 3, 1, 2)


class Layer(nn.Module):
    def __init__(self, width, dt, df):
        super().__init__()
        self.conv = nn.Conv2d(width, width, (3, 3), padding=(dt, df), dilation=(dt, df))
        self.proj = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + 0.5 * self.proj(F.silu(self.conv(F.silu(x))))


def protect(old, new):
    """Control the local waveform energy on a grid independent of the FFT."""

    def rms(x):
        return torch.sqrt(x.reshape(len(x), -1, 128).square().mean(2) + 1e-10)

    change = (rms(old) / rms(new)).clamp(0.25, 4)
    # Half-step interpolation over the hop with constant endpoints.
    t = (torch.arange(128, device=old.device, dtype=old.dtype) + 0.5) / 128
    c = torch.cat([change[:, :1], change, change[:, -1:]], 1)
    level = c[:, :-1, None] * (1 - t) + c[:, 1:, None] * t
    return new * level.flatten(1)[:, 64:-64]


class Treble(nn.Module):
    """Project corrections into the 120 signed uniform high bins per hop."""

    def __init__(self):
        super().__init__()
        u = torch.arange(128, dtype=torch.float64) + 0.5
        q = torch.cos((torch.pi / 128) * u[:, None] * u[:8]) / 8
        angle = (torch.pi / 256) * u[:64]
        self.register_buffer("c", angle.cos().float())
        self.register_buffer("s", angle.sin().float())
        self.register_buffer("low", q.float())

    def _fold(self, x, s):
        a, b = x[:, :, :64], x[:, :, 64:]
        left, right = b[:, :-1], a[:, 1:].flip(-1)
        newb = left * self.c - s * right
        newa = (self.c * right + s * left).flip(-1)
        return torch.cat(
            [torch.cat([a[:, :1], newa], 1), torch.cat([newb, b[:, -1:]], 1)], 2
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            f = self._fold(x.float().reshape(len(x), -1, 128), self.s)
            u = f - (f @ self.low) @ self.low.T
            return self._fold(u, -self.s).flatten(1)


class Filter(nn.Module):
    def __init__(self, n, width=24):
        super().__init__()
        self.frame = Frame(n)
        self.stem = nn.Conv2d(10, width, 3, padding=1)
        self.label = nn.Embedding(2, width)
        nn.init.normal_(self.label.weight, std=0.15)
        self.blocks = nn.Sequential(
            *(Layer(width, t, f) for t, f in ((1, 1), (1, 2), (2, 1), (2, 4), (1, 1)))
        )
        self.head = nn.Conv2d(width, 6, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, y):
        z = self.frame(x)
        a = self.stem(self.frame.describe(z))
        a = self.blocks(a + self.label(y - 3)[:, :, None, None].to(a.dtype))
        gain, theta, lp, lq, rp, rq = self.head(F.silu(a)).float().tanh().unbind(1)
        center = torch.polar((gain * 1.30).exp(), theta * 0.85) - 1
        # The envelope suppresses transfer into dead frames. A following hop
        # can still reinforce the current one under independently varying phase.
        power = z.abs().square().mean(-1, keepdim=True)
        scale = (power + 1.0e-9).sqrt()
        unit = z / scale
        blank = torch.zeros_like(z[:, :1])
        left = torch.cat((blank, unit[:, :-1]), 1)
        right = torch.cat((unit[:, 1:], blank), 1)
        other = left * torch.complex(lp, lq) + right * torch.complex(rp, rq)
        return self.frame.inverse(z * center + 0.48 * scale * other)


WIDTH = (2, 2, 4, 4, 7, 9, 10, 6, 8, 8)


def spectrum(x):
    if x.ndim != 2 or x.shape[1] != N:
        raise ValueError("Expected 32768 untapered samples")
    z = torch.fft.rfft(x.float(), norm="ortho")
    p = (z.real.square() + z.imag.square())[:, 1024:16384]
    return z, torch.stack(
        [
            q.reshape(len(p), 256, n).mean(-1)
            for q, n in zip(
                p.split([256 * w for w in WIDTH], dim=1), WIDTH, strict=True
            )
        ],
        -1,
    )


def project(x, target):
    """Pull toward predicted lines with a per-band gain anchor."""
    if target.shape != (len(x), 256, 10):
        raise ValueError("Expected predicted Atlas powers")
    z, p = spectrum(x)
    p = p.clamp_min(1.0e-10)
    q = target.clamp_min(1.0e-10)
    relative = (q / q.mean(1, keepdim=True)) / (p / p.mean(1, keepdim=True))
    # Half the log-power change would be full correction.
    gain = relative.clamp(1.0 / 25.0, 25.0).pow(0.41) - 1.0
    gain = torch.cat(
        [gain[:, :, i, None].expand(-1, -1, w).flatten(1) for i, w in enumerate(WIDTH)],
        1,
    )
    return x + torch.fft.irfft(z * F.pad(gain, (1024, 1)), norm="ortho")


class Lens(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.slow = Filter(4096, width)
        self.fast = Filter(1024, width)
        self.treble = Treble()

    @property
    def frame(self):
        return self.fast.frame

    def forward(self, x, y, amount=1.0, *, lines=None):
        if lines is None:
            raise ValueError("Lens requires the jointly sampled spectrum")
        a = x.float()
        b = a + self.slow(a, y)
        # Gain-matching before the short pass prevents long Fourier ripples
        # in dead parts of a short or choked hat.
        v = protect(a, project(b, lines))
        v = v + self.fast(v, y)
        level = protect(a, v)
        r = a.reshape(len(a), -1, 128)
        u = level.reshape_as(r)

        def rms(x):
            return x.square().mean(-1, keepdim=True).add(1.0e-10).sqrt()

        safe = u * (1.5 * rms(r) / rms(u)).clamp(max=1.0)
        return a + amount * self.treble(safe.flatten(1) - a)


@torch.inference_mode()
def apply(wave, labels, fields, net, amount=1.0):
    """Filter generated hats and cymbals. Use their own unnormalized dB fields."""
    x = np.asarray(wave, float)
    y = np.asarray(labels)
    b = np.asarray(fields)
    if (
        x.ndim != 2
        or x.shape[1] != 32768
        or not len(x)
        or b.shape != (len(x), 256, 10)
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
        or y.shape != (len(x),)
        or not np.isin(y, [3, 4]).all()
        or y.dtype.kind not in "iu"
        or not 0 <= amount <= 1.0
        or net.training
    ):
        raise ValueError(
            "Expected frozen phase filter and matching generated spectral lines"
        )
    dev = net.frame.bell.device
    scale = np.sqrt((x**2).mean(1, keepdims=True)).clip(1.0e-12)
    high = timing.treble(x / scale)
    a = torch.as_tensor(np.ascontiguousarray(high), device=dev, dtype=torch.float32)
    k = torch.as_tensor(y, device=dev, dtype=torch.long)
    lines = torch.as_tensor(
        10.0 ** (np.clip(b.astype(float), -100.0, 50.0) * 0.1),
        device=dev,
        dtype=torch.float32,
    )
    u = net(a, k, amount, lines=lines)
    delta = (u - a).cpu().numpy().astype(float)
    return x + scale * timing.treble(delta)


def render(wave, fields, labels, seeds, net):
    b = np.asarray(fields, dtype=float)
    cymbal = labels == 4
    soft = bass.apply_db(
        np.asarray(wave, dtype=float),
        b[:, :, 50],
        amount=np.where(cymbal, 0.82, 0.50),
        protect=512,
        fade=1024,
    )
    mild = soft.copy()
    if cymbal.any():
        mild[cymbal] = resonance.apply(
            soft[cymbal], b[cymbal, :, 40:50], np.asarray(seeds)[cymbal], mild=True
        )
    x = soft + 0.48 * (mild - soft)
    return guarded(soft, apply(x, labels, fields[..., 40:50], net))
