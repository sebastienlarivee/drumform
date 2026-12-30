"""Equivariant flow over paired high-frequency coefficients."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dsp import basis_sphere as sphere, lapped_hit as h, basis_timing as timing
from . import dips


class HighRotation(nn.Module):
    """Map [batch, 256, 120] uniform treble to interleaved Atlas FFT lanes.

    Channels in each input hop are signed DCT-IV coefficients 8 through
    127 in order, before any level normalization or Family regrouping.
    Both directions return float32. Use full float32 matmul precision.
    """

    widths = (2, 2, 4, 4, 7, 9, 10, 6, 8, 8)

    @staticmethod
    def _cosine(width):
        t = np.arange(width) + 0.5
        return np.cos(np.pi / width * np.outer(t, t)) * np.sqrt(2 / width)

    @staticmethod
    def _angle(half):
        return np.pi * (np.arange(half) + 0.5) / (4 * half)

    @classmethod
    def _basis(cls, w, left, right):
        """One folded analysis block as a matrix on two hops of samples."""
        h = w // 2
        angle = cls._angle(h)
        fold = np.eye(w, 2 * w, k=h)
        j = np.arange(h)
        if left:
            fold[j, h + j] = np.cos(angle[::-1])
            fold[j, h - 1 - j] = np.sin(angle[::-1])
        if right:
            fold[h + j, w + j] = np.cos(angle)
            fold[h + j, 2 * w - 1 - j] = -np.sin(angle)
        return cls._cosine(w)[-120:] @ fold

    @classmethod
    def _phase(cls):
        """Cancel the same-bin phase shift between the two analysis grids.

        For input tone j+1024 and proxy tone j, the carriers line up at
        every hop. A sample pair at local offsets l,m contributes phase
        2*pi*(l/32 + j*(15*l-16*m)/491520). Sum the three block types
        and evaluate all 15359 interior frequencies with one FFT.
        """
        cross = np.zeros((256, 240))
        for left, right, count in (
            (False, True, 1),
            (True, True, 254),
            (True, False, 1),
        ):
            cross += count * (
                cls._basis(128, left, right).T @ cls._basis(120, left, right)
            )
        physical = np.arange(-64, 192)[:, None]
        proxy = np.arange(-60, 180)[None, :]
        order = 16 * proxy - 15 * physical
        carrier = cross * np.exp(2j * np.pi * physical / 32)
        impulse = np.zeros(491520, dtype=np.complex128)
        np.add.at(impulse, order, carrier)
        response = np.fft.fft(impulse)[1:15360]
        return response.conj() / np.abs(response)

    def __init__(self):
        super().__init__()

        def buffer(name, a):
            self.register_buffer(
                name, torch.tensor(a, dtype=torch.float32), persistent=False
            )

        buffer("cosine", self._cosine(120))
        angle = self._angle(60)
        buffer("c", np.cos(angle))
        buffer("s", np.sin(angle))
        phase = self._phase() * np.sqrt(2.0)
        buffer("phase", np.stack([phase.real, phase.imag], axis=-1))
        offsets = np.cumsum((0, *self.widths)) * 256
        order = np.concatenate(
            [
                np.arange(a, b).reshape(256, -1)
                for a, b in zip(offsets[:-1], offsets[1:])
            ],
            axis=-1,
        ).ravel()
        for name, idx in (("pack", order), ("unpack", np.argsort(order))):
            self.register_buffer(
                name, torch.tensor(idx, dtype=torch.long), persistent=False
            )

    @staticmethod
    def _check(x):
        if (
            x.ndim != 3
            or x.shape[1:] != (256, 120)
            or x.shape[0] == 0
            or x.dtype != torch.float32
        ):
            raise ValueError("Expected float32 uniform treble [batch,256,120]")

    def _fold(self, x, s):
        # Pair the second half of each hop with the mirrored first half
        # of the next. Leave the exterior half hops alone.
        a = x[:, :-1, 60:]
        b = x[:, 1:, :60].flip(-1)
        left = torch.cat((x[:, :1, :60], (self.c * b + s * a).flip(-1)), dim=1)
        right = torch.cat((self.c * a - s * b, x[:, -1:, 60:]), dim=1)
        return torch.cat((left, right), dim=-1)

    def forward(self, x):
        self._check(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            wave = self._fold(x @ self.cosine, -self.s).flatten(1)
            z = torch.fft.rfft(wave, norm="ortho")
            edge = torch.stack((z[:, 0].real, z[:, -1].real), dim=-1)[:, None]
            mid = torch.view_as_real(z[:, 1:-1] * torch.view_as_complex(self.phase))
            lanes = torch.cat((edge, mid), dim=1).index_select(1, self.pack)
            return lanes.reshape(x.shape)

    def inverse(self, x):
        self._check(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            lanes = x.reshape(x.shape[0], 15360, 2).index_select(1, self.unpack)
            mid = torch.view_as_complex(lanes[:, 1:]) * (
                torch.view_as_complex(self.phase).conj() * 0.5
            )
            z = torch.cat((lanes[:, :1, 0], mid, lanes[:, :1, 1]), dim=1)
            wave = torch.fft.irfft(z, n=30720, norm="ortho").reshape(x.shape)
            return self._fold(wave, self.s) @ self.cosine


BINS = 15360

WIDTHS = (2, 2, 4, 4, 7, 9, 10, 6, 8, 8)

LAGS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def geometry():
    widths = np.repeat(WIDTHS, 256)
    cell = np.repeat(np.arange(len(widths)), widths)
    k = np.arange(BINS)
    width = widths[cell]
    within = (k - (np.cumsum(widths) - widths)[cell] + 0.5) / width
    pos = np.column_stack(
        (
            k / BINS,
            width / 10.0,
            within - 0.5,
            np.cos(2 * np.pi * within),
            np.sin(2 * np.pi * within),
        )
    )
    return (
        torch.tensor(cell, dtype=torch.long),
        torch.tensor(pos, dtype=torch.float32),
    )


def to_pairs(v, rotation):
    """Unscaled high coordinates to physical order. Keep DC and Nyquist together."""
    packed = rotation(v)
    return packed.reshape(len(v), BINS, 2)[:, rotation.unpack]


def from_pairs(z, rotation):
    return rotation.inverse(z[:, rotation.pack].reshape(len(z), 256, 120))


def normalize(z):
    """Set mean per real coordinate inside each generated spectral cell to one."""
    if z.ndim != 3 or z.shape[1:] != (BINS, 2):
        raise ValueError("Expected full ordered spectrum")
    out = []
    for v, m in zip(z.split([256 * r for r in WIDTHS], dim=1), WIDTHS, strict=True):
        group = v.reshape(len(z), 256, 2 * m)
        rms = group.square().mean(-1, keepdim=True).clamp_min(1.0e-16).sqrt()
        out.append((group / rms).reshape(len(z), -1, 2))
    return torch.cat(out, 1)


def prepare(fields, y, cell, pos):
    """Return compressed band and frequency conditions. Both input maps are physical dB."""
    if fields.ndim != 3 or fields.shape[1:] != (256, 20) or y.shape != (len(fields),):
        raise ValueError("Expected paired Atlas fields and class labels")
    time, db = fields.float().transpose(1, 2).chunk(2, dim=1)
    power = torch.softmax(time * (math.log(10) / 10), dim=-1)
    # With random time-local excitation, these are the expected correlations
    # of bins separated by the chosen lags, apart from a half-frame delay.
    f = torch.fft.rfft(power)[:, :, list(LAGS)]
    moments = torch.view_as_real(f).flatten(2)
    tag = (y.float() - 3.5).reshape(-1, 1, 1).expand(-1, 10, 1)
    env = torch.cat([moments, tag], dim=2)
    level = 10 / math.log(10) * torch.logsumexp(
        db * (math.log(10) / 10), dim=-1, keepdim=True
    ) - 10 * math.log10(256)
    shape = (db - level).clamp(-60, 40)
    near = F.avg_pool1d(F.pad(shape, (3, 3), mode="replicate"), 7, stride=1)
    spectral = torch.stack(
        [db.clamp(-100, 50) / 40, shape / 15, (shape - near) / 8], -1
    )
    return env, spectral.reshape(len(y), 2560, 3), cell, pos


def condition(data, i, j):
    env, spec, cell, pos = data
    selected = cell[j]
    return torch.cat((env[i, selected // 256], spec[i, selected], pos[j]), -1)


def neighbors(x, d):
    left = F.pad(x[:, :-d], (0, 0, d, 0))
    right = F.pad(x[:, d:], (0, 0, 0, d))
    return left, right


def product(a, b):
    x, y = a.unbind(-1)
    u, v = b.unbind(-1)
    return torch.stack((x * u - y * v, x * v + y * u), -1)


class Layer(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.d = d
        self.norm = nn.LayerNorm(width)
        self.merge = nn.Linear(width * 2, width * 2)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        h = self.norm(x)
        left, right = neighbors(h, self.d)
        side = torch.cat([left.chunk(2, dim=-1)[0], right.chunk(2, dim=-1)[1]], -1)
        a, b = self.merge(torch.cat([h, side], -1)).chunk(2, -1)
        return x + 0.5 * self.out(a * F.silu(b))


class Filament(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        # 33 known channels, one magnitude, six phase differences, eight time features.
        self.stem = nn.Linear(48, width)
        self.blocks = nn.Sequential(
            *(Layer(width, d) for d in (1, 1, 2, 4, 8, 4, 2, 1))
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 14))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer(
            "clock",
            torch.arange(1, 5, dtype=torch.float32)[None] * math.pi,
            persistent=False,
        )

    def forward(self, x, t, c):
        power = x.square().sum(-1, keepdim=True)
        unit = x / (power + 0.05).sqrt()
        rotation = torch.stack((unit[..., 0], -unit[..., 1]), -1)
        views = []
        bank = [x]
        for d in (1, 2, 3):
            shifted = neighbors(unit, d)[0]
            views.append(product(rotation, shifted))
            bank.extend(neighbors(x, d))
        w = t[:, None] * self.clock
        time = torch.cat((w.sin(), w.cos()), 1)[:, None].expand(-1, x.shape[1], -1)
        h = torch.cat([c, torch.log(power + 0.05), *views, time], -1)
        weights = (
            self.head(self.blocks(self.stem(h)))
            .float()
            .reshape(len(x), x.shape[1], 7, 2)
        )
        return product(weights, torch.stack(bank, 2)).sum(2)


@torch.inference_mode()
def generate(net, fields, y, seeds, steps=20):
    """One seeded sample per hit, without a chunk seam across bands."""
    dev = next(net.parameters()).device
    n = len(fields)
    if (
        np.shape(fields) != (n, 256, 20)
        or np.shape(y) != (n,)
        or not np.isin(y, [3, 4]).all()
        or np.shape(seeds) != (n,)
        or steps < 1
        or n < 1
    ):
        raise ValueError("Expected valid metal hit cues")
    z = torch.stack(
        [
            torch.randn((BINS, 2), generator=torch.Generator().manual_seed(int(s)))
            for s in seeds
        ]
    ).to(dev)
    b = torch.as_tensor(fields, dtype=torch.float32, device=dev)
    k = torch.as_tensor(y, dtype=torch.long, device=dev)
    aux = prepare(b, k, *(u.to(dev) for u in geometry()))
    c = condition(
        aux,
        torch.arange(n, device=dev)[:, None],
        torch.arange(1, BINS, device=dev)[None, :].expand(n, -1),
    )
    h = math.pi * 0.5 / steps
    a = z[:, 1:]
    for j in range(steps):
        v = net(a, a.new_full((n,), j / steps), c)
        a = math.cos(h) * a + math.sin(h) * v
    v = normalize(torch.cat([z[:, :1], a], dim=1))
    if not v.isfinite().all():
        raise ValueError("Nonfinite draw")
    return v.cpu().numpy()


def prior(white, fields, rotation, bands):
    # The first part of the source has the correct timescale and band
    # envelopes before normalizing spectral cells. Provide a small second
    # independent Gaussian so every trajectory starts with full support.
    if white.shape != (len(fields), 2, BINS, 2) or fields.shape[1:] != (256, 20):
        raise ValueError("Expected two draws and paired power maps")
    drive = white[:, 1].reshape(len(fields), 256, 120)
    amplitude = (
        fields[:, :, :10].float().clamp(-100, 50)[:, :, bands] * (math.log(10) / 20)
    ).exp()
    colored = normalize(to_pairs(drive * amplitude, rotation))
    return 0.96 * colored + 0.28 * white[:, 0]


@torch.inference_mode()
def bridge(net, fields, y, seeds, rotation, steps=20):
    """One seeded sample per hit, without a chunk seam across bands."""
    dev = next(net.parameters()).device
    n = len(fields)
    if (
        np.shape(fields) != (n, 256, 20)
        or np.shape(y) != (n,)
        or not np.isin(y, [3, 4]).all()
        or np.shape(seeds) != (n,)
        or steps < 1
        or n < 1
    ):
        raise ValueError("Expected valid metal hit cues")
    white = torch.stack(
        [
            torch.randn((2, BINS, 2), generator=torch.Generator().manual_seed(int(s)))
            for s in seeds
        ]
    ).to(dev)
    b = torch.as_tensor(fields, dtype=torch.float32, device=dev)
    k = torch.as_tensor(y, dtype=torch.long, device=dev)
    bands = torch.tensor(np.repeat(np.arange(10), np.array(WIDTHS) * 2), device=dev)
    z = prior(white, b, rotation, bands)
    aux = prepare(b, k, *(u.to(dev) for u in geometry()))
    c = condition(
        aux,
        torch.arange(n, device=dev)[:, None],
        torch.arange(1, BINS, device=dev)[None, :].expand(n, -1),
    )
    h = math.pi * 0.5 / steps
    a = z[:, 1:]
    for j in range(steps):
        v = net(a, a.new_full((n,), j / steps), c)
        a = math.cos(h) * a + math.sin(h) * v
    v = normalize(torch.cat([z[:, :1], a], dim=1))
    if not v.isfinite().all():
        raise ValueError("Nonfinite draw")
    return v.cpu().numpy()


def direction_time(rotation, pairs, maps):
    """Uniform lapped coefficients before restoring local band power."""
    cell, _ = geometry()
    lines = torch.as_tensor(maps[:, :, 40:50], dtype=torch.float32)
    power = lines.transpose(1, 2).reshape(len(maps), 2560)[:, cell]
    amplitude = torch.exp(power.clamp(-100, 50) * (np.log(10.0) / 20))
    return from_pairs(pairs * amplitude[..., None], rotation).numpy().astype(float)


def fields(maps):
    x = np.asarray(maps, dtype=float)
    if (
        x.ndim != 3
        or not len(x)
        or x.shape[1:] != (256, 171)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected generated directions, profile and power fields")
    return x


def uniform(maps, *, normalize=True):
    """Raw 128-point inverse, with optional projection to local band RMS."""
    x = fields(maps)
    direction = x[..., 51:]
    lo = x[..., :8] * h.gains(x[..., 8:12])[..., h.OWNER[:8]]
    if normalize:
        proxy = x[..., :30].copy()
        proxy[..., 12:22] = x[..., 30:40]
        direction = sphere.project(proxy, direction)
    hi = direction * h.gains(x[..., 30:40])[..., sphere.OWNER]
    frames = np.concatenate([lo, hi], -1)
    return timing.UNIFORM.inverse(frames.reshape(len(x), h.N))


def guarded(dry, processed):
    """Protect the first three frames of the high subspace, including pre-roll."""
    grid = timing.UNIFORM
    v = grid.forward(processed - dry)
    frames = v.reshape(len(dry), 256, 128)
    frames[:, :, :8] = 0.0
    frames[:, :3] = 0.0
    frames[:, 3:6] *= np.array([0.15, 0.5, 0.85])[None, :, None]
    return dry + grid.inverse(v)


def unit(x):
    energy = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Silent input")
    return x / energy


def render(dry, maps, labels, pred, rotation, *, antiresonance=False):
    time = direction_time(rotation, torch.from_numpy(pred), maps)
    treble = unit(uniform(np.concatenate((maps, time), axis=-1)))
    out = guarded(dry, treble)
    if antiresonance:
        out = np.stack(
            [
                dips.apply(u) if label == 4 else u
                for u, label in zip(out, labels, strict=True)
            ]
        )
    return unit(out)
