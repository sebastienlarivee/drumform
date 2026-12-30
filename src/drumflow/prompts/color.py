"""Multiresolution color edits with local power and transient protection."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal.windows import hann
from scipy.ndimage import uniform_filter1d
from .. import PREROLL, RATE

N = 32768


@dataclass(frozen=True)
class Layout:
    n: int
    # Interior boundaries of each partition. The outer cells are open.
    ms: tuple
    hz: tuple

    @property
    def shape(self):
        return len(self.ms) + 1, len(self.hz) + 1

    @property
    def hop(self):
        return self.n // 4


GRIDS = (
    Layout(
        256,
        (1, 3, 6, 10, 16, 26, 42, 70, 112, 180, 290, 470),
        (
            500,
            1000,
            1500,
            2000,
            2700,
            3600,
            4800,
            6000,
            7100,
            8200,
            9600,
            11500,
            13700,
            16000,
            19000,
        ),
    ),
    Layout(
        1024,
        (6, 14, 25, 45, 76, 123, 200, 330, 500),
        (
            200,
            330,
            500,
            720,
            1000,
            1280,
            1600,
            2000,
            2500,
            3150,
            4000,
            5000,
            6300,
            8000,
            9600,
            11500,
            13500,
            16000,
            19000,
        ),
    ),
    Layout(
        4096,
        (21, 48, 90, 150, 240, 400),
        (
            42,
            62,
            83,
            105,
            133,
            165,
            200,
            245,
            300,
            360,
            430,
            515,
            630,
            770,
            900,
            1080,
            1400,
            1800,
            2400,
            3250,
            4800,
            8000,
            12500,
            16000,
        ),
    ),
)


@lru_cache(24)
def geometry(g, n=N):
    # Include all overlapping windows. Constant squared overlap even at edges.
    t = np.arange(-g.hop, n + 2 * g.hop, g.hop)
    f = np.fft.rfftfreq(g.n, 1 / RATE)
    window = hann(g.n, sym=False).astype("f")
    ti = np.r_[0, np.searchsorted(t, np.array(g.ms) * RATE / 1000 + PREROLL)]
    fi = np.r_[0, np.searchsorted(f, g.hz)]
    if np.any(np.diff(np.r_[ti, len(t)]) <= 0) or np.any(
        np.diff(np.r_[fi, len(f)]) <= 0
    ):
        raise ValueError("Grid contains empty cells")
    return window, t, f, ti, fi


def stft(x, g):
    w, t, *_ = geometry(g, x.shape[-1])
    margin = 3 * g.hop
    pad = np.pad(x, ((0, 0), (margin, margin + (-x.shape[-1]) % g.hop)))
    u = np.lib.stride_tricks.sliding_window_view(pad, g.n, axis=-1)[:, :: g.hop]
    if u.shape[1] != len(t):
        raise ValueError("Frame mismatch")
    return rfft(u * w, axis=-1)


def inverse(v, g, n=N):
    win = geometry(g, n)[0]
    out = np.zeros((len(v), (v.shape[1] + 3) * g.hop), dtype=v.real.dtype)
    u = irfft(v, axis=-1) * (win / 1.5)
    for phase in range(4):
        data = u[:, phase::4].reshape(len(v), -1)
        start = phase * g.hop
        out[:, start : start + data.shape[1]] += data
    return out[:, 3 * g.hop : 3 * g.hop + n].copy()


def sums(p, ti, fi):
    return np.add.reduceat(np.add.reduceat(p, fi, -1), ti, -2)


BANDS = (200, 1000, 2000, 8000, 16000)


def interpolation(nodes, n):
    center = (np.r_[nodes, n][1:] + np.asarray(nodes) - 1) * 0.5
    x = np.arange(n)
    return np.array(
        [np.interp(x, center, row) for row in np.eye(len(nodes))], dtype="f"
    ).T.copy()


@lru_cache(24)
def masks(i, n):
    g = GRIDS[i]
    _, time, freq, ti, fi = geometry(g, n)
    t = interpolation(ti, len(time))
    f = interpolation(fi, len(freq))
    broad = np.searchsorted(freq, BANDS)
    wide = interpolation(np.r_[0, broad], len(freq))
    # Assign short windows to high frequencies and long windows to the bass.
    a = np.clip((freq - 300) / 540, 0, 1)
    b = np.clip((freq - 2300) / 2750, 0, 1)
    zone = np.array([b, a - b, 1 - a], dtype="f")[i]
    density = np.diff(np.r_[ti, len(t)])[:, None] * np.diff(np.r_[fi, len(f)])
    return t, f, wide, zone, density.astype("f")


def guarded(p, db, zone, t, wide, knee, amount):
    # Smoothly correct marginal energy changes in broad bands and timing
    # windows. Work with the entire mix as the reference, including bins
    # where a different time-frequency resolution supplies the gain.
    before_t = p.sum(1) @ t
    before_f = p.sum(0) @ wide
    baseline = p.sum() * 1.0e-7 + 1.0e-14

    def power(v):
        return np.exp2((knee / 3.0103) * np.tanh(v / knee)) * zone + (1 - zone)

    intensity = db.copy()
    for _ in range(2 if amount else 0):
        y = p * power(intensity)
        f_ratio = (before_f + baseline) / (y.sum(0) @ wide + baseline)
        intensity += (3.0103 * amount) * (wide @ np.log2(f_ratio))
        y = p * power(intensity)
        t_ratio = (before_t + baseline) / (y.sum(1) @ t + baseline)
        intensity += (3.0103 * amount) * (t @ np.log2(t_ratio))[:, None]
    return np.exp2((knee / 6.0206) * np.tanh(intensity / knee)) * zone + (1 - zone)


def correction(x, effect, i, amount, protection, focus, ceiling):
    g = GRIDS[i]
    n = x.shape[-1]
    t, f, wide, zone, density = masks(i, n)
    _, _, _, ti, fi = geometry(g, n)
    grid = stft(x, g)
    p = (grid.real**2 + grid.imag**2).sum(0)
    # Evaluate the relative emphasis of each TF coefficient within its cell.
    # Under a positive concentration request, favor strong transient bins and
    # peaks over diffuse energy. Smooth the reference to avoid cell seams.
    cells = sums(p, ti, fi) / density
    avg = t @ cells @ f.T
    floor = max(1e-15, float(p.max()) * 1e-8)
    delta = 3.0103 * np.log2((p + floor) / (avg + floor)).clip(-4.0, 4.0)
    power, peaks = effect.astype("f")
    tilt = (0.28 * amount * focus * (t @ peaks @ f.T)).clip(-0.50, 0.7)
    db = amount * (t @ power @ f.T) + tilt * delta
    scale = guarded(p, db, zone, t, wide, ceiling, protection)
    return inverse(grid * (scale - 1), g, n)


def apply(x, effects, amount=1.0, *, protect=0.8, focus=1.0, ceiling=10.0):
    """Input is a mono vector or channels first. Keep pre-roll and quiet areas."""
    a = np.asarray(x)
    if (
        a.ndim not in (1, 2)
        or a.shape[-1] < N
        or not np.isfinite(a).all()
        or a.dtype.kind != "f"
    ):
        raise ValueError("Expected a finite floating hit including the pre-roll")
    if (
        not 0 <= amount <= 6
        or not 0 <= protect <= 1
        or not 0 <= focus <= 3
        or not 1 <= ceiling <= 18
    ):
        raise ValueError("Invalid color controls")
    if len(effects) != len(GRIDS) or any(
        v.shape != (2, *g.shape) or not np.isfinite(v).all()
        for g, v in zip(GRIDS, effects, strict=True)
    ):
        raise ValueError("Invalid effect plan")
    if not amount or not any(np.any(e) for e in effects):
        return a.copy()
    signal = a.astype("f").reshape(-1, a.shape[-1])
    delta = sum(
        correction(signal, shape, i, amount, protect, focus, ceiling)
        for i, shape in enumerate(effects)
    )

    # Bound the size of a new component in local holes and prevent a long FFT
    # window from adding a swell in front of an isolated onset.
    def power(v):
        return np.maximum(
            uniform_filter1d(np.sum(v.astype(float) ** 2, axis=0), 127), 0.0
        )

    local = power(signal)
    change = power(delta)
    gate = np.sqrt(
        np.minimum(
            1.0, local * 1.65 / (change + max(1.0e-20, float(local.max()) * 1.0e-8))
        )
    )
    left = np.clip((np.arange(len(local)) - PREROLL + 72) / 100, 0, 1)
    gate = np.minimum(left, gate).astype("f")
    result = signal + delta * gate
    result *= np.sqrt(
        np.sum(signal**2, dtype=float) / max(np.sum(result**2, dtype=float), 1.0e-22)
    )
    return result.reshape(a.shape).astype(a.dtype)
