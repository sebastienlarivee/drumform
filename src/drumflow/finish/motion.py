"""Slow frequency drift for cymbal decays with sustained partials."""

import numpy as np
from .. import RATE, FRAMES
from . import cymbal as b


def _slope(cells, n):
    t = (np.arange(n) - (n - 1) / 2) / 10
    return t @ cells[-n:] / (t @ t)


def damping(x):
    """Return positive dB/s losses at the join and asymptotically, or decline.

    Use only the first 1.95 s. The caller supplies the long-cymbal prior.
    Veto obvious silence, sharp endings, secondary attacks and dominated bass.
    These checks cannot detect edits beyond the prefix.
    """
    x = np.asarray(x[: b.CUT], dtype=float)
    scale = abs(x).max()
    if scale:
        x = x / scale
    if not b.active(x):
        return None
    past = b.table(x, past=True)
    recent = past[:, 0]
    one = -_slope(past, 10)
    end = b.db(np.mean(x[-1102:] ** 2))
    if (
        recent[-1] < recent.max() - 28
        or end < recent[-1] - 6
        or not 2 < one[0] < 14
        or np.diff(recent[-10:]).min() < -5
        or (recent[5:] - np.minimum.accumulate(recent[5:])).max() > 4
        or past[-3:, 1].mean() > recent[-3:].mean() - 2
    ):
        return None
    # Keep the short-time response band-specific. Pull longer predictions
    # toward a simple frequency-dependent loss curve, with no stationary floor.
    local = np.clip(0.65 * one[1:] + 0.15 * one[0] - 0.2 * _slope(past, 16)[1:], 2, 26)
    khz = b.CENTERS / 1000
    trend = np.minimum(2.0 + 1.3 * khz + 0.9 * np.maximum(khz - 2, 0), 10)
    return local, 0.20 * local + 0.80 * trend


def levels(local, late):
    """Integrate a smooth exponential relaxation of decay rate in each band."""
    t = np.linspace(0, b.LENGTH / b.RATE, 82)
    early = -0.45 * np.expm1(-t / 0.45)
    return t, -np.outer(t - early, late) - np.outer(early, local)


def _extend(mid, seed, *, project=b.modal, schedule=None):
    p = np.asarray(mid)
    if (
        p.shape != (b.FRAMES,)
        or p.dtype not in (np.float32, np.float64)
        or not np.isfinite(p).all()
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError(
            "Expected a finite two-second floating vector and nonnegative seed"
        )
    rates = damping(p)
    if rates is None:
        return b.extend(p, seed)
    times, gains = levels(*rates)
    if schedule is not None:
        gains = schedule(p, times, gains)
    return _render(p, seed, times, gains, project=project)


def _render(p, seed, times, gains, *, project=b.modal):
    """Pair different schedules with the same projection and fade."""
    x = p[: b.CUT].astype(float)
    scale = abs(x).max()
    x /= scale
    slope = b.decay(x, False)[0]
    t = np.arange(-b.HISTORY, 0) / b.RATE
    recent = x[-b.HISTORY :] * 10 ** (-slope * t / 20)
    rms = np.sqrt(np.mean(recent**2))
    residual, tones = project(recent / rms, np.random.default_rng([seed, 8864]))
    fresh = b.noise(residual, np.random.default_rng([seed, 642]))
    tail = b.shade(fresh + tones, times, gains)
    fade = round(b.RATE * 0.72)
    tail[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    out = np.empty(b.MAX, dtype=p.dtype)
    out[: b.CUT] = p[: b.CUT]
    out[b.CUT :] = tail * (scale * rms)
    out[-1] = 0
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite continuation")
    return out


def detuning(omega, depth, knots, rng):
    """Return Hz offsets at 100 ms knots. The first 100 ms stay fixed."""
    rho = np.exp(-0.1 / 0.45)
    scale = np.sqrt(1 - rho**2)
    walks = rng.standard_normal((len(omega), len(knots)))
    for i in range(1, len(knots)):
        walks[:, i] = rho * walks[:, i - 1] + scale * walks[:, i]
    walks[:, :2] = 0
    hz = omega * b.RATE / (2 * np.pi)
    bound = np.minimum(1.4, 0.002 * hz)[:, None]
    return np.clip(walks * 1.7 * depth[:, None], -bound, bound)


def oscillators(x, rng):
    """Same partials, history, AM/PM streams and block size as Beyond.modal.

    Add the integral of slowly wandering frequency to each continued phase.
    """
    w, g, c = b.partials(x)
    if not len(w):
        return x, np.zeros(b.LENGTH)
    history = (np.exp(1j * np.arange(-len(x), 0)[:, None] * w) @ g).real
    depth = np.sqrt(np.maximum(0, 1 - c**2))
    knots = np.arange(b.FUTURE + 2) * b.HOP
    am, pm = rng.standard_normal((2, len(w), len(knots)))
    am[:, 0], pm[:, 0] = 0, 0
    u = np.exp((am * 0.42 + 1j * np.cumsum(pm * 0.65, axis=1)) * depth[:, None])

    hz = detuning(w, depth, knots, rng)
    width = 110
    start = np.arange(0, b.LENGTH, width)
    fine = np.arange(width)
    s = np.arange(len(start) + 1) * width
    # Integrate a piecewise linear frequency exactly between 100 ms knots.
    step = 2 * np.pi * b.HOP / b.RATE
    area = step * np.cumsum((hz[:, :-1] + hz[:, 1:]) / 2, axis=1)
    phase = np.column_stack([np.zeros(len(w)), area])
    index = s // b.HOP
    fraction = s % b.HOP / b.HOP
    turn = phase[:, index] + step * fraction * (
        hz[:, index] + 0.5 * fraction * np.diff(hz, axis=1)[:, index]
    )
    curves = np.stack([np.interp(s, knots, z) for z in u], axis=1) * np.exp(1j * turn.T)
    rot = np.exp(1j * start[:, None] * w) * g
    cycles = np.exp(1j * w[:, None] * fine)
    y = ((rot * curves[:-1]) @ cycles).real
    y += ((rot * np.diff(curves, axis=0)) @ cycles).real * (fine / width)
    return x - history, y.ravel()[: b.LENGTH]


def motion_decay(mid, seed):
    """Use late drift only on eligible cymbal tails. Return audio and gate state."""

    applied = damping(mid) is not None
    y = _extend(mid, seed, project=oscillators)
    if applied:
        # Keep the six-second renderer's own taper unless all remaining cells
        # are quiet well before it starts. Never cut through a later recovery.
        hop = RATE // 10
        power = np.mean(y.reshape(-1, hop) ** 2, axis=1)
        active = np.flatnonzero(power > power[:19].max() * 10 ** (-5.6))
        start = max(FRAMES, (int(active[-1]) + 1) * hop)
        end = start + 2 * hop
        if end <= len(y) - round(0.72 * RATE):
            y = y[:end].copy()
            y[start:] *= np.cos(np.linspace(0, np.pi / 2, end - start)) ** 2
            y[-1] = 0
    return y, applied
