"""Model longer cymbal tails with damped partials and correlated noise."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve
from .. import RATE, FRAMES

from scipy.fft import rfftfreq
from scipy.signal import find_peaks

MAX = RATE * 6

HOP = RATE // 10

CUT = FRAMES - HOP // 2

PAST = 19

FUTURE = 41

BANDS = np.array([0, 400, 900, 1600, 2400, 3600, 5200, 7200, 9600, 12800, 16500])

CENTERS = (BANDS + np.r_[BANDS[1:], RATE / 2]) / 2

HISTORY = 5 * HOP

LENGTH = MAX - CUT

FFT = 262144

MEMORY = 1536

MODES = ("fixed", "flow", "tracked")


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-28))


def table(x, *, past=False):
    """RMS dB in adjacent 100 ms cells. Last cell zero pads 50 ms."""
    n = PAST if past else PAST + FUTURE
    t = np.zeros(n * HOP)
    a = x[HOP // 2 : HOP // 2 + len(t)]
    t[: len(a)] = a
    p = abs(rfft(t.reshape(n, HOP) * np.sin(np.pi * (np.arange(HOP) + 0.5) / HOP))) ** 2
    p[:, [0, -1]] *= 0.5
    bands = np.add.reduceat(p, BANDS // 10, axis=1) * (4 / HOP**2)
    return db(np.column_stack((bands.sum(1), bands)))


def active(x):
    """Allow only tails with energy still present immediately before the join."""
    y = x[:CUT]
    return bool(y[-1102:] @ y[-1102:] > 1e-7 * (y @ y))


def decay(x, fixed):
    """Predict broad-band and frequency dependent attenuation from the past."""
    a = table(x, past=True)
    a = (a - a[:, 0].max()).clip(-110, 0)

    def fit(n):
        time = (np.arange(n) - (n - 1) / 2) * 0.1
        return time @ a[-n:] / (time @ time)

    s = 0.8 * fit(10) + 0.2 * fit(5)
    full = np.clip(s[0] * 0.9 - 1.5, -70, -4)
    bands = (0.85 * s[1:] + 0.15 * s[0]).clip(-54, -3)
    if fixed:
        bands[:] = full
    # Last cell center is 50 ms from the join.
    end = a[-3:].mean(0) + s * 0.15
    level = np.clip(end[0], a[-1, 0] - 5, a[-1, 0] + 1.5)
    weights = 10 ** ((end[1:] - end[1:].max()) / 10)
    weights /= weights.sum()
    times = np.linspace(0, LENGTH / RATE, 82)
    mixture = db((10 ** (times[:, None] * bands / 10)) @ weights)
    total = 0.5 * (full * times + mixture)
    levels = times[:, None] * bands + (total - mixture)[:, None]
    stop = np.interp(56 + level, -total, times)
    frames = np.clip(CUT + round(stop * RATE), FRAMES + HOP, MAX)
    return full, times, levels, frames


def partials(x, *, minimum=0.92):
    """Find only strong and persistent modes, with phase referenced to the join."""
    cell = len(x) // 5
    scale = HOP / cell
    win = np.hanning(len(x))
    n = 65536
    power = abs(rfft(win * x, n)) ** 2
    bins = find_peaks(
        power,
        distance=round(10 * scale),
        height=0.0003 * (win.sum() ** 2) * np.mean(x * x),
    )[0]
    bins = bins[(bins > 110) & (bins < n // 2 - 110)]
    k = bins[np.argsort(power[bins])[-40:]]
    left, center, right = np.log(power[k[:, None] + np.arange(-1, 2)] + 1e-40).T
    omega = (
        k + 0.5 * (left - right) / np.minimum(left - 2 * center + right, -1e-16)
    ) * (2 * np.pi / n)
    # Demodulate in five disjoint cells. Discard peaks with inconsistent
    # phase, including those on the shoulders of stronger nearby modes.
    t = np.arange(-len(x), 0).reshape(5, cell)
    short = np.hanning(cell)
    z = (np.exp(-1j * omega[:, None, None] * t[None, :, :]) * x.reshape(5, cell)) @ (
        short * (2 / short.sum())
    )
    speed = np.angle((z[:, 1:] * z[:, :-1].conj()).sum(1)) / cell
    z = z * np.exp(-1j * speed[:, None] * t.mean(1))
    gain = z.mean(1)
    coherence = abs(gain) / np.sqrt(np.mean(abs(z) ** 2, axis=1) + 1e-24)
    valid = (
        (coherence > minimum)
        & (abs(speed) < 2 * np.pi / RATE * scale)
        & (abs(gain) ** 2 > 0.001 * np.mean(x * x))
    )
    take = np.where(valid)[0]
    take = take[np.argsort(abs(gain[take]))[-24:]]
    return (omega + speed)[take], gain[take], coherence[take]


def modal(x, rng, *, minimum=0.92, length=LENGTH):
    """Remove fitted modes, then continue with weak random AM and phase drift."""
    w, g, c = partials(x, minimum=minimum)
    if not len(w):
        return x, np.zeros(length)
    history = (np.exp(1j * np.arange(-len(x), 0)[:, None] * w) @ g).real
    # A smooth gain envelope is linear over each 2.5 ms span. Compute
    # oscillations inside a span once and rotate them at the span boundaries.
    width = 110
    start = np.arange(0, length, width)
    fine = np.arange(width)
    knots = (
        np.arange(FUTURE + 2) * HOP
        if len(x) == HISTORY
        else np.arange(0, length + HOP, HOP // 2)
    )
    depth = np.sqrt(np.maximum(0, 1 - c**2))
    am, pm = rng.standard_normal((2, len(w), len(knots)))
    am[:, 0], pm[:, 0] = 0, 0
    u = np.exp((am * 0.42 + 1j * np.cumsum(pm * 0.65, axis=1)) * depth[:, None])
    s = np.arange(len(start) + 1) * width
    curves = np.stack([np.interp(s, knots, z) for z in u], axis=1)
    rot = np.exp(1j * start[:, None] * w) * g
    cycles = np.exp(1j * w[:, None] * fine)
    y = ((rot * curves[:-1]) @ cycles).real
    y += ((rot * np.diff(curves, axis=0)) @ cycles).real * (fine / width)
    return x - history, y.ravel()[:length]


def noise(x, rng):
    """Stationary draw from the residual spectrum conditioned on its last 35 ms."""
    window = np.ones(HISTORY)
    window[:1024] = np.sin(np.linspace(0, np.pi / 2, 1024)) ** 2
    window[-1024:] = window[:1024][::-1]
    spec = abs(rfft(window * x, FFT)) ** 2 / (window @ window)
    # A small locally smoothed component prevents phase recycling of
    # exactly frozen notches. Keep the floor tied to the residual level.
    even = np.r_[spec, spec[-2:0:-1]]
    smooth = (np.roll(even, 59) + np.roll(even, -59))[: len(spec)] / 2
    prior = 0.98 * spec + 0.02 * smooth + max(1e-15, 1e-8 * spec.mean())
    y = irfft(rfft(rng.standard_normal(FFT)) * np.sqrt(prior))
    cov = irfft(prior)[:HISTORY]
    weights = solve_toeplitz(cov[:MEMORY], x[-MEMORY:] - y[:MEMORY])
    delta = fftconvolve(weights, cov)[MEMORY:]
    out = y[MEMORY : MEMORY + LENGTH]
    out[: len(delta)] += delta
    return out


def shade(y, times, levels):
    """Time-varying, smooth spectral attenuation using squared sine overlap-add."""
    n = 4096
    hop = n // 2
    grid = rfftfreq(n, 1 / RATE)
    envelope = np.stack([np.interp(grid, CENTERS, row) for row in levels])
    window = np.sin(np.pi * (np.arange(n) + 0.5) / n)
    x = np.pad(y, (hop, n))
    out = np.zeros_like(x)
    for j in range(0, len(y) + hop, hop):
        index = np.interp(j / RATE, times, np.arange(len(times)))
        i = min(int(index), len(times) - 2)
        gain = 10 ** (
            (envelope[i] + (index - i) * (envelope[i + 1] - envelope[i])) / 20
        )
        out[j : j + n] += irfft(rfft(x[j : j + n] * window) * gain) * window
    return out[hop : hop + len(y)]


def extend(mid, seed=0, *, mode="tracked"):
    """Return 2–6 s of mono audio. Keep precisely the first 1.95 s.

    Input is a finite real floating waveform of shape (88200,) at 44100 Hz.
    The result has the same dtype. Only samples before CUT enter the forecast.
    """
    p = np.asarray(mid)
    if (
        p.shape != (FRAMES,)
        or p.dtype not in (np.float32, np.float64)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected a finite mono floating waveform at 44.1 kHz")
    if mode not in MODES or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Unknown renderer or invalid seed")
    x = p[:CUT].astype(float)
    scale = abs(x).max()
    if scale:
        x /= scale
    if not active(x):
        out = p.copy()
        out[CUT:] *= np.cos(np.linspace(0, np.pi / 2, FRAMES - CUT)) ** 2
    else:
        slope, times, levels, frames = decay(x, mode == "fixed")
        t = np.arange(-HISTORY, 0) / RATE
        recent = x[-HISTORY:] * 10 ** (-slope * t / 20)
        rms = np.sqrt(np.mean(recent**2))
        recent /= rms
        projected = np.zeros(LENGTH)
        if mode == "tracked":
            recent, projected = modal(recent, np.random.default_rng([seed, 8864]))
        fresh = noise(recent, np.random.default_rng([seed, 642]))
        tail = shade(fresh + projected, times, levels)
        out = np.empty(frames, dtype=p.dtype)
        out[:CUT] = p[:CUT]
        n = frames - CUT
        fade = min(n, round(RATE * (0.72 if frames == MAX else 0.32)))
        tail[n - fade : n] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
        out[CUT:] = tail[:n] * (scale * rms)
    out[-1] = 0
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite continuation")
    return out
