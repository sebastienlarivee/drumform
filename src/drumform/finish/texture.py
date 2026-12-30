"""Continue the prefix with conditioned texture and a smooth overlap."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve
from .. import RATE, FRAMES
from ..dsp.lapped_hit import N, FADE as BLEND

CUT = N - BLEND

HALF = round(1.5 * RATE)

EPS = 1e-24

W = 8192

HOP = W // 2

FADE = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, BLEND))

MEMORY = 1536

HISTORY = 16384

FFT = 131072


def envelope(x, times):
    cells = np.square(x[-6 * HOP :].reshape(6, HOP)).mean(-1)
    levels = 10 * np.log10(np.maximum(cells, EPS))
    slope = np.median(levels[2:] - levels[:-2]) * RATE / (2 * HOP)
    slope = np.clip(0.9 * slope - 1.5, -90, -4)
    return np.sqrt(cells[-1]) * 10 ** (slope * (times + HOP / 2) / (20 * RATE))


def conditional(prefix, seed, end, *, local=False, past_variance=0.0):
    """Draw a stationary continuation. Only the past observations can be noisy."""
    if not np.isfinite(past_variance) or not 0 <= past_variance <= 1:
        raise ValueError("Expected a relative observation variance in [0, 1]")
    if end not in (CUT, N) or np.shape(prefix) != (N,) or not np.isfinite(prefix).all():
        raise ValueError(
            "Expected a finite complete prefix and a known prediction point"
        )
    x = np.asarray(prefix[:end], float)
    total = x @ x
    if total <= EPS or x[-1024:] @ x[-1024:] < 1e-6 * total:
        return None
    gain = envelope(x, np.arange(-HISTORY, FRAMES - end))
    recent = x[-HISTORY:] / np.maximum(gain[:HISTORY], EPS)
    if local:
        # Keep regularization near each frequency. A flat floor introduces
        # broadband hiss and an oversized join step on nearly pure bass.
        history = recent.copy()
        history[:BLEND] *= FADE[::-1]
        history[-BLEND:] *= FADE
        prior = abs(rfft(history, n=FFT)) ** 2 / max(EPS, history @ history)
        # Symmetric shifts of approximately 10 Hz on the full even spectrum.
        full = np.r_[prior, prior[-2:0:-1]]
        smooth = (np.roll(full, 31) + np.roll(full, -31))[: len(prior)] / 2
        prior = (0.98 * prior + 0.02 * smooth) * (1 - 1e-8) + 1e-8
    else:
        prior = abs(rfft(recent, n=FFT)) ** 2 / max(EPS, recent @ recent)
        prior = 0.99 * prior + 0.01
    cov = irfft(prior)[:HISTORY]
    rng = np.random.default_rng([584624, seed])
    noise = irfft(rfft(rng.standard_normal(FFT)) * np.sqrt(prior))
    # A Toeplitz solve gives K^-1 [observed past, independent past]. Convolving
    # with positive lags applies the future-to-past block of the same covariance.
    values = np.column_stack((recent[-MEMORY:], noise[:MEMORY]))
    past = cov[:MEMORY]
    if past_variance:
        # Matheron's update with independent errors on the observed history.
        # The future spectrum and cross-covariance stay exactly as estimated.
        var = past_variance * past[0]
        past = past.copy()
        past[0] += var
        values[:, 1] += np.sqrt(var) * rng.standard_normal(MEMORY)
    weights = solve_toeplitz(past, values)
    correction = fftconvolve(weights, cov[:, None], axes=0)[MEMORY:]
    future = noise[MEMORY : MEMORY + FRAMES - end]
    shift = np.zeros_like(future)
    shift[: len(correction)] = correction[:, 0]
    adjusted = future.copy()
    adjusted[: len(correction)] += correction[:, 0] - correction[:, 1]
    scale = gain[HISTORY:]
    return scale * future, scale * adjusted, scale * shift
