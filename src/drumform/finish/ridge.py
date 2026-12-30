"""Identify sustained high-frequency ridges."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

FIRST, STOP = 47, 372
H = 1024

START = 2560

WINDOW = np.hanning(H)


def grid(x, shift=0):
    """Same cells as longtest. Keep the complex values and ridge support."""
    frames = x[START + shift : START + shift + 29 * H].reshape(29, H)
    z = rfft(frames * WINDOW)[:, FIRST:STOP]
    p = abs(z) ** 2
    peaks = (
        (maximum_filter1d(p, 3) == p)
        & (p > 0.005 * np.maximum(p.sum(-1, keepdims=True), 0.002))
        & (
            uniform_filter1d(p, 3) * 3
            > 0.30 * np.maximum(uniform_filter1d(p, 21) * 21, 1e-10)
        )
    )
    step = z[1:] * z[:-1].conj()
    step /= np.maximum(abs(step), 1e-16)
    coherent = abs(sliding_window_view(step, 5, axis=0).mean(-1)) > 0.85
    return z, peaks, sustained(peaks, 6) & coherent


def sustained(mask, length):
    return sliding_window_view(mask, length, axis=0).all(-1)


def runs(mask, length=1):
    """Half-open runs at fixed bins."""
    edges = np.diff(mask.astype(np.int8), axis=0, prepend=0, append=0)
    for k in np.flatnonzero(mask.sum(0) >= length):
        ids = np.flatnonzero(edges[:, k])
        for i, j in ids.reshape(-1, 2):
            if j - i >= length:
                yield i, j, k
