"""Measurable class-relative drum controls. All scales are fitted to training only."""

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann
from drumform import RATE, PREROLL, FRAMES


NAMES = (
    "attack",
    "body",
    "decay",
    "width",
    "bass",
    "low_mid",
    "upper_mid",
    "air",
    "ring",
    "pitch",
    "resonance",
    "crest",
)
W = hann(882, sym=False).astype("f")
CENTERS = np.rint(np.arange(100) * RATE * 0.005).astype(int)


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-14))


def analyze(x):
    # Waveform (time,channels). Invariant to a common stereo gain and polarity.
    x = x[:FRAMES]
    energy = np.sum(x.astype("d") ** 2, axis=1)
    cum = energy.cumsum()
    total = max(cum[-1], 1.0e-18)
    start = np.searchsorted(cum, [0.1 * total, 0.5 * total, 0.95 * total])
    times = np.maximum(1, (start - PREROLL) / 44.1)
    side = ((x[:, 0] - x[:, 1]) ** 2).sum(dtype="d") / (2 * total)
    crest = db(np.max(np.abs(x)) ** 2 / (total / (FRAMES * 2)))
    h = np.zeros((23000 + 882, 2), dtype="f")
    h[441 : 441 + min(len(x), 23000)] = x[:23000]
    f = np.lib.stride_tricks.sliding_window_view(h, 882, axis=0)[CENTERS]
    pooled = (np.abs(rfft(f * W, axis=-1)) ** 2).sum((0, 1), dtype="d")
    bands = pooled[160:320].reshape(8, 20)
    share = 100 * bands.max(1).sum() / max(1.0e-12, bands.sum())
    b = np.add.reduceat(pooled, [0, 4, 20, 40, 160, 320])
    floor = max(pooled.sum() * 1.0e-7, 1e-18)
    a, bm, c, d, e, g = b + floor
    spectrum = [db(a / (bm + c + d + e)), db(bm / (c + d)), db(d / (bm + c)), db(e / d)]
    # A low-frequency peak location, not a pitch label for unpitched sources.
    lo = (np.abs(rfft(x[:8192], n=8192, axis=0)) ** 2).sum(1, dtype="d")
    tone = (np.argmax(lo[6:279]) + 6) * RATE / 8192
    mids = pooled[20:160].reshape(7, 20)
    res = 100 * mids.max(1).sum() / max(1e-12, mids.sum())
    return np.array(
        [
            *np.log2(times),
            db(side + 0.0002),
            *spectrum,
            np.log2(max(share, 1)),
            np.log2(tone),
            np.log2(max(1, res)),
            crest,
        ],
        dtype="f",
    )
