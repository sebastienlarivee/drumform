"""Optional boundary fade for complete mono lapped hits, before the end taper."""

import numpy as np
from scipy.signal import butter, sosfilt

from drumflow import PREROLL as P, RATE
from .lapped_hit import N

# Compare onset energy after isolating the high-frequency component.
BAND = butter(4, [2000, 16000], btype="bandpass", fs=RATE, output="sos")
END = P + 16
WINDOW = P + 1024


def ramp(start, stop):
    """Quintic rise with sample offsets relative to alignment, as in preroll."""
    t = ((np.arange(END) - P - start) / (stop - start)).clip(0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


# Back off the fade into the pre-roll, then lengthen it for dark hits.
FADES = np.stack(
    [ramp(t - 24, t) for t in (16, 12, 8, 4, 0)] + [ramp(-48, 0), ramp(-96, 0)]
)


def _power(x):
    return (x * x).sum(axis=1)


def _stable(x, db):
    e = _power(x)
    bound = 10 ** (db / 10)
    return (e >= e[0] / bound) & (e <= e[0] * bound)


def gate(w):
    """Return a copy of one untapered 44.1 kHz mono hit, keeping w[272:] exact.

    Skip quiet prefixes or possible early strikes. Choose the strongest of
    seven fades passing local jump, first-millisecond and treble checks.
    """
    w = np.asarray(w)
    if (
        w.shape != (N,)
        or w.dtype not in (np.float32, np.float64)
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected 32768 finite mono float32 or float64 samples")
    out = w.copy()
    peak = float(abs(w).max())
    before = float(abs(w[:P]).max())
    if before <= 0.02 * peak or before > 0.5 * float(abs(w[P:WINDOW]).max()):
        return out

    # Check the rounded samples that would actually be returned.
    heads = (w[None, :END] * FADES).astype(w.dtype)
    x = np.tile(w[:WINDOW].astype(float), (1 + len(heads), 1))
    x[1:, :END] = heads
    x /= peak
    dx = abs(np.diff(x[:, :END], axis=1, prepend=0))
    jump = dx.max(axis=1)
    y = sosfilt(BAND, x, axis=1)
    pre = _power(y[:, :P])
    attack = y[:, P:]
    ok = (
        (jump <= jump[0] + 0.01)
        & (dx[:, P] <= dx[0, P] + 0.01)
        & (pre < pre[0])
        & _stable(x[:, P : P + 44], 1)
        & _stable(attack[:, :44], 1)
        & _stable(attack, 0.5)
        & (_power(attack - attack[:1]) <= 0.063 * _power(attack[:1]))
    )
    choices = np.flatnonzero(ok[1:])
    if len(choices):
        out[:END] = heads[choices[0]]
    return out
