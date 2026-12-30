"""Inspect and change the ten signed treble groups in a Family detail draw."""

import numpy as np
from . import lapped_hit as h

START = len(h.SMOOTH)
CUT = h.CUTS[START:] - h.LOW
COUNT = np.diff(CUT)
OWNER = h.OWNER[h.LOW :] - START
assert CUT[0] == 0 and CUT[-1] == h.DETAIL
EPS = 1e-20


def groups(x):
    return np.add.reduceat(x, CUT[:-1], axis=-1)


def inputs(body, detail):
    a, b = np.asarray(body, float), np.asarray(detail, float)
    if (
        a.ndim != 3
        or not len(a)
        or a.shape[1:] != (h.T, h.BODY)
        or b.shape != (len(a), h.T, h.DETAIL)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected paired, finite Family body and detail batches")
    return a[..., h.LOW + START : h.LOW + h.BANDS], b


def project(body, detail, *, exponent=1.0, radius=True):
    """Optionally reshape directions, preserving sign and keeping floor groups.

    Above the recording floor, one signed detail vector has norm sqrt(n).
    Never assign a direction to a zero vector.
    """
    db, x = inputs(body, detail)
    if not np.isfinite(exponent) or not 0.5 <= exponent <= 2:
        raise ValueError("Invalid exponent")
    power = groups(x * x)
    u = np.sign(x) * abs(x) ** exponent
    scale = np.sqrt((COUNT if radius else power) / np.maximum(EPS, groups(u * u)))
    return np.where(
        ((db > -99.99) & (power > EPS))[..., OWNER], u * scale[..., OWNER], x
    )
