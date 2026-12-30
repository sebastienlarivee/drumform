"""Pack variable-length local cosine blocks into equal-cost drum flow tokens."""

from itertools import groupby

import numpy as np
from scipy.ndimage import uniform_filter1d

from drumform import CLASSES
from . import basis_grid as g, lapped_hit as h, basis_anchor

# Keep the same number of signed bass coefficients and dB and time channels.
MEMBERS = {"family-" + name: (g.FAMILY[name], "sine") for name in CLASSES}


def layout(widths):
    """Interleave short frames in frequency order. Stripe long blocks across frames."""
    ids = []
    positions = []
    start = 0
    for width, run in groupby(widths):
        n = len(tuple(run))
        stop = start + n * width
        if start % h.HOP or stop % h.HOP or max(width, h.HOP) % min(width, h.HOP):
            raise ValueError("Need aligned runs of nested widths")
        block = np.arange(start, stop)
        if width < h.HOP:
            # Each channel spans one short time segment within a coarse band.
            take = block.reshape(-1, h.HOP // width, width).transpose(0, 2, 1)
        else:
            # The channel axis spans the spectrum. Adjacent tokens sample
            # adjacent frequencies within each 128-bin coarse grid cell.
            take = block.reshape(n, h.HOP, width // h.HOP).transpose(0, 2, 1)
        ids.append(take.reshape(-1, h.HOP))
        count = len(ids[-1])
        span = max(1, width // h.HOP)
        step = np.arange(count) % span
        angle = 2 * np.pi * step / span
        positions.extend(
            np.column_stack(
                (
                    np.full(count, np.log2(width / h.HOP) / 4),
                    np.sin(angle),
                    np.cos(angle),
                    step == 0,
                    step == span - 1,
                )
            )
        )
        start = stop
    return np.concatenate(ids), np.stack(positions).astype("f")


def neighboring_bins(order, widths):
    """Return a permutation of anchored tokens, local within each treble power band.

    Long frames have multiple tokens. Instead of placing every L-th coefficient
    in a token, assign each token one contiguous sub-interval of each of its
    original bands. L is the number of tokens in that frame. Do not touch the
    signed bass path, short frames or any time or frequency boundaries.
    """
    perm = np.arange(order.size).reshape(order.shape)
    start = 0
    for width in widths:
        if width > h.HOP:
            sl = slice(start // h.HOP, (start + width) // h.HOP)
            for a, b in zip(h.CUTS[:-1], h.CUTS[1:], strict=True):
                if a >= h.LOW:
                    block = perm[sl, a:b]
                    block[:] = block.T.flatten().reshape(block.shape)
        start += width
    np.testing.assert_array_equal(np.sort(perm.ravel()), np.arange(order.size))
    return perm


def levels(f):
    power = np.add.reduceat(f * f, h.CUTS[:-1], axis=-1) / h.COUNTS
    for j, radius in enumerate(h.SMOOTH):
        power[..., j] = uniform_filter1d(power[..., j], radius, axis=-1, mode="nearest")
    return 10 * np.log10(np.maximum(power, h.FLOOR**2))


class Codec:
    def __init__(self, arm, *, raw=False):
        self.arm = arm
        if arm == "family" and not raw:
            self.members = tuple(Codec(name) for name in MEMBERS)
            self.position = np.stack([c.position for c in self.members])
            return
        if arm != "sine" and arm not in MEMBERS:
            raise ValueError("Unknown flow grid")
        self.anchor = arm if arm in MEMBERS and not raw else None
        self.local = self.anchor is not None
        self.grid = g.Grid(*MEMBERS[arm]) if arm in MEMBERS else g.Grid()
        self.order, self.position = layout(self.grid.widths)
        if self.grid.n != h.N or self.order.shape != (h.T, h.HOP):
            raise ValueError("Invalid packed dimensions")
        np.testing.assert_array_equal(np.sort(self.order.ravel()), np.arange(h.N))
        np.testing.assert_array_equal(
            self.grid.freq[self.order] < g.RATE / 32,
            np.broadcast_to(np.arange(h.HOP) < h.LOW, self.order.shape),
        )
        if self.local:
            self.reband = neighboring_bins(self.order, self.grid.widths)
            self.undo = np.argsort(self.reband.ravel()).reshape(self.reband.shape)
            self.order = self.order.ravel()[self.reband]
        self.recover = np.argsort(self.order.ravel())

    def grouped(self, labels, callback, *arrays):
        """Route a mixed batch without learning or transmitting any extra labels."""
        if self.arm != "family":
            return callback(self, *arrays)
        y = np.asarray(labels)
        if (
            not arrays
            or not len(arrays[0])
            or y.shape != (len(arrays[0]),)
            or y.dtype.kind not in "iu"
            or y.min() < 0
            or y.max() >= len(self.members)
            or any(len(a) != len(y) for a in arrays)
        ):
            raise ValueError("One class per hit required by this grid")
        out = None
        for k in np.unique(y):
            idx = np.flatnonzero(y == k)
            x = callback(self.members[k], *(a[idx] for a in arrays))
            items = x if isinstance(x, tuple) else (x,)
            if out is None:
                many = isinstance(x, tuple)
                out = tuple(np.empty((len(y), *v.shape[1:]), v.dtype) for v in items)
            for dst, v in zip(out, items, strict=True):
                dst[idx] = v
        return out if many else out[0]

    def forward(self, w):
        if self.anchor is not None:
            tokens = basis_anchor.forward(w, self.anchor)
            if self.local:
                return tokens.reshape(*tokens.shape[:-2], h.N)[..., self.reband]
            return tokens
        return self.grid.forward(w)[..., self.order]

    def inverse(self, x):
        if x.shape[-2:] != (h.T, h.HOP):
            raise ValueError("Incomplete tokens")
        if self.anchor is not None:
            if self.local:
                x = x.reshape(*x.shape[:-2], h.N)[..., self.undo]
            return basis_anchor.inverse(x, self.anchor)
        return self.grid.inverse(x.reshape(*x.shape[:-2], h.N)[..., self.recover])

    def analyze(self, w, *, labels=None):
        """Use the exact signed, spectral and micro-time feature counts of lapped_hit."""
        if self.arm == "family":
            return self.grouped(labels, lambda c, x: c.analyze(x), np.asarray(w))
        x = np.asarray(w, dtype=float)
        if x.ndim != 2 or x.shape[1] != h.N:
            raise ValueError("Expect a batch of mono hits")
        scale = np.sqrt((x * x).mean(-1))
        if not len(x) or scale.min() <= 1e-12:
            raise ValueError("Silent or empty")
        f = self.forward(x / scale[:, None])
        db = levels(f)
        phase = f / h.gains(db)[..., h.OWNER]
        f[..., : h.LOW] = 0
        high = self.inverse(f).reshape(len(x), h.T, h.CELLS, -1)
        micro = 10 * np.log10(np.maximum((high * high).mean(-1), h.FLOOR**2))
        body = np.concatenate([phase[..., : h.LOW], db, micro], axis=-1)
        return body, phase[..., h.LOW :], scale

    def synthesize(self, body, detail, match=0.0, *, labels=None):
        if self.arm == "family":
            return self.grouped(
                labels,
                lambda c, b, d: c.synthesize(b, d, match=match),
                np.asarray(body),
                np.asarray(detail),
            )
        a = np.asarray(body, dtype=float)
        b = np.asarray(detail, dtype=float)
        if (
            a.ndim != 3
            or a.shape[1:] != (h.T, h.BODY)
            or b.shape != (len(a), h.T, h.DETAIL)
            or not 0 <= match <= 1
        ):
            raise ValueError("Invalid batch of flow coordinates")
        phase = np.concatenate([a[..., : h.LOW], b], axis=2)
        db = a[..., h.LOW : h.LOW + h.BANDS]
        f = phase * h.gains(db)[..., h.OWNER]
        if match:
            adjust = np.clip(db - levels(f), -9, 9)
            f *= h.gains(match * adjust)[..., h.OWNER]
        return self.inverse(f)
