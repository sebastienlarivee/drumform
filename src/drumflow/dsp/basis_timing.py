"""Match generated high-frequency decay to the body while retaining every signed low."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from . import lapped_hit as h, basis_grid as grid

# Raw encode/decode always uses Codec.synthesize. These options apply to
# generated audio only. The 1.4 kHz split is the anchored uniform subspace.
LONG = tuple("family-" + k for k, v in grid.FAMILY.items() if max(v) >= 4096)
CENTERS = (np.arange(h.T) + 0.5) * h.HOP - 0.5
GRID = np.arange(h.N)


UNIFORM = grid.Grid()


def treble(x):
    f = UNIFORM.forward(x)
    f.reshape(-1, h.T, h.HOP)[..., : h.LOW] = 0
    return UNIFORM.inverse(f)


def project(raw, body, start=0, cap=4.0):
    """One smooth envelope update in the orthogonal complement of the bass.

    The final eight body channels are the target dB powers of eight cells per
    hop. Only during given-body diagnostics can these come from recorded audio.
    """
    x = np.asarray(raw, float)
    b = np.asarray(body, float)
    if (
        x.ndim != 2
        or x.shape[1] != h.N
        or b.shape != (len(x), h.T, h.BODY)
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
        or not 0 <= start <= h.N - h.HOP
        or not 1 <= cap <= 8
    ):
        raise ValueError(
            "Expected generated audio, matched body frames and a valid gain cap"
        )
    high = treble(x)
    target = np.power(10.0, np.clip(b[..., -h.CELLS :], -100.0, 50.0) / 10.0).mean(-1)
    actual = np.square(high.reshape(len(x), h.T, h.CELLS, -1)).mean(-1)
    observed = actual.clip(min=h.FLOOR**2).mean(-1)

    def smooth(v):
        return uniform_filter1d(v, size=3, axis=-1, mode="nearest").clip(min=h.FLOOR**2)

    gain = np.minimum(np.sqrt(smooth(target) / smooth(observed)), cap)
    # Preserve the short lapped attack. Introduce the edit over two hops.
    ramp = (
        1
        if start == 0
        else np.sin(0.5 * np.pi * np.clip((GRID - start) / (2 * h.HOP), 0, 1)) ** 2
    )
    delta = high * ramp * np.stack([np.interp(GRID, CENTERS, g - 1) for g in gain])
    # Time-varying gain can create bass sidebands. Remove them exactly.
    return x + treble(delta)


def boundary(codec):
    if codec.arm not in LONG or not codec.local:
        raise ValueError("Expected an anchored long decay")
    widths = codec.grid.widths
    i = next(i for i, v in enumerate(widths) if v >= 4096)
    return sum(widths[:i]) - widths[i - 1] // 2


def synthesize(codec, body, detail, *, timed=None, labels=None):
    """Use the same explicit decode path for the command line and both panels."""
    if codec.arm == "family":
        return codec.grouped(
            labels, lambda c, b, d: synthesize(c, b, d, timed=timed), body, detail
        )
    raw = codec.synthesize(body, detail)
    if timed is None:
        timed = codec.arm in LONG
    if not timed:
        return raw
    return project(raw, body, boundary(codec))
