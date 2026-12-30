"""Two complementary high-frequency power maps for a Family hit."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import basis_timing as timing, lapped_hit as h

CUTS = h.CUTS[len(h.SMOOTH) :]
WIDTH = np.diff(CUTS)
BANDS = len(WIDTH)
EXTRA = 2 * BANDS
FFT_CUTS = CUTS * (h.N // (2 * h.HOP))
FFT_WIDTH = np.diff(FFT_CUTS) // h.T


def _local_power(frames):
    return np.add.reduceat(frames * frames, CUTS[:-1], axis=-1) / WIDTH


def _line_power(spectrum):
    # Within a column, positions ascend in frequency, independently of time.
    return np.stack(
        [
            np.square(np.abs(spectrum[:, a:b])).reshape(len(spectrum), h.T, -1).mean(-1)
            for a, b in zip(FFT_CUTS[:-1], FFT_CUTS[1:], strict=True)
        ],
        axis=-1,
    )


def features(x):
    """Measure [batch, 256, 20] dB fields on already RMS-normalized mono hits.

    First ten columns use the uniform lapped grid. The remaining ten use
    contiguous positive-frequency bins of the treble projection, omitting
    Nyquist. No temporal smoothing or one-sided power doubling is applied.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != h.N or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty batch of finite mono hits")
    frames = timing.UNIFORM.forward(x).reshape(len(x), h.T, h.HOP)
    local = _local_power(frames)
    frames[..., : h.LOW] = 0
    high = timing.UNIFORM.inverse(frames.reshape(len(x), h.N))
    lines = _line_power(np.fft.rfft(high, norm="ortho"))
    return 10 * np.log10(np.maximum(np.concatenate((local, lines), axis=-1), 1e-10))


CELL = h.HOP // h.CELLS
MID = np.arange(h.N // CELL) * CELL + (CELL - 1) * 0.5


def _smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=1, mode="nearest")


def _color(high, goal, strength):
    """Bound the FFT correction and preserve the scale of each coarse band."""
    spectrum = np.fft.rfft(high, norm="ortho")
    observed = _line_power(spectrum).clip(min=1e-10)
    target = goal * (observed.sum(1, keepdims=True) / goal.sum(1, keepdims=True))
    # Smooth some of the ratio in power space to resist isolated bad bins.
    broad = _smooth(target, 3) / _smooth(observed, 3)
    ratio = (target / observed) ** 0.65 * broad**0.35
    gain = ratio.clip(1 / 16, 16) ** (0.5 * strength)
    for j, (lo, hi) in enumerate(zip(FFT_CUTS[:-1], FFT_CUTS[1:], strict=True)):
        spectrum[:, lo:hi] *= np.repeat(gain[..., j], FFT_WIDTH[j], axis=1)
    return np.fft.irfft(spectrum, n=h.N, norm="ortho")


def _mass(power):
    return (power * WIDTH).sum(-1, keepdims=True)


def _local_target(initial, mass, goal):
    """Use the maps for local changes in spectral shape."""
    target = goal * (mass / _mass(goal))
    # Cancel persistent bias per field, then re-establish the original hop sum.
    target *= _smooth(initial, 8) / _smooth(target, 8)
    target *= mass / _mass(target)
    return target


def _local(high, target, mass, strength):
    frames = timing.UNIFORM.forward(high).reshape(len(high), h.T, h.HOP)
    frames[..., : h.LOW] = 0
    observed = _local_power(frames).clip(min=1e-10)
    ratio = (target / observed) * (_mass(observed) / mass)
    gain = ratio.clip(1 / 9, 9) ** (0.5 * strength)
    # Undo circular Fourier leakage into the quiet parts of the hit.
    gain *= np.minimum(np.sqrt(mass / _mass(observed * gain**2)), 4)
    frames[..., h.LOW :] *= np.repeat(gain, WIDTH, axis=-1)
    return timing.UNIFORM.inverse(frames.reshape(len(high), h.N))


def _envelope(high, body):
    """Recover sub-hop attack timing while limiting common gain on the tail."""
    db = body[..., -h.CELLS :].reshape(len(high), -1)
    target = 10.0 ** (db.clip(-100, 50) / 10)
    actual = np.square(high.reshape(len(high), -1, CELL)).mean(-1).clip(min=1e-10)
    fine = _smooth(target, 0.5) / _smooth(actual, 0.5)
    focus = np.clip((2000 - MID) / 1024, 0, 1)
    gain2 = fine ** (0.94 * (0.2 + 0.8 * focus))
    # Keep strong attenuation in silent cells, including those in the decay.
    gain = np.sqrt(np.minimum(gain2, 4 * fine**0.65).clip(max=16))
    delta = high * np.stack([np.interp(timing.GRID, MID, g - 1) for g in gain])
    return high + timing.treble(delta)


def _refine(codec, raw, body, extra, *, color=0.7, local=0.53, envelope=True, steps=2):
    frames = timing.UNIFORM.forward(raw).reshape(len(raw), h.T, h.HOP)
    frames[..., : h.LOW] = 0
    high = timing.UNIFORM.inverse(frames.reshape(len(raw), h.N))
    low = raw - high
    energy = np.square(high).sum(-1, keepdims=True)
    initial = _local_power(frames).clip(min=1e-10)
    mass = _mass(initial)
    maps = 10.0 ** (extra.clip(-100, 50) / 10)
    target = _local_target(initial, mass, maps[..., :BANDS])
    # In a run of native 128-sample blocks the Family body already
    # specifies the local shape. Prefer the existing measurement there.
    widths = np.asarray(codec.grid.widths)
    native = np.repeat(widths == h.HOP, widths).reshape(h.T, h.HOP).all(-1)
    target[:, native] = initial[:, native]
    for _ in range(steps):
        if color:
            high = _color(high, maps[..., BANDS:], color)
        high = _local(high, target, mass, local)
    if envelope:
        high = _envelope(high, body)
    power = np.square(high).sum(-1, keepdims=True)
    high *= np.minimum(np.sqrt(energy / power.clip(min=1e-20)), 4)
    return low + high


def synthesize(codec, body, detail, extra, *, labels=None):
    """Refine standard timed Family synthesis with predicted power maps."""
    b, d, e = (np.asarray(v, dtype=float) for v in (body, detail, extra))
    if (
        b.ndim != 3
        or b.shape[1:] != (h.T, h.BODY)
        or not len(b)
        or d.shape != (len(b), h.T, h.DETAIL)
        or e.shape != (len(b), h.T, EXTRA)
        or not all(np.isfinite(x).all() for x in (b, d, e))
    ):
        raise ValueError("Expected finite matching body, detail and map batches")
    if codec.arm == "family":
        return codec.grouped(labels, synthesize, b, d, e)
    raw = timing.synthesize(codec, b, d)
    return _refine(codec, raw, b, e)
