"""Extend a mono prefix, tune a kick if requested and synthesize stereo."""

import numpy as np
from safetensors.numpy import load_file
from .. import FRAMES, RATE
from ..runtime import load_network
from . import continuation, cymbal, kick, motion, stereo


def valid_width(q):
    if not np.isfinite(q) or not (q == 0 or 0.003 <= q <= 0.40):
        raise ValueError(
            "Width is the fraction of total energy in the side signal. Choose zero for mono or .003 to .40."
        )


def output(mid, label, seed, *, width, spatial):
    """Preserve the mid and side energy ratio using one shared gain."""
    valid_width(width)
    x = np.asarray(mid, float)
    if (
        x.ndim != 1
        or not FRAMES <= len(x) <= 6 * RATE
        or not np.isfinite(x).all()
        or not x.any()
    ):
        raise ValueError("Bad mono hit")
    if not width:
        data = x
    else:
        if len(x) == FRAMES:
            data = stereo.render(x, label, width, seed, spatial, bass_guard=True)
        else:
            data = stereo.render_extended(
                x, label, width, seed, spatial, bass_guard=True
            )
        if data.shape != (len(x), 2):
            raise ValueError("Invalid channel layout")
        np.testing.assert_allclose(data.mean(1), x, rtol=1e-8, atol=1e-10)
        side = (data[:, 0] - data[:, 1]) / 2
        q = (side @ side) / (side @ side + x @ x)
        np.testing.assert_allclose(q, width, rtol=1e-8, atol=1e-10)
    peak = float(abs(data).max())
    if not 1e-12 < peak < 1e12:
        raise ValueError("Invalid output peak")
    return data * (0.8 / peak)


class Finisher:
    def __init__(self, folder):
        self.tail = load_network(folder, "tail", continuation.Tail())
        self.spatial = load_file(folder / "weights/stereo.safetensors")

    def render(self, x, instrument, seed, *, width, hz, tail):
        mid = continuation.complete(x, instrument, seed, self.tail, stabilize=True)
        mid = continuation.guard(mid)
        if tail == "motion":
            mid, _ = motion.motion_decay(mid, seed)
        elif tail == "natural":
            mid = cymbal.extend(mid, seed)
        else:
            n = round(RATE * 0.12)
            mid[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
            mid[-1] = 0.0
        pitch = None
        if hz is not None:
            mid, pitch = kick.adjust_pitch(mid, hz)
        return output(mid, instrument, seed, width=width, spatial=self.spatial), pitch
