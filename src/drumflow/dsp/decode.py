"""Synthesize a mono body with seed-specific treble directions."""

import numpy as np
from scipy.fft import dct, idct
from . import basis_atlas as atlas, basis_sphere as sphere, basis_timing as timing
from . import lapped_hit as h

CHANNELS = h.BODY + atlas.EXTRA


def _inputs(codec, body, seeds):
    b = np.asarray(body, dtype=float)
    seeds = np.asarray(seeds)
    if (
        b.ndim != 3
        or b.shape[1:] != (h.T, CHANNELS)
        or not len(b)
        or not np.isfinite(b).all()
        or seeds.shape != (len(b),)
        or seeds.dtype.kind not in "iu"
        or seeds.min() < 0
    ):
        raise ValueError("Expected finite Atlas bodies and one nonnegative seed each")
    if codec.arm != "family" and not codec.arm.startswith("family-"):
        raise ValueError("Expected a Family codec or a Family member")
    return b, seeds


def smooth_extension(body):
    """Estimate the part of a smooth bass signal missing from the low projection."""
    f = np.zeros((len(body), h.T, h.HOP))
    f[..., : h.LOW] = (
        body[..., : h.LOW] * h.gains(body[..., 8:12])[..., h.OWNER[: h.LOW]]
    )
    low = timing.UNIFORM.inverse(f.reshape(len(body), h.N))
    freq = np.arange(h.N) * h.RATE / (2 * h.N)
    mask = 0.5 + 0.5 * np.cos(np.pi * np.clip((freq - 1220) / 260, 0, 1))
    return idct(dct(low, norm="ortho") * mask, norm="ortho")


def extension(codec, body):
    db = body[..., 12:22]
    inferred = (
        codec.forward(smooth_extension(body))[..., h.LOW :]
        / h.gains(db)[..., sphere.OWNER]
    )
    rms = np.sqrt(sphere.groups(inferred**2) / sphere.COUNT)
    share = np.minimum(1.0, rms)
    direction = inferred / (rms.clip(min=1e-15)[..., sphere.OWNER])
    return direction, share


def compensate(body, detail, prior):
    direction, share = prior
    mixed = (
        detail * np.sqrt(1 - share**2)[..., sphere.OWNER]
        + direction * share[..., sphere.OWNER]
    )
    return sphere.project(body[..., : h.BODY], mixed)


def shaped(codec, body, seeds, *, line):
    noise = np.stack(
        [np.random.default_rng(int(seed)).normal(size=h.N) for seed in seeds]
    )
    if line:
        power = 10 ** (body[..., 40:].clip(-100, 50) / 10)
        noise = atlas._color(noise, power, 0.7)
    profile = 10 ** (body[..., 22:30].reshape(len(body), -1).clip(-100, 50) / 10)
    amp = np.sqrt(atlas._smooth(profile, 2))
    x = noise * np.stack([np.interp(timing.GRID, atlas.MID, g) for g in amp])
    detail = codec.forward(x)[..., h.LOW :]
    return sphere.project(body[..., : h.BODY], detail)


def detail(codec, body, seeds):
    """Sample signed directions for one instrument from the 50-channel body."""
    b, seeds = _inputs(codec, body, seeds)
    if codec.arm == "family":
        raise ValueError("Use a single Family member to sample detail")
    prior = extension(codec, b)
    return compensate(b, shaped(codec, b, seeds, line=True), prior)


def synthesize(codec, body, seeds, *, labels=None, refine=False):
    """Draw once from an Atlas body, optionally applying its two-map refinement."""
    b, seeds = _inputs(codec, body, seeds)
    if type(refine) is not bool:
        raise ValueError("Expected a boolean refinement flag")
    if codec.arm == "family":
        return codec.grouped(
            labels, lambda c, u, v: synthesize(c, u, v, refine=refine), b, seeds
        )
    d = detail(codec, b, seeds)
    if refine:
        return atlas.synthesize(codec, b[..., : h.BODY], d, b[..., h.BODY :])
    return timing.synthesize(codec, b[..., : h.BODY], d)
