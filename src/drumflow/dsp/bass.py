"""Adjust low-frequency energy for hats and cymbals."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from . import basis_timing as timing, lapped_hit as h

grid = timing.UNIFORM


def frames(w):
    return grid.forward(w).reshape(len(w), h.T, h.HOP)


def project(w):
    return w - timing.treble(w)


def convert(body):
    f = np.zeros((len(body), h.T, h.HOP))
    f[..., : h.LOW] = body[..., :8] * h.gains(body[..., 8:12])[..., h.OWNER[:8]]
    return grid.inverse(f.reshape(len(f), h.N))


def match(x, ref):
    return (
        x
        * (np.linalg.norm(ref, axis=1) / np.linalg.norm(x, axis=1).clip(1e-12))[:, None]
    )


def power(z):
    return (abs(z[:, :1024]) ** 2).reshape(len(z), 256, 4).sum(-1)


def low_column(wave):
    """Linear power of four FFT bins per cell. Only cells 56..255 are applied."""
    return power(np.fft.rfft(project(wave), norm="ortho"))


def impose(low, goal):
    """A single 256-cell power column, no target phase or target envelope."""
    if (
        goal.shape != (len(low), 256)
        or not np.isfinite(goal).all()
        or (goal < 0).any()
        or (goal[:, 56:].sum(1) <= 0).any()
    ):
        raise ValueError("Expected one valid linear low-frequency power map per hit")

    def envelope(w):
        p = (w.reshape(len(w), h.T, h.HOP) ** 2).sum(2)
        return uniform_filter1d(p, 9, axis=1).clip(1e-20)

    def fft(w):
        return np.fft.rfft(w, norm="ortho")

    old = power(fft(low))
    goal = (
        goal
        / goal[:, 56:].sum(1, keepdims=True).clip(1e-20)
        * old[:, 56:].sum(1, keepdims=True)
    )
    env = envelope(low)
    w = low
    for _ in range(2):
        z = fft(w)
        gain = np.sqrt(goal / power(z).clip(1e-20))
        z[:, 224:1024] *= np.repeat(gain[:, 56:], 4, axis=1)
        w = np.fft.irfft(z, norm="ortho")
        gain = np.sqrt(env / envelope(w))
        w = project(w * np.repeat(gain, h.HOP, axis=1))
    return match(w, low)


def impose_db(low_wave, db):
    """Apply the measured two-pass projection directly to signed lows.

    low_wave is [B,32768] from convert or project. db is [B,256] or
    [B,200] in dB power, with arbitrary common dB offset per hit.
    Return [B,32768] float64, matching each input low waveform's norm.
    """
    low_wave = np.asarray(low_wave, dtype=float)
    db = np.asarray(db, dtype=float)
    if (
        low_wave.ndim != 2
        or low_wave.shape[1] != h.N
        or not len(low_wave)
        or not np.isfinite(low_wave).all()
        or db.shape not in ((len(low_wave), 256), (len(low_wave), 200))
        or not np.isfinite(db).all()
    ):
        raise ValueError("Expected low [batch,32768] and dB targets [batch,256 or 200]")
    p = db[:, -200:]
    goal = np.zeros((len(p), 256))
    goal[:, 56:] = 10 ** ((p - p.max(1, keepdims=True)).clip(-200, 0) / 10)
    return impose(low_wave, goal)


def apply_db(wave, db, *, amount=1.0, protect=0, fade=0):
    """Modify only the low projection of full-band mono [B,32768] crops.

    db follows impose_db. amount is a scalar or [B] in [0,1]. protect
    and fade are sample counts from crop start, including preroll. A
    nonzero protection uses whole lapped frames to keep the protected
    prefix exact. Fade is additional half-cosine duration. A taper or
    partial blend need not preserve total energy. No final normalization.
    """
    wave = np.asarray(wave, dtype=float)
    amount = np.asarray(amount, dtype=float)
    if (
        wave.ndim != 2
        or wave.shape[1] != h.N
        or not len(wave)
        or not np.isfinite(wave).all()
        or amount.shape not in ((), (len(wave),))
        or not np.isfinite(amount).all()
        or (amount < 0).any()
        or (amount > 1).any()
        or any(
            not isinstance(v, (int, np.integer)) or v < 0 or v > h.N
            for v in (protect, fade)
        )
    ):
        raise ValueError("Invalid crop, blend or sample counts")
    low = project(wave)
    delta = impose_db(low, db) - low
    if protect or fade:
        # The uniform MDCT lapping extends half a hop before each frame.
        start = np.arange(h.T) * h.HOP - h.HOP // 2
        weight = (start >= protect).astype(float)
        if fade:
            weight *= np.sin(np.pi / 2 * ((start - protect) / fade).clip(0, 1)) ** 2
        f = frames(delta)
        f[..., h.LOW :] = 0
        f *= weight[None, :, None]
        delta = grid.inverse(f.reshape(len(f), h.N))
    return wave + amount.reshape(-1, 1) * delta
