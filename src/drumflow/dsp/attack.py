"""Constrained 16-sample envelope projection for attack detail."""

import numpy as np
from . import basis_grid, basis_sphere as sphere, lapped_hit as h

CELL = h.HOP // h.CELLS
PREFIX = 2048
ATTACK = basis_grid.Grid([h.HOP] * (PREFIX // h.HOP))
ALL = basis_grid.Grid()


def radius(detail):
    return np.sqrt(sphere.groups(detail**2))


def restore(base, proposed):
    """Project the proposed high directions onto the ten original spheres per hop."""
    fixed = base[..., h.LOW :]
    a = proposed[..., h.LOW :]
    r = radius(a)
    gain = radius(fixed) / np.maximum(r, 1e-30)
    out = base.copy()
    out[..., h.LOW :] = np.where(
        (r > 1e-20)[..., sphere.OWNER], a * gain[..., sphere.OWNER], fixed
    )
    return out


def apply_micro(wave, body, *, steps=2, strength=1.0, attack_only=True):
    """Change treble directions using the predicted 16-sample envelope.

    Pass float mono [B,32768] at any overall gain and the corresponding physical
    [B,256,C>=30] body (dB powers in columns 22:30). Returns a new float64
    array. Signed low coordinates and all ten uniform high-band energies per
    128-sample hop are retained. The attack fades after hop 11 including
    preroll and leaves samples >=2048 untouched. Strength blends directions
    before final normalization. No model or reference audio is required.
    """
    x = np.asarray(wave, float)
    b = np.asarray(body)
    if (
        x.ndim != 2
        or x.shape[1] != h.N
        or not len(x)
        or b.ndim != 3
        or b.shape[:2] != (len(x), h.T)
        or b.shape[2] < h.BODY
        or not np.isfinite(x).all()
        or not np.isfinite(b[..., : h.BODY]).all()
        or type(steps) is not int
        or not 0 <= steps <= 8
        or not 0 <= strength <= 1
        or type(attack_only) is not bool
    ):
        raise ValueError(
            "Expected finite paired waves and physical bodies, 0–8 steps and a unit blend"
        )
    out = x.copy()
    if steps == 0 or strength == 0:
        return out
    grid = ATTACK if attack_only else ALL
    n = grid.n
    rows = n // h.HOP

    def forward(v):
        return grid.forward(v).reshape(len(x), rows, h.HOP)

    base = forward(x[:, :n])
    current = base
    target = b[:, :rows, h.BODY - h.CELLS : h.BODY].astype(float).reshape(len(x), -1)
    rms = np.sqrt((x * x).mean(1, keepdims=True))
    goal = 10 ** (target.clip(-100, 50) / 20) * rms
    positions = np.arange(n)
    centers = positions[::CELL] + (CELL - 1) / 2
    for _ in range(steps):
        hi = current.copy()
        hi[..., : h.LOW] = 0
        w = grid.inverse(hi.reshape(len(x), n))
        obs = np.sqrt((w.reshape(len(x), -1, CELL) ** 2).mean(2))
        gain = np.clip(goal / np.maximum(obs, np.maximum(1e-5 * rms, 1e-30)), 0.25, 4.0)
        field = np.stack([np.interp(positions, centers, row) for row in gain])
        current = restore(base, forward(w * field))
        if attack_only:
            current[:, -2:] = base[:, -2:]
    mix = np.full(rows, float(strength))
    if attack_only:
        mix[-5:] *= [0.85, 0.5, 0.15, 0, 0]
    blended = restore(base, base + (current - base) * mix[None, :, None])
    if attack_only:
        blended[:, -2:] = base[:, -2:]
    out[:, :n] = grid.inverse(blended.reshape(len(x), n))
    if attack_only:
        out[:, n - 192 :] = x[:, n - 192 :]
    return out
