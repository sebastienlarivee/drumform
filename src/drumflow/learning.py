"""Training inputs and the Tonal704 rotation-flow objective."""

import math

import numpy as np
import torch
from scipy.signal import resample_poly
import soundfile as sf

from . import CLASSES, PREROLL, RATE
from .dsp import basis_atlas, bass, controls, lapped_hit


def read_hit(path):
    """Align a single isolated WAV. A close attack matters more than exact file length."""
    with sf.SoundFile(path) as f:
        if (
            f.format not in ("WAV", "WAVEX", "RF64")
            or f.channels not in (1, 2)
            or not 8000 <= f.samplerate <= 192000
            or not 0 < f.frames <= 15 * f.samplerate
        ):
            raise ValueError(
                f"{path}: expected an isolated mono/stereo WAV up to 15 seconds"
            )
        audio = f.read(always_2d=True).mean(axis=1)
        if f.samplerate != RATE:
            audio = resample_poly(audio, RATE, f.samplerate)
    peak = np.abs(audio).max()
    if not np.isfinite(peak) or peak < 1e-7:
        raise ValueError(f"{path}: silent or invalid mid channel")
    trigger = int(np.argmax(abs(audio) >= 0.01 * peak))
    aligned = np.zeros(lapped_hit.N)
    start = max(0, trigger - PREROLL)
    pad = max(0, PREROLL - trigger)
    v = audio[start : start + len(aligned) - pad]
    aligned[pad : pad + len(v)] = v
    return aligned


def encode(core, instrument, waves):
    """Convert aligned mono [B,32768] to standardized fields and class controls.

    Callers with their own 64-dimensional residual codes can fill the first
    64 slots of channel 50 for the joint training target before computing loss.
    """
    cls = CLASSES.index(instrument)
    member = core.codec.members[cls]
    x = np.asarray(waves, dtype=float)
    body, _, scale = member.analyze(x)
    treble = basis_atlas.features(x / scale[:, None])
    profile = 10 * np.log10(
        bass.power(np.fft.rfft(bass.convert(body), norm="ortho")).clip(min=1e-10)
    )
    profile -= profile[:, 56:].mean(1, keepdims=True)
    curve = core.curve[cls]
    norm = core.net.table[cls].detach().cpu().numpy()
    fields = np.zeros((len(body), 256, 52), np.float32)
    fields[..., :50] = (np.concatenate([body, treble], axis=2) - norm[0]) / norm[1]
    fields[..., 51] = (profile - curve[0]) / curve[1]
    measured = np.stack(
        [controls.analyze(np.repeat(w[:, None].astype("f"), 2, axis=1)) for w in x]
    )
    z = np.clip((measured - core.center[cls]) / core.scale[cls], -3, 3)
    z[:, 3] = 0
    if not np.isfinite(fields).all() or not np.isfinite(z).all():
        raise ValueError("Invalid training example")
    return torch.from_numpy(fields), torch.from_numpy(z)


def objective(net, x, cond, seed):
    """The 64k body's angular velocity loss. The joint style loss applies on hidden rows."""
    rng = torch.Generator(device=x.device).manual_seed(seed)

    def noise(n):
        return torch.randn((*x.shape[:2], n), device=x.device, generator=rng)

    primary = noise(50)
    t = torch.rand(len(x), device=x.device, generator=rng)
    eps = torch.cat([primary, noise(1), noise(1)], -1)
    angle = t[:, None, None] * (math.pi / 2)
    s, c = angle.sin(), angle.cos()
    mixed = x * s + eps * c
    with torch.autocast(
        x.device.type,
        dtype=torch.bfloat16,
        enabled=x.is_cuda and torch.cuda.is_bf16_supported(),
    ):
        prediction = net(mixed, t, cond).float()
    err = (prediction - (x * c - eps * s)).square()
    hidden = 1 - cond[1][:, 12:13]
    base = (err[..., :50] * net.weights).mean() + 0.1 * (
        hidden * err[:, :64, 50]
    ).mean()
    return base + 0.05 * err[:, :, 51].mean()
