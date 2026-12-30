"""Pitch the exact cached hit from its trigger with one band-limited rate change.

Speed is musical playback transposition. It moves every frequency, including
noise and pitch bends, and changes the duration. It never calls the generator.
Existing kick targeting in Hz and learned spectral-peak conditioning remain
separate. Amount zero is an exact copy of the caller's audio.
"""

from dataclasses import dataclass
import numpy as np
from drumform import RATE, PREROLL


@dataclass(frozen=True)
class Rate:
    semitones: float
    ratio: float
    origin: int
    offset: float
    before: int
    after: int
    backend: str
    envelope_ms: tuple | None = None


def placement(anchor, ratio):
    """Choose padding for both a nonnegative crop and low sub-sample drift."""
    pad = max(0, int(np.ceil(anchor * (ratio - 1)))) + np.arange(64)
    ideal = (anchor + pad) / ratio - anchor
    start = np.rint(ideal)
    delta = ideal - start
    j = int(np.argmin(abs(delta)))
    return int(pad[j]), int(start[j]), float(delta[j])


def transpose(x, semitones, *, origin=PREROLL, sr=RATE, keep_envelope=False):
    """Accept finite mono or time-major stereo audio. Preserve the whole decay."""
    if type(keep_envelope) is not bool:
        raise ValueError("Use a boolean for envelope compensation")
    a = np.asarray(x)
    if (
        a.ndim not in (1, 2)
        or (a.ndim == 2 and a.shape[1] not in (1, 2))
        or a.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected floating mono or stereo audio")
    if not isinstance(origin, (int, np.integer)) or not 0 <= origin < len(a):
        raise ValueError("Trigger outside the recording")
    if (
        not 8000 <= sr <= 192000
        or not np.isfinite(semitones)
        or not -12 <= semitones <= 12
    ):
        raise ValueError("Use a sample rate between 8 and 192 kHz and up to one octave")
    if semitones == 0:
        return a.copy(), Rate(0.0, 1.0, int(origin), 0.0, len(a), len(a), "identity")

    import soxr

    semitones = float(semitones)
    ratio = 2.0 ** (semitones / 12.0)
    count = max(origin + 1, origin + round((len(a) - origin) / ratio))
    pad, start, delta = placement(origin, ratio)
    signal = np.pad(a, [(pad, 16)] + [(0, 0)] * (a.ndim - 1))
    wave = soxr.resample(signal, sr * ratio, sr, quality="HQ")
    result = wave[start : start + count].copy()
    if len(result) != count or not np.isfinite(result).all():
        raise ValueError("Invalid resampled audio")
    heard = None
    if keep_envelope and np.any(result):
        from . import sculpt as sc

        result = preserve(a, result, sr, limit=10.0, origin=origin)
        p = sc.power(result.reshape(len(result), -1))
        if p.sum() > 1.0e-18:
            heard = tuple(map(float, sc.read_times(sc.landmarks(p), sr, origin)))
    return result, Rate(
        semitones, ratio, int(origin), delta, len(a), len(result), "soxr HQ", heard
    )


def audition(x, semitones, *, origin=PREROLL, sr=RATE, peak=0.8, keep_envelope=False):
    """Match the generator peak convention after possible inter-sample overshoot."""
    if not np.isfinite(peak) or not 0 < peak <= 1:
        raise ValueError("Invalid output headroom")
    y, info = transpose(x, semitones, origin=origin, sr=sr, keep_envelope=keep_envelope)
    if semitones and y.any():
        # A near-silent transposition should stay quiet. Limit make-up gain.
        y *= min(1.5, peak / float(np.max(abs(y))))
    return y, info


def peak(x, sr, origin):
    from scipy.fft import rfft

    n = 1 << int(np.ceil(np.log2(sr)))
    start = max(0, origin - round(0.004 * sr))
    stop = min(len(x), origin + round(0.210 * sr))
    if stop - start < 0.035 * sr:
        return 0.0, False
    w = x[start:stop].astype("f").copy()
    fade = min(len(w) // 6, round(0.018 * sr))
    w[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
    power = np.sum(abs(rfft(w, n=n, axis=0)) ** 2, axis=1)
    lo, hi = round(n * 20 / sr), round(n * 1500 / sr)
    i = lo + int(power[lo:hi].argmax())
    a, b, c = np.log(power[i - 1 : i + 2] + 1e-25)
    pos = i + np.clip(0.5 * (c - a) / max(2 * b - a - c, 1e-9), -0.5, 0.5)
    r = round(n * 9 / sr)
    prominent = (
        power[i - r : i + r + 1].sum() > 0.038 * power.sum() and power[i] > 1e-12
    )
    return pos * sr / n, prominent


def preserve(x, y, sr, *, limit=9.0, protect=True, origin=PREROLL):
    from . import sculpt as sc

    old, new = (np.asarray(a).reshape(len(a), -1) for a in (x, y))
    if new.shape[1] != old.shape[1] or len(new) == 0:
        raise ValueError("Mismatched audio")
    prev, energy = sc.power(old), sc.power(new)
    if min(prev.sum(), energy.sum()) <= 1.0e-18 or not limit:
        return y.copy()
    target = sc.landmarks(prev)
    got = sc.landmarks(energy)
    if target[-1] >= len(new):
        # Nothing to amplify after the file runs out. Leave a short margin
        # before the edge for the gain fit. Relax earlier markers as needed.
        factor = max(0.0, (len(new) - 1 - got[-1]) / max(1, target[-1] - got[-1]))
        target = np.rint(got + (target - got) * min(1.0, 0.8 * factor)).astype(int)
    env = sc.envelope(energy, target, sr, limit=limit)
    if protect:
        hz, reliable = peak(new, sr, origin)
        if reliable:
            # Attenuate correction on tonal sweeps where changing relative
            # levels can cause a different apparent note to dominate.
            for _ in range(3):
                shifted, _ = peak(new * env[:, None], sr, origin)
                motion = 1200 * abs(np.log2(max(shifted, 1e-6) / hz))
                if motion < 17:
                    break
                env = 1 + (env - 1) * max(0.22, 13 / motion)
    return (new * env[:, None]).reshape(y.shape).astype(y.dtype)
