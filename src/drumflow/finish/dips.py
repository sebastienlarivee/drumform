"""Dampen narrow spurious cymbal tones while preserving sustained events."""

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from ..dsp import basis_timing as timing
from . import ridge as rp

N = 32768

WINDOW = 4096

STEP = WINDOW // 4

BELL = np.hanning(WINDOW + 1)[:-1]

FREQ = np.fft.rfftfreq(WINDOW, 1 / 44100)

EPS = 1e-22


def _fade(x):
    return np.sin(0.5 * np.pi * np.clip(x, 0, 1)) ** 2


def gains(power):
    """Slow spectral nulls, with removed energy sent to the nearby shoulders."""
    # Average log prominence over the decay. An isolated near-zero bin in
    # one noisy frame provides weak evidence for a persistent null.
    fine = gaussian_filter1d(power, 1.2, axis=1)
    broad = uniform_filter1d(power, 91, axis=1).clip(0)
    contrast = np.log((fine + EPS) / (broad + EPS))
    q = gaussian_filter1d(contrast, 2.0, axis=0)
    transmission = np.exp(np.clip(0.78 * (q + 0.30), -2.75, 0))
    # Energy should go to moderate bins. Giving it to the strongest
    # partials would turn short, subtle rings into dominant tones.
    receiver = np.exp(-0.5 * (q / 0.75) ** 2)
    lost = gaussian_filter1d(power * (1 - transmission), 8.0, axis=1)
    take = gaussian_filter1d(power * transmission * receiver, 8.0, axis=1)
    factor = 1 + np.minimum(receiver * lost / (take + EPS), 0.48)
    band = _fade((FREQ - 1550) / 700) * _fade((17200 - FREQ) / 1700)
    response = transmission * factor
    # Limit any rise of short tonal clusters relative to their surroundings.
    # The 54 Hz standard deviation spans about 127 Hz at half height.
    core = gaussian_filter1d(power, 5, axis=1)
    after = power * response
    wide_ratio = (uniform_filter1d(after, 91, axis=1).clip(0) + EPS) / (broad + EPS)
    core_ratio = (gaussian_filter1d(after, 5, axis=1) + EPS) / (core + EPS)
    prominence = np.log((core + EPS) / (broad + EPS))
    hot = _fade((prominence - 0.2) / 0.5)
    correction = np.clip(0.95 * wide_ratio / core_ratio, 0.75, 1.0)
    response *= 1 + hot * (correction - 1)
    return 1 + band * (np.sqrt(response) - 1)


def _inventory(x):
    """Events per frequency at the standard and half-hop frame starts."""

    x = x / np.linalg.norm(x)
    table = np.zeros((2, rp.STOP - rp.FIRST, 3), int)
    for i, shift in enumerate((0, rp.H // 2)):
        for start, stop, k in rp.runs(rp.grid(x, shift)[2]):
            table[i, k, 0] += 1
            table[i, k, 1 if stop - start < 7 else 2] += 1
    return table


def _risk(before, after):
    """Flag new events, additional brief events or loss of a long tone."""
    problem = (after[..., :2] > before[..., :2]).any(2) | (
        after[..., 2] < before[..., 2]
    )
    return np.flatnonzero(problem.any(0))


def _synthesize(delta, x, scale):
    frames = irfft(delta) * BELL / 1.5
    y = np.zeros(N + WINDOW)
    for start, frame in zip(range(0, N + 1, STEP), frames, strict=True):
        y[start : start + WINDOW] += frame
    change = y[WINDOW // 2 : -WINDOW // 2]
    # Fade into the decay and limit spill into quiet frames.
    t = np.arange(N)
    fade = _fade((t - 3968) / 2048) * _fade((N - 256 - t) / 1024)
    local = uniform_filter1d(x * x, 1024).clip(0)
    excess = uniform_filter1d(change**2, 1024).clip(0)
    limit = uniform_filter1d(np.minimum(1, 0.25 * np.sqrt(local / (excess + EPS))), 256)
    return scale * timing.treble((change * fade * limit)[None])[0]


def apply(wave):
    """Edit one mono prefix in its original gain. Leave the attack and bass alone."""
    raw = np.asarray(wave, float)
    if raw.shape != (N,) or not np.isfinite(raw).all():
        raise ValueError("Expected one finite mono prefix")
    scale = np.linalg.norm(raw)
    if not scale:
        return raw.copy()
    x = timing.treble((raw / scale)[None])[0]
    pad = np.pad(x, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(pad, WINDOW)[::STEP]
    z = rfft(frames * BELL)
    delta = z * (gains(abs(z) ** 2) - 1)
    before = _inventory(raw)
    result = raw + _synthesize(delta, x, scale)
    bins = _risk(before, _inventory(result))
    if bins.size:
        # Try once with original neighborhoods restored. Give up if the
        # remaining edit still increases ringing or drops long events.

        centers = (bins + rp.FIRST) * 44100 / rp.H
        distance = abs(FREQ[:, None] - centers).min(1)
        result = raw + _synthesize(delta * _fade((distance - 200) / 200), x, scale)
        if _risk(before, _inventory(result)).size:
            return raw.copy()
    return result
