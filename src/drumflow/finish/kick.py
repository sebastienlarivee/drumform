"""Protect the kick transient while tuning its low-frequency body."""

from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft, ifft
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt
from .. import RATE, PREROLL, FRAMES
from ..dsp.lapped_hit import N

TIME = (np.arange(N) - PREROLL) / RATE

FREQ = np.arange(N + 1) * (RATE / (2 * N))

HOLDS_MS = (22, 15, 8, 2)


def dominant(x):
    """Fast estimate on a 1 Hz grid. Evaluation uses a separate 0.25 Hz grid."""
    p = abs(rfft(x[:8192], n=RATE)) ** 2
    i = 20 + int(np.argmax(p[20:181]))
    a, b, c = np.log(p[i - 1 : i + 2] + 1e-25)
    return float(i + np.clip(0.5 * (c - a) / max(2 * b - a - c, 1e-12), -0.5, 0.5))


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def elapsed(hold_ms, time=TIME):
    """Integral of a 12 ms linear ramp in translation speed."""
    u = np.maximum(time - hold_ms * 0.001, 0.0)
    return np.where(u < 0.012, u * u / 0.024, u - 0.006)


@dataclass(frozen=True)
class Edit:
    wave: np.ndarray
    initial: float
    actual: float
    shift: float
    hold_ms: int


def tune(w, hz, *, holds=HOLDS_MS):
    """Make a bounded frequency translation of the analytic bass component.

    Prefer a long unaltered onset. Reduce the hold on short hits where the
    translation misses the peak. Only edit generated audio, after any onset
    cleanup. No subsequent gain normalization is applied here.
    """
    x = np.asarray(w, dtype=float)
    if (
        x.shape not in ((N,), (FRAMES,))
        or not np.isfinite(x).all()
        or not x[:8192].any()
        or not 32 <= hz <= 146
    ):
        raise ValueError("Expected one finite nonempty kick and a 32 to 146 Hz target")
    if not holds or any(h not in HOLDS_MS for h in holds):
        raise ValueError("Unsupported delay")
    peak = dominant(x)
    best = Edit(x.copy(), peak, peak, 0.0, 0)
    goal = max(0.75, 0.012 * hz)
    if abs(peak - hz) <= goal:
        return best
    # Zero padding leaves room for bass near the start. Do not wrap it
    # into the quiet tail or introduce energy in a pause between hits.
    n = len(x)
    freq = FREQ if n == N else np.arange(n + 1) * (RATE / (2 * n))
    time = TIME if n == N else (np.arange(n) - PREROLL) / RATE
    spec = 2 * rfft(x, n=2 * n) * (1 - ease((freq - 180) / 92))
    mag = maximum_filter1d(np.abs(x), size=662, mode="constant")
    gate = ease(mag / (0.027 * mag.max())) * ease((n - 1 - np.arange(n)) / 1280)
    cached = {}
    for hold in holds:
        phase = elapsed(hold, time)
        delta = hz - peak
        for _ in range(4):
            shift = float(np.clip(delta, -min(0.72 * peak, 90), min(1.7 * peak, 78)))
            # Leave the frequencies that would go through DC in place.
            low = max(1.0, 3 - shift)
            if low not in cached:
                cached[low] = ifft(spec * ease((freq - low) / 14), n=2 * n)[:n]
            diff = (cached[low] * (np.exp((2j * np.pi * shift) * phase) - 1)).real
            y = x + gate * diff
            actual = dominant(y)
            if abs(actual - hz) < abs(best.actual - hz):
                best = Edit(y, peak, actual, shift, hold)
                if abs(actual - hz) <= goal:
                    return best
            if abs(delta - shift) > 1e-4:
                break
            delta += hz - actual
    return best


LOW = butter(6, 20, fs=RATE, output="sos")

WINDOW = round(0.010 * RATE)

PAD = round(0.100 * RATE)


def _fade(t):
    return np.sin(0.5 * np.pi * np.clip(t, 0, 1)) ** 2


RAMP = _fade((TIME - 0.002) / 0.010) * _fade((TIME[-1] - TIME) / 0.025)


def _weight(x):
    # Smooth the activity after compression so a zero crossing does not
    # abruptly switch off the correction. A silent gap has no DC pedestal.
    energy = np.maximum(uniform_filter1d(x * x, WINDOW, mode="constant"), 0)
    weight = energy / (energy + (0.025 * np.max(abs(x))) ** 2)
    for _ in range(2):
        weight = uniform_filter1d(weight, WINDOW, mode="constant")
    weight[weight < 1e-10] = 0
    ramp = RAMP
    if len(x) != N:
        t = (np.arange(len(x)) - PREROLL) / RATE
        ramp = _fade((t - 0.002) / 0.010) * _fade((t[-1] - t) / 0.025)
    return ramp * np.minimum(weight, 1)


def clean(w):
    """Keep pre-roll and the first 2 ms intact. Apply peak gain separately."""
    x = np.array(w, dtype=float, copy=True)
    if x.shape not in ((N,), (FRAMES,)) or not np.isfinite(x).all():
        raise ValueError("Expected one finite mono kick")
    if not x.any():
        return x
    weight = _weight(x)
    area = weight.sum()
    if area < WINDOW:
        # An isolated click has too little support for a smooth DC correction.
        return x
    # Feed silence after the hit to let the forward pass decay. Starting
    # both passes at rest avoids mirroring the transient across an edge.
    low = sosfilt(LOW, np.pad(x, (0, PAD)))
    x -= weight * sosfilt(LOW, low[::-1])[::-1][: len(x)]
    # The fades can reintroduce DC. Remove it over the same active samples.
    x -= weight * (x.sum() / area)
    return x


def peak(power, lo, hi):
    """Log-power interpolation on a quarter-Hz grid."""
    left, right = int(np.ceil(4 * lo)), int(np.floor(4 * hi))
    j = left + int(power[left : right + 1].argmax())
    a, b, c = np.log(power[j - 1 : j + 2] + 1e-25)
    shift = np.clip(0.5 * (c - a) / max(2 * b - a - c, 1e-12), -0.5, 0.5)
    return float(np.clip((j + shift) / 4, lo, hi))


def adjust_pitch(mid, hz):
    """Translate only the analytic bass, using the attack-protected edit."""
    edit = tune(mid, hz)
    x = clean(edit.wave)
    actual = peak(abs(rfft(x[:8192].astype(float), n=4 * RATE)) ** 2, 20, 180)
    return x, dict(
        source_hz=float(edit.initial),
        target_hz=float(hz),
        output_hz=float(actual),
        shift_hz=float(edit.shift),
        hold_ms=int(edit.hold_ms),
        cleanup_hz=20,
    )
