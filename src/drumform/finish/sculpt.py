"""Fine timing and spectral controls for generated hits.

The time knobs are energy landmarks. Solve for a smooth, common stereo gain
that moves those landmarks without moving any samples. Preserve the original
when idle. Report the actual result including any limit on a requested edit.
"""

from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np

MARKS = np.array([0.1, 0.5, 0.95])
FRACTIONS = np.diff(np.r_[0.0, MARKS, 1.0])


def landmarks(power):
    total = np.cumsum(power, dtype=np.float64)
    if not total.size or total[-1] <= 1.0e-18:
        raise ValueError("Need a non-silent hit")
    return np.searchsorted(total, MARKS * total[-1])


def steps(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def windows(target, sr, n):
    """Smooth allocation per sample. Rows sum to one at every point."""
    x = np.arange(n)
    # Avoid impulses for adjacent landmarks and long slopes across attacks.
    gap = np.diff(np.r_[0, target, n])
    width = np.clip(
        np.minimum(gap[:-1], gap[1:]) * 0.62,
        sr * 0.0015,
        sr * np.array([0.012, 0.035, 0.090]),
    )
    v = [steps((x - edge) / w + 0.5) for edge, w in zip(target, width, strict=True)]
    # Overlapping transitions may have different slopes.
    mid = np.minimum(v[0], v[1])
    last = np.minimum(mid, v[2])
    return np.column_stack([1 - v[0], v[0] - mid, mid - last, last])


def envelope(power, target, sr, *, limit=12.0, masks=None):
    """Find positive local gains in powers. Minimize errors in log ratios."""
    n = len(power)
    if not (
        np.shape(target) == (3,)
        and np.isfinite(target).all()
        and (np.diff(target) >= 0).all()
        and target[0] >= 0
        and target[-1] < n
        and 0.0 <= limit <= 24.0
    ):
        raise ValueError("Invalid energy landmarks")
    if not limit or np.array_equal(landmarks(power), target):
        return np.ones(n, dtype="f")
    # A centered continuous boundary divides the sample in half. A clipped
    # location at the start or end still has some nonzero support.
    if masks is None:
        masks = windows(target, sr, n)
    u = np.asarray(power, float) / max(np.sum(power, dtype=float), 1.0e-18)
    chunk = np.vstack(
        [
            np.einsum("i,ij->j", u[j:i], masks[j:i])
            for j, i in zip([0, *target], [*target, n], strict=True)
        ]
    )
    edges = (0.5 * u[target, None]) * masks[target]
    chunk[:-1] += edges
    chunk[1:] -= edges
    # Fit relative energies. Damp the inverse when a segment is silent or tiny.
    gain = np.zeros(4)
    cap = limit * np.log(10.0) / 10.0
    for _ in range(6):
        w = chunk * np.exp(gain)
        energy = w.sum(1)
        rel = np.log((energy + 1.0e-9) / FRACTIONS)
        dc = w / (energy[:, None] + 1.0e-9)
        # Center the weighted residual, keep extreme requests bounded.
        resid = rel - rel.mean()
        jac = dc - dc.mean(0)
        delta = np.linalg.solve(
            jac.T @ jac + 0.015 * np.eye(4), jac.T @ resid + 0.005 * gain
        )
        gain -= np.clip(delta, -0.95, 0.95)
        gain -= 0.5 * (gain.min() + gain.max())
        gain *= min(1.0, cap / max(np.ptp(gain), 1.0e-12))
        if np.max(abs(delta)) < 1.0e-4:
            break
    ratio = masks @ np.exp(gain)
    return np.sqrt(ratio / max(u @ ratio, 1.0e-12)).astype("f")


TIMES = ("attack", "body", "decay")
BANDS = ("bass", "low_mid", "upper_mid", "air")


def power(x):
    return np.einsum("ij,ij->i", x, x, dtype=np.float64)


def filters(gains, sr):
    """Minimum-phase biquads for the four broad controls. No anticipation."""
    # Low shelf, two broad peaking filters, high shelf. The fixed 1-2 kHz
    # reference band permits opposing moves on either side of it.
    sos = []
    for j, (db, f) in enumerate(
        zip(gains, (178.0, 488.0, 4250.0, 8360.0), strict=True)
    ):
        if not db or f > 0.47 * sr:
            continue
        angle = 2 * np.pi * f / sr
        c, s = np.cos(angle), np.sin(angle)
        a = 10.0 ** (db / 40.0)
        if j in (0, 3):
            sign = 1 if j == 0 else -1
            p, m = a + 1.0, a - 1.0
            w = np.sqrt(2 * a) * s
            b = [
                a * (p - sign * m * c + w),
                sign * 2 * a * (m - sign * p * c),
                a * (p - sign * m * c - w),
            ]
            d = [
                p + sign * m * c + w,
                -sign * 2 * (m + sign * p * c),
                p + sign * m * c - w,
            ]
        else:
            alpha = s / (2 * 0.79)
            b = [1 + alpha * a, -2 * c, 1 - alpha * a]
            d = [1 + alpha / a, -2 * c, 1 - alpha / a]
        sos.append(np.r_[b, d] / d[0])
    return np.array(sos).reshape(-1, 6)


def bounded_eq(g, jac, err, regularization, compensate):
    """Solve the local band correction while respecting filter gain limits."""
    h = jac.T @ jac + (0.031 + regularization) * np.eye(4)
    rhs = jac.T @ err - regularization * g
    d = np.linalg.solve(h, rhs)
    # When a filter reaches a limit, re-fit the other gains to the residual.
    # The trust region only limits the size of an individual iteration.
    if not compensate:
        return np.clip(g + np.clip(d, -6.0, 6.0), -10.0, 10.0)
    fixed = np.zeros(4, dtype=bool)
    for _ in range(4):
        excess = np.where(fixed, 0.0, abs(g + d) - 10.0)
        j = np.argmax(excess)
        if excess[j] <= 0:
            break
        fixed[j] = True
        d[j] = np.copysign(10.0, g[j] + d[j]) - g[j]
        if fixed.all():
            break
        d[~fixed] = np.linalg.solve(
            h[~fixed][:, ~fixed], rhs[~fixed] - h[~fixed][:, fixed] @ d[fixed]
        )
    return np.clip(g + np.clip(d, -6.0, 6.0), -10.0, 10.0)


def settling_end(x, sr):
    """Include all nonzero input and allow time for bass filters to settle."""
    # A silent channel may have its last nonzero frame much earlier, or none.
    if np.any(x[-1]):
        return len(x)
    nz = x[::-1, 0] != 0
    if x.shape[1] == 2:
        nz |= x[::-1, 1] != 0
    end = len(x) - int(np.argmax(nz))
    return min(len(x), end + round(0.32 * sr))


def filter_hit(sos, x, end):
    """Avoid subnormal arithmetic in padded silence for float32 or PCM24 output."""
    from scipy.signal import sosfilt

    if end == len(x):
        return sosfilt(sos, x, axis=0)
    state = np.zeros((len(sos), 2, x.shape[1]), dtype=np.float64)
    first, state = sosfilt(sos, x[:end], axis=0, zi=state)
    y = np.zeros(x.shape, dtype=first.dtype)
    y[:end] = first
    # Only drop a tail already far below float32's smallest subnormal.
    # Resume from the actual state if a filter has not finished ringing.
    if np.max(abs(state)) >= 1.0e-70:
        y[end:], _ = sosfilt(sos, x[end:], axis=0, zi=state)
    return y


@lru_cache(16)
def geometry(sr):
    # Match the training measurement at 44.1 kHz. For other rates retain
    # the same durations and band boundaries as far as Nyquist permits.
    from scipy.signal import sosfreqz

    n = round(0.020 * sr)
    f = np.fft.rfftfreq(n, 1 / sr)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype("f")
    bank = np.eye(6)[np.searchsorted([175, 975, 1975, 7975, 15975], f)][:, :5]
    jac = np.zeros((len(f), 4))
    for j, db in enumerate(np.eye(4)):
        sos = filters(db, sr)
        if len(sos):
            _, h = sosfreqz(sos, worN=f, fs=sr)
            jac[:, j] = 20.0 * np.log10(np.maximum(1.0e-20, abs(h)))
    return window, bank, jac


def spectrum(audio, sr, origin, space="pivot"):
    """Linked stereo band ratios and the local 4 by 4 response to dB moves."""
    from scipy.fft import rfft

    w, bank, deriv = geometry(sr)
    mid = np.rint(np.arange(100) * sr * 0.005).astype(int)
    n = len(w)
    start = origin - round(sr * 256 / 44100)
    buf = np.zeros((mid[-1] + n, audio.shape[1]), dtype="f")
    left = max(0, n // 2 - start)
    i = max(0, start - n // 2)
    size = min(len(buf) - left, len(audio) - i)
    if size > 0:
        buf[left : left + size] = audio[i : i + size]
    x = np.lib.stride_tricks.sliding_window_view(buf, n, axis=0)[mid]
    y = rfft(x * w, axis=-1)
    spec = (y.real * y.real + y.imag * y.imag).sum((0, 1), dtype=float)
    floor = max(1.0e-20, spec.sum() * 1.0e-7)
    p = spec @ bank + floor
    gradient = bank.T @ (spec[:, None] * deriv)
    num = np.eye(5)[[0, 1, 3, 4]]
    denom = np.array(
        [[0, 1, 1, 1, 1], [0, 0, 1, 1, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 0]]
    )
    # The legacy mid ratios include each other in the denominator. They
    # cannot both be positive dB. Separate their reference in mix mode.
    if space == "pivot":
        denom[1, 3] = denom[2, 1] = 0
    elif space != "training":
        raise ValueError("Unknown spectral reference")
    u, v = num @ p, denom @ p
    return 10 * np.log10(u / v), (num / u[:, None] - denom / v[:, None]) @ gradient


def read_times(marks, sr, origin):
    return np.maximum(0.0, (marks - origin) * 1000.0 / sr)


def desired(current, edits, sr, origin, n):
    if set(edits) - set(TIMES):
        raise ValueError("Unknown timing landmark")
    target = current.copy()
    for j, t in enumerate(TIMES):
        if t in edits:
            v = number(edits[t], 0.0, (n - 1 - origin) * 1000.0 / sr)
            if not (v == 0.0 and current[j] <= origin):
                target[j] = origin + round(sr * v / 1000.0)
    if (np.diff(target) < 0).any():
        raise ValueError("Attack, body and decay must be in order")
    return target


def number(v, lo, hi):
    if (
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, (float, int, np.integer, np.floating))
        or not lo <= v <= hi
    ):
        raise ValueError(f"Use a number in [{lo}, {hi}]")
    return float(v)


def labels(keys, a):
    return dict(zip(keys, map(float, a), strict=True))


def mix_side(x, gain):
    if not gain:
        return x
    if x.shape[1] != 2:
        raise ValueError("Stereo width needs a two-channel hit")
    side = (x[:, 0] - x[:, 1]) * 0.5
    return x + side[:, None] * np.array([[1.0, -1.0]]) * (10 ** (gain / 20.0) - 1.0)


@dataclass
class Change:
    times: dict
    levels: dict
    applied: dict
    reached: dict
    filter_db: dict
    max_env_db: float
    gain_db: float
    rate: dict


class Sculptor:
    """One immutable input. Provide absolute time landmarks and relative levels."""

    def __init__(self, audio, sr, origin, *, space="pivot", pcm24=False):
        x = np.asarray(audio)
        if (
            x.ndim not in (1, 2)
            or (x.ndim == 2 and x.shape[1] not in (1, 2))
            or x.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not np.isfinite(x).all()
            or type(sr) is not int
            or not 8000 <= sr <= 192000
            or not isinstance(origin, (int, np.integer))
            or not 0 <= origin < len(x)
            or len(x) > sr * 15
        ):
            raise ValueError("Expected a finite mono or stereo hit up to 15 seconds")
        self.original = x.copy()
        self.x = self.original.reshape(len(x), -1)
        self.sr = sr
        self.origin = int(origin)
        self.energy = power(self.x)
        self.landmarks = landmarks(self.energy)
        self.times = read_times(self.landmarks, sr, origin)
        # Keep double-precision kernels while discarding
        # settled tails many orders below the export format's last bit.
        self.skip_settled = x.dtype == np.float32 or pcm24
        self.space = space
        self.levels, self.jac = spectrum(self.x, sr, origin, space)

    def render(
        self,
        *,
        times=None,
        tone=None,
        levels=None,
        side_db=0.0,
        semitones=0.0,
        keep_envelope=False,
        limit=12.0,
        trim_db=0.0,
        link=True,
        regularization=0.005,
    ):
        """Match energy and spectrum before optional turntable transposition.

        Adjustments are bounded. Silence outside the source is never filled to
        reach an impossible timing target. Headroom is applied as a single gain.
        """
        from . import tuning

        side_db = number(side_db, -24.0, 12.0)
        semitones = number(semitones, -12.0, 12.0)
        limit = number(limit, 0.0, 18.0)
        regularization = number(regularization, 0.0, 0.1)
        trim_db = number(trim_db, -36.0, 12.0)
        times = {} if times is None else times
        tone = {} if tone is None else tone
        levels = {} if levels is None else levels
        if (set(tone) | set(levels)) - set(BANDS):
            raise ValueError("Unknown spectrum band")
        if set(tone) & set(levels):
            raise ValueError("Use an absolute level or a relative change per band")
        sr, origin = self.sr, self.origin
        target = desired(self.landmarks, times, sr, origin, len(self.x))
        eq = np.array([number(tone.get(k, 0.0), -12.0, 12.0) for k in BANDS])
        for j, k in enumerate(BANDS):
            if k in levels:
                eq[j] = np.clip(
                    number(levels[k], -240.0, 240.0) - self.levels[j], -12.0, 12.0
                )
        if any(
            eq[j] and f > 0.47 * sr
            for j, f in enumerate((178.0, 488.0, 4250.0, 8360.0))
        ):
            raise ValueError("This band is above the usable frequency range")
        ref = mix_side(self.x, side_db)
        active = bool(eq.any() or not np.array_equal(target, self.landmarks) or side_db)
        current, jac = (
            spectrum(ref, sr, origin, self.space)
            if side_db
            else (self.levels, self.jac)
        )
        g = np.zeros(4)
        env = np.ones(len(ref), dtype="f")
        y = ref
        if active:
            end = settling_end(ref, sr) if self.skip_settled else len(ref)
            masks = windows(target, sr, len(ref)) if times or link else None
            # Re-measure after each step. Fit the linked solution including
            # unintended changes in other bands, gentle regularization and
            # a cap on any boost. Every trial filters the unmodified source.
            for j in range(5):
                if eq.any() or (link and j):
                    err = self.levels + eq - current
                    if j and abs(err).max() < 0.06:
                        break
                    g = bounded_eq(
                        g, jac, err, regularization, np.count_nonzero(eq) >= 2
                    )
                sos = filters(g, sr)
                y = filter_hit(sos, ref, end) if len(sos) else ref
                if times or link:
                    env = envelope(power(y), target, sr, limit=limit, masks=masks)
                    y = y * env[:, None]
                current, jac = spectrum(y, sr, origin, self.space)
                if not link and not eq.any():
                    break
        after = landmarks(power(y))
        after_ms = read_times(after, sr, origin)
        y = y.astype(self.original.dtype).reshape(self.original.shape)
        pitched, info = tuning.transpose(
            y, semitones, origin=origin, sr=sr, keep_envelope=keep_envelope
        )
        gain = 1.0
        if active or semitones or trim_db:
            if active or semitones:
                ratio = np.sqrt(
                    self.energy.sum()
                    / info.ratio
                    / max(np.square(pitched.astype(float)).sum(), 1.0e-20)
                )
                gain = min(2.0, float(ratio))
            gain = min(
                gain * 10 ** (trim_db / 20.0),
                0.999 / max(1.0e-12, float(np.max(abs(pitched)))),
            )
            pitched *= gain
        if not np.isfinite(pitched).all():
            raise ValueError("Nonfinite edit")
        meta = Change(
            labels(TIMES, self.times),
            labels(BANDS, self.levels),
            dict(**labels(TIMES, read_times(target, sr, origin)), **labels(BANDS, eq)),
            dict(**labels(TIMES, after_ms), **labels(BANDS, current - self.levels)),
            labels(BANDS, g),
            float(20 * np.log10(env.max() / env.min())),
            float(20 * np.log10(gain)),
            asdict(info),
        )
        report = dict(space=self.space, **asdict(meta))
        report["limits"] = dict(
            envelope_db=limit,
            envelope_hit=bool(
                meta.max_env_db >= limit - 1e-4 and not np.array_equal(after, target)
            ),
            filter_db=10.0,
            filters_hit=[k for k, v in meta.filter_db.items() if abs(v) >= 9.9999],
            clipped_targets=[
                k
                for j, k in enumerate(BANDS)
                if k in levels and abs(float(levels[k]) - self.levels[j]) > 12.0
            ],
        )
        if levels:
            report.update(
                level_targets={k: float(v) for k, v in levels.items()},
                level_result=labels(BANDS, current),
            )
        return pitched, report
