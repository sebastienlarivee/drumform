"""Side energy, lag and phase generation for normal and extended hits."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfilt
from .. import CLASSES, FRAMES, PREROLL, RATE
from ..dsp import basis_grid as grid, lapped_hit as lh
from . import kick as hp

N = lh.N

FREQ = RATE / 256 * (2 ** np.arange(7))

END = np.ones(N)
END[-lh.FADE :] = np.cos(np.linspace(0, np.pi / 2, lh.FADE)) ** 2
END[-1] = 0
INITIAL_GRID = grid.Grid((128,) * 8 + (256,) * 12 + (512,) * 16 + (1024,) * 20)

INITIAL_TIME = np.array([512, 1024, 2048, 4096, 8192, 12288, 20480])


def unit(x):
    length = np.linalg.norm(x)
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("Silent or invalid input")
    return x / length


def allowed(q):
    return (q >= 0.003) & (q <= 0.4)


def assemble(mid, side, q):
    """Fixed fold and energy share. No peak normalization or clipping."""
    gain = np.linalg.norm(mid) * np.sqrt(q / (1 - q))
    s = unit(side) * gain
    return np.column_stack([mid + s, mid - s])


STOP = PREROLL + round(0.005 * RATE)


def profile(x):
    p = np.cumsum(x * x)
    p /= p[-1]
    at = np.searchsorted(p, [0.10, 0.50, 0.95, 0.99])
    ms = np.maximum((at - PREROLL) * 1000 / RATE, 0)
    return np.r_[
        p[STOP - 1], ms, 20 * np.log10(np.max(abs(x)) / np.sqrt(np.mean(x * x)))
    ]


def velocity(model, z, c, t):
    from scipy.special import expit

    a = np.pi * t
    ft = np.array([4 * t - 2, np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)])
    h = np.concatenate([z, c, np.broadcast_to(ft, (*c.shape[:-1], 5))], axis=-1)
    for i in range(0, 8, 2):
        h = h @ model[f"p{i}"].T + model[f"p{i + 1}"]
        if i < 6:
            h *= expit(h)
    return h + (2 * t - 1) / (t**2 + (1 - t) ** 2) * z


def align(m, side, fade, cues):
    """Recompose a direct cue and a possible reflection within active support."""
    logit, offset, direct, sign = cues
    peak = 1 / (1 + np.exp(-np.clip(logit, -7, 4)))
    shift = round(
        4 * np.sinh(np.clip(offset, -np.arcsinh(441 / 4), np.arcsinh(441 / 4)))
    )
    rho = np.clip(np.sinh(np.clip(direct, -3, 3)) / 9, -peak, peak)
    u = unit(m * fade)
    y = unit(side)
    projected = y - u * (y @ u)
    result = rho * u
    rest = 1 - rho * rho
    # Low peaks have poorly identified lags. Skip them and impractical
    # shifts whose surviving waveform is too small to define a direction.
    if peak > 0.30 and shift and peak > abs(rho) + 0.02:
        delayed = np.zeros_like(m)
        if shift > 0:
            delayed[shift:] = m[:-shift]
        else:
            delayed[:shift] = m[-shift:]
        delayed *= fade
        norm = np.linalg.norm(delayed)
        if norm > 0.05 * np.linalg.norm(m):
            delayed /= norm
            a = delayed @ u
            v = delayed - a * u
            b = np.linalg.norm(v)
            if b > 0.15:
                v /= b
                value = (np.copysign(peak, sign) - a * rho) / b
                # A sampled offset need not agree with the mid's actual
                # autocorrelation. Do not force an incompatible projection.
                if abs(value) < np.sqrt(rest):
                    result += value * v
                    rest -= value**2
                    projected -= v * (projected @ v)
    if np.linalg.norm(projected) < 1e-10:
        return y
    return result + np.sqrt(rest) * unit(projected)


GRID = grid.Grid(INITIAL_GRID.widths + (1024,) * 53 + (1160,))

TIME = np.r_[INITIAL_TIME, N, 40960, 53248, 66560, 77824]

ROWS = len(TIME) + 1

BANDS = len(FREQ) + 1

CELL = BANDS * np.searchsorted(TIME, GRID.center) + np.searchsorted(FREQ, GRID.freq)

SIZE = ROWS * BANDS

FLOOR = 0.05 / np.bincount(CELL)[CELL]

REGIONS = {"joint": (slice(None),), "split": (slice(None, 5), slice(5, None))}

KNOT = np.array([50] * 5 + [100] * 3 + [300] * (ROWS - 8))

BASS = butter(6, 155, fs=RATE, output="sos")


def dot(x, y):
    return np.bincount(CELL, weights=x * y, minlength=SIZE)


def orthogonal(x, *basis):
    for v in basis:
        x = x - v * dot(v, x)[CELL]
    norm = np.sqrt(dot(x, x))
    return x / np.where(norm > 1e-12, norm, np.inf)[CELL]


def frame(m):
    """Analyze the whole hit with a single orthogonal rotated cosine grid."""
    m = unit(m)
    a = GRID.forward(m)
    b = GRID.forward(hilbert(m, FRAMES * 2).imag[:FRAMES])
    u = orthogonal(a)
    v = orthogonal(b, u)
    return np.sqrt(dot(a, a)), u, v


def reshape(x):
    return x.reshape(*x.shape[:-1], ROWS, BANDS)


def bands(x):
    return np.linalg.norm(x, axis=-2)


def time(x):
    return np.linalg.norm(x, axis=-1)


def context(x, profile, k, q):
    a = reshape(x)
    return np.concatenate(
        [
            np.eye(len(CLASSES))[k],
            np.log(q / (1 - q))[..., None],
            np.log1p(profile),
            np.arcsinh(64 * x),
            np.arcsinh(KNOT * time(a)),
            np.arcsinh(50 * bands(a)),
        ],
        axis=-1,
    )


def size(arm):
    return ROWS + 3 * BANDS * len(REGIONS[arm]) + 4


def unpack(x, values, arm):
    """Fit sampled row and regional band energies onto a mid-derived prior."""
    m = reshape(x)
    base = time(m)
    lengths = (
        np.sinh(np.clip(values[:ROWS] + np.arcsinh(KNOT * base), 0, np.arcsinh(KNOT)))
        / KNOT
    )
    # Suppress extrapolation when an entire cell row has vanishing mid support.
    lengths = np.minimum(lengths, base * 16)
    lengths = unit(lengths) if lengths.sum() > 1e-8 else base
    start = ROWS + BANDS * len(REGIONS[arm])
    angles = values[start:].reshape(-1, 2, BANDS)
    result = np.zeros((3, ROWS, BANDS))
    for j, rows in enumerate(REGIONS[arm]):
        a = m[rows]
        row = lengths[rows]
        total = np.linalg.norm(row)
        if total < 1e-10:
            continue
        i = ROWS + j * BANDS
        raw = values[i : i + BANDS] + np.arcsinh(50 * bands(a))
        freq = np.sinh(raw.clip(0, np.arcsinh(50))) / 50
        if freq.sum() < 1e-8:
            freq = bands(a)
        freq = unit(freq) * total
        # Alternate scaling of the two marginals. Close with the temporal
        # constraint so finite iteration cannot put energy in a silent tail.
        w = a**2 + 1e-7
        for _ in range(12):
            w *= freq**2 / np.maximum(w.sum(0), 1e-20)
            w *= (row**2 / np.maximum(w.sum(1), 1e-20))[:, None]
        amp = np.sqrt(w)
        projection = np.sinh(angles[j].clip(-np.arcsinh(6), np.arcsinh(6))) / 6
        projection *= bands(a) * bands(amp) / np.maximum((a * amp).sum(0), 1e-12)
        projection /= np.maximum(np.linalg.norm(projection, axis=0), 1)
        direction = np.vstack(
            [projection, np.sqrt(np.maximum(1 - (projection**2).sum(0), 0))]
        )
        result[:, rows] = direction[:, None, :] * amp
    return result.reshape(3, -1)


def sample(model, cond, x, rng, steps=12):
    """Jointly sample the field and global lag cues with a midpoint ODE."""
    arm = "split"
    c = np.clip((cond - model["mu"]) / model["sd"], -4, 4)
    z = rng.standard_normal(size(arm))
    for i in range(steps):
        tmp = z + velocity(model, z, c, i / steps) * (0.5 / steps)
        z = z + velocity(model, tmp, c, (i + 0.5) / steps) / steps
    raw = z * model["scale"]
    count = model["bias"].shape[1]
    raw[:count] += model["bias"][0] + c @ model["bias"][1:]
    swap = rng.choice([-1, 1])
    raw[count:-4] *= swap
    raw[-2:] *= swap
    return unpack(x, raw[:-4], arm), raw[-4:]


def gate(m, *, floor=None):
    """Short look-ahead for the side and a smooth release through quiet gaps."""
    power = m * m
    if floor is None:
        floor = 1e-5
        local = uniform_filter1d(power, 883, origin=384, mode="constant") * 883
    else:
        local = (
            uniform_filter1d(power[::-1], 883, origin=-384, mode="constant")[::-1] * 883
        )
    local = np.maximum(local, 0)
    active = local / (local + floor * power.sum())
    fade = uniform_filter1d(active, 201, mode="constant")
    fade[fade < 1e-8] = 0
    fade[:PREROLL] = 0
    fade[PREROLL : PREROLL + 24] *= np.sin(np.linspace(0, np.pi / 2, 24)) ** 2
    fade[-1024:] *= END[-1024:]
    return fade


def low_cut(x, fade):
    """Project out DC on active support after a side-only 20 Hz low cut."""
    area = fade.sum()
    if area <= 1e-12:
        raise ValueError("No active side support after onset")
    for _ in range(2):
        f = sosfilt(hp.LOW, np.pad(x, (0, hp.PAD)))
        x = x - fade * sosfilt(hp.LOW, f[::-1])[::-1][: len(x)]
    return x - fade * (x.sum() / area)


def balance(m, side, fade, q):
    """Limit the L/R energy gap to 3 dB while preserving support and zero DC."""
    m = unit(m)
    s = unit(low_cut(side, fade))
    rho = m @ s
    limit = np.tanh(3 * np.log(10) / 20) / (2 * np.sqrt(q * (1 - q)))
    if abs(rho) <= limit:
        return s
    # Rotate towards a gated low-cut copy of the mid. If collinear, use
    # quadrature as the second axis instead. Both directions have zero DC.
    v = low_cut(m * fade, fade)
    z = v - s * (s @ v)
    if np.linalg.norm(z) < 1e-10:
        v = low_cut(hilbert(m, len(m) * 2).imag[: len(m)] * fade, fade)
        z = v - s * (s @ v)
    z = unit(z)
    b = m @ z
    theta = np.arccos(limit / np.hypot(rho, b)) - np.arctan2(abs(b), abs(rho))
    return s * np.cos(theta) - np.copysign(1.0, rho * b) * z * np.sin(theta)


def decode(basis, code, rng):
    _, u, v = basis
    raw = rng.standard_normal(FRAMES) * np.sqrt(u * u + v * v + FLOOR)
    residual = orthogonal(raw, u, v)
    a, b, c = code
    return GRID.inverse(a[CELL] * u + b[CELL] * v + c[CELL] * residual)


def bass_power(x):
    """Squared norm below 120 Hz over the complete signal."""
    a = np.fft.rfft(x)[: (120 * len(x) + RATE - 1) // RATE]
    return (2 * np.vdot(a, a).real - abs(a[0]) ** 2) / len(x)


def guard(m, side, fade, q):
    """Reduce low-band L/R inversion, preserving the requested global width.

    The target is soft. A very narrow spectrum or very short support can
    make the local and global requirements incompatible.
    """
    # Spend at most 75% of the mid's bass power on the low side. Leave a
    # floor at 0.25% of all energy so trace bass need not drive correction.
    target = max(0.0025, 0.75 * (1 - q) * bass_power(m) / (m @ m)) / q
    power = bass_power(side)
    for _ in range(3):
        if power <= target * 1.05:
            break
        # For an ideal split this is the low-band gain *before* restoring
        # unit side length. Recheck after smooth filtering and pan control.
        gain = np.sqrt(target * max(0, 1 - power) / (power * (1 - target)))
        f = sosfilt(BASS, np.pad(side, (0, hp.PAD)))
        low = sosfilt(BASS, f[::-1])[::-1][: len(m)]
        candidate = balance(m, side - (1 - gain) * fade * low, fade, q)
        after = bass_power(candidate)
        if after >= power:
            break
        side, power = candidate, after
    return side


def draw(m, k, q, seed, model, basis, profile, fade, *, bass_guard=False):
    rng = np.random.default_rng(seed)
    cond = context(basis[0], profile, k, q)
    code, cues = sample(model, cond, basis[0], rng)
    side = decode(basis, code, rng) * fade
    side = align(m, side, fade, cues)
    side = balance(m, side, fade, q)
    if bass_guard:
        side = guard(m, side, fade, q)
    return assemble(m, side, q)


def render(mid, label, q, seed, model, *, bass_guard=False):
    """Render one 88,200-sample 44.1 kHz mid to a float64 [samples, 2] pair.

    The input includes the 256-sample pre-roll. q is the side energy
    divided by combined mid and side energy. Zero returns exact dual mono.
    bass_guard reduces low-band L/R inversion for wide settings.
    No peak normalization is applied. Use a shared gain when exporting.
    """
    if np.shape(mid) != (FRAMES,) or not np.isrealobj(mid):
        raise ValueError("Expected one complete two-second mono hit")
    if label not in CLASSES or not (q == 0 or allowed(q)):
        raise ValueError("Expected a drum class and side share 0 or 0.003 to 0.4")
    m = np.asarray(mid, float)
    if q == 0:
        unit(m)
        return np.column_stack([m, m])
    basis = frame(m)
    return draw(
        m,
        CLASSES.index(label),
        q,
        seed,
        model,
        basis,
        profile(m),
        gate(m),
        bass_guard=bass_guard,
    )


BRIDGE = (66560, 77824)

WINDOW = 4096

HOP = WINDOW // 4

PHASE_SECONDS = 0.6


def _response(basis, code):
    """Estimate a regularized per-band transfer from the last five rows."""
    x = reshape(basis[0])[8:]
    a, b, c = reshape(code)[:, 8:]
    w = np.array([1, 2, 3, 4, 5])[:, None]
    side = a * a + b * b + c * c
    pm = (w * x * x).sum(0)
    ps = (w * side).sum(0)
    # Shrink weak bands toward the broadband ratio and near-silent decays
    # toward equal *normalized* mid and side lengths.
    prior = 1e-5
    ratio = np.sqrt((ps.sum() + prior) / (pm.sum() + prior))
    floor = 0.02 * (pm.sum() + prior)
    gain = np.sqrt((ps + floor * ratio**2) / (pm + floor))
    gain = np.clip(gain / max(ratio, 1e-12), 0.33, 3) * np.clip(ratio, 0.33, 3)
    # A positive Hilbert component acts as -i at positive frequencies.
    mean = (w * np.sqrt(side) * (a - 1j * b)).sum(0) / np.maximum(ps, 1e-16)
    center = FREQ[0] / np.sqrt(2) * 2 ** np.arange(BANDS)
    hz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    strength = np.exp(np.interp(hz, center, np.log(gain)))
    direction = np.interp(hz, center, mean)
    return strength, direction


def _continue(m, basis, code, rng, seconds=PHASE_SECONDS, compensate=True):
    """Follow the actual continuing mid with smooth random phase offsets."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.fft import rfft, irfft

    strength, direction = _response(basis, code)
    # A wrapped normal with this standard deviation has circular mean
    # direction D, since E exp(i*sigma*Z) = exp(-sigma**2/2).
    phase = np.angle(direction)
    spread = np.sqrt(-2 * np.log(np.clip(abs(direction), 0.01, 1)))
    lo = BRIDGE[0]
    length = len(m) - lo
    begin = lo - (WINDOW - HOP)
    x = np.pad(m[begin:] / np.linalg.norm(m[:FRAMES]), (0, WINDOW))
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    window = np.sin(np.pi * (np.arange(WINDOW) + 0.5) / WINDOW) / np.sqrt(2)
    z = rfft(frames * window)
    # Adjacent bins see related phase so one narrow partial isn't split
    # into uncorrelated components. Innovations keep its response moving.
    sigma = 5.0
    noise = gaussian_filter1d(rng.standard_normal(z.shape), sigma, axis=1, mode="wrap")
    noise *= np.sqrt(2 * np.sqrt(np.pi) * sigma)
    persistence = np.exp(-HOP / (RATE * seconds))
    noise[1:] *= np.sqrt(1 - persistence**2)
    for i in range(1, len(noise)):
        noise[i] += persistence * noise[i - 1]
    if compensate:
        # The four overlapping sine-window powers have average lag weights
        # 3/8, 3/8, 1/8, 1/8. For a locally stationary tone the phase
        # process predicts the cross-window coherence at each lag.
        attenuation = 3 / 8
        for lag, weight in enumerate((3 / 8, 1 / 8, 1 / 8), 1):
            attenuation += weight * np.exp(-(spread**2) * (1 - persistence**lag))
        strength /= np.sqrt(attenuation)
        # A slow gain fluctuation in the diffuse part allows natural
        # mid/side level drift. Its mean squared multiplier is one.
        motion = gaussian_filter1d(rng.standard_normal(len(z) + 24), 3.0)[12:-12]
        motion *= np.sqrt(6 * np.sqrt(np.pi))
        depth = 0.09 * np.sqrt(np.maximum(1 - abs(direction) ** 2, 0))
        z *= np.exp(motion[:, None] * depth - depth**2)
    z *= strength * np.exp(1j * (phase + spread * noise))
    y = irfft(z) * window
    out = np.zeros_like(x)
    for i, row in enumerate(y):
        out[i * HOP : i * HOP + WINDOW] += row
    return out[WINDOW - HOP : WINDOW - HOP + length]


def _bridge(short, tail):
    """Cosine blend with a correlation correction in the overlap."""
    a, b = BRIDGE
    n = b - a
    u, v = short[a:b], tail[:n]
    rho = (u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-20)
    w = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    denom = np.sqrt(1 - 2 * (1 - np.clip(rho, -0.5, 1)) * w * (1 - w))
    middle = ((1 - w) * u + w * v) / denom
    return np.concatenate([short[:a], middle, tail[n:]])


def render_extended(mid, label, q, seed, model, *, bass_guard=False):
    """Render a 2–6 second natural-length mid. The fold and q apply globally.

    Designed for the output of basis_beyond.extend. The first two seconds
    must contain the hit. The 88,200-sample case is exactly render().
    """
    if np.ndim(mid) != 1 or not FRAMES <= len(mid) <= 6 * RATE or not np.isrealobj(mid):
        raise ValueError("Expected one real 2–6 second mid at 44.1 kHz")
    if len(mid) == FRAMES:
        return render(mid, label, q, seed, model, bass_guard=bass_guard)
    if label not in CLASSES or not (q == 0 or allowed(q)):
        raise ValueError("Expected a drum class and side share 0 or 0.003 to 0.4")
    m = np.asarray(mid, float)
    unit(m)
    if q == 0:
        return np.column_stack([m, m])
    return _draw_extended(m, label, q, seed, model, bass_guard, PHASE_SECONDS)


def _draw_extended(m, label, q, seed, model, bass_guard, seconds, compensate=True):
    first = m[:FRAMES]
    basis = frame(first)
    rng = np.random.default_rng(seed)
    cond = context(basis[0], profile(first), CLASSES.index(label), q)
    code, cues = sample(model, cond, basis[0], rng)
    short = decode(basis, code, rng)
    continuation = _continue(m, basis, code, rng, seconds, compensate)
    side = _bridge(short, continuation)
    # Preserve deliberate weak decays. Move the gate floor down by 50 dB
    # through the bridge and integrate from the quiet end for precision.
    a, b = BRIDGE
    floor = 10.0 ** np.interp(np.arange(len(m)), [a, b], [-5, -10])
    fade = gate(m, floor=floor)
    side = align(m, side * fade, fade, cues)
    side = balance(m, side, fade, q)
    if bass_guard:
        side = guard(m, side, fade, q)
    return assemble(m, side, q)
