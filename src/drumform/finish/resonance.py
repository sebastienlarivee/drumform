"""Control the strength and phase of narrow components in cymbal decays."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from ..dsp import basis_atlas as atlas, lapped_hit as h, basis_timing as timing

N = h.N

SIZE = 2048

HOP = 512

WINDOW = np.hanning(SIZE + 1)[:-1]

FREQ = np.arange(SIZE // 2 + 1) * h.RATE / SIZE

GRID = np.arange(N)

GATE = np.sin(np.pi * 0.5 * ((GRID - 1792) / 1536).clip(0, 1)) ** 2

GATE *= np.sin(np.pi * 0.5 * ((N - 1 - GRID) / 1024).clip(0, 1)) ** 2
EPS = 1e-20

START = np.repeat(atlas.FFT_CUTS[:-1], h.T)

WIDTH = np.repeat(atlas.FFT_WIDTH, h.T)

HZ = (
    (START + np.tile(np.arange(h.T), atlas.BANDS) * WIDTH + (WIDTH - 1) * 0.5)
    * h.RATE
    / N
)

FULL = dict(lo=0.12, hi=0.94, threshold=4.3, boost=1.20, spread=1.6, count=24)

MILD = dict(lo=0.12, hi=0.91, threshold=4.65, boost=1.08, spread=1.6, count=16)


def analyze(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, SIZE // 2), SIZE)[::HOP]
    return rfft(frames * WINDOW)


def overlap(delta):
    y = np.zeros(N + SIZE)
    for j, row in enumerate(irfft(delta) * WINDOW / 1.5):
        y[HOP * j : HOP * j + SIZE] += row
    return y[SIZE // 2 : -SIZE // 2]


def peaks(db, z, count):
    # Favor persistent, locally prominent concentrations in the actual tail.
    power = abs(z[4:-1]) ** 2
    scale = power.sum(1)
    average = (power / (scale[:, None] + 0.003 * scale.max() + EPS)).mean(0)
    contrast = average / uniform_filter1d(average, 31).clip(min=EPS)
    score = average**0.7 * contrast**0.5
    keep = (
        (FREQ >= 2000)
        & (FREQ <= 16000)
        & (score == maximum_filter1d(score, 11))
        & (contrast > 2.25)
    )
    index = np.flatnonzero(keep)
    # Resolve exact ties without assigning any STFT coefficient twice.
    selected = []
    for pos in index[np.argsort(-score[index], kind="stable")]:
        if all(abs(pos - u) > 5 for u in selected):
            selected.append(pos)
        if len(selected) == count:
            break
    center = np.asarray(selected, dtype=int)
    # Resolve the precise tone from the requested power, around the sustained ridge.
    if not len(center):
        return center, center.astype(float), contrast[center]
    spec = 10 ** (db.T.ravel().clip(-100, 50) * 0.1)
    v = np.exp(-0.5 * ((FREQ[center, None] - HZ) / 20) ** 2) * spec
    hz = HZ[v.argmax(1)].clip(FREQ[center] - 25, FREQ[center] + 25)
    return center, hz, contrast[center]


def rotate(z, center, hz, rng, *, width, drift, amount, boost, align=0):
    if not len(center):
        return z
    ids = center[:, None] + np.arange(-width, width + 1)
    band = z[:, ids]
    # Random initial phase with slow changes of instantaneous frequency.
    wander = gaussian_filter1d(rng.normal(size=(len(z), len(center))), 3, axis=0)
    increments = (hz + drift * wander * 3.25) * 2 * np.pi * HOP / h.RATE
    angles = rng.uniform(-np.pi, np.pi, len(center)) + np.cumsum(increments, axis=0)
    # Continuous-bin response of the periodic Hann window, with frame center phase.
    shift = (FREQ[ids] - hz[:, None]) * SIZE / h.RATE
    main = np.sinc(shift) + 0.5 * (np.sinc(shift - 1) + np.sinc(shift + 1))
    main = main * (-1.0) ** ids
    energy = np.linalg.norm(band, axis=2, keepdims=True)
    unit = band / energy.clip(min=EPS)
    atom = (
        np.exp(1j * angles[:, :, None])
        * main
        / np.linalg.norm(main, axis=1, keepdims=True)
    )
    if align:
        # Preserve the slow phase of a line already present at the target frequency.
        base = (band * atom.conj()).sum(2)
        filtered = gaussian_filter1d(base, align, axis=0)
        atom *= np.exp(1j * np.angle(filtered))[:, :, None]
    u = atom * amount + unit * np.sqrt(1 - amount**2)
    y = z.copy()
    y[:, ids] = (
        boost * energy * u / np.linalg.norm(u, axis=2, keepdims=True).clip(min=EPS)
    )
    return y


def resonance(
    high,
    db,
    key,
    *,
    align=7,
    boost=1.14,
    lo=0.53,
    hi=0.96,
    count=16,
    width=2,
    protection=0.06,
    adaptive=True,
    spread=1.25,
    drift=1.4,
    threshold=4,
):
    z = analyze(high)
    center, hz, contrast = peaks(db, z, count)
    if not len(center):
        return np.zeros_like(high)
    rng = np.random.default_rng([632871, int(key)])
    # Favor coherent phase where many sustained narrow partials support it.
    evidence = contrast[:8].sum() / 8
    if adaptive:
        strength = lo + (hi - lo) * np.clip(0.5 + (evidence - threshold) / spread, 0, 1)
    else:
        strength = hi
    energy = abs(z) ** 2
    local = uniform_filter1d(energy, 5, axis=1)[:, center] * 5
    total = energy.sum(1, keepdims=True)
    relative = local / (total + 0.001 * total.max() + EPS)
    exposed = gaussian_filter1d(relative, 4, axis=0)
    gain = 1 + (boost - 1) * np.clip(2 - exposed / protection, 0, 1)
    moved = rotate(
        z,
        center,
        hz,
        rng,
        width=width,
        drift=drift,
        amount=strength,
        boost=gain[:, :, None],
        align=align,
    )
    edited = high + overlap(moved - z)
    original = uniform_filter1d(high**2, 2048).clip(min=0)
    after = uniform_filter1d(edited**2, 2048).clip(min=0)
    ratio = np.sqrt((original + EPS) / (after + EPS)).clip(0.65, 1.4)
    return GATE * (edited * uniform_filter1d(ratio, 512) - high)


def _batch(x, spec, s, **opts):
    high = timing.treble(x)
    change = np.stack(
        [resonance(y, z, key, **opts) for y, z, key in zip(high, spec, s, strict=True)]
    )
    return x + timing.treble(change)


def apply(raw, spectrum, seeds, *, mild=False):
    """Edit a cymbal batch using one fine power map in dB per hit."""
    x = np.asarray(raw, float)
    spec = np.asarray(spectrum, float)
    s = np.asarray(seeds)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != N
        or spec.shape != (len(x), h.T, atlas.BANDS)
        or s.shape != (len(x),)
        or s.dtype.kind not in "iu"
        or s.min() < 0
        or type(mild) is not bool
        or not np.isfinite(x).all()
        or not np.isfinite(spec).all()
    ):
        raise ValueError(
            "Expected finite cymbal hits, matching power maps and one nonnegative seed each"
        )
    return _batch(x, spec, s, **(MILD if mild else FULL))
