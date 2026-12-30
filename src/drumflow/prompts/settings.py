"""Validated generation settings shared by presets, the command line and Python."""

import numpy as np
from .. import CLASSES
from ..dsp.controls import NAMES
from ..finish.decode import DETAILS
from ..finish.render import valid_width
from ..finish.sculpt import BANDS, TIMES
from .prior import MAX_MS, order_times, compatible

TEXT_START = {
    "kick": ("techno, heavy, Playboi Carti", 8042901, 0.65),
    "snare": ("an old Motown recording", 5794179, 0.65),
    "clap": ("electronic clap in a house tune", 2359148, 0.95),
    "hat": ("closed hat with a woody stick tip", 9062140, 0.85),
    "cymbal": ("defined ride ping over a smooth wash", 3086121, 0.95),
    "perc": ("conga", 2389201, 0.95),
}

LIMIT = 2**31 - 1

PARAMS = tuple(x for x in NAMES if x != "width")


def numeric(v, low, high, name):
    if type(v) not in (int, float) or not low <= v <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return v


def seed(v):
    if type(v) is not int:
        raise ValueError("Use a whole number for the seed")
    return numeric(v, 0, LIMIT, "Seed")


WIDTHS = {
    "kick": 0.009,
    "snare": 0.055,
    "clap": 0.10,
    "hat": 0.065,
    "cymbal": 0.14,
    "perc": 0.06,
}


def starter(instrument):
    """One example per instrument. The seed and phrase are editable."""
    if instrument not in CLASSES:
        raise ValueError("Select an instrument")
    phrase, first, suggest = TEXT_START[instrument]
    return dict(instrument=instrument, seed=first, prompt=phrase, suggest=suggest)


def values(data, names, lo, hi, *, complete=False):
    if (
        not isinstance(data, dict)
        or set(data) - set(names)
        or (complete and set(data) != set(names))
    ):
        raise ValueError("Invalid control snapshot")
    return {k: numeric(v, lo, hi, k) for k, v in data.items()}


def _basic(d):
    if not isinstance(d, dict) or set(d) - {
        "instrument",
        "prompt",
        "seed",
        "shapeSeed",
        "styleSeed",
        "width",
        "hz",
        "knobs",
        "linked",
        "detail",
        "engine",
        "tail",
        "dips",
    }:
        raise ValueError("Unknown setting")
    key = d.get("instrument")
    if not isinstance(key, str) or key not in CLASSES:
        raise ValueError("Select an instrument")

    s = seed(d.get("seed"))
    cs = d.get("shapeSeed")
    style = d.get("styleSeed")
    detail = d.get("detail", DETAILS[key][0])
    model = d.get("engine", "v1")
    if (
        detail not in DETAILS[key]
        or not isinstance(model, str)
        or model not in ("v1", "candidate")
    ):
        raise ValueError("Check the model and detail settings")
    tail = d.get("tail", "natural" if key == "cymbal" else "fixed")
    if tail not in (("fixed", "natural", "motion") if key == "cymbal" else ("fixed",)):
        raise ValueError("Choose a supported decay")
    width = numeric(d.get("width", WIDTHS[key]), 0, 0.4, "Width")
    valid_width(width)
    hz = d.get("hz")
    if hz is not None:
        if key != "kick":
            raise ValueError("Pitch targeting is for kicks")
        numeric(hz, 32, 146, "Pitch target")
    knobs = d.get("knobs", {})
    if not isinstance(knobs, dict) or not set(knobs).issubset(PARAMS):
        raise ValueError("Unknown knob")
    if "pitch" in knobs and hz is not None:
        raise ValueError("Use either the pitch knob or a kick target")
    for name, v in knobs.items():
        numeric(v, -3, 3, name)
    linked = d.get("linked", False)
    if type(linked) is not bool:
        raise ValueError("Invalid control mode")
    dips = d.get("dips", True)
    if type(dips) is not bool:
        raise ValueError("Invalid cymbal filter")
    return dict(
        instrument=key,
        seed=s,
        shapeSeed=seed(cs) if cs is not None else None,
        styleSeed=seed(style) if style is not None else None,
        detail=detail,
        knobs=dict(knobs),
        linked=linked,
        engine=model,
        tail=tail,
        dips=dips,
        hz=hz,
        width=width,
    )


def settings(req):
    if not isinstance(req, dict):
        raise ValueError("Expected a mapping of settings")
    data = dict(req)
    if "style_seed" in data:
        if "styleSeed" in data:
            raise ValueError("Specify the style seed once")
        data["styleSeed"] = data.pop("style_seed")
    prompt = data.pop("prompt", "")
    if not isinstance(prompt, str) or len(prompt) > 240:
        raise ValueError("Use a prompt up to 240 characters")
    amount = numeric(data.pop("amount", 1), 0, 1.6, "Style")
    suggest = numeric(data.pop("suggest", 0.65), 0, 1, "Shape")
    semitones = numeric(data.pop("semitones", 0), -12, 12, "Tune")
    keep = data.pop("keep_envelope", False)
    if type(keep) is not bool:
        raise ValueError("Check the timing switch")
    frozen = data.pop("frozen", None)
    if frozen is not None:
        frozen = values(frozen, PARAMS, -3, 3, complete=True)
    timing = values(data.pop("timing", {}), TIMES, -50, 100)
    tone = values(data.pop("tone", {}), BANDS, -12, 12)
    pin = data.pop("pin", None)
    if pin is not None:
        if not isinstance(pin, dict) or set(pin) != {"times", "levels"}:
            raise ValueError("Pin a rendered sound first")
        pin = dict(
            times=values(pin["times"], TIMES, 0, 15000, complete=True),
            levels=values(pin["levels"], BANDS, -220, 220, complete=True),
        )
    d = _basic(data)
    if d["linked"] or d["shapeSeed"] is not None:
        raise ValueError("Use Freeze knobs with the text model")
    if semitones and d["hz"] is not None:
        raise ValueError("Choose Tune or a kick target")
    d.update(
        engine="v1",
        prompt=prompt,
        amount=amount,
        suggest=suggest,
        semitones=semitones,
        keep_envelope=keep,
        frozen=frozen,
        timing=timing,
        tone=tone,
        pin=pin,
    )
    return d


def fine_edits(d, marks, maximum):
    # Scale the freshly rendered times unless explicitly pinned. This also
    # lets the same relative edit follow a new seed or a shorter cymbal tail.
    original = d["pin"] or marks
    times = {}
    limited = []
    prev = 0
    for name in TIMES:
        target = original["times"][name] * (1 + d["timing"].get(name, 0) / 100)
        t = max(prev, min(maximum, target))
        if target != t:
            limited.append(name)
        times[name] = t
        prev = t
    if d["pin"]:
        levels = {k: v + d["tone"].get(k, 0) for k, v in original["levels"].items()}
        return dict(times=times, levels=levels), limited
    return dict(times=times if d["timing"] else {}, tone=d["tone"]), limited


def levels(s):
    return {n: float(s[i]) for i, n in enumerate(NAMES) if n != "width"}


def edit(proposal, edits, k, prior, locked=()):
    """Lock all explicit values. Move only free neighbors for time ordering."""
    if set(locked) - set(NAMES):
        raise ValueError("Unknown lock")
    z = proposal.copy()
    if not edits:
        return z
    for name, val in edits.items():
        if name not in PARAMS or not np.isfinite(val) or not -3 <= val <= 3:
            raise ValueError("Unknown or out-of-range control")
        z[NAMES.index(name)] = val
    if set(edits).intersection(NAMES[:3]):
        mu = prior.center[k].astype(float)
        sd = prior.scale[k].astype(float)
        mask = np.array([name in edits or name in locked for name in NAMES])
        order_times(z[None], mask, mu, sd, limits=(0.0, np.log2(MAX_MS)))
        t = mu[:3] + sd[:3] * z[:3]
        if not compatible(t) or t[-1] > np.log2(MAX_MS) + 1e-6:
            raise ValueError("Attack, body and decay cannot have those times together")
    return z


def describe(prior, k):
    """Calibration for the three times (log2 ms) and the spectral peak (log2 Hz)."""
    center, scale = prior.center[k].astype(float), prior.scale[k].astype(float)
    lo = np.maximum(-3.0, (1e-5 - center[:3]) / scale[:3])
    hi = np.minimum(3.0, (np.log2(MAX_MS) - 1e-5 - center[:3]) / scale[:3])
    measures = {
        n: list(map(float, (center[i], scale[i], lo[i], hi[i])))
        for i, n in enumerate(NAMES[:3])
    }
    return dict(measures=measures, peak=[float(center[9]), float(scale[9])])


def plan(d, reader, prior):
    from .reader import Options
    from dataclasses import replace

    k = CLASSES.index(d["instrument"])
    seed, amount = d["seed"], d["amount"]
    base = prior.initial(d["instrument"], seed, d["hz"])
    held = ("pitch",) if d["hz"] is not None else ()
    edits = dict(d["frozen"] or {}, **d["knobs"])
    if held:
        edits.pop("pitch", None)
    patch = 0 if d["frozen"] else amount * d["suggest"]
    p = reader.plan(
        k,
        d["prompt"] if amount else "",
        base,
        prior,
        options=Options(patch=patch),
        locked=held,
    )
    if patch:
        p = reader.start(k, p, base, prior, seed, patch, held)
    z = edit(p.z, edits, k, prior, held)
    proposal = dict(inputs=levels(z), base=levels(p.z), **describe(prior, k))
    info = dict(settings=d, proposal=proposal, interpretation=p.info)
    return replace(
        p, z=z, offset=p.offset * amount, shift=p.shift * amount, color=p.color * amount
    ), info
