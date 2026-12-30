"""Convert a phrase into directions in timbre, controls and time-frequency space."""

from dataclasses import dataclass
import numpy as np
from .. import CLASSES
from ..dsp.controls import NAMES
from . import language
from .prior import MAX_MS, order_times, compatible

COLUMNS = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11)

PARENTS = {
    "atlanta trap": "trap",
    "melodic trap": "trap",
    "rage": "trap",
    "supertrap": "trap",
    "drill": "trap",
    "jerk": "trap",
    "plugg": "trap",
    "deep house": "house",
    "hard techno": "techno",
    "hardstyle": "techno",
    "garage": "house",
    "jersey club": "house",
    "jungle": "drum and bass",
    "breakcore": "drum and bass",
    "phonk": "hip hop",
    "cloud rap": "hip hop",
    "boom bap": "hip hop",
    "synthwave": "synth",
    "glitch": "experimental",
    "digicore": "hyperpop",
    "amapiano": "afro",
    "808": "drum machine",
    "909": "drum machine",
}

BY_EAR = {
    "techno": "club 1.35",
    "house": "club .95",
    "deep house": "club .85",
    "garage": "club .75",
    "hard techno": "club 1 processed .6",
    "club": "club 1.25",
    "rave": "club .9 processed .45",
    "industrial": "processed .8 experimental .55",
    "hardstyle": "club .85 processed .6",
    "trap": "trap 1.5",
    "melodic trap": "trap 1.15",
    "supertrap": "trap .8 experimental .65",
    "drill": "trap .95",
    "atlanta trap": "trap 1.15",
    "rage": "trap .8 processed .7",
    "jerk": "trap .75 experimental .4",
    "plugg": "trap .9",
    "hip hop": "boom_bap .6 trap .4",
    "boom bap": "boom_bap 1.5",
    "lofi": "boom_bap .85 processed .65",
    "jazz": "live 1 acoustic .85",
    "rock": "live .95 acoustic .95",
    "glitch": "experimental 1.15",
    "experimental": "experimental 1.3",
    "weird": "experimental 1.2",
    "acoustic": "acoustic 1.4 live .85",
    "natural": "acoustic 1.2 live .9",
    "mechanical": "machine 1.1",
    "drum machine": "machine 1.05 digital .7",
    "digital": "digital 1.25",
    "synth": "digital 1 machine .55",
    "clean": "digital 1.15 processed -.65",
    "driven": "processed 1.25",
    "crunchy": "processed .75",
    "smooth": "processed -.75",
    "dusty": "processed .75 boom_bap .7",
    "polished": "digital .75 processed -.7",
}


def magnitude(x, metric):
    return float(max(0.0, x @ metric @ x) ** 0.5)


def limit(x, metric, radius):
    return x * min(1.0, radius / max(magnitude(x, metric), 1e-7))


@dataclass
class Direction:
    timbre: np.ndarray
    dials: np.ndarray
    coefficients: np.ndarray
    detail: dict


class Profiles:
    def __init__(self, names, data):
        self.names = names
        self.index = {s: i for i, s in enumerate(names)}
        self.timbre = data["timbre"]
        self.knobs = data["knobs"]
        self.metric = data["metric"]
        self.shape = data["shape"]
        self.trust = data["trust"]

    def resolve(self, k, label):
        family, name = label.split("/", 1)
        candidates = [label]
        if family == "machine":
            if name in ("tr 808", "tr 909"):
                candidates.append("scene/" + name[-3:])
            candidates.append("scene/drum machine")
        if family == "scene" and name in PARENTS:
            candidates.append("scene/" + PARENTS[name])
        for target in candidates:
            i = self.index.get(target)
            if i is not None and self.trust[k, i] > 0:
                return i
        return None

    def opinions(self, k, cue):
        extra = {}
        for component in cue.name.split(", "):
            hint = BY_EAR.get(component)
            if hint is None:
                continue
            for tag, weight in language.links(hint):
                label = "judged/" + tag
                i = self.index.get(label)
                if i is not None and self.trust[k, i] > 0:
                    extra[label] = max((weight, extra.get(label, 0.0)), key=abs)
        return (*cue.links, *extra.items())

    def direction(self, k, text, *, defer=False):
        if k not in range(6):
            raise ValueError("Choose one drum")
        intent = language.parse(CLASSES[k], text)
        return self.resolve_intent(k, intent, text, defer=defer)

    def resolve_intent(self, k, intent, text, *, defer=False):
        notes = []
        extra = list(intent.rest)
        labels = []
        q = np.zeros(len(self.names))
        for cue in intent.cues:
            u = np.zeros_like(q)
            reports = []
            links = self.opinions(k, cue)
            for key, power in links:
                i = self.resolve(k, key)
                if i is None:
                    notes.append(
                        "No support for " + key.split("/", 1)[1] + " on " + CLASSES[k]
                    )
                    continue
                trust = self.trust[k, i]
                if self.names[i] != key:
                    notes.append(key + " approximated by " + self.names[i])
                u[i] += power * trust
                reports.append(dict(label=self.names[i]))
            if not np.any(u):
                extra.append(cue.term)
                continue
            if cue.kind == "association":
                notes.append(cue.term + " interpreted as " + cue.name)
            # Mixtures are one concept. Allow uncertainty to attenuate it.
            norm = np.linalg.norm([w for _, w in links])
            q += u * cue.magnitude / max(norm, 1e-6)
            labels.append(
                dict(
                    term=cue.term,
                    name=cue.name,
                    kind=cue.kind,
                    amount=cue.magnitude,
                    sources=reports,
                )
            )
        if not labels and extra and not defer:
            raise ValueError(
                "No supported style cues for this instrument: " + ", ".join(extra)
            )
        if labels:
            q /= np.sqrt(len(labels))
        metric = self.metric[k].astype(float)
        shape = self.shape[k].astype(float)
        vector = q @ self.timbre[k].astype(float)
        z = q @ self.knobs[k].astype(float)
        if extra and not defer:
            notes.append("Unrecognized or unsupported words: " + ", ".join(extra))
        if (labels or (extra and not defer)) and magnitude(vector, metric) < 1e-6:
            notes.append("Opposing style cues canceled")
        gain = max([0.0] + [abs(a["amount"]) for a in labels])
        v = limit(vector, metric, max(1.0, gain))
        d = limit(z, shape, max(1.0, gain))
        return Direction(
            v,
            d,
            q,
            dict(
                cues=labels,
                unmatched=extra,
                notes=list(dict.fromkeys(notes)),
                requested_distance=magnitude(v, metric),
            ),
        )


def suggest(z, offset, k, mu, sd, strength=0.0, locked=()):
    """Optional suggestion. Ignore this entirely for normal style-only use."""

    if not np.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("Use shape assistance between zero and two")
    base = np.asarray(z, dtype="f").reshape(1, 12)
    if np.shape(offset) != (11,) or not np.isfinite(offset).all():
        raise ValueError("Expected a direction on the eleven mono settings")
    fixed = np.array([t in locked for t in NAMES])
    if set(locked) - set(NAMES):
        raise ValueError("Unknown locked dial")
    q = base.copy()
    if strength:
        q[:, COLUMNS] += strength * np.asarray(offset)
        np.clip(q, -3, 3, out=q)
        q[:, fixed] = base[:, fixed]
        order_times(q, fixed, mu[k], sd[k], limits=(0, np.log2(MAX_MS)))
        timing = mu[k, :3] + sd[k, :3] * q[0, :3]
        if not compatible(timing) or np.exp2(timing[-1]) > MAX_MS:
            q[:, :3] = base[:, :3]
    return q[0].copy()


class Patch:
    def __init__(self, data):
        self.moves = data["moves"]
        self.metric = data["shape"]

    def delta(self, k, z, direction):
        """Map the undisturbed seed once, independently of any edited settings."""
        v = np.asarray(z, dtype=float)
        if v.shape != (12,) or not np.isfinite(v).all():
            raise ValueError("Expected a single control vector")
        c = direction.coefficients
        which = (c < 0).astype(int)
        change = self.moves[k, np.arange(len(c)), which]
        offsets = np.r_[1, v[list(COLUMNS)]] @ change
        # Use a mixture for competing categorical requests. When perception
        # labels and recording tags describe the same sound, vote once.
        norm = np.sum(abs(c))
        if norm == 0:
            return direction.dials
        mixture = abs(c) @ offsets / max(1.0, norm)
        return limit(mixture, self.metric[k], 3.4)
