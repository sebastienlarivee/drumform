"""Combine acoustic anchors, a continuous phrase response and a seed proposal."""

import json
from dataclasses import dataclass, replace
import numpy as np

from scipy.special import softmax
from .. import CLASSES
from . import color, style, language, sentence


@dataclass(frozen=True)
class Options:
    joint: float = 3.7
    learned: float = 3.4
    color: float = 1.25
    patch: float = 1.0


@dataclass
class Plan:
    info: dict
    z: np.ndarray
    shift: np.ndarray
    offset: np.ndarray
    effect: list
    color: float

    def finish(self, wave):
        return color.apply(wave, self.effect, self.color)


SOURCES = {"acoustic", "drum machine", "analog", "synth", "foley"}


def choose(intent):
    """Glossary votes for genre cues only. Avoid counting multiple aliases."""
    counts = {}
    extra = len(intent.rest)
    modifiers = 0
    for c in intent.cues:
        if c.magnitude <= 0:
            return {}, 0.0
        scene = c.kind in ("scene", "association") or c.name in SOURCES
        if c.kind == "sound" and c.name == "lofi":
            # The canonical spelling also has a timbre recipe. Treat the
            # canonical term and all scene aliases as the same concept.
            scene = True
        if not scene:
            modifiers += 1
            continue
        choices = [s for s in c.name.split(", ") if s in language.SCENES]
        for word in choices:
            counts[word] = max(counts.get(word, 0), c.magnitude / len(choices))
    if not counts:
        return {}, 0.0
    evidence = sum(counts.values())
    ratio = evidence / (evidence + 1.2 * modifiers + 0.26 * extra)
    return counts, float(0.72 * ratio**0.78 * min(evidence, 1.0))


NAMES = {
    2: ("hands", "electronic clap", "finger snap", "snare clap"),
    5: ("tom", "block", "bell", "shaker", "clap like"),
}

CHOICES = {
    (2, "hands"): 0,
    (2, "machine clap"): 1,
    (2, "finger snap"): 2,
    (2, "snare clap"): 3,
    (5, "tom"): 0,
    (5, "wood block"): 1,
    (5, "rimshot"): 1,
    (5, "bell"): 2,
    (5, "shaker"): 3,
    (5, "hand clap"): 4,
}

INDEX = list(style.COLUMNS)


def hand_drum_hint(text):
    """A suggestion only. Keep the full request intact for the style model."""
    vocab = language.in_context("perc").copy()
    for name in (
        "hand drum",
        "hand drums",
        "handdrum",
        "handdrums",
        "open palm hit",
        "palm strike",
        "congas",
        "bongos",
        "djembe",
        "djembe drum",
        "tabla",
        "darbuka",
        "doumbek",
        "cajon",
    ):
        vocab[tuple(name.split())] = vocab[("tom",)]
    parsed = language.parse_with(vocab, text)
    cues = [c for c in parsed.cues if c.kind == "family"]
    if len(cues) == 1 and cues[0].name == "tom" and cues[0].magnitude > 0:
        return dict(name="tom", term=cues[0].term, amount=cues[0].magnitude)
    return None


def predict(kernel, z):
    return softmax(z @ kernel[:-1] + kernel[-1], axis=1)


GROUPS = ("hand", "conga", "bongo")


def group(term):
    if term in ("tom", "toms", "tom drum", "floor tom", "rack tom", "resonant drum"):
        return None
    if term in ("conga", "congas"):
        return 1
    if term in ("bongo", "bongos"):
        return 2
    return 0


class Anchors:
    def __init__(self, names, data):
        self.profiles = style.Profiles(names, data)
        self.patch = style.Patch(data)
        self.latent = data["latent"]
        self.weights = data["weights"]
        self.effects = [data["effect." + str(i)] for i in range(3)]

    def _combine(self, k, d, base, prior, *, options=Options(), locked=()):
        q = d.coefficients
        code = q @ self.latent[k]
        code = code / max(
            1.0, np.linalg.norm(code) / max(1.0, d.detail["requested_distance"])
        )
        delta = self.patch.delta(k, base, d)
        family = any(c["kind"] == "family" for c in d.detail["cues"])
        if family:
            dz = 0.9 * delta + 0.4 * d.dials
        else:
            dz = 0.63 * delta + 0.64 * d.dials
        z = style.suggest(base, dz, k, prior.center, prior.scale, options.patch, locked)
        offset = np.asarray(options.learned * (code @ self.weights[k]), dtype="f")
        shift = np.asarray(options.joint * d.timbre, dtype="f")
        return Plan(
            d.detail,
            z,
            shift,
            offset,
            [np.einsum("l,lafb->afb", q, a[k]) for a in self.effects],
            options.color,
        )

    def anchored(self, k, d, base, prior, *, options=Options(), locked=()):
        old = self._combine(k, d, base, prior, options=options, locked=locked)
        labels = d.detail["cues"]
        if k not in (0, 5) or not any(
            c["name"] in ("pillowy", "clicky") for c in labels
        ):
            return old
        q = d.coefficients.copy()
        idx = self.profiles.index["trait/clicky"]
        if q[idx] >= -1.0e-7:
            return old
        support = self.profiles.support[k, idx, 5]
        if support <= 0:
            return old
        alt = self.profiles.direction(k, "soft smooth clean")
        gain = -q[idx] / support
        q[idx] = 0
        q += gain * alt.coefficients
        radius = max(1.0, max(abs(c["amount"]) for c in labels))

        def move(v, metric):
            return style.limit(q @ v[k], metric[k], radius)

        tone = move(self.profiles.timbre, self.profiles.metric)
        z = move(self.profiles.knobs, self.profiles.shape)
        info = dict(
            d.detail,
            requested_distance=style.magnitude(tone, self.profiles.metric[k]),
        )
        info["notes"] = [
            *info["notes"],
            "Uses the independent soft, smooth and clean timbre profiles.",
        ]
        fixed = style.Direction(tone, z, q, info)
        p = self._combine(k, fixed, base, prior, options=options, locked=locked)
        # Float64 interpolation keeps equal float32 endpoints bit-exact.
        return replace(
            p, z=(old.z.astype(float) * 0.7 + p.z.astype(float) * 0.3).astype("f")
        )


class Reader:
    """Maps the prompt to additive biases, a proposal and a bounded color edit."""

    candidates = {2: 32, 5: 96}

    def __init__(self, folder, data):
        vocab = json.loads((folder / "vocabulary.json").read_bytes())
        self.engine = Anchors(vocab["profiles"], data)
        self.translate = sentence.Translator(folder, vocab["words"], data)
        self.glossary = data["glossary"]
        self.families = {k: data[f"family.{k}"] for k in self.candidates}
        self.centers = data["register.centers"]
        self.metrics = data["register.metrics"]

    def resolve(self, k, phrase, mode):
        if mode != "auto":
            d = self.engine.profiles.direction(k, phrase, defer=mode != "tags")
        else:
            intent = language.parse(CLASSES[k], phrase, contextual=True)
            d = self.engine.profiles.resolve_intent(k, intent, phrase, defer=True)
            scenes, proportion = choose(intent)
            if scenes:
                d.detail.update(scene_words=scenes, scene_share=proportion)
            if k == 5 and not any(c["kind"] == "family" for c in d.detail["cues"]):
                hint = hand_drum_hint(phrase)
                if hint:
                    d.detail["proposal_hint"] = hint
        return d, sentence.weights(d.detail, mode)

    def plan(
        self, k, phrase, base, prior, *, options=Options(), locked=(), mode="auto"
    ):
        p = self._mix(k, phrase, base, prior, options=options, locked=locked, mode=mode)
        return self.enrich(k, p, base, prior, options, locked)

    def _mix(
        self, k, phrase, base, prior, *, options=Options(), locked=(), mode="auto"
    ):
        m = self.engine
        d, (known, free) = self.resolve(k, phrase, mode)
        info = d.detail
        fixed = tuple(locked)
        base = np.asarray(base, dtype="f")
        anchored = m.anchored(k, d, base, prior, options=options, locked=fixed)
        info = anchored.info
        info.update(
            encoder=self.translate.name,
            language=0.0,
            mode=mode,
            matched=bool(info["cues"]),
        )
        if not free:
            return anchored
        values = self.translate.project(k, phrase)
        if values is None:
            info["notes"].append(
                "No text features for this spelling. Using any matched cues alone."
            )
            return anchored
        z, r, c, maps, levels = self.translate.separate(k, values)
        info.update(language=free, relative_response=levels)
        if not known:
            info["notes"].append(
                "Interpreted the whole phrase from listening descriptions."
            )
        # The predicted bias is bounded to preserve the identity of the seed.
        # Interpolate complete patches. Both already share every requested lock.
        proposed = style.suggest(
            base, z * 1.55, k, prior.center, prior.scale, options.patch, fixed
        )
        result = base.copy()
        if options.patch:
            result = (
                anchored.z.astype(float) * known + free * proposed.astype(float)
            ).astype("f")
        offset = known * anchored.offset + free * options.learned * (c @ m.weights[k])
        shift = known * anchored.shift + free * options.joint * r
        fx = [known * a + free * b for a, b in zip(anchored.effect, maps, strict=True)]
        dist = style.magnitude(shift, m.profiles.metric[k])
        info["requested_distance"] = dist / max(options.joint, 1e-8)
        return Plan(
            info, result, shift.astype("f"), offset.astype("f"), fx, options.color
        )

    def enrich(self, k, p, base, prior, options, locked):
        m = self.engine
        share = p.info.get("scene_share", 0.0)
        if share <= 0:
            return p
        names = p.info["scene_words"]
        x = sum(
            self.glossary[k, language.SCENES.index(key)] * w for key, w in names.items()
        ) / sum(names.values())
        z, r, c, maps, _ = self.translate.separate(k, x)
        start = style.suggest(
            base, z * 1.65, k, prior.center, prior.scale, options.patch, locked
        )

        def blend(a, b):
            return ((1 - share) * a.astype(float) + share * b.astype(float)).astype("f")

        return replace(
            p,
            z=blend(p.z, start),
            shift=blend(p.shift, r * options.joint),
            offset=blend(p.offset, options.learned * (c @ m.weights[k])),
            effect=[blend(a, b) for a, b in zip(p.effect, maps, strict=True)],
            info=dict(
                p.info,
                notes=[
                    *p.info["notes"],
                    "Includes typical sounds associated with the requested style.",
                ],
            ),
        )

    def candidates_for(self, k, prior, seed, base):
        # The same candidate bank for every interpretation and amount.
        seeds = [(int(seed) + j * 65537) % (2**62) for j in range(self.candidates[k])]
        family, z = prior.propose(CLASSES[k], seeds)
        if family != k:
            raise ValueError("Incorrect instrument")
        z[0] = base
        return z[:, INDEX]

    def target(self, k, goal, prior, seed, base):
        x = self.candidates_for(k, prior, seed, base)
        score = predict(self.families[k], x)[:, goal]
        # Prefer a close proposal if several already realize the type.
        dist = np.mean((x - base[INDEX]) ** 2, axis=1)
        best = int(np.argmax(np.log(score + 1.0e-6) - 0.060 * dist))
        return x[best], float(score[best])

    def register_target(self, prior, seed, base, j):
        a = base[INDEX]
        z = self.candidates_for(5, prior, seed, base)
        d = z - self.centers[j]
        distance = np.einsum("ij,ij->i", d @ self.metrics[j], d)
        p = predict(self.families[5], z)[:, 0]
        score = (
            np.log(0.025 + p) - 0.15 * distance - 0.06 * np.mean((z - a) ** 2, axis=1)
        )
        x = z[score.argmax()]
        return x, float(predict(self.families[5], x[None])[0, 0])

    def start(self, k, p, base, prior, seed, patch, held):
        if not patch or p.info["mode"] != "auto":
            return p
        cues = [c for c in p.info["cues"] if c["kind"] == "family"]
        if not cues and "proposal_hint" in p.info:
            cues = [p.info["proposal_hint"]]
        if len(cues) != 1 or cues[0]["amount"] <= 0:
            return p
        if k in (3, 4):
            name = cues[0]["name"]
            role = {
                (3, "closed"): "closed hat",
                (3, "open"): "open hat",
                (4, "ride"): "ride cymbal",
                (4, "crash"): "crash cymbal",
            }.get((k, name))
            if role is None:
                return p
            _, proposal = prior.propose(role, [int(seed)])
            amount = min(1.0, patch * min(1.0, cues[0]["amount"]))
            delta = p.z[INDEX] - base[INDEX]
            desired = (
                0.82 * amount * (proposal[0, INDEX] - base[INDEX])
                + (1.0 - 0.60 * amount) * delta
            )
            z = style.suggest(base, desired, k, prior.center, prior.scale, 1.0, held)
            return replace(p, z=z, info=dict(p.info, starting_family=role))
        goal = CHOICES.get((k, cues[0]["name"]))
        if goal is None:
            return p
        j = None
        if k == 5 and goal == 0:
            j = group(cues[0]["term"])
        if j is not None:
            target, confidence = self.register_target(prior, seed, base, j)
            p = replace(
                p,
                info=dict(
                    p.info,
                    register=GROUPS[j],
                    register_method="rank",
                ),
            )
        else:
            target, confidence = self.target(k, goal, prior, seed, base)
        amount = min(1.0, patch * min(1.0, cues[0]["amount"]))
        delta = p.z[INDEX] - base[INDEX]
        # Retain a fraction of the original modifier response.
        step = amount * (target - base[INDEX]) + (1.0 - 0.78 * amount) * delta
        z = style.suggest(base, step, k, prior.center, prior.scale, 1.0, held)
        return replace(
            p,
            z=z,
            info=dict(
                p.info,
                starting_family=NAMES[k][goal],
                proposal_score=round(confidence, 4),
            ),
        )
