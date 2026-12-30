"""Continuous text directions from static embeddings and word-level features."""

from functools import lru_cache
import re
import unicodedata
import numpy as np
from . import style, color


def plain(text):
    # Do not discard a phrase because it contains an emoji or uncommon glyph.
    s = unicodedata.normalize("NFKD", text.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+(?:'[a-z]+)?", s))


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def _potion(folder):
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    vectors = load_file(folder / "model.safetensors")["embeddings"]
    unknown = tokenizer.token_to_id("[UNK]")

    def encode(texts):
        out = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        for i, text in enumerate(texts):
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if ids and unknown not in ids:
                out[i] = vectors[ids].mean(0)
        return out

    return encode


class Encoder:
    def __init__(self, folder):
        self.encode = _potion(folder / "potion")
        self.one = lru_cache(maxsize=192)(self._one)

    def batch(self, text):
        if not len(text):
            raise ValueError("No descriptions")
        lines = [plain(t) for t in text]
        if any(len(t) > 1024 for t in lines):
            raise ValueError("Description too long")
        v = self.encode(lines)
        zero = np.linalg.norm(v, axis=-1) < 1.0e-6
        # A stray out-of-alphabet word can be ignored. Never inject a vector
        # from padding when the whole request is blank.
        for i in np.flatnonzero(zero):
            words = lines[i].split()
            if len(words) > 1:
                v[i] = self.encode(words).mean(0)
        v[[not s for s in lines]] = 0
        return normalized(v)

    def _one(self, text):
        x = self.batch([text])[0]
        x.flags.writeable = False
        return x


class Translator:
    """Mix whole-sentence and token responses. Normalize the mixture once."""

    name = "potion+terms"
    cut = 1241

    def __init__(self, folder, words, data):
        self.words = {w: j for j, w in enumerate(words)}
        self.encoder = Encoder(folder)
        self.minimum, self.metric, self.shape = (
            data["minimum"],
            data["metric"],
            data["shape"],
        )
        self.data = data

    def project(self, k, text):
        x = self.encoder.one(text)
        if not x.any():
            return None
        a = (x - self.data["base.center"][k]) @ self.data["base.matrix"][k]
        w = np.zeros(len(self.words), dtype="f")
        for term in plain(text).split():
            if term in self.words:
                w[self.words[term]] = 1
        if not w.any():
            return a
        b = (normalized(w) - self.data["terms.center"][k]) @ self.data["terms.matrix"][
            k
        ]
        return 0.65 * a + 0.35 * b

    def separate(self, k, values):
        z = values[:11]
        r = values[11:75]
        c = values[self.cut :]
        levels = np.array(
            [
                style.magnitude(z, self.shape[k]),
                style.magnitude(r, self.metric[k]),
                np.linalg.norm(c),
            ]
        )
        dz, dr, dc = np.maximum(self.minimum[k] * 0.82, levels)
        maps = []
        idx = 75
        for g in color.GRIDS:
            end = idx + int(2 * np.prod(g.shape))
            maps.append(values[idx:end].reshape(2, *g.shape) / dr)
            idx = end
        return (
            z / dz,
            r / dr,
            c / dc,
            maps,
            (levels / self.minimum[k]).round(3).tolist(),
        )


def weights(info, mode):
    if mode not in ("auto", "caption", "tags"):
        raise ValueError("Choose auto, caption, or tags")
    known = len(info["cues"])
    extra = len(info["unmatched"])
    if mode == "tags" or not extra and not known:
        return 1.0, 0.0
    if mode == "caption" or not known:
        return 0.0, 1.0
    if not extra:
        return 1.0, 0.0
    # Shared information shouldn't be counted twice. A few recognized
    # words inside a full analogy serve as additional evidence.
    ratio = extra / (known + extra)
    free = min(0.86, 0.12 + 0.83 * ratio)
    if any(c["kind"] in ("family", "association", "machine") for c in info["cues"]):
        free = min(free, 0.55)
    return 1.0 - free, free
