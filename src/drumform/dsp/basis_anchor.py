"""Keep one orthonormal low subspace while taking the detail basis from another.

Let U and V be the two matrices of low analysis rows, with U V' = P c Q'.
In principal coordinates E=P'U and F=Q'V, row i of E and F has cosine c_i.
Rotate E onto F in each principal plane and leave its complement fixed.
Only the action on V's high rows matters. In each plane, that action can be
written as removal of E' (E + F) / (1 + c) followed by high analysis.
The low coordinates passed to synthesis are exactly Ux.
"""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import scipy
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.linalg import svd
from . import lapped_hit as h

DIM = h.LOW * h.T


def low(codec, w):
    return codec.forward(w)[..., : h.LOW].reshape(-1, DIM)


def up(codec, coeff):
    pad = np.zeros((len(coeff), h.T, h.HOP), float)
    pad[..., : h.LOW] = coeff.reshape(-1, h.T, h.LOW)
    return codec.inverse(pad)


def weights(overlap):
    p, c, qt = svd(overlap, full_matrices=False)
    if c.min() < 1e-5 or c.max() > 1 + 1e-11:
        raise ValueError("Invalid or ambiguous principal angles")
    scale = p / (1 + c)
    return scale @ p.T, scale @ qt, c


def cache_path(member):
    """Only fixed, analytical transforms live here. No audio or controls."""
    root = os.getenv("DRUMFORM_BASIS_CACHE")
    if root == "off":
        return None
    if not root:
        base = (
            os.getenv("LOCALAPPDATA")
            if os.name == "nt"
            else os.getenv("XDG_CACHE_HOME")
        )
        root = Path(base or Path.home() / ".cache") / "drumform" / "basis"
    return Path(root).expanduser() / (member + ".safetensors")


def identity(member, widths):
    version = (
        "principal-1",
        member,
        tuple(widths),
        h.N,
        h.LOW,
        h.HOP,
        np.__version__,
        scipy.__version__,
    )
    return sha256(repr(version).encode()).hexdigest()


def fingerprint(tag, arrays):
    h = sha256(tag.encode())
    for a in arrays:
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


def cached(path, tag):
    if path is None or not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="numpy") as f:
            meta = f.metadata() or {}
            if meta.get("key") != tag or set(f.keys()) != {"d", "g", "c"}:
                return None
            shapes = ((DIM, DIM), (DIM, DIM), (DIM,))
            if any(
                tuple(f.get_slice(k).get_shape()) != shape
                for k, shape in zip(("d", "g", "c"), shapes, strict=True)
            ):
                return None
            arrays = tuple(f.get_tensor(k) for k in ("d", "g", "c"))
            if any(a.dtype != np.float64 for a in arrays) or meta.get(
                "digest"
            ) != fingerprint(tag, arrays):
                return None
            return arrays
    except (OSError, ValueError, KeyError, SafetensorError):
        return None


def save(path, tag, arrays):
    if path is None:
        return
    tmp = None
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        save_file(
            dict(zip(("d", "g", "c"), arrays, strict=True)),
            str(tmp),
            metadata={"key": tag, "digest": fingerprint(tag, arrays)},
        )
        tmp.replace(path)
    except (OSError, SafetensorError):
        # An unwritable cache should only cost initialization time.
        pass
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


@lru_cache(maxsize=7)
def bases(high):
    from .basis_codec import Codec, MEMBERS

    if high not in MEMBERS:
        raise ValueError("Unsupported treble partition")
    a, b = Codec("sine"), Codec(high, raw=True)
    path = cache_path(high)
    tag = identity(high, b.grid.widths)
    matrices = cached(path, tag)
    if matrices is None:
        with threadpool_limits(limits=1, user_api="blas"):
            matrices = build(a, b)
        save(path, tag, matrices)
    return a, b, *matrices


def build(a, b):
    cross = np.empty((DIM, DIM))
    for j in range(0, DIM, 32):
        group = np.zeros((32, DIM))
        group[np.arange(32), np.arange(32) + j] = 1.0
        cross[j : j + 32] = low(b, up(a, group))
    return weights(cross)


def forward(w, high):
    a, b, d, g, _ = bases(high)
    x = np.asarray(w, float)
    if x.shape[-1] != h.N:
        raise ValueError("Expected complete waveforms")
    v = x.reshape(-1, h.N)
    u = low(a, v)
    z = u @ d + low(b, v) @ g.T
    out = b.forward(v - up(a, z))
    out[..., : h.LOW] = u.reshape(-1, h.T, h.LOW)
    return out.reshape(*x.shape[:-1], h.T, h.HOP)


def inverse(tokens, high):
    a, b, d, g, _ = bases(high)
    v = np.asarray(tokens, float).reshape(-1, h.T, h.HOP)
    treble = v.copy()
    treble[..., : h.LOW] = 0
    x = b.inverse(treble)
    # Apply the adjoint, combining the two uniform low terms in one pass.
    correction = low(a, x)
    u = v[..., : h.LOW].reshape(-1, DIM)
    w = x + up(a, u - correction @ d) - up(b, correction @ g)
    return w.reshape(*tokens.shape[:-2], h.N)
