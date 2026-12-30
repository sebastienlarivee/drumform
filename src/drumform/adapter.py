"""Apply a single tag adapter to a fresh Core."""

import torch
from safetensors import safe_open
from . import CLASSES
from .weights import MANIFEST_SHA256


def apply(core, path, instrument):
    """Return the style argument for Core.render. Apply once per Core."""
    if getattr(core, "has_adapter", False):
        raise ValueError("Use a fresh Core for another adapter")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("method") != "tag-style-v1"
            or meta.get("base") != MANIFEST_SHA256
            or meta.get("instrument") != instrument
        ):
            raise ValueError("Use the matching base model and instrument")
        delta = f.get_tensor("delta")
        style = f.get_tensor("style")
        for v, n in ((delta, 704), (style, 64)):
            if (
                v.dtype != torch.float32
                or tuple(v.shape) != (n,)
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Invalid adapter tensors")
    with torch.no_grad():
        core.net.tag.weight[CLASSES.index(instrument)].add_(delta.to(core.device))
    core.has_adapter = True
    return style
