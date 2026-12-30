"""Decode a generated hit with its requested transient or metal detail."""

from functools import cached_property
import numpy as np
import torch
from .. import CLASSES
from ..dsp import attack, bass, boundary_hit, decode
from ..runtime import load_network, Detail
from . import filament, lens, needle

DETAILS = {
    "kick": ("micro", "plain", "needle"),
    "snare": ("needle", "plain", "micro"),
    "clap": ("needle", "plain", "micro"),
    "hat": ("bridge", "filament", "lens", "plain"),
    "cymbal": ("filament", "bridge", "lens", "plain"),
    "perc": ("needle", "plain"),
}


def unit(w):
    energy = np.sum(w * w, axis=-1, keepdims=True)
    if not np.isfinite(energy).all() or (energy <= 1e-12).any():
        raise ValueError("Invalid waveform")
    return (w / np.sqrt(energy)).astype("f")


class Decoder:
    def __init__(self, core):
        self.core = core
        self.models = {}

    def network(self, name):
        if name not in self.models:
            cls = needle.Needle if name == "needle" else filament.Filament
            net = load_network(self.core.folder, name, cls(), self.core.device)
            self.models[name] = Detail(net) if self.core.replay else net
        return self.models[name]

    @cached_property
    def rotation(self):
        return filament.HighRotation()

    @cached_property
    def bridge_rotation(self):
        return filament.HighRotation().to(self.core.device)

    @cached_property
    def lens(self):
        return load_network(self.core.folder, "lens", lens.Lens())

    @torch.inference_mode()
    def render(self, instrument, seed, fields, detail, *, dips=True):
        if detail not in DETAILS[instrument]:
            raise ValueError(f"Unsupported detail mode for {instrument}")
        k = CLASSES.index(instrument)
        y, seeds = np.array([k]), [seed]
        member = self.core.codec.members[k]
        wave = decode.synthesize(member, fields[..., :50], seeds, refine=True)
        if detail in ("bridge", "filament"):
            # Both heads decode in the same CPU rotation. Only Bridge also
            # uses a second copy on the inference device for its excitation.
            net = self.network(detail)
            powers = fields[..., 30:50]
            if detail == "bridge":
                pred = filament.bridge(net, powers, y, seeds, self.bridge_rotation)
            else:
                pred = filament.generate(net, powers, y, seeds)
            x = filament.render(
                unit(wave),
                fields,
                y,
                pred,
                self.rotation,
                antiresonance=dips and instrument == "cymbal",
            )
        else:
            if detail == "lens":
                wave = lens.render(wave, fields, y, seeds, self.lens)
            elif instrument in ("hat", "cymbal"):
                wave = bass.apply_db(wave, fields[..., 50])
            x = unit(wave)
            if detail == "needle":
                directions = needle.generate(self.network(detail), fields, y, seeds)
                x = needle.render(x, fields, directions)
            elif detail == "micro":
                x = attack.apply_micro(x, fields[..., :50], steps=1, attack_only=True)
        return boundary_hit.gate(x[0])
