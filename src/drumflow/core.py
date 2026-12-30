"""The 32,768-sample mono generator. Detail models and tails run downstream."""

import math
import numpy as np
from safetensors.torch import load_file
import torch

from . import CLASSES
from .dsp import attack, bass, boundary_hit, decode
from .dsp.basis_codec import Codec
from .model import Tonal704
from .weights import resolve
from .runtime import Replay, load_network


def _tensor(values, count, device):
    array = torch.as_tensor(values, device=device, dtype=torch.float32)
    if array.numel() != count or not torch.isfinite(array).all():
        raise ValueError(f"Expected {count} finite numbers")
    return array.reshape(1, count)


def _noise(seed, device):
    # Maintain separate random streams for the original representation, two
    # high-frequency maps, the timbre code and the bass curve.
    parts = []
    for delta, n in ((0, 30), (3129679, 20), (7106111, 1), (8844373, 1)):
        rng = torch.Generator(device="cpu").manual_seed(seed + delta)
        parts.append(torch.randn((1, 256, n), generator=rng, device="cpu"))
    return torch.cat(parts, dim=-1).to(device)


class Core:
    def __init__(
        self, folder=None, *, device="cpu", release=None, offline=False, replay=False
    ):
        folder = resolve(folder, release=release, offline=offline)
        self.device = torch.device(device)
        self.folder = folder
        self.net = load_network(folder, "body", Tonal704(), self.device)
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.replay = bool(replay and self.device.type == "cuda")
        self._predict = Replay(self._evaluate) if self.replay else self._evaluate
        scales = load_file(str(folder / "weights/scales.safetensors"))
        self.curve = scales["curve"].numpy()
        self.center = scales["center"].numpy()
        self.scale = scales["scale"].numpy()
        self.codec = Codec("family")

    def _evaluate(self, x, t, y, z, offset, shift):
        return self.net(x, t, (y, z), offset=offset, shift=shift)

    def velocity(self, x, t, y, z, offset=None, shift=None):
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            if offset is None or shift is None:
                return self.net(x, t, (y, z), offset=offset, shift=shift).float()
            return self._predict(x, t, y, z, offset, shift).float()

    @torch.inference_mode()
    def draw(
        self,
        instrument,
        seed,
        *,
        controls=None,
        style=None,
        offset=None,
        shift=None,
        steps=32,
    ):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("Expected an integer seed from 0 to 2147483647")
        if type(steps) is not int or not 2 <= steps <= 256:
            raise ValueError("Expected 2 to 256 steps")
        k = CLASSES.index(instrument)
        y = torch.tensor([k], dtype=torch.long, device=self.device)
        z = torch.zeros(1, 77, device=self.device)
        if controls is not None:
            z[:, :12] = _tensor(controls, 12, self.device)
        if style is not None:
            z[:, 12] = 1
            z[:, 13:] = _tensor(style, 64, self.device)
        if offset is not None:
            offset = _tensor(offset, 704, self.device)
        if shift is not None:
            shift = _tensor(shift, 64, self.device)
        x = _noise(seed, self.device)
        h = math.pi / (2 * steps)
        for i in range(steps):
            t = torch.full((1,), i / steps, device=self.device)
            velocity = self.velocity(x, t, y, z, offset, shift)
            x = math.cos(h) * x + math.sin(h) * velocity
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite draw")
        body = (x[..., :50] * self.net.table[y, 1] + self.net.table[y, 0]).cpu().numpy()
        profile = x[..., 51].cpu().numpy() * self.curve[k, 1] + self.curve[k, 0]
        return np.concatenate((body, profile[..., None]), axis=2)

    def render(self, instrument, seed, *, micro=False, **options):
        """Generate the unit-energy mono prefix, before full-length finishing."""
        if micro and instrument not in ("kick", "snare", "clap"):
            raise ValueError("Micro is for kicks, snares and claps")
        fields = self.draw(instrument, seed, **options)
        member = self.codec.members[CLASSES.index(instrument)]
        wave = decode.synthesize(member, fields[..., :50], [seed], refine=True)
        if instrument in ("hat", "cymbal"):
            wave = bass.apply_db(wave, fields[..., 50])
        energy = np.sum(wave * wave, axis=-1, keepdims=True)
        if not np.isfinite(energy).all() or (energy <= 1e-12).any():
            raise ValueError("Invalid waveform")
        x = (wave / np.sqrt(energy)).astype("f")
        if micro:
            x = attack.apply_micro(x, fields[..., :50], steps=1, attack_only=True)
        x[0] = boundary_hit.gate(x[0])
        return x[0]
