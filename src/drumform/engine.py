"""One loadable worker shared by the CLI, a local instrument and Python clients."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
from safetensors.numpy import load_file
from safetensors.torch import load_file as torch_file
import soundfile as sf
from threadpoolctl import ThreadpoolController
import torch

from . import CLASSES, RATE, PREROLL, __version__
from .core import Core
from .dsp import controls
from .dsp.controls import NAMES
from .finish import sculpt, tuning
from .finish.decode import Decoder
from .finish.render import Finisher
from .prompts import settings as cfg, timbre
from .prompts.prior import Prior
from .prompts.reader import Reader
from .runtime import load_network
from .weights import MANIFEST_SHA256


@dataclass(frozen=True)
class Hit:
    """WAV bytes and JSON-compatible settings and measurements."""

    wav: bytes
    info: dict

    @property
    def digest(self):
        return self.info["digest"]

    @property
    def settings(self):
        return self.info["settings"]

    def tagged_wav(self):
        """Add the generation settings, including the prompt, to this WAV."""
        from .presets import tagged

        return tagged(self.wav, self.preset())

    def save(self, path, *, embed=False):
        """Save a WAV. Set embed=True to include the preset for later recall."""
        path = Path(path)
        if path.suffix.lower() != ".wav":
            raise ValueError("Choose a WAV file")
        audio = self.tagged_wav() if embed else self.wav
        with path.open("xb") as out:
            out.write(audio)
        return path

    def packet(self):
        """Inline the WAV for use by a browser client."""
        return dict(self.info, audio=base64.b64encode(self.wav).decode("ascii"))

    def preset(self):
        """Capture generation settings, without embedding audio."""
        if "proposal" not in self.info:
            raise ValueError("A preset needs a complete generation result")
        return dict(
            format=1,
            version=__version__,
            model=self.info["model"],
            settings=self.settings,
            controls=self.info["proposal"]["inputs"],
            digest=self.digest,
        )


def _device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name not in ("cpu", "cuda"):
        raise ValueError("Choose auto, cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable. Use CPU or install a CUDA build of PyTorch."
        )
    return name


# DSP libraries may share process-wide thread pools. Restrict them only while
# this process is rendering, restoring the caller's settings on exit.
_LOCK = RLock()


class Engine:
    """A serialized inference worker. Keep one worker per interactive session."""

    def __init__(
        self,
        folder=None,
        *,
        device="auto",
        release=None,
        offline=False,
        replay=True,
        threads=1,
        adapter=None,
    ):
        self.device = _device(device)
        if type(threads) is not int or threads < 1:
            raise ValueError("Use a positive thread count")
        self.threads = threads
        self.pools = ThreadpoolController()
        self.model = release.digest if release else MANIFEST_SHA256
        self.adapter = None
        with self._worker():
            self.core = Core(
                folder,
                device=self.device,
                release=release,
                offline=offline,
                replay=replay,
            )
            self.folder = self.core.folder
            data = load_file(self.folder / "weights/conditioning.safetensors")
            self.prior = Prior(
                self.core, torch_file(self.folder / "weights/intent.safetensors"), data
            )
            self.reader = Reader(self.folder, data)
            self.decoder = Decoder(self.core)
            self.finish = Finisher(self.folder)
            if adapter is not None:
                from .adapter import apply

                if (
                    not isinstance(adapter, tuple)
                    or len(adapter) != 2
                    or adapter[0] not in CLASSES
                ):
                    raise ValueError("Use (instrument, adapter_path)")
                name, path = adapter
                v = apply(self.core, path, name)
                with Path(path).open("rb") as stream:
                    import hashlib

                    key = hashlib.file_digest(stream, "sha256").hexdigest()
                self.adapter = (name, v.cpu().numpy(), key)
                self.model = self.model + "+" + key
        self.clear()

    @contextmanager
    def _worker(self):
        with _LOCK, self.pools.limit(limits={"blas": 1, "openmp": self.threads}):
            yield

    def clear(self):
        """Drop the last generated hit and cached control and prompt data."""
        with _LOCK:
            self._body = self._finished = self._trim_key = None
            self._mono = self._wave = self._sculpt = self._trim = self._pitch = (
                self._margin
            ) = None
            self.prior.clear()
            self.reader.translate.encoder.one.cache_clear()

    @cached_property
    def style_net(self):
        return load_network(self.folder, "style", timbre.Prior())

    def plan(self, instrument, seed, prompt="", **options):
        """Return the interpreted controls without synthesizing audio."""
        d = cfg.settings(dict(options, instrument=instrument, seed=seed, prompt=prompt))
        with self._worker():
            return cfg.plan(d, self.reader, self.prior)[1]

    def render(self, instrument, seed, prompt="", **options):
        """Generate a one-shot. Use the same seed when moving a control."""
        start = perf_counter()
        d = cfg.settings(dict(options, instrument=instrument, seed=seed, prompt=prompt))
        with self._worker():
            p, info = cfg.plan(d, self.reader, self.prior)
            return self._render(d, p, info, start)

    def handle(self, request, render=True):
        """Dictionary boundary for a local UI. Omit the WAV for control previews."""
        if not isinstance(request, dict) or type(render) is not bool:
            raise ValueError("Expected a request and a render switch")
        d = cfg.settings(request)
        return self.render(**d).packet() if render else self.plan(**d)

    def recall(self, preset):
        """Replay a generation preset with the matching model and adapter."""
        if (
            not isinstance(preset, dict)
            or preset.get("format") != 1
            or preset.get("model") != self.model
        ):
            raise ValueError("Preset requires a matching Drumform model")
        return self.render(**cfg.settings(preset.get("settings")))

    def _render(self, d, p, info, start):
        instrument, seed, detail = d["instrument"], d["seed"], d["detail"]
        k = CLASSES.index(instrument)
        style = None
        if self.adapter is not None:
            if instrument != self.adapter[0] or d["styleSeed"] is not None:
                raise ValueError("Use the adapter's instrument without a style seed")
            style = self.adapter[1]
        elif d["styleSeed"] is not None:
            style = timbre.sample(
                self.style_net, np.array([k]), p.z[None], [d["styleSeed"]]
            )[0]
        if style is not None and p.shift.any():
            style = (style + p.shift).clip(-3, 3)
        dips = d["dips"] and k == 4 and detail in ("filament", "bridge")
        key = (
            instrument,
            seed,
            detail,
            dips,
            None if style is None else frozen(style),
            frozen(p.z),
            frozen(p.offset),
            frozen(p.shift),
        )
        refresh = key != self._body
        if refresh:
            fields = self.core.draw(
                instrument,
                seed,
                controls=p.z,
                style=style,
                offset=p.offset,
                shift=p.shift,
            )
            self._mono = self.decoder.render(
                instrument, seed, fields, detail, dips=dips
            )
            self._body = key
            self._finished = None
        effects = tuple(frozen(v) for v in p.effect) if p.color else ()
        finish_key = p.color, effects, d["width"], d["hz"], d["tail"]
        finish = finish_key != self._finished
        if finish:
            mid = p.finish(self._mono.copy())
            self._wave, self._pitch = self.finish.render(
                mid, instrument, seed, width=d["width"], hz=d["hz"], tail=d["tail"]
            )
            self._sculpt = self._trim_key = self._trim = None
            self._finished = finish_key
        marks = self._landmarks()
        limited = []
        fine = None
        source = self._wave
        if d["pin"] or d["timing"] or d["tone"]:
            maximum = (len(self._wave) - 1 - PREROLL) * 1000 / RATE
            edits, limited = cfg.fine_edits(d, marks, maximum)
            source, fine = self._trim_audio(edits)
            limits = fine.get("limits", {})
            if limits.get("envelope_hit"):
                limited.append("envelope")
            limited.extend(limits.get("filters_hit", []))
            limited.extend(limits.get("clipped_targets", []))
        wave, rate = tuning.audition(
            source, d["semitones"], keep_envelope=d["keep_envelope"]
        )
        raw = encode(wave)
        info.update(
            model=self.model,
            digest=sha256(raw).hexdigest(),
            measured=measure(raw, self.prior, instrument),
            seconds=round(perf_counter() - start, 3),
            meta=dict(
                channels=1 if wave.ndim == 1 else wave.shape[1],
                draws=[
                    dict(
                        seconds=len(wave) / RATE,
                        pitch=self._pitch,
                        inputs=info["proposal"]["inputs"],
                    )
                ],
                landmarks=marks,
                fine=fine,
                rate=asdict(rate),
                limited=list(dict.fromkeys(limited)),
                steps=dict(generated=refresh, finished=finish),
            ),
        )
        return Hit(raw, info)

    def _landmarks(self):
        """Current times in milliseconds and balance in dB before fine edits."""
        if self._finished is None:
            raise ValueError("Generate a hit first")
        if self._sculpt is None:
            self._sculpt = sculpt.Sculptor(self._wave, RATE, PREROLL, pcm24=True)
        m = self._sculpt
        return dict(
            times=sculpt.labels(sculpt.TIMES, m.times),
            levels=sculpt.labels(sculpt.BANDS, m.levels),
        )

    def _trim_audio(self, fine):
        """The last fine edit is reused when only playing speed changes."""
        if not isinstance(fine, dict) or set(fine) - {
            "times",
            "tone",
            "levels",
            "side_db",
            "link",
        }:
            raise ValueError(
                "Use times, tone, levels, side_db or link for fine changes"
            )
        if any(
            k in fine and not isinstance(fine[k], dict)
            for k in ("tone", "times", "levels")
        ):
            raise ValueError("Expected a control mapping")
        if type(fine.get("link", True)) is not bool:
            raise ValueError("Expected a boolean")
        key = json.dumps(fine, sort_keys=True, allow_nan=False)
        if key != self._trim_key:
            self._landmarks()
            edited, results = self._sculpt.render(**fine)
            if not np.array_equal(edited, self._wave):
                edited *= min(1.5, 0.8 / max(1.0e-12, float(abs(edited).max())))
            self._trim = edited
            self._margin = json.dumps(results, allow_nan=False)
            self._trim_key = key
        return self._trim, json.loads(self._margin)


def frozen(x):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise ValueError("Expected numeric controls")
    return a.shape, a.dtype.str, a.tobytes()


def encode(wave):
    if not np.isfinite(wave).all() or np.max(abs(wave)) > 1:
        raise ValueError("Invalid render")
    stream = BytesIO()
    sf.write(stream, wave, RATE, format="WAV", subtype="PCM_24")
    return stream.getvalue()


def measure(raw, proposer, key):
    """Measure the actual WAV using the first 32768 mid samples."""

    audio, rate = sf.read(BytesIO(raw), always_2d=True, dtype="float64")
    if rate != RATE or audio.shape[1] not in (1, 2) or len(audio) < 32768:
        raise ValueError("Unexpected audio format")
    mid = audio[:32768].mean(1).astype("f")
    obs = controls.analyze(np.stack((mid, mid), 1))
    k = CLASSES.index(key)
    rel = (obs - proposer.center[k]) / proposer.scale[k]
    values = {name: float(rel[i]) for i, name in enumerate(NAMES)}
    for i in (0, 1, 2, 9):
        values[NAMES[i]] = float(np.exp2(float(obs[i])))
    side = 0.0
    if audio.shape[1] == 2:
        side = np.sum((audio[:, 0] - audio[:, 1]) ** 2) / max(
            2 * np.sum(audio**2), 1e-12
        )
    values["width"] = float(side)
    return values
