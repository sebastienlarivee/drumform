"""Generate a one-shot, recall a preset or verify the offline model."""

import argparse
import json
from pathlib import Path

from . import __version__, CLASSES
from .weights import resolve
from .presets import read_preset


def _controls(entries):
    result = {}
    for item in entries:
        name, _, v = item.partition("=")
        if not name or not v or name in result:
            raise ValueError("Set each control once as name=value")
        result[name] = float(v)
    return result


def _runtime(cmd):
    cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cmd.add_argument("--threads", type=int, default=1, help="CPU inference threads")


def _output(cmd, *, preset=False):
    cmd.add_argument("output", type=Path, help="A new .wav file")
    cmd.add_argument(
        "--json", action="store_true", help="Print the measurements as JSON"
    )
    cmd.add_argument(
        "--plain-wav", action="store_true", help="Omit prompt and settings from the WAV"
    )
    if preset:
        cmd.add_argument(
            "--save-preset",
            type=Path,
            metavar="FILE.json",
            help="Also save a recallable preset",
        )
    _runtime(cmd)


def _generate(cmd):
    cmd.add_argument("instrument", choices=CLASSES)
    cmd.add_argument("--prompt", default="", help="A short sound description")
    cmd.add_argument("--seed", type=int, default=1090)
    cmd.add_argument("--amount", type=float, default=1, help="Style strength, 0 to 1.6")
    cmd.add_argument(
        "--suggest",
        type=float,
        default=0.65,
        help="Influence on initial controls, 0 to 1",
    )
    cmd.add_argument(
        "--semitones", type=float, default=0, help="Transpose by up to one octave"
    )
    cmd.add_argument(
        "--keep-envelope",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compensate timing changes during transposition",
    )
    cmd.add_argument(
        "--timing",
        action="append",
        default=[],
        metavar="NAME=PERCENT",
        help="Relative attack, body or decay change",
    )
    cmd.add_argument(
        "--tone",
        action="append",
        default=[],
        metavar="BAND=DB",
        help="Adjust bass, low_mid, upper_mid or air",
    )
    cmd.add_argument(
        "--knob",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Hold a measured control between -3 and 3",
    )
    cmd.add_argument(
        "--style-seed", type=int, help="Use a second independent timbre seed"
    )
    cmd.add_argument(
        "--width", type=float, help="Side energy share, 0 for mono or 0.003 to 0.4"
    )
    cmd.add_argument("--hz", type=float, help="Kick target, 32 to 146 Hz")
    cmd.add_argument(
        "--tail",
        choices=("fixed", "natural", "motion"),
        help="Longer modes are for cymbals",
    )
    cmd.add_argument(
        "--dips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dampen spurious cymbal resonances",
    )
    modes = cmd.add_mutually_exclusive_group()
    modes.add_argument(
        "--detail", choices=("plain", "micro", "needle", "lens", "filament", "bridge")
    )
    modes.add_argument(
        "--micro",
        dest="detail",
        action="store_const",
        const="micro",
        help=argparse.SUPPRESS,
    )
    cmd.add_argument(
        "--freeze-from",
        type=Path,
        metavar="FILE.wav|FILE.json",
        help="Preserve controls from a preset of the same instrument",
    )


def _request(a):
    opts = {
        k: getattr(a, k)
        for k in (
            "instrument",
            "seed",
            "prompt",
            "amount",
            "suggest",
            "keep_envelope",
            "semitones",
        )
    }
    opts.update(tone=_controls(a.tone), timing=_controls(a.timing))
    opts["knobs"] = _controls(a.knob)
    for name in ("style_seed", "detail", "tail", "hz", "width", "dips"):
        if getattr(a, name) is not None:
            opts[name] = getattr(a, name)
    if a.freeze_from:
        preset = read_preset(a.freeze_from)
        if preset["settings"].get("instrument") != a.instrument or not isinstance(
            preset.get("controls"), dict
        ):
            raise ValueError("Freeze from a preset of the same instrument")
        opts["frozen"] = preset["controls"]
    return opts


def parser():
    p = argparse.ArgumentParser(prog="drumform", description=__doc__)
    p.add_argument("--version", action="version", version=f"Drumform {__version__}")
    p.add_argument("--model-dir", type=Path, help="Use a local model folder")
    p.add_argument(
        "--offline",
        action="store_true",
        help="Read only local files and the existing cache",
    )
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch", help="Prepare and verify all model files")
    render = sub.add_parser("render", help="Generate a full-length drum hit")
    _generate(render)
    _output(render, preset=True)
    render.add_argument("--adapter", type=Path, help="Apply a matching fine-tune")
    plan = sub.add_parser(
        "plan", help="Print the proposed controls without rendering audio"
    )
    _generate(plan)
    recall = sub.add_parser(
        "recall", help="Recall settings from a tagged WAV or preset JSON"
    )
    recall.add_argument("preset", type=Path)
    _output(recall)
    recall.add_argument("--adapter", type=Path)
    core = sub.add_parser("core", help="Preview the mono generator before finishing")
    core.add_argument("instrument", choices=CLASSES)
    core.add_argument("output", type=Path)
    _runtime(core)
    core.add_argument("--seed", type=int, default=1090)
    core.add_argument("--micro", action="store_true")
    core.add_argument("--adapter", type=Path)
    from .studio import arguments

    arguments(sub)
    return p


def _core(a):
    import numpy as np
    import torch
    from .core import Core
    from .adapter import apply
    from .engine import _device, encode

    torch.set_num_threads(a.threads)
    core = Core(a.model_dir, device=_device(a.device), offline=a.offline)
    style = apply(core, a.adapter, a.instrument) if a.adapter else None
    x = core.render(a.instrument, a.seed, style=style, micro=a.micro).astype(float)
    x[-1024:] *= np.cos(np.linspace(0, np.pi / 2, 1024)) ** 2
    with a.output.open("xb") as f:
        f.write(encode(x * (0.8 / np.max(abs(x)))))
    print(a.output)


def run(a):
    if a.action == "studio":
        from .studio.server import launch

        return launch(a)
    if a.action == "fetch":
        print(resolve(a.model_dir, offline=a.offline))
        return
    if getattr(a, "threads", 1) < 1:
        raise ValueError("Choose a positive thread count")
    if hasattr(a, "output") and (
        a.output.exists() or a.output.suffix.lower() != ".wav"
    ):
        raise ValueError("Choose a new WAV path")
    save = getattr(a, "save_preset", None)
    if save and (save.exists() or save.suffix.lower() != ".json"):
        raise ValueError("Choose a new preset JSON path")
    if a.action == "core":
        _core(a)
        return
    from .engine import Engine
    from .prompts.settings import settings

    preset = read_preset(a.preset) if a.action == "recall" else None
    req = settings(preset["settings"] if preset else _request(a))
    adapter = (req["instrument"], a.adapter) if getattr(a, "adapter", None) else None
    # A one-shot command cannot amortize CUDA graph capture.
    e = Engine(
        a.model_dir,
        device=getattr(a, "device", "cpu"),
        offline=a.offline,
        threads=getattr(a, "threads", 1),
        replay=False,
        adapter=adapter,
    )
    if a.action == "plan":
        print(json.dumps(e.plan(**req), indent=2, allow_nan=False))
        return
    hit = e.recall(preset) if preset else e.render(**req)
    hit.save(a.output, embed=not a.plain_wav)
    if save:
        with save.open("x", encoding="utf-8") as f:
            json.dump(hit.preset(), f, allow_nan=False, indent=2)
            f.write("\n")
    print(json.dumps(hit.info, indent=2, allow_nan=False) if a.json else a.output)


def main():
    p = parser()
    try:
        run(p.parse_args())
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
