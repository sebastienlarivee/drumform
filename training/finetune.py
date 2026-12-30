"""Adapt one instrument embedding and a shared timbre code on a folder of WAVs."""

import argparse
from pathlib import Path
import math

import torch
from safetensors.torch import save_file

from drumform import CLASSES
from drumform.core import Core
from drumform.learning import encode, objective, read_hit
from drumform.weights import MANIFEST_SHA256


def fit(core, instrument, paths, steps, batch, seed):
    if not paths or steps < 1 or batch < 1:
        raise ValueError("Supply WAVs and a positive batch size and step count")
    k = CLASSES.index(instrument)
    device = core.device
    net = core.net
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Train only the selected row. No weight decay on untouched rows.
    net.requires_grad_(False)
    tag = net.tag.weight.requires_grad_(True)
    initial = tag[k].detach().clone()
    style = torch.nn.Parameter(torch.zeros(1, 64, device=device))
    trainable = [tag, style]
    optimizer = torch.optim.Adam(trainable, lr=0.003, betas=(0.9, 0.99))
    examples = [encode(core, instrument, [read_hit(path)]) for path in paths]
    audio, controls = [torch.cat(values, 0) for values in zip(*examples, strict=True)]
    print(f"Training on {len(paths)} {instrument} hits", flush=True)
    for step in range(1, steps + 1):
        idx = torch.randint(len(paths), (batch,), generator=rng)
        x = audio[idx].to(device)
        # This example supplies a learned shared code instead of requiring
        # private per-hit residual labels. The joint code loss is masked out.
        z = torch.cat(
            [
                controls[idx].to(device),
                torch.ones(batch, 1, device=device),
                style.expand(batch, -1),
            ],
            1,
        )
        y = torch.full((batch,), k, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(net, x, (y, z), seed + step)
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"Step {step:5}  loss {loss.item():.5f}", flush=True)
    net.requires_grad_(False)
    delta = tag[k].detach() - initial
    return {"delta": delta.cpu(), "style": style.detach().cpu().flatten()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instrument", choices=CLASSES)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        p.error("Choose a new .safetensors path for this adapter")
    files = sorted(
        f for f in args.folder.iterdir() if f.is_file() and f.suffix.lower() == ".wav"
    )
    if not files:
        p.error("No WAVs in the selected directory")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    core = Core(args.model_dir, device=args.device)
    tensors = fit(core, args.instrument, files, args.steps, args.batch, args.seed)
    meta = dict(instrument=args.instrument, base=MANIFEST_SHA256, method="tag-style-v1")
    save_file(tensors, str(args.output), metadata=meta)


if __name__ == "__main__":
    main()
