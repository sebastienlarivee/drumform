# Drumform

Synthesize drum one-shots at 44.1 kHz. Choose **kick, snare, clap, hat, cymbal or perc**, type a description, then keep the seed fixed while you sculpt the hit.

This repository includes Studio, the Python engine, command-line tools, an optional desktop window and a local MCP server. The [Drumform v1 model](https://huggingface.co/sebastienlarivee/drumform-v1) contains the weights and text assets.

## First hit

With [uv](https://docs.astral.sh/uv/) installed, clone the code and enter the project folder.

```sh
git clone https://github.com/sebastienlarivee/drumform.git
cd drumform
```

**Private preview.** You need access to both repositories. If you have not signed in to Hugging Face on this machine, run `uv run --locked huggingface-cli login` once with a token that can read the model. An existing Hub login or `HF_TOKEN` also works. Skip this step if you have a complete local model.

```sh
uv run --locked drumform studio --open
```

This installs the locked CPU environment and opens Studio in your browser. The first hit downloads about 511 MiB from the [pinned model revision](https://huggingface.co/sebastienlarivee/drumform-v1/tree/82954d8879a22158f3d300ffc2cbf0b4523b1cc8) and verifies the files. Press **Space** to hear it. Turn on **Live** and drag a knob to shape the same hit.

To prefetch the model or render from the command line, run

```sh
uv run --locked drumform fetch
uv run --locked drumform render snare snare.wav --seed 701 --prompt "short papery snare in a small room" --save-preset snare.json
```

The first sound for each instrument takes longer while Drumform calculates and caches its transform. A single Python process can reuse both the model and the last hit.

**NVIDIA GPU** on Windows or Linux with a driver compatible with CUDA 12.6

```sh
uv run --locked --no-default-groups --group cu126 drumform render hat hat.wav --device cuda --seed 310 --prompt "tight closed hat with a woody tick"
```

Keep the same group flags on subsequent GPU commands. To use a different compatible PyTorch build, install it in a Python 3.11 or 3.12 environment and run `python -m pip install -e .` in that environment. The locked setup uses Python 3.11 by default.

**Offline use.** After the first download, `uv run --locked drumform --offline fetch` verifies the cached model. For a separate [model bundle](docs/model-format.md), set `DRUMFORM_MODEL_DIR`, pass `--model-dir`, or keep a complete `drumform-v1` folder beside the source checkout. A Git clone of the model needs Git LFS. The offline flag covers model access. Installing missing Python packages can still require a network connection.

## Open the instrument

Run `uv run --locked drumform studio --open` for CPU, or use the CUDA group above.

```sh
uv run --locked --no-default-groups --group cu126 drumform studio --open
```

Pick a drum, enter a prompt and press Space to audition it. Drag knobs to shape the same seed. **New take** rolls a different seed and gives unlocked knobs a fresh start. Use a dial’s padlock or **Freeze knobs** to carry values across takes. **Star** a version to protect it in the local take history. [Studio controls and shortcuts](docs/studio.md) cover Live mode, the level curve, A/B comparison, fine edits and recall. The [optional desktop window](desktop/README.md) supports dragging a WAV onto a DAW or into a folder.

Choose a light, dark or system theme in **Settings**. The [optional MCP server](mcp/README.md) lets an agent generate and audition variations privately. Enable **Allow local agents** in Studio to let an agent work from the selected hit and put its edit on B for comparison.

## Play with the result

```sh
uv run --locked drumform recall snare.wav recalled.wav
uv run --locked drumform render snare alternate.wav --seed 701 --freeze-from snare.json --prompt "dusty roomy backbeat" --tone air=2
uv run --locked drumform render snare lower.wav --seed 701 --prompt "short papery snare in a small room" --semitones -2 --keep-envelope --timing decay=-15
```

CLI renders use new paths. By default Studio and the render and recall commands embed the prompt and generation settings in the WAV. Drop a tagged WAV or JSON preset into Studio to recall its controls. Use `--plain-wav` to export audio without the recipe. To inspect the proposed controls without rendering, run `uv run --locked drumform plan perc --prompt "woody conga"`.

## Python

```python
from drumform import Engine, starter

engine = Engine()
request = starter("cymbal")
hit = engine.render(**request)
hit.save("ride.wav", embed=True)

# Reuse the seed and move one control. Pitch and fine EQ reuse the cached hit.
shifted = engine.render(**request, semitones=-2, keep_envelope=True, tone={"air": -2})
shifted.save("ride-lower.wav")

# Freeze the proposed sound shape while trying another description.
controls = hit.info["proposal"]["inputs"]
alternate = engine.render("cymbal", request["seed"], "bright crash", frozen=controls)
alternate.save("crash.wav")
```

The same seed fixes the noise sources. Prompt changes can still alter the identity of the sound. Keep the actual WAV when exact playback matters across devices or software versions.

## More

- [Controls and Python API](docs/controls.md) covers prompts, fixed controls, live tuning and preset recall.
- [Model format](docs/model-format.md) explains verification, caching and the signal path.
- [Training and fine-tuning](training/README.md) includes a small adapter example, the generator architecture and the velocity loss.
- [Examples](examples/) show how to use one loaded engine.

Run `uv run --locked python -m unittest discover -s tests` for offline tests. Set `DRUMFORM_MODEL_DIR` to include real renders, control changes and preset replay. The integration tests default to CPU. Set `DRUMFORM_TEST_DEVICE=cuda` with the CUDA environment to exercise GPU replay. Run `node --test tests/studio.test.mjs` with Node 22.12 or newer for the UI logic and file tests.

## License

Original code is released under the [MIT license](LICENSE). Model weights carry their own license and notices. [Third-party components](THIRD_PARTY.md) retain their original licenses. No training audio is included.
