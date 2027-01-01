# Drumform

**An open-source neural drum synthesizer.** Describe a sound, keep the seed fixed and turn the knobs to shape the same hit. Drumform makes kicks, snares, claps, hi-hats, cymbals and percussion as 44.1 kHz, 24-bit WAVs.

## Choose your setup

| Where | Start here | What you get |
| --- | --- | --- |
| **Windows** | [Download Setup](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-Windows-Setup.exe) | Standalone app and VST3 · Windows 10/11 x64 with AVX2 |
| **Mac** | [Download installer](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-macOS-arm64.pkg) | Standalone app, VST3 and Audio Unit · Apple Silicon, macOS 13.3+ |
| **Browser** | [Try the demo](https://huggingface.co/spaces/sebastienlarivee/drumform) | Play examples immediately and generate on a shared GPU |
| **Google Colab** | [Open notebook](https://colab.research.google.com/github/sebastienlarivee/drumform/blob/main/Drumform.ipynb) | Run Studio and download batches of WAVs on a Colab runtime |
| **Python and agents** | [Run from source](#run-from-source) | Local Studio, [CLI](#command-line), [Python API](#python), [MCP](mcp/README.md) and [fine-tuning](training/README.md) |

Choose the app, plug-ins or both during installation. They share a **304 MiB model download** and run without Python. The Windows build is unsigned. The Mac build hasn’t been notarized and macOS may block it.

[Installation guide](docs/install.md) · [Portable ZIPs and checksums](https://github.com/sebastienlarivee/drumform/releases/tag/studio-v1.0.0) · [Model weights](https://huggingface.co/sebastienlarivee/drumform-v1) · [Architecture](#architecture)

**Sound on.** Every hit in this 58-second demo was made with Drumform.

https://github.com/user-attachments/assets/0d033ba3-341a-4c43-9fb6-efb9e38f66bc

## First hit

Choose **Snare**, type *short papery snare in a small room* and press **Enter**. Use **Space** to retrigger in Studio. Turn on **Live** and drag a dial to hear the same seed change.

In your DAW, add **Drumform Studio** as an instrument. Any MIDI note plays the selected hit. Use one instance per drum. [Set up the plug-in](docs/install.md#in-your-daw).

## Shape a sound

[![Drumform Studio showing a snare, its waveform and the twelve Sound controls](docs/studio.png)](https://huggingface.co/spaces/sebastienlarivee/drumform)

- **Live** previews edits as you drag. The local app can render continuously. On the Space, Live waits for you to release a dial or pause typing. Leave Live off to make several edits before pressing **Apply**.
- **Prompt strength** sets the influence of the text. Turn **Prompt → knobs** down to zero to try another style without moving the starting controls.
- **New take** rolls a fresh seed. Lock individual knobs or use **Freeze knobs** to carry their values across takes. **Set A** keeps a reference for comparison.
- **Save WAV** embeds the prompt and settings by default. Drop a tagged Drumform WAV back into Studio to restore the recipe. Plain WAVs and files stripped of their metadata cannot restore settings. Turn off embedding when sharing audio without the prompt.

See the [Studio guide](docs/studio.md) for tuning, timing, take history and shortcuts. The [native app and plug-ins](docs/install.md) support dragging a WAV straight to a sampler, DAW or folder.

## Run from source

For the Python edition, install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/). Use this setup for the API, training or [local agents](mcp/README.md). These commands start Studio on CPU.

```sh
git clone https://github.com/sebastienlarivee/drumform.git
cd drumform
uv run --locked drumform studio --open
```

Studio opens at [127.0.0.1:8788](http://127.0.0.1:8788/). The first render downloads and verifies about 511 MiB of [model files](https://huggingface.co/sebastienlarivee/drumform-v1/tree/82954d8879a22158f3d300ffc2cbf0b4523b1cc8) automatically. No Hugging Face login is needed. The first hit for each instrument takes longer while Drumform builds its transform cache.

**NVIDIA GPU.** On Windows or Linux with a CUDA 12.6-compatible driver, use this command in the checkout instead.

```sh
uv run --locked --no-default-groups --group cu126 drumform studio --device cuda --open
```

Keep the group flags on subsequent GPU commands. For another compatible PyTorch build, use a Python 3.11 or 3.12 environment with that build installed and run `python -m pip install -e .` there.

The optional [Electron window](desktop/README.md) adds native file dragging to Python Studio. For the C++ app and DAW plug-ins, see the [native build instructions](native/README.md).

## Architecture

![The prompt, eleven sound controls and seeded noise feed coupled time and frequency streams. Lapped cosine synthesis, detail, tail and stereo width turn the result into a 44.1 kHz WAV.](docs/architecture.png)

Drumform v1 uses flow matching without a learned audio autoencoder. The full system has about **132M parameters**, including text conditioning and the specialist models. The **110M-parameter generator** runs 32 sampling steps. Its time and frequency streams exchange information after blocks 4, 8 and 12 of 16.

Eleven controls guide the mono sound. The twelfth, **Width**, acts during stereo synthesis. Fine edits and Tune work on the rendered audio, so the local engine can reuse the same hit. See the [signal path](docs/model-format.md#from-a-phrase-to-a-wav), [network](src/drumform/model.py) and [training recipe](training/README.md#how-the-original-backbone-was-trained).

## Command line

Run these from the checkout. Use new output filenames for each run.

```sh
uv run --locked drumform render snare snare.wav --seed 701 --prompt "short papery snare in a small room" --save-preset snare.json
uv run --locked drumform recall snare.wav recalled.wav
uv run --locked drumform render snare alternate.wav --seed 701 --freeze-from snare.json --prompt "dusty roomy backbeat" --tone air=2
uv run --locked drumform render snare lower.wav --seed 701 --prompt "short papery snare in a small room" --semitones -2 --keep-envelope --timing decay=-15
```

Use `--plain-wav` to omit the recipe. To inspect the proposed controls without rendering, run `uv run --locked drumform plan perc --prompt "woody conga"`.

**Offline use.** Run `uv run --locked drumform fetch` while connected. Then `uv run --locked drumform --offline fetch` verifies the cached files. For a [separate bundle](docs/model-format.md), use `DRUMFORM_MODEL_DIR`, `--model-dir` or a sibling `drumform-v1` directory. A Git clone of the weights requires Git LFS. The offline flag covers model access. Installing Python packages can still require a network connection.

## Python

```python
from drumform import Engine, starter

engine = Engine()
request = starter("cymbal")
hit = engine.render(**request)
hit.save("ride.wav", embed=True)

# Pitch and fine EQ can reuse the cached hit.
shifted = engine.render(**request, semitones=-2, keep_envelope=True, tone={"air": -2})
shifted.save("ride-lower.wav")

# Keep the proposed sound shape while trying a new phrase.
controls = hit.info["proposal"]["inputs"]
alternate = engine.render("cymbal", request["seed"], "bright crash", frozen=controls)
alternate.save("crash.wav")
```

`Hit.save` writes plain audio unless you pass `embed=True`. A fixed seed holds the noise sources steady. Keep the original WAV for exact playback across devices and versions. See [controls and Python API](docs/controls.md) and [examples](examples/).

## Training and tests

[Adapt one instrument to your own WAVs](training/README.md) or inspect the [velocity loss](src/drumform/learning.py). The example trains a small adapter while leaving the base model unchanged.

Run `uv run --locked python -m unittest discover -s tests` for offline tests. Set `DRUMFORM_MODEL_DIR` to include real renders, control changes and preset replay. The integration tests default to CPU. Set `DRUMFORM_TEST_DEVICE=cuda` with the CUDA environment to exercise GPU replay. Use `node --test tests/studio.test.mjs` with Node 22.12 or newer for Studio logic and file tests.

## License

Original [code](LICENSE) and [Drumform v1 weights](https://huggingface.co/sebastienlarivee/drumform-v1/blob/main/LICENSE) are available under MIT. [Third-party components](THIRD_PARTY.md) retain their original licenses. Training audio is excluded.
