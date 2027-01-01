# Drumform

**An open-source neural drum synthesizer.** Describe a sound, keep the seed fixed and turn the knobs to shape the same hit. Drumform makes kicks, snares, claps, hi-hats, cymbals and percussion as 44.1 kHz, 24-bit WAVs.

[Try Studio in your browser](https://huggingface.co/spaces/sebastienlarivee/drumform) · [Open in Colab](https://colab.research.google.com/github/sebastienlarivee/drumform/blob/main/Drumform.ipynb) · [Run locally](#first-hit) · [Model weights](https://huggingface.co/sebastienlarivee/drumform-v1) · [Architecture](#architecture) · [Fine-tuning](training/README.md) · [MCP](mcp/README.md)

**Sound on.** Every hit in this 58-second demo was made with Drumform.

https://github.com/user-attachments/assets/0d033ba3-341a-4c43-9fb6-efb9e38f66bc

## First hit

In the [Hugging Face Space](https://huggingface.co/spaces/sebastienlarivee/drumform), pick an instrument and press **Space** to hear the example. Try *short papery snare in a small room*, then press **Enter**. Fresh renders use the shared ZeroGPU queue. You can replay examples and saved takes without using GPU time.

If you hit the Space limit, [open Drumform in Google Colab](https://colab.research.google.com/github/sebastienlarivee/drumform/blob/main/Drumform.ipynb) and choose **Runtime → Run all**. You can make a batch from a prompt, edit a hit in Studio right inside the notebook and save tagged WAVs. Colab has its own [usage limits](https://research.google.com/colaboratory/faq.html). Choose a GPU if available or use CPU. Download your sounds before the session ends.

For the local app, install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/). These commands start Studio on CPU.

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

## Shape a sound

[![Drumform Studio showing a snare, its waveform and the twelve Sound controls](docs/studio.png)](https://huggingface.co/spaces/sebastienlarivee/drumform)

- **Live** previews edits as you drag. The local app can render continuously. On the Space, Live waits for you to release a dial or pause typing. Leave Live off to make several edits before pressing **Apply**.
- **Prompt strength** sets the influence of the text. Turn **Prompt → knobs** down to zero to try another style without moving the starting controls.
- **New take** rolls a fresh seed. Lock individual knobs or use **Freeze knobs** to carry their values across takes. **Set A** keeps a reference for comparison.
- **Save WAV** embeds the prompt and settings by default. Drop a tagged Drumform WAV back into Studio to restore the recipe. Plain WAVs and files stripped of their metadata cannot restore settings. Turn off embedding when sharing audio without the prompt.

The [Studio guide](docs/studio.md) covers timing, tuning, fine edits, take history and shortcuts. The [desktop window](desktop/README.md) adds native drag into a sampler, DAW or folder. The optional [local MCP server](mcp/README.md) lets an agent audition variations privately and put a favorite on B for comparison.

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
