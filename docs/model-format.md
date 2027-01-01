# Model bundle and signal path

The `drumform` package contains the Python implementation. A separate `drumform-v1` folder holds the model. The engine reads JSON and SafeTensors from the bundle. It never imports Python from the model directory or unpickles a checkpoint.

The [native app and plug-ins](../native/README.md) use a separate verified GGUF download. The setup steps below apply to the Python edition.

## Locating the bundle

From the [source checkout](../README.md#run-from-source), `uv run --locked drumform fetch` downloads the public weights without a login. Run `uv run --locked drumform --offline fetch` to verify a local copy and print its directory. The engine looks for an explicit `folder` argument or `--model-dir` first, then `DRUMFORM_MODEL_DIR`. An explicit path is authoritative. An incomplete local override raises an error.

With no override, a source checkout can use a sibling `drumform-v1` directory. Otherwise the [loader](../src/drumform/weights.py) uses the [pinned Hub revision](https://huggingface.co/sebastienlarivee/drumform-v1/tree/82954d8879a22158f3d300ffc2cbf0b4523b1cc8). A custom `Release` specifies the Hub repository ID, full 40-character commit and matching SHA-256 digest of `manifest.json`.

The loader checks the Hugging Face cache first. If files are missing, it requests only the manifest and the 14 required assets. It tries anonymous access first. If the pinned model requires authorization, it can retry with your Hugging Face login on `https://huggingface.co`. Set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` to prevent this retry. Other endpoints and custom revisions get no login token.

`offline=True`, `--offline` or `HF_HUB_OFFLINE=1` disables network access for the model. Every load verifies the manifest and all required assets, including cached copies.

If validation fails, check the path and revision. With an LFS checkout, run `git lfs pull` inside the model repository. For offline use, copy the full model directory with real tensors. A changed file needs a clean replacement before the model will load.

## Format 2

`manifest.json` pins the instrument order, architecture, training update, sample rate, trigger position, filenames, byte sizes and SHA-256 hashes. The 14 assets total 535,378,267 bytes (about 511 MiB). Together with the manifest they occupy 535,380,544 bytes. Keep the directory structure intact.

| Path | Contents |
| --- | --- |
| `weights/body.safetensors` | Tonal704 generator at update 64,000, averaged parameters, class normalization and basis buffers |
| `weights/scales.safetensors` | Class control scales and low-frequency profile scales |
| `potion/model.safetensors`, `potion/tokenizer.json` | Fixed text embeddings and tokenizer |
| `vocabulary.json` | Terms used by the text interpreter |
| `weights/conditioning.safetensors` | Text projection, timbre and tone tables |
| `weights/intent.safetensors` | Prior for starting controls |
| `weights/style.safetensors` | Optional seeded timbre model |
| `weights/needle.safetensors` | Transient refinement |
| `weights/filament.safetensors`, `weights/bridge.safetensors`, `weights/lens.safetensors` | High-frequency detail options for hats and cymbals |
| `weights/tail.safetensors` | Decay continuation |
| `weights/stereo.safetensors` | Spatial synthesis parameters |

## From a phrase to a WAV

[![Drumform v1 signal path, from the prompt, controls and noise to audio](architecture.png)](architecture.svg)

The full pipeline has approximately 132M parameters. It uses fixed signal transforms and seeded high-frequency synthesis in place of a learned audio autoencoder. The transforms use a different [partition](../src/drumform/dsp/basis_grid.py) for each instrument, with short windows around the strike.

1. [Prompt interpretation](../src/drumform/prompts/) combines static text embeddings, term features and the selected instrument. A seeded prior proposes a sound shape. The phrase can move that proposal and provide additional timbre and tone conditioning. Apply the user's overrides last.
2. The [generator](../src/drumform/model.py) predicts a velocity field. [Core](../src/drumform/core.py) takes 32 rotational sampling steps on 256 frames of 52 channels. The generator has 110,038,067 parameters. Two streams of 16 blocks combine dilated convolutions and self-attention. After blocks 4, 8 and 12 the streams share information through bidirectional cross-attention. The sampler uses separate noise streams so changing a control can preserve the same underlying draw.
3. The [synthesis stage](../src/drumform/finish/decode.py) combines signed low-frequency coefficients, generated energy profiles and seeded detail using a lapped cosine transform. It builds the first 32,768 mono samples and applies the selected attack or treble pass. The trigger is at sample 256, about 5.8 ms after the start.
4. The [finisher](../src/drumform/finish/render.py) extends the decay, optionally tunes the kick and constructs stereo around the mono signal. Fine edits and playback transposition operate on the rendered sound. Generation outputs 24-bit WAV at 44.1 kHz.

`drumform core` exposes a short mono preview for development. Use `drumform render` or [Engine](../src/drumform/engine.py) for finished hits.

## Caches and presets

The first render of an instrument builds fixed transform matrices. These use about 64 MiB per instrument, roughly 384 MiB for all six. They contain no recorded audio. They are regenerated if absent or invalid. The default directory is `%LOCALAPPDATA%\drumform\basis` on Windows, or `$XDG_CACHE_HOME/drumform/basis` with a fallback to `~/.cache/drumform/basis`. Set `DRUMFORM_BASIS_CACHE` to another directory or `off` to skip disk caching.

A format 1 generation preset includes the engine version, the manifest digest, any adapter digest, the request, its proposed inputs and the rendered WAV digest. The preset contains the prompt in plain text. Keep private prompts out of shared presets. Preset JSON contains no audio. See [controls and recall](controls.md).
