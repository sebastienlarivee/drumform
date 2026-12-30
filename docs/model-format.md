# Model bundle and signal path

The `drumflow` package contains the Python implementation. A separate `drumflow-v1` folder holds the model. The engine reads JSON and SafeTensors from the bundle. It never imports Python from the model directory or unpickles a checkpoint.

## Locating the bundle

`drumflow --offline fetch` verifies a local copy and prints its directory. The engine looks for an explicit `folder` argument or `--model-dir` first, then `DRUMFLOW_MODEL_DIR`. An explicit path is authoritative. An incomplete local override raises an error.

This build has no public Hub revision. With no override, a source checkout can use a sibling `drumflow-v1` directory. For a wheel installed elsewhere, supply the model path.

The [loader](../src/drumflow/weights.py) also accepts a `Release` containing a Hub repository ID, its full 40-character commit and the matching SHA-256 digest of `manifest.json`. Given a pinned release, it checks the Hugging Face cache first. If files are missing, it can fetch just the manifest and the named assets without sending a login token. `offline=True`, `--offline` or `HF_HUB_OFFLINE=1` disables this fallback. Every load verifies the manifest and all required assets, including cached copies.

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

1. [Prompt interpretation](../src/drumflow/prompts/) combines static text embeddings, term features and the selected instrument. A seeded prior proposes a sound shape. The phrase can move that proposal and provide additional timbre and tone conditioning. Apply the user's overrides last.
2. The [generator](../src/drumflow/model.py) predicts a velocity field. [Core](../src/drumflow/core.py) takes 32 rotational sampling steps on 256 frames of 52 channels. Its 110,038,067 parameters belong to the main network alone. The sampler uses separate noise streams so changing a control can preserve the same underlying draw.
3. The [decoder](../src/drumflow/finish/decode.py) reconstructs a 32,768-sample mono prefix from the generated fields and applies the selected detail pass. The trigger is at sample 256, about 5.8 ms after the start.
4. The [finisher](../src/drumflow/finish/render.py) extends the decay, optionally tunes the kick and constructs stereo around the mono signal. Fine edits and playback transposition operate on the rendered sound. Generation outputs 24-bit WAV at 44.1 kHz.

`drumflow core` exposes a short mono preview for development. Use `drumflow render` or [Engine](../src/drumflow/engine.py) for finished hits.

## Caches and presets

The first render of an instrument builds fixed transform matrices. These use about 64 MiB per instrument, roughly 384 MiB for all six. They contain no recorded audio. They are regenerated if absent or invalid. The default directory is `%LOCALAPPDATA%\drumflow\basis` on Windows, or `$XDG_CACHE_HOME/drumflow/basis` with a fallback to `~/.cache/drumflow/basis`. Set `DRUMFLOW_BASIS_CACHE` to another directory or `off` to skip disk caching.

A format 1 generation preset includes the engine version, the manifest digest, any adapter digest, the request, its proposed inputs and the rendered WAV digest. The preset contains the prompt in plain text. Keep private prompts out of shared presets. Preset JSON contains no audio. See [controls and recall](controls.md).
