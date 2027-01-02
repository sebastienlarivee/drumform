# Drumform Studio · Native v1 preview

This branch builds the standalone instrument and DAW plug-ins from the public v1 model and Studio interface. It runs locally. Python and Node are build tools only. There is no local server to start.

| Target | App | VST3 | Audio Unit v2 | Render backend |
| --- | --- | --- | --- | --- |
| Windows 10/11 x64 with AVX2 | WASAPI or DirectSound | Yes | — | Vulkan or CPU |
| macOS 13.3+ on Apple Silicon | Core Audio | Yes | Yes | Metal or CPU |

Windows uses the WebView2 Evergreen runtime. Run an arm64 DAW on Mac. See the [Windows](packaging/Windows.txt) and [Mac](packaging/Mac.txt) guides for installation and the [first hit guide](packaging/Using%20Studio.txt) for controls. Windows binaries are unsigned. The macOS bundles are ad hoc signed and the installer is unsigned. The Mac builds have not been notarized.

## First run

Choose **Download model** when prompted. The app and plug-ins share one 304 MiB [v1 F16 GGUF](https://huggingface.co/thepatch/drumform-v1-GGUF). The download can pause and resume. The renderer verifies the expected SHA-256 before loading it. Prompts, presets, history and audio stay local.

For an offline install, copy `drumform-v1-f16.gguf` into the `models` subfolder of the platform's data folder.

| Platform | Data folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\Drumform` |
| macOS | `~/Library/Application Support/Drumform` |

The expected file is 318244640 bytes, SHA-256 `ddf2f2ddecc6408287614340207461eea67f7d27ff23c495751c82670ed2bb46`. Studio keeps its preferences and standalone takes under `Studio-v1`. The original Python app can stay installed.

## In a DAW

- Use one instance per drum. Any MIDI note triggers the current hit at its original pitch. Velocity scales level. **Output** is host-automatable. The other controls tell the background renderer what to make next.
- The lower-right grip requests a resize. Double-click it for 1024 × 694. With the grip focused, use the arrow keys, Shift for larger steps, or Home to reset. The VST3 also accepts host-driven resizes. The host can constrain or refuse changes. Close the editor to remember the accepted size locally.
- The selected waveform, settings and locks travel in project state. Reopening a project and playing or bouncing it requires no regeneration, model download or network. Save other sounds as WAVs before unloading an instance. The plug-in's take list is temporary.
- Preview and MIDI skip quiet lead-in, rechecked after every render and edit. The playback offset preserves eight samples ahead of the first detectable strike where possible. The exported 24-bit WAV retains the full signal and can include the v1 recipe. A slow attack can still sound late.
- A fresh render can differ slightly across backends and from the Python implementation. Keep the WAV or save the instance for exact recall. Existing Workbench Lab sessions continue using their own instrument. The desktop MCP connection is in the Python edition.

## Build from source

Use a short checkout path. From the repo root, use Git with submodules, CMake 3.24 or later, Ninja, Python 3.11+, Node 22+ and npm. Windows needs an x64 MSVC developer prompt with the Windows SDK and Vulkan SDK. macOS needs Xcode and its command-line tools. A CPU-only build can disable the respective CMake option `DRUMFORM_VULKAN` or `DRUMFORM_METAL`.

```sh
python native/dependencies.py
npm ci --prefix native/web --ignore-scripts --no-audit --no-fund
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4 --target studio-offline studio-model DrumformStudio-app DrumformStudio-vst3
ctest --test-dir build --output-on-failure
```

On Mac use `python3`, add `-DCMAKE_OSX_ARCHITECTURES=arm64` at configure time and build `DrumformStudio-au` as an additional target. The [Apple Silicon workflow](../.github/workflows/apple-silicon.yml) shows the exact bundle checks, ad hoc signing, validation and packaging. The workflow is manual.

Builds write into `build/out`. Nothing is installed into your DAW during compilation. Use a new destination folder for packaging.

```sh
python native/tools/package.py --build build --dist dist
```

On Windows, use the following command from a developer PowerShell with NSIS 3 on PATH to build Setup from the staged portable folder.

```powershell
makensis "/DDIST=$PWD\dist" native\packaging\windows.nsi
```

On Mac, sign all three bundles before packaging. The packaging script verifies their signatures and produces a ZIP and a customizable installer. Production distribution needs signing, notarization and verification on a clean Mac.

## Verification

The CTest target exercises project recall, MIDI timing, voice swaps, preview, invalid state and stereo onset alignment without a model or audio device.

```sh
build/studio-model /path/to/drumform-v1-f16.gguf build/hits cpu
```

This writes 13 sets of WAV, JSON and state fixtures. Pass `gpu` in place of `cpu` for the accelerated path. The following optional integration tests run against those fixtures.

- `python native/tests/check_python.py build/hits` uses an installed Python Drumform and its original v1 model in offline mode. It checks the native recipes and meters with the public engine.
- `python native/tests/host.py build/out/DrumformStudio.vst3 build/hits` uses NumPy, soundfile and pedalboard to check two VST3 instances, three sample rates, different block sizes and model-free playback. Use an isolated test environment.
- Validate VST3 bundles with the Steinberg SDK validator. The Mac workflow also runs `auval -v aumu DfS1 SLrv`, opens the app in WebKit and exercises both plug-ins in separate Cocoa hosts. [The VST3 view host](tests/vst_view.cpp) tests rapid close and reopen, resizing and recall without a model. [The AU host](tests/mac_host.mm) generates a new hit and compares MIDI playback against a fresh instance.
- For the optional strike timing test, build the `studio-alignment` target and run `build/studio-alignment /path/to/drumform-v1-f16.gguf gpu`. It renders 72 seeds and instrument combinations plus 156 edits. It compares the delay to the first 1% and 10% full-scale samples against the previous lead-in rule. A gradual attack can still take longer to sound loud. The test checks that the new playback start never skips samples louder than 0.008 full scale.

## Implementation

The UI bundles [Studio](../src/drumform/studio/web) with [a small native bridge](web/entry.js). [Session](src/Session.cpp) handles editor requests and takes. [Worker](src/Worker.cpp) serializes generation on a background thread shared by plug-in instances of the same format in a process. It releases idle weights after three minutes. When the GPU lacks an operation, drumform.cpp moves to the CPU.

[Sampler](src/Sampler.h) plays immutable PCM from fixed slots with 12 voices and fractional resampling. Existing voices can finish after a new hit arrives. The audio callback does no inference, file I/O, memory allocation or locking in the sampler. [Sound](src/Sound.cpp) validates and stores the exact WAV and metadata.

[The dependency script](dependencies.py) pins [drumform.cpp](https://github.com/betweentwomidnights/drumform.cpp), its ggml and iPlug2 submodules, and the [VST3 SDK](https://github.com/steinbergmedia/vst3sdk). Native build adaptations are applied to generated copies. Redistribute the generated license notices with any build.

| Optional environment variable | Purpose |
| --- | --- |
| `DRUMFORM_GGUF` | Full path to the verified v1 model |
| `DRUMFORM_STUDIO_DIR` | Override the preferences and standalone history directory for testing |
| `DRUMFORM_NATIVE_DEVICE=cpu` | Force CPU rendering |
| `DRUMFORM_STUDIO_TRACE=1` | Print editor and renderer lifecycle events for diagnostics |
