# Installing Drumform Studio

Pick **one** installer for your computer. It includes the standalone app and the plug-ins for that platform. You can choose which components to install. The app and plug-ins share the same model.

| Computer | Installer | Manual install |
| --- | --- | --- |
| Windows 10 or 11 · x64 with AVX2 | [Windows Setup](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-Windows-Setup.exe) | [Windows ZIP](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-Windows-x64.zip) |
| Apple Silicon · macOS 13.3 or newer | [Mac package](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-macOS-arm64.pkg) | [Mac ZIP](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/DrumformStudio-macOS-arm64.zip) |

[Download checksums](https://github.com/sebastienlarivee/drumform/releases/download/studio-v1.0.0/SHA256SUMS.txt) · [All release files](https://github.com/sebastienlarivee/drumform/releases/tag/studio-v1.0.0)

**Signing status.** The Windows files are unsigned. The Mac bundles are ad hoc signed, the package is unsigned and the build has not been notarized. Windows may display a warning and macOS may prevent the app or plug-in from opening. If installation is blocked, you can [use Studio online](#without-installing) or [run the Python edition](../README.md#run-from-source).

## Windows

1. Close any running copy of Drumform Studio and your DAW. Run **DrumformStudio-Windows-Setup.exe**.
2. Choose **Standalone app**, **VST3 instrument** or both. Setup installs for your Windows account.
3. Launch **Drumform Studio** from the Start menu or [rescan instruments in your DAW](#in-your-daw).

The standalone app uses WASAPI by default. A compatible Vulkan driver enables GPU acceleration. CPU generation is also available. Studio needs [Microsoft Edge WebView2 Evergreen](https://developer.microsoft.com/microsoft-edge/webview2/).

**Using the ZIP**

Extract the whole folder. Open `DrumformStudio.exe` for the app. For the instrument, copy the entire `DrumformStudio.vst3` folder to `%LOCALAPPDATA%\Programs\Common\VST3`. Some hosts only scan `C:\Program Files\Common Files\VST3`, which can require administrator access. Keep just one copy in the folders your DAW scans.

## Mac

1. Close Studio and your DAW. Open **DrumformStudio-macOS-arm64.pkg**. The package requires administrator access.
2. Choose **Customize** to select the app, Audio Unit or VST3. The installer places the app in Applications and the instruments under `/Library/Audio/Plug-Ins/`.
3. Open **DrumformStudio** from Applications or start a native Apple Silicon DAW. Intel and Rosetta hosts are outside this build.

**Using the ZIP**

Extract the archive. In Finder choose **Go → Go to Folder** and enter a destination below. Copy each bundle intact. The tilde stands for your home folder.

| Bundle | Destination |
| --- | --- |
| `DrumformStudio.app` | `~/Applications/` |
| `DrumformStudio.component` | `~/Library/Audio/Plug-Ins/Components/` |
| `DrumformStudio.vst3` | `~/Library/Audio/Plug-Ins/VST3/` |

## First launch

Select **Download model** when prompted. Studio verifies one 304 MiB [Drumform v1 model](https://huggingface.co/thepatch/drumform-v1-GGUF) and keeps it on this computer. You can pause and resume the download. After setup, generation works offline. There is no account or Python requirement. The first render can take longer than later edits.

For a computer without internet access, see [offline model setup](../native/README.md#first-run). The Python edition uses a separate model cache.

## In your DAW

1. Rescan plug-ins, create a MIDI or instrument track and load **Drumform Studio**. Use **Audio Unit** in Logic Pro or GarageBand and **VST3** in a VST3 host. Look under instruments.
2. Choose a drum and press a MIDI key. Every note plays that hit at its original pitch. Velocity controls level. Use one instance per drum.
3. Start a loop and try **Live**. A new sound takes over on the next note once generation finishes. Use **Output** for host volume automation. Changes to the sound controls render in the background.
4. Save your project. The selected audio, recipe and locks stay in the project, so it plays without regenerating. The plug-in's other takes are temporary. Save your favorites as WAVs.

**Resize** by dragging the lower-right grip. Double-click the grip to return to the default size. Close the editor to remember its size. Some hosts limit resizing.

**Timing** is adjusted for each hit and edit. MIDI and preview skip the quiet lead-in. WAV exports keep the complete 44.1 kHz, 24-bit signal. A slow attack still takes time to reach full level.

**Drag or save** the waveform to use it in a sampler. Dragged files remain in `Music/Drumform`. Leave them there if your DAW references them. A tagged Drumform WAV can reopen its recipe. The default metadata includes your prompt. Turn off **Include prompt and settings in WAVs** to share plain audio.

## Without installing

- [Open the demo](https://huggingface.co/spaces/sebastienlarivee/drumform) to play examples immediately. New renders use shared GPU time.
- [Open Colab](https://colab.research.google.com/github/sebastienlarivee/drumform/blob/main/Drumform.ipynb) for a separate session with Studio and batch WAV export. Choose **Runtime → Change runtime type** for a GPU if one is available, then **Runtime → Run all**. CPU also works. Download your WAVs before the session ends. [Colab limits](https://research.google.com/colaboratory/faq.html) vary.

## Updates and removal

Close Studio and your DAW before replacing files. On Windows, remove a Setup installation in **Settings → Apps**. To remove a manual install or the Mac build, remove the app and the corresponding instrument bundles from the locations above. The model, saved WAVs and local takes stay in place.

[Playing Studio](studio.md) · [Python and MCP setup](../README.md#run-from-source) · [Building the native app and plug-ins](../native/README.md)
