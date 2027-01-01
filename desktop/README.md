# Electron window for Python Studio

For a standalone app or DAW plug-in that runs without Python, use the [Windows or Mac installer](../docs/install.md).

The desktop window uses the local Studio interface. It adds a native file drag from the waveform, the operating system’s Save As dialog and a persistent drag folder. No frontend build is needed.

## Start

Install [uv](https://docs.astral.sh/uv/) and Node.js 22.12 or newer. From the [Drumform checkout](../README.md#run-from-source), create the Python environment and fetch the public weights before starting the window. For CUDA, replace the first command with `uv run --locked --no-default-groups --group cu126 drumform fetch`. Keep that environment in `.venv`.

```sh
uv run --locked drumform fetch
cd desktop
npm ci
npm start
```

If Studio already runs at `http://127.0.0.1:8788/` the window attaches to it. Otherwise it looks for the parent checkout’s `.venv` and starts `python -m drumform studio`. Closing the window stops a server it started. A separately launched server stays available. To use another environment, start the [local server](../docs/studio.md) there first. To choose another port, pass `npm start -- --port=8790`.

For a split installation such as a Windows window and a WSL engine, the simplest setup is to start the Python server in WSL first. The desktop folder can live on the Windows drive. Run `npm ci` from that folder on Windows.

An optional `--engine-command=PATH` switch accepts a trusted local JSON file containing an array of command arguments. The first item must be an absolute executable path. It is used only when the server is absent. Use your own launcher configuration and keep it outside the checkout. This is a program invocation with your privileges. Never accept a launcher configuration from a preset, model or other download.

## Files and local storage

- Dragging creates a 24-bit WAV in **Music / Drumform** and hands the file to the host via [Electron’s native file drag API](https://www.electronjs.org/docs/latest/tutorial/native-file-drag-drop). Check the **Drag folder** button under Settings. Leave these files in place if your DAW references them. Equal files can be reused. Different contents never replace an existing drag file.
- If a host declines the drop, use **Save WAV** and import that file into the host.
- The default WAV contains the prompt and generation settings. Disable metadata in Settings for plain audio. [Playing Studio](../docs/studio.md) covers recall and local take history.
- The window uses an isolated, sandboxed renderer. The preload bridge handles saving, dragging the generated file and opening the drag folder. It provides no general filesystem or process API.

For a no-install preview, [try the Space](https://huggingface.co/spaces/sebastienlarivee/drumform). Both the Electron window and the native builds support dragging WAVs to the desktop.

## Application icon

The source artwork is [mark.svg](../src/drumform/studio/web/mark.svg). Keep `drumform.png` beside `files.cjs` for the native window and the WAV drag cursor. Use `drumform.ico` for Windows shortcuts. Its embedded sizes range from 16 to 256 pixels.
