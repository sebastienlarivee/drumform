# Drumform for local agents

Ask an agent to find sounds, listen to them and offer a variation in Studio. The [Model Context Protocol](https://modelcontextprotocol.io/) adapter talks over standard input and output. It uses Studio's own knob scales, lock rules and engine. No screen access or simulated clicks are needed.

## Try it

> Take my current snare. Keep its attack and seed. Give me three drier, shorter versions. Listen privately, put your favorite on B and leave my original on A.

> Find a pitched percussion hit with a woody attack. Give it a short tail and save two tagged WAVs. Leave Studio alone.

The first request uses the optional Studio connection. The second works with the editor closed.

## Install

Use the [local engine](../README.md#run-from-source) and Node.js 22.16 or newer. For control of a Studio window, start Python Studio in your browser or the [Electron window](../desktop/README.md). The native app, plug-ins, Space and Colab do not expose the agent connection. Run these commands from the checkout to prepare the offline worker. For CUDA, use `uv run --locked --no-default-groups --group cu126 drumform fetch` for the first command.

```sh
uv run --locked drumform fetch
cd mcp
npm ci --ignore-scripts
```

For Codex, register the adapter using the absolute path to `server.mjs`. Example for a POSIX shell, from the `mcp` directory

```sh
codex mcp add drumform -- node "$PWD/server.mjs"
```

PowerShell, from that same directory

```powershell
codex mcp add drumform -- node (Resolve-Path -LiteralPath .\server.mjs).Path
```

Restart the client or open a new session and check for `engine_info`. Other MCP hosts can launch a local stdio process with this configuration. Replace paths with your own. The Python and model overrides are optional when the checkout has its own `.venv` and the model is cached or available in a sibling `drumform-v1` folder.

```json
{
  "mcpServers": {
    "drumform": {
      "command": "node",
      "args": [
        "/absolute/path/drumform/mcp/server.mjs",
        "--library", "/absolute/path/exports",
        "--read-dir", "/absolute/path/collection"
      ],
      "env": {
        "DRUMFORM_PYTHON": "/absolute/path/drumform/.venv/bin/python",
        "DRUMFORM_MODEL_DIR": "/absolute/path/drumform-v1"
      }
    }
  }
}
```

- `--port` defaults to `8788`. Use the same port as the local Studio service. Run the adapter under the same user and OS as the Python process. For a Windows window with a WSL engine, start the adapter inside that WSL distribution. Use Linux paths for the folders.
- `--library` defaults to `~/Music/Drumform`. This is the one folder the adapter writes to. Save names are plain stems. Existing files are kept and a new name gets a numbered suffix.
- `--read-dir` adds one optional collection of Drumform exports. Choose a specific folder, since an agent can discover filenames and embedded prompts there. Use relative paths with forward slashes in tool calls.
- The adapter prefers the running engine, even with editor sharing off. With Studio closed it can start a private, offline Python process on demand. It exits after two idle minutes. Run the regular model setup first. Tool discovery needs no model, GPU or open window.

## Sharing a Studio window

In one Studio window choose **Settings → Agents → Allow local agents**, then close Settings. This option is off by default and is remembered. Turn it off to revoke access. The engine issues a temporary key to clients under your account. Only enable it on a computer with trusted local software. A second Studio window cannot take the connection from the first.

The connection exposes the current prompt, controls, measurements, comparison state and take history on request. An agent can add a take, star or unstar it, change locks, select A or B, and explicitly play or stop a hit. Any changes on the panel during an agent render cancel presentation. Wait for a clean render and close any dialogs first. If you are already comparing two hits, the agent can still put an alternative in Takes with `mode: "add"`.

A local client may send tool results, including prompts, filenames and audio previews, to its model provider. Use a client you trust. Turning off the editor connection does not revoke the separate ability to generate or read and save files within the configured roots. Disable or remove the MCP server in the host to turn off those tools.

## Agent workflow

1. Call `studio_state`. It returns a revision and a temporary `current.clip` if the hit is ready. A limit of 1–12 includes recent takes. Use `starred` and `offset` to narrow the list. `capture_take` copies a listed take by ID without selecting it.
2. Use `edit_hit` on the clip. Omit `seed` to shape the same hit. For a fresh variation use `seed: "random"` or a new number. Set `soundLocks` and `fineLocks` to a list of dial names, `"all"` to lock a bank, or `[]` to release it. Unlocked dials are free on the next seed.
3. Compare up to four clips privately with `hear_hits`, or request `audio: true` on a render. These are 44.1 kHz mono PCM16 previews for hosts that accept audio results. The original 24-bit WAV retains its channels. No preview plays on the user's speakers automatically.
4. Use `present_hit` with the original revision and the preferred clip. The default `compare` puts the original on A and the variation on B. `add` saves to Takes without changing the current sound. `select` opens a new take. If the editor changed, read it again and confirm the target is still appropriate.
5. `studio_control` takes the latest revision and a specific action. Use `play` only when requested. Use `save_hit` to keep a file independently of Studio. A clip handle lives in the current connection and the cache keeps the 32 most recently used clips.

For a new instrument, call `engine_info` for compatible kits and detail modes, then `make_hit`. An empty prompt is allowed. For example

```json
{
  "instrument": "perc",
  "prompt": "small hollow wooden block",
  "seed": 715,
  "sound": { "body": 60, "decay": 220, "width": 8 },
  "audio": true
}
```

Use `sound` for front-panel values. Attack, body and decay are successive energy landmarks in milliseconds. Set them together in increasing order. Pitch is the Low peak dial in Hz. Width is a percentage. The other sound dials use the displayed scale. Use `toneDb` and `timingPct` for Fine edits. `tune` is measured in semitones. A kick's `targetHz` and nonzero `tune` are mutually exclusive. Pass `null` for an individual dial to restore its automatic value. See [controls](../docs/controls.md) for the synthesis details.

## Files and recovery

- `find_hits` searches a configured collection by filename, instrument, prompt or seed. It skips plain audio, hidden files and links. A bounded scan reports `truncated` if it reaches its limit. A known path can still be opened directly.
- `open_hit` reads the settings from a tagged WAV or JSON preset, then renders them privately. The audio is never an input to the synthesizer. Check `matchesSavedAudio` if exact recall matters. A different device or version can change the result.
- `save_hit` supports `wav`, `tagged`, `plain` and `json`. For captured Studio takes, `wav` follows the embed preference at capture. Fresh private renders default to tagged WAVs. Use `plain` to omit generation metadata from a WAV. Presets and tagged files include prompt and settings. A matching kit must be installed to recall an adapter render.
- If a source clip expires, capture the take again or reopen a saved recipe. An exact export of a Studio take is refused if a new render would differ. In that case export directly from Studio.

## Test

`npm test` checks tool discovery, validation, lock handling, audio previews, file search and export without loading weights. Set `DRUMFORM_TEST_MCP_INFERENCE=1` for a real offline render and recall test. The Python suite covers the loopback link, revocation and timeouts.
