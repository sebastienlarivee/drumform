# Drumform Studio

[Install the standalone app or DAW plug-in](install.md) or [start Python Studio](#python-studio). Both editions use Drumform v1. The first hit uses an editable example. Click the waveform or press **Space** to hear it. Studio does not autoplay on launch.

[Try the hosted Space](https://huggingface.co/spaces/sebastienlarivee/drumform) to audition six examples or queue a new render. The Space uses shared GPU time and applies Live changes on release or after a pause. The controls below describe the local app.

## In a DAW

Add **Drumform Studio** to a MIDI track and use one instance per sound. Any MIDI note triggers the selected hit. The host may keep **Space** for transport. A new render plays on the next note after it finishes. Drag the lower-right grip to resize the editor or double-click it to reset. See [plug-in setup and saving](install.md#in-your-daw).

## Python Studio

Follow the [model setup](../README.md#run-from-source) first. From the source checkout, run one of these commands.

**CPU**

```sh
uv run --locked drumform studio --open
```

**CUDA 12.6**

```sh
uv run --locked --no-default-groups --group cu126 drumform studio --device cuda --open
```

Open [127.0.0.1:8788](http://127.0.0.1:8788/) if a browser does not open. The [optional desktop window](../desktop/README.md) adds native file dragging and a Save As dialog. Both use the same UI. History and preferences belong to each browser profile and local address. A browser and the desktop window have separate libraries.

The local server binds to `127.0.0.1` and serializes work on a single inference thread. Keep it on loopback. `--port` selects another port, `--threads` sets CPU inference threads and `--idle` sets seconds before the engine releases its model from memory. The default is 600 seconds. `--idle 0` keeps it loaded. Preparing the engine, an instrument’s first render or an adapter change can take longer than subsequent edits. Stop a terminal-launched server with Ctrl+C.

## A quick session

1. Pick an instrument. Choose **Ideas** or type a short prompt. Enter applies it to the current seed. The seed gives you a consistent starting point while you shape the sound.
2. Set **Prompt strength** for overall text influence and **Prompt → knobs** for how far the phrase can move the automatic Sound controls. At zero knob influence you can still hear changes in timbre. Click a number to type. **Tune** changes playback speed in semitones. **Keep timing** compensates with a gain curve. File length can still change.
3. Drag dials vertically, hold Shift for smaller movements, click a value to type or double-click a dial to reset. A blue value marks an edit on the current take. Hover over a dial or focus it with the keyboard to reveal the padlock. Click the padlock to keep that value across takes. You can still turn a locked dial. It will use the latest value.
4. **Live** previews changes automatically. Settings offers a retrigger limit of 2, 3, 4, 6 or 8 hits per second, or playback on release. The limit is a ceiling. A slower render can take longer. With Live off, **Apply** renders the edited controls at the same seed. Space plays the last completed preview. Live defaults on with CUDA and off with CPU.
5. **New take** rolls the seed and keeps the prompt, tuning and locked knobs. Unlocked model controls get a fresh suggestion, Width returns to the instrument default and unlocked Fine edits return to zero. Typing a new **Seed** works the same way. Switching instruments recalls the last state of each during this session.
6. **Set A** stores a temporary comparison. Edit B or roll a new take, then switch between A and B. The selected version owns the waveform, controls, Space, star and export. Both sides are editable. Close the comparison to continue with the selected version.
7. **Save WAV** exports a 44.1 kHz, 24-bit PCM file. The playback volume affects monitoring only.

## Keeping a sound across takes

**Freeze knobs** locks all twelve Sound dials including Width. Unlock any individual dial to let just that one vary. **Freeze edits** does the same for the seven Fine edits. Each bank has its own locks. Click the lock count to clear a partial selection, or **Unfreeze** to release a full bank. Locking and unlocking are silent. **Reset** resets the visible bank and clears its locks.

The numeric targets can stay fixed while the new seed changes how the hit sounds. Even with everything frozen, each take can have different texture and detail.

## What the knobs mean

**Sound** guides synthesis. Attack, Body and Decay request the times by which 10%, 50% and 95% of the sound’s energy have arrived. These targets must stay in order. A locked neighbor can limit an edit. Low peak guides a low spectral feature. Use Tune for transposition. Width controls stereo side energy. Zero exports mono.

**Fine edits** shapes the generated hit before Tune. Timing shifts the three full-hit energy landmarks in percent using a smooth gain curve. Tone adjusts four broad bands in dB. These edits can reuse the cached synthesis. **Pin targets** carries the original measured landmarks and spectral balance to other generations. Gain and timing limits can prevent a complete match.

**Envelope** follows the final audio, including tuning. Hover a timing dial to show it briefly or click Envelope to keep it visible. The line follows smoothed peaks. The dots show measured 10%, 50% and 95% energy crossings across both channels of the full rendered file, relative to the nominal strike. The dotted cursor shows an approximate requested time for the active dial. With Live off you can see the new target against the previous audio before applying. The waveform fits the audible region. The WAV keeps the complete tail.

**Settings** contains the attack or texture pass, kick bass targeting, cymbal tail, style seed, adapter selection, prompt interpretation and measurements. Plain leaves the base detail alone. Micro uses a predicted envelope in 16-sample cells to shape treble near the strike. Needle uses a learned attack pass there as well. The difference can be subtle, particularly on low kicks. See [controls](controls.md) for units and instrument defaults.

## Appearance and agents

Choose **Settings → Appearance** for Light, Dark or System. Studio remembers the theme on this device. The typefaces, icons and waveform display all work offline. System follows changes to the OS theme.

To connect a [local MCP agent](../mcp/README.md), open the Python edition and enable **Settings → Agents → Allow local agents** in one window. Close the dialog before asking for changes. Try asking the agent to shorten the selected snare at the same seed and put a variation on B. The original stays on A. Edits are silent unless the agent requests playback.

Access is off by default. While enabled, trusted programs running under your account can read the editor and take history, including prompts, play audio and add variations. Turn it off to disconnect the window. The MCP host controls independent generation and access to its configured export folders.

## History, files and privacy

- Reopening standalone Studio restores the last completed take. A DAW project stores the selected audio, settings and locks. Other plug-in takes last only for the current instance. Export any you want to keep.
- Open **Takes** from the top right. Studio remembers whether the panel was visible on a wide window. Standalone Studio keeps recent takes and starred versions in its local data folder. Python Studio keeps them in browser storage. Edits normally update the current row. Star a sound before continuing to keep that exact version. Editing a starred or recalled version creates a separate take. Click a miniature waveform to audition a row without switching. Unapplied drafts and undo history are temporary. Back up important sounds with **Save WAV**.
- By default Studio and the render and recall commands include the prompt, seed, model identifier, settings, proposed inputs and original audio digest in a `DFRM` RIFF chunk after the PCM data. Turn off **Include prompt and settings in WAVs** for plain audio, including drag exports, or pass `--plain-wav` on the CLI. The desktop drag folder persists because music projects may reference it.
- Drag a tagged WAV or JSON preset into Studio, or use **Open WAV or preset**. Studio reads the recipe locally and sends the settings to the local engine. It does not use dropped audio as model input. A matching adapter must be installed first. Some audio editors strip custom WAV chunks. Keep a preset JSON for an independent copy of the recipe. Hold on to the WAV for exact playback across hardware and engine versions.
- To load a [fine-tuned kit](../training/README.md), choose **Settings → Add kit**. Studio validates and copies the small SafeTensors adapter into its local kits directory on the engine host. It appears only for the matching instrument. In the Python edition, pass `--kits PATH` to select a different directory. The base model is Drumform v1.

## Shortcuts

| Action | Key |
| --- | --- |
| Retrigger from the start outside text fields | Space |
| Stop audio or close an open panel | Escape |
| Apply the current prompt | Enter |
| Roll a new take | Ctrl / Cmd + Enter |
| Undo or redo within a take | Ctrl / Cmd + Z or Shift + Ctrl / Cmd + Z |
| Save WAV or open a recipe | Ctrl / Cmd + S or O |
| Seek within the waveform | Shift + click |
| Move a focused dial | Arrows, with Shift for fine steps |
| Reset a focused dial | Delete or Backspace |
| Toggle the level curve | E |
| Quick guide | ? |
