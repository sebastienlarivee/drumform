# Playing Drumform

Hold the seed to explore one sound. Change the seed to try a different take. A seed is a whole number from 0 through 2147483647. The six instruments are `kick`, `snare`, `clap`, `hat`, `cymbal` and `perc`.

## Find a starting point

```python
from drumform import Engine, starter

engine = Engine()
request = starter("snare")
plan = engine.plan(**request)
print(plan["interpretation"])
print(plan["proposal"]["inputs"])

first = engine.render(**request)
locked = first.info["proposal"]["inputs"]
darker = engine.render("snare", request["seed"], "dark 90s hip hop", frozen=locked)
darker.save("darker.wav")
```

`plan` returns the validated request in `settings`, an interpretation of the phrase and a proposal for the eleven learned controls. `render` accepts the same arguments. Both require an instrument and a seed. Use `starter(instrument)` for one editable example per instrument.

Short English descriptions work best. Text can affect the timbre of the generator, propose starting controls and change the final tone. The response depends on the instrument and seed. Unfamiliar words can have little effect.

| Python argument | CLI flag | What changes |
| --- | --- | --- |
| `prompt` | `--prompt` | Up to 240 characters. The default is empty. |
| `amount` | `--amount` | Overall text strength from 0 to 1.6. The default is 1. At 0 the engine ignores the phrase. |
| `suggest` | `--suggest` | Influence of text on the starting controls from 0 to 1. The default is 0.65. Set 0 to keep the seed's starting controls while exploring style. |
| `frozen` | `--freeze-from preset.json` | Use a previous set of eleven input values for the same instrument. Seed, width and finishing options remain separate. |
| `knobs` | `--knob air=0.5` | Override individual proposed or frozen values. Repeat the flag for additional controls. |
| `style_seed` | `--style-seed` | Optional extra timbre draw. Omit it to use the default generator. The serialized key is `styleSeed`. |

## Shape the hit

The values in `knobs` are absolute, class-relative targets between -3 and 3. Zero is typical for the selected instrument. A target of 1 is roughly one standard deviation above that instrument's mean on the corresponding measurement scale. A fixed input controls one aspect of generation. The sound can change in other ways too.

| Learned control | Measurement |
| --- | --- |
| `attack`, `body`, `decay` | Times by which the sound has delivered 10%, 50% and 95% of its energy. Larger values move the landmark later. The three times must remain in order. |
| `bass`, `low_mid`, `upper_mid`, `air` | Relative power in different regions of the spectrum. |
| `ring` | Concentration of energy in narrow peaks from 8 to 16 kHz. |
| `resonance` | Concentration of peaks from 1 to 8 kHz. |
| `crest` | Peak level relative to average energy. |
| `pitch` | Location of a strong low spectral peak. Noisy hits often have no clear note. |

`proposal.inputs` records the actual model inputs after overrides. `measured` reports observations on the resulting WAV. Its times are in milliseconds, pitch is in Hz and width is a fraction. Other measurements use class-relative units. These observations use the first 32,768 mid samples, except width which uses the entire hit. The separate fine controls measure the full hit before transposition. [Studio’s envelope](studio.md) shows the final full-length rendered signal, including transposition.

### Tuning and fine controls

```python
hit = engine.render("kick", 345, "round and punchy", knobs={"crest": 0.4}, width=0)
changed = engine.render(**dict(hit.settings, semitones=-3, keep_envelope=True,
                               timing={"decay": -20}, tone={"air": 1.5}))
print(changed.info["meta"]["steps"])
```

- `semitones` transposes the rendered audio by -12 to +12 semitones using a band-limited playback rate change. `keep_envelope=True` compensates for some of the timing shift using a smooth gain curve. File length can still change. This switch defaults to off.
- `hz` requests a kick bass target from 32 to 146 Hz. It guides generation and attempts a protected low-end adjustment. This is an estimate. Leave out the pitch knob and keep semitones at zero for this mode.
- `timing` moves `attack`, `body` or `decay` by -50 to +100 percent. `tone` adjusts `bass`, `low_mid`, `upper_mid` or `air` by -12 to +12 dB. For example, `--timing decay=-20 --tone air=1.5` shortens the decay and brightens the top end.
- Pass `pin=hit.info["meta"]["landmarks"]` to target the same absolute full-hit times and spectral balance on another generation. Relative edits are applied to those landmarks. The gain and filter limits can prevent a perfect match. Inspect `meta.limited` and `meta.fine`.

### Detail, tail and stereo

| Instrument | `detail` choices, default first | Default `width` |
| --- | --- | --- |
| kick | micro, plain, needle | 0.009 |
| snare | needle, plain, micro | 0.055 |
| clap | needle, plain, micro | 0.10 |
| hat | bridge, filament, lens, plain | 0.065 |
| cymbal | filament, bridge, lens, plain | 0.14 |
| perc | needle, plain | 0.06 |

`plain` skips the extra detail pass. `micro` and `needle` focus on attacks. `bridge`, `filament` and `lens` are alternative approaches to high-frequency texture. On cymbals with `filament` or `bridge`, `dips=True` reduces narrow resonances.

`tail="fixed"` makes a two-second file before transposition. Cymbals also support `natural` (default) and `motion`, which can extend to six seconds. `width` specifies the fraction of energy in the side channel before fine edits. Use zero for mono or 0.003 through 0.40 for stereo.

## Integrate an instrument

- Construct `Engine(folder=None, device="auto", offline=False, replay=True, threads=1)` once per session. `auto` chooses CUDA when available, otherwise CPU. CUDA replay helps repeated renders. Set `replay=False` for a one-shot command. Pass `adapter=("kick", path)` for a [fine-tuned instrument](../training/README.md).
- `engine.handle(request, render=False)` returns a control preview. With `render=True` it returns a JSON-compatible response with a base64 WAV in `audio`. Keep one worker per session. Calls are serialized within the Python process while the engine changes thread limits.
- `Hit.wav` is the WAV in bytes. `Hit.info` holds measurements and settings. `Hit.digest` is the SHA-256 of the WAV. `Hit.save(path)` requires a new `.wav` path. The Python API saves plain audio by default. Pass `embed=True` to write a recallable WAV or use `hit.tagged_wav()` for its bytes.
- To read a tagged WAV or preset JSON, use `from drumform.presets import read_preset` and call `engine.recall(read_preset(path))`.
- Serialize `hit.preset()` to JSON and pass the decoded object to `engine.recall(preset)`. Recall checks the model and adapter identity. Compare the resulting digest with `preset["digest"]` if exact replay matters. Save the WAV for portability across machines and versions.
- Reuse the previous settings with a small change. `meta.steps.generated` and `meta.steps.finished` report whether the body and finish were recomputed. The most recent result is cached in memory. `engine.clear()` drops it and clears cached control draws and prompt embeddings.
