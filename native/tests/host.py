"""End-to-end VST3 check with an independent JUCE host (pedalboard).

Run studio-model first. A project embeds the selected hit, so this second
process can work with no weights. Nothing is sent to a sound card.
"""
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import load_plugin

plugin = Path(sys.argv[1]).resolve()
fixtures = Path(sys.argv[2])
os.environ["DRUMFORM_GGUF"] = str(fixtures / "absent.gguf")
if sys.platform == "win32" and plugin.is_dir():
    # Pedalboard on Windows scans the module inside a bundle.
    plugin = next((plugin / "Contents/x86_64-win").glob("*.vst3"))


def host_bytes(block):
    # JUCE's MemoryBlock uses six little-endian bits per character.
    alphabet = b".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
    values = np.frombuffer(block, dtype="u1")
    bits = np.unpackbits(values, bitorder="little")
    bits = np.pad(bits, (0, -len(bits) % 6)).reshape(-1, 6)
    indices = np.packbits(bits, axis=1, bitorder="little").ravel()
    return str(len(block)).encode() + b"." + np.frombuffer(alphabet, dtype="u1")[indices].tobytes()


def project(instance, name):
    block = (fixtures / (name + ".state")).read_bytes()
    payload = struct.pack("<i", len(block)) + block + struct.pack("<di", 0., 0)
    raw = instance.raw_state
    assert raw.startswith(b"VC2!") and b"<IComponent>20.D....PjQSEC" in raw, raw[:200]
    xml = re.sub(b"<IComponent>.*?</IComponent>", b"<IComponent>" + host_bytes(payload) + b"</IComponent>", raw[8:])
    return raw[:4] + struct.pack("<I",len(xml)-1) + xml


def play(synth, rate, block):
    return synth([(bytes([0x90,36,127]),0.0)],duration=0.5,sample_rate=rate,
                 num_channels=2,buffer_size=block,reset=True)


a,b = load_plugin(str(plugin)),load_plugin(str(plugin))
assert a.is_instrument and b.is_instrument
print("Loaded two offline instruments", flush=True)
assert not play(a,44100,512).any()
cold_a = project(a,"kick")
cold_b = project(b,"snare")
a.raw_state = cold_a
b.raw_state = cold_b
stored = a.raw_state
assert len(stored) > 100000
for synth,name in [(a,"kick"),(b,"snare")]:
    expected, sr = sf.read(fixtures / (name+".wav"),always_2d=True,dtype="float32")
    lead = np.abs(expected[:256 + 1764]).max(1)
    gate = np.clip(lead.max() * .0125, .0003, .008)
    start = max(0, int(next(iter(np.flatnonzero(lead > gate)), 256)) - 8)
    rendered = play(synth,sr,257)
    ref = expected[start:start+rendered.shape[-1]].T
    delta = np.abs(rendered-ref).max()
    print(name, "max PCM error", delta, "peak", np.abs(rendered).max(), flush=True)
    assert delta < 1e-6 and np.abs(rendered).max() > 0.2
    for rate in (48000,96000):
        x,y = play(synth,rate,64),play(synth,rate,1024)
        assert np.isfinite(x).all() and np.array_equal(x,y) and np.abs(x).max() > 0.2
b.raw_state = stored
assert np.array_equal(play(a,44100,512),play(b,44100,64))
print("Recall across instances and sample rates passed.")
