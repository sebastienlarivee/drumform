"""Read native renders with the official v1 engine and compare the meters."""
import hashlib
import json
import sys
from pathlib import Path

from drumform import Engine
from drumform.engine import measure
from drumform.presets import read_preset
from drumform.prompts.settings import settings

engine = Engine(device="cpu", offline=True, threads=3)
files = sorted(Path(sys.argv[1]).glob("*.wav"))
assert files
errors = {}
for f in files:
    raw = f.read_bytes()
    p = read_preset(f)
    s = settings(p["settings"])
    info = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
    raw = bytearray(raw[: raw.rindex(b"DFRM")])
    raw[4:8] = (len(raw) - 8).to_bytes(4, "little")
    assert hashlib.sha256(raw).hexdigest() == p["digest"]
    measured = measure(bytes(raw), engine.prior, s["instrument"])
    for key, value in measured.items():
        errors[key] = max(errors.get(key, 0), abs(value - info["measured"][key]))
    if not any(k in s.get("knobs", {}) for k in ["attack", "body", "decay"]):
        proposal = engine.plan(**s)["proposal"]
        for k, v in info["proposal"]["inputs"].items():
            assert abs(proposal["inputs"][k] - v) < 0.001, (f, k)
print(f"{len(files)} WAVs accepted. Maximum meter differences", errors)
assert max(errors.values()) < 0.002
