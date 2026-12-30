"""Run with uv run --locked python examples/render.py from the checkout."""

import json
from pathlib import Path

from drumflow import Engine, starter


def main():
    engine = Engine()
    request = starter("snare")
    hit = engine.render(**request)
    hit.save("backbeat.wav")
    with Path("backbeat.json").open("x", encoding="utf-8") as out:
        json.dump(hit.preset(), out, indent=2, allow_nan=False)
        out.write("\n")

    # Reuse the same generated audio for pitch, decay and EQ.
    tighter = engine.render(
        **request,
        semitones=1,
        keep_envelope=True,
        timing={"decay": -15},
        tone={"air": 1.5},
    )
    tighter.save("tighter.wav")
    print("Recomputed stages", tighter.info["meta"]["steps"])

    # Try a new timbre with the same seed and frozen model inputs.
    room = engine.render(
        "snare",
        request["seed"],
        "live rock kit in a concrete room",
        frozen=hit.info["proposal"]["inputs"],
    )
    room.save("room.wav")
    print("Preset digest", hit.digest)


if __name__ == "__main__":
    main()
