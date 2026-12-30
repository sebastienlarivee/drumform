"""Carry a generation preset in a RIFF chunk after the PCM data."""

import json
import struct
from pathlib import Path

CHUNK = b"DFRM"
MAX_BYTES = 64 * 1024


def tagged(wav, preset):
    """Attach a compact preset to a generated WAV. Preserve the sample data."""
    if (wav[:4], wav[8:12]) != (b"RIFF", b"WAVE") or int.from_bytes(
        wav[4:8], "little"
    ) != len(wav) - 8:
        raise ValueError("Expected a complete RIFF WAV")
    payload = json.dumps(
        preset, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf8")
    if len(payload) > MAX_BYTES:
        raise ValueError("Settings are too large")
    extra = CHUNK + struct.pack("<I", len(payload)) + payload + bytes(len(payload) % 2)
    return b"RIFF" + struct.pack("<I", len(wav) - 8 + len(extra)) + wav[8:] + extra


def read_preset(path):
    """Read the settings from a preset JSON or Studio WAV without decoding samples."""
    file = Path(path)
    with file.open("rb") as stream:
        header = stream.read(12)
        if header[:4] == b"RIFF" and header[8:] == b"WAVE":
            end = int.from_bytes(header[4:8], "little") + 8
            if end > file.stat().st_size or end > 32 * 1024**2:
                raise ValueError("Expected a complete Drumform WAV under 32 MiB")
            for _ in range(256):
                if stream.tell() + 8 > end:
                    raise ValueError(
                        "No Drumform settings in this WAV. Try a preset JSON."
                    )
                kind, size = struct.unpack("<4sI", stream.read(8))
                if stream.tell() + size + (size % 2) > end:
                    raise ValueError("Truncated WAV chunk")
                if kind == CHUNK:
                    if size > MAX_BYTES:
                        raise ValueError("Settings are too large")
                    raw = stream.read(size)
                    break
                stream.seek(size + size % 2, 1)
            else:
                raise ValueError("Too many WAV chunks")
        else:
            stream.seek(0)
            raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Use a small Drumform preset or tagged WAV")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise ValueError("Could not read Drumform settings") from e
    if (
        not isinstance(data, dict)
        or data.get("format") != 1
        or not isinstance(data.get("settings"), dict)
    ):
        raise ValueError("Expected a Drumform v1 preset")
    return data
