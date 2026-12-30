"""Private stdio fallback. Only started on demand when Studio is closed."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        from drumform.studio.server import Worker

        worker = Worker(
            SimpleNamespace(
                model_dir=None,
                kits=None,
                device="auto",
                threads=1,  # Match the default Studio and CLI render path.
                idle=0,
                offline=True,
            )
        )
        for line in sys.stdin.buffer:
            try:
                req = json.loads(line)
                if req["op"] not in {"plan", "render", "config"}:
                    raise ValueError("Unknown request")
                message = {"result": worker.handle(req["op"], req.get("body"))}
                data = json.dumps(message, allow_nan=False, separators=(",", ":"))
            except (ValueError, FileNotFoundError) as exc:
                data = json.dumps({"error": str(exc)[:260]})
            except Exception as exc:
                print(type(exc).__name__, str(exc)[:300], file=sys.stderr)
                data = json.dumps(
                    {"error": "Check the local model installation or start Studio."}
                )
            print(data, file=output, flush=True)


if __name__ == "__main__":
    main()
