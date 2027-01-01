"""Exercise the installed WebKit editor and bridge on a hosted Mac without I/O."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

binary, model = [Path(s).resolve() for s in sys.argv[1:3]]
with tempfile.TemporaryDirectory(prefix="drumform-ui-") as tmp:
    root = Path(tmp)
    (root / "app.json").write_text('{"volume":0,"live":true}')
    env = dict(os.environ, DRUMFORM_STUDIO_DIR=str(root), DRUMFORM_GGUF=str(model), DRUMFORM_STUDIO_TRACE="1")
    process = subprocess.Popen([str(binary), "--no-io"], env=env)
    try:
        for i in range(240):
            if process.poll() is not None:
                raise RuntimeError(f"App exited with status {process.returncode}")
            for index in (root / "Takes").glob("*.json"):
                item = json.loads(index.read_text())
                saved = index.with_suffix(".take").read_bytes()
                assert item["kind"] == "kick" and len(item["digest"]) == 64
                assert len(saved) > 100000 and b"RIFF" in saved and b"DFRM" in saved
                assert len(item["mini"]) == 192
                print("Standalone editor rendered a kick and saved a tagged waveform", len(saved), "bytes")
                sys.exit(0)
            if i == 120:
                # Sample only our own app to diagnose a stalled hosted test.
                sample = root / "stack.txt"
                subprocess.run(["sample",str(process.pid),"1","-file",str(sample)],timeout=15)
                if sample.is_file():
                    stack = sample.read_text(errors="replace").split("Call graph:")[-1]
                    print(stack[:2800], flush=True)
                    print("\n".join(line[:160] for line in stack.splitlines()
                                     if "studio::" in line or "DrumformStudio::" in line)[:1200], flush=True)
            time.sleep(.25)
        raise RuntimeError("No completed take appeared from the app")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
