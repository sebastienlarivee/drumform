"""Serve the instrument on loopback. No audio uploads, network shares or remote code."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import tempfile
from threading import BoundedSemaphore
from time import monotonic
import traceback
import webbrowser

from .link import StudioLink
from .. import CLASSES, RATE, __version__
from ..weights import MANIFEST_SHA256, ModelAccessError

SERVICE = "drumform-studio-v1"
WEB = Path(__file__).with_name("web")
MIMES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
MAX_KIT = 16384


def kit_folder():
    root = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME")
    return Path(root or Path.home() / ".local/share") / "drumform" / "kits"


class Kits:
    def __init__(self, folder):
        self.folder = folder
        self.items = {}

    def scan(self):
        """Expose validated IDs to the UI, never arbitrary paths from a request."""
        from ..adapter import read_adapter

        self.items.clear()
        for p in sorted(self.folder.glob("*.safetensors")):
            try:
                if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_KIT:
                    continue
                key = hashlib.sha256(p.read_bytes()).hexdigest()
                instrument, _, _ = read_adapter(p)
                name = p.stem.removesuffix("-" + key[:12])
                self.items[key] = (p, dict(id=key, instrument=instrument, name=name))
            except (OSError, ValueError, KeyError, RuntimeError):
                continue
        return [v[1] for v in self.items.values()]

    def install(self, data):
        """A single tiny adapter for the released generator, never a checkpoint."""
        from ..adapter import read_adapter

        if (
            not isinstance(data, dict)
            or not isinstance(data.get("name"), str)
            or not isinstance(data.get("file"), str)
        ):
            raise ValueError("Select a Drumform kit")
        name = re.sub(r"[^a-zA-Z0-9 _-]+", "", data["name"]).strip()[:48] or "Kit"
        raw = base64.b64decode(data["file"], validate=True)
        if not 1 <= len(raw) <= MAX_KIT:
            raise ValueError("Choose a small Drumform kit adapter")
        key = hashlib.sha256(raw).hexdigest()
        if key not in self.items:
            with tempfile.TemporaryDirectory() as tmp:
                candidate = Path(tmp) / "kit.safetensors"
                candidate.write_bytes(raw)
                read_adapter(candidate)
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / (name + "-" + key[:12] + ".safetensors")
            with path.open("xb") as output:
                output.write(raw)
        items = self.scan()
        if key not in self.items:
            raise ValueError("Kit unavailable")
        return dict(kits=items, selected=key)

    def choice(self, key, instrument):
        if key is None:
            return None
        if type(key) is not str or key not in self.items:
            raise ValueError("Add the matching kit under Settings first")
        p, info = self.items[key]
        if info["instrument"] != instrument:
            raise ValueError("Choose the instrument for this kit")
        if (
            p.is_symlink()
            or p.stat().st_size > MAX_KIT
            or hashlib.sha256(p.read_bytes()).hexdigest() != key
        ):
            raise ValueError("This kit changed. Reload Drumform.")
        return instrument, p


class Worker:
    """Keep one inference worker on one thread for the lifetime of its CUDA graph."""

    def __init__(self, args):
        self.args = args
        self.kits = Kits((args.kits or kit_folder()).expanduser())
        self.engine = None
        self.key = None
        self.used = monotonic()

    def config(self):
        from ..engine import _device
        from ..finish.decode import DETAILS
        from ..prompts.settings import starter, WIDTHS

        return dict(
            service=SERVICE,
            model=MANIFEST_SHA256,
            version=__version__,
            rate=RATE,
            device=_device(self.args.device),
            kits=self.kits.scan(),
            details=DETAILS,
            widths=WIDTHS,
            start={k: starter(k) for k in CLASSES},
        )

    def release(self):
        if self.engine is not None:
            import torch

            self.engine.clear()
            self.engine = None
            self.key = None
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def handle(self, path, data):
        from ..engine import Engine
        from ..prompts.settings import settings

        if path == "config":
            return self.config()
        if path == "install":
            return self.kits.install(data)
        if not isinstance(data, dict) or set(data) - {"settings", "kit"}:
            raise ValueError("Expected a generation request")
        req = settings(data.get("settings"))
        if any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in req["prompt"]):
            raise ValueError("Use a single line of text")
        key = data.get("kit")
        adapter = self.kits.choice(key, req["instrument"])
        if adapter and req["styleSeed"] is not None:
            raise ValueError(
                "A kit supplies its own timbre. Switch off the style seed."
            )
        if self.engine is not None and (
            key != self.key
            or (self.args.idle and monotonic() - self.used >= self.args.idle)
        ):
            self.release()
        if self.engine is None:
            self.engine = Engine(
                self.args.model_dir,
                device=self.args.device,
                threads=self.args.threads,
                offline=self.args.offline,
                adapter=adapter,
            )
            self.key = key
        try:
            if path == "plan":
                return self.engine.plan(**req)
            if path != "render":
                raise ValueError("Unknown action")
            hit = self.engine.render(**req)
            return dict(
                hit.info, audio=base64.b64encode(hit.tagged_wav()).decode("ascii")
            )
        finally:
            self.used = monotonic()

    def expire(self):
        if (
            self.engine is not None
            and self.args.idle
            and monotonic() - self.used >= self.args.idle
        ):
            self.release()


class Handler(BaseHTTPRequestHandler):
    server_version = "Drumform"

    def log_message(self, *args):
        pass

    def local(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and self.headers.get(
            "Origin"
        ) in (None, "http://" + host)

    def reply(self, status, body, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; media-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Use the local address"})
        path = self.path.partition("?")[0]
        if path == "/api/status":
            return self.reply(200, dict(service=SERVICE, version=__version__))
        if path == "/api/config":
            return self.invoke("config", None)
        name = "index.html" if path == "/" else path[1:]
        if re.fullmatch(r"[a-z0-9-]+\.(html|css|js|svg|woff2)", name):
            file = WEB / name
            if file.is_file():
                return self.reply(200, file.read_bytes(), MIMES[file.suffix])
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if (
            not self.local()
            or self.headers.get("X-Drumform") != "studio-v1"
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(403, {"error": "Open the local instrument"})
        if self.path not in (
            "/api/render",
            "/api/plan",
            "/api/install",
            "/api/stop",
            "/api/editor",
            "/api/agent",
        ):
            return self.reply(404, {"error": "Not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 1 <= n <= 32768 or "Transfer-Encoding" in self.headers:
                raise ValueError()
            self.connection.settimeout(15)
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise ValueError()
            data = json.loads(raw)
        except (OSError, ValueError, RecursionError):
            return self.reply(400, {"error": "Use a small, valid settings object"})
        if self.path in ("/api/editor", "/api/agent"):
            return self.link(data)
        if self.path == "/api/stop":
            self.reply(200, {"ok": True})
            self.server.shutdown()
            return
        self.invoke(self.path.split("/")[-1], data)

    def link(self, data):
        if not isinstance(data, dict):
            return self.reply(400, {"error": "Check the link request"})
        origin = self.headers.get("Origin")
        editor = self.path == "/api/editor"
        if (editor and not origin) or (not editor and origin is not None):
            return self.reply(403, {"error": "Use the local editor or stdio adapter"})
        if not self.server.connections.acquire(False):
            return self.reply(429, {"error": "Studio link is busy"})
        try:
            if editor:
                result = self.server.link.receive(data)
            else:
                result = self.server.link.call(
                    self.headers.get("X-Drumform-Key", ""), data
                )
            self.reply(200, result)
        except PermissionError:
            self.reply(403, {"error": "Enable local agents in Studio settings."})
        except (ValueError, RecursionError):
            self.reply(400, {"error": "Invalid editor request"})
        except OSError:
            self.reply(503, {"error": "Studio could not create the local agent key."})
        finally:
            self.server.connections.release()

    def invoke(self, action, data):
        if not self.server.slots.acquire(False):
            return self.reply(429, {"error": "Engine busy. Try again in a moment."})
        try:
            body = self.server.pool.submit(
                self.server.worker.handle, action, data
            ).result()
            self.reply(200, body)
        except (ValueError, RecursionError) as e:
            self.reply(400, {"error": str(e)[:240]})
        except ModelAccessError as exc:
            self.reply(403, {"error": str(exc)})
        except FileNotFoundError:
            self.reply(
                503,
                {
                    "error": "Model or kit missing. Run drumform fetch to check the bundle."
                },
            )
        except Exception:
            traceback.print_exc()
            self.reply(
                500, {"error": "Render failed. Try another seed or restart the engine."}
            )
        finally:
            self.server.slots.release()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, args):
        super().__init__(("127.0.0.1", args.port), Handler)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.slots = BoundedSemaphore(6)
        self.connections = BoundedSemaphore(5)
        self.link = StudioLink(kit_folder().parent / "agents", self.server_port)
        self.worker = Worker(args)
        self.sweep = None

    def service_actions(self):
        if (
            self.worker.engine is not None
            and self.worker.args.idle
            and monotonic() - self.worker.used >= self.worker.args.idle
            and (self.sweep is None or self.sweep.done())
        ):
            self.sweep = self.pool.submit(self.worker.expire)

    def server_close(self):
        if hasattr(self, "link"):
            self.link.close()
        if hasattr(self, "pool"):
            self.pool.shutdown(wait=True, cancel_futures=True)
        super().server_close()


def launch(args):
    if not 1 <= args.port <= 65535 or args.threads < 1 or args.idle < 0:
        raise ValueError("Check port, thread count and idle time")
    with Server(args) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print("Drumform is listening at", address, flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
