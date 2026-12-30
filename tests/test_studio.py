"""Local UI paths, preset portability and kit validation without model weights."""

import base64
import hashlib
import http.client
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from safetensors.numpy import save
import soundfile as sf

from drumform import CLASSES, RATE
from drumform.cli import parser
from drumform.engine import encode, Hit
from drumform.presets import read_preset, tagged, MAX_BYTES
from drumform.studio.server import Kits, Server, SERVICE
from drumform.weights import MANIFEST_SHA256


def fixture_hit(channels=2):
    samples = np.linspace(-0.125, 0.5, 101, dtype=np.float32)
    raw = encode(samples if channels == 1 else np.stack((samples, -samples), axis=1))
    return Hit(
        raw,
        dict(
            settings=dict(instrument="hat", seed=0, prompt="crépitement ☼"),
            digest=hashlib.sha256(raw).hexdigest(),
            model=MANIFEST_SHA256,
            proposal=dict(inputs={}),
        ),
    )


class Presets(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as tmp:
            for channels in (1, 2):
                h = fixture_hit(channels)
                wav = h.save(Path(tmp) / f"test-{channels}.wav", embed=True)
                raw = wav.read_bytes()
                self.assertEqual(len(raw), int.from_bytes(raw[4:8], "little") + 8)
                self.assertEqual(raw[8 : len(h.wav)], h.wav[8:])
                self.assertEqual(read_preset(wav), h.preset())
                expected, sr = sf.read(BytesIO(h.wav), dtype="int32")
                actual, rate = sf.read(wav, dtype="int32")
                self.assertEqual(rate, sr)
                self.assertEqual(sr, RATE)
                np.testing.assert_array_equal(expected, actual)
                plain = h.save(Path(tmp) / f"plain-{channels}.wav")
                self.assertEqual(plain.read_bytes(), h.wav)
                with self.assertRaisesRegex(ValueError, "No Drumform"):
                    read_preset(plain)
                with self.assertRaises(FileExistsError):
                    h.save(wav, embed=True)
                preset = Path(tmp) / "saved.json"
                preset.write_text(json.dumps(h.preset()), encoding="utf8")
                self.assertEqual(read_preset(preset), h.preset())

    def test_chunk_bounds(self):
        h = fixture_hit()
        valid = h.tagged_wav()
        with self.assertRaises(ValueError):
            tagged(h.wav, {"oversize": "x" * MAX_BYTES})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            for content in (
                valid[:-1],
                b"RIFF\xff\xff\xff\xffWAVE",
                b"null",
                b"{}",
                valid[: len(h.wav) + 4]
                + struct.pack("<I", 0xFFFFFFFF)
                + valid[len(h.wav) + 8 :],
                b"[" * 40000 + b"]" * 40000,
                b"\xff\xff",
            ):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    read_preset(path)

    def test_cli(self):
        p = parser()
        self.assertFalse(p.parse_args(["recall", "hit.wav", "out.wav"]).plain_wav)
        self.assertTrue(
            p.parse_args(
                ["render", "kick", "kick.wav", "--seed", "1", "--plain-wav"]
            ).plain_wav
        )


class LocalServer(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.args = parser().parse_args(
            [
                "--offline",
                "studio",
                "--port",
                "0",
                "--device",
                "cpu",
                "--kits",
                self.folder.name,
            ]
        )
        self.http = Server(self.args)
        self.addCleanup(self.http.server_close)
        self.thread = threading.Thread(
            target=self.http.serve_forever, args=(0.02,), daemon=True
        )
        self.thread.start()
        self.addCleanup(self.thread.join, 3)
        self.addCleanup(self.http.shutdown)
        self.port = self.http.server_port

    def call(self, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        base = {"Content-Type": "application/json", "X-Drumform": "studio-v1"}
        try:
            if body is None:
                conn.request("GET", path, headers=headers)
            else:
                if not isinstance(body, bytes):
                    body = json.dumps(body)
                conn.request("POST", path, body, base | headers)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_agents_require_opt_in_and_separate_origins(self):
        origin = f"http://127.0.0.1:{self.port}"
        link = self.http.link
        link.file = Path(self.folder.name) / "test.token"
        link.poll = 0
        poll = {"op": "poll", "window": "a" * 32}
        cmd = {"op": "state"}
        self.assertEqual(self.call("/api/agent", cmd)[0], 403)
        self.assertEqual(self.call("/api/editor", poll)[0], 403)
        self.assertEqual(
            self.call("/api/editor", poll, Origin="https://example.net")[0], 403
        )
        self.assertFalse(link.file.exists())
        self.assertEqual(self.call("/api/editor", poll, Origin=origin)[0], 200)
        key = {"X-Drumform-Key": link.file.read_text()}
        self.assertEqual(self.call("/api/agent", cmd, Origin=origin, **key)[0], 403)
        self.assertEqual(self.call("/api/agent", cmd)[0], 403)
        self.assertEqual(self.call("/api/agent", {"op": "unknown"}, **key)[0], 400)
        self.assertEqual(
            self.call("/api/editor", dict(poll, op="detach"), Origin=origin)[0], 200
        )
        self.assertFalse(link.file.exists())
        self.assertEqual(self.call("/api/agent", cmd, **key)[0], 403)
        self.assertIsNone(self.http.worker.engine)

    def test_local_assets_and_config(self):
        for file in (
            "",
            "studio.js",
            "agent.js",
            "controls.js",
            "locks.js",
            "envelope.js",
            "files.js",
            "audio.js",
            "library.js",
            "queue.js",
            "view.js",
            "studio.css",
            "cove.css",
            "cove.js",
            "edge.js",
            "manrope.woff2",
            "plex-mono.woff2",
            "mark.svg",
        ):
            status, body = self.call("/" + file)
            self.assertEqual(status, 200, file)
            self.assertGreater(len(body), 30, file)
            if file.endswith(".woff2"):
                self.assertTrue(body.startswith(b"wOF2"), file)
        self.assertEqual(self.call("/../engine.py")[0], 404)
        self.assertEqual(self.call("/api/status", Host="example.net")[0], 403)
        self.assertEqual(self.call("/api/config", Origin="https://example.net")[0], 403)
        data = json.loads(self.call("/api/config")[1])
        self.assertEqual(data["service"], SERVICE)
        self.assertEqual(data["device"], "cpu")
        self.assertEqual(set(data["details"]), set(CLASSES))
        self.assertIsNone(self.http.worker.engine)

    def test_invalid_requests(self):
        self.assertEqual(self.call("/api/stop", {}, Origin="null")[0], 403)
        self.assertEqual(
            self.call("/api/render", {}, **{"X-Drumform": "wrong"})[0], 403
        )
        self.assertEqual(
            self.call("/api/render", {}, **{"Content-Type": "text/plain"})[0], 403
        )
        for bad in (
            b"",
            b"-",
            b" " * 40000,
            [],
            {},
            {"settings": {"instrument": "hat", "seed": True}},
            {"settings": {"instrument": "hat", "seed": 0, "prompt": "\ud800"}},
            {"settings": {"instrument": "snare", "seed": 7}, "source": "file.wav"},
            {"settings": {"instrument": "snare", "seed": 7}, "kit": "../file"},
        ):
            self.assertEqual(self.call("/api/render", bad)[0], 400)
        self.assertEqual(
            self.call("/api/install", {"name": "bad", "file": "AQID"})[0], 400
        )
        self.assertIsNone(self.http.worker.engine)
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_private_model_sign_in_message(self):
        from drumform.weights import ModelAccessError

        message = "Sign in to Hugging Face with read access."
        with patch("drumform.engine.Engine", side_effect=ModelAccessError(message)):
            code, body = self.call("/api/render", {"settings": fixture_hit().settings})
        self.assertEqual(code, 403)
        self.assertEqual(json.loads(body)["error"], message)
        self.assertIsNone(self.http.worker.engine)

    def test_render_contract_and_idle_release(self):
        hit = fixture_hit()
        fake = MagicMock()
        fake.plan.return_value = dict(settings=hit.settings)
        fake.render.return_value = hit
        with patch("drumform.engine.Engine", return_value=fake) as load:
            req = dict(settings=hit.settings)
            plan = json.loads(self.call("/api/plan", req)[1])
            self.assertNotIn("audio", plan)
            code, body = self.call("/api/render", req)
            self.assertEqual(code, 200)
            packet = json.loads(body)
            self.assertEqual(base64.b64decode(packet["audio"]), hit.tagged_wav())
            self.assertEqual(packet["digest"], hit.digest)
            load.assert_called_once()
            self.http.worker.used -= 1000
            self.http.pool.submit(self.http.worker.expire).result()
            fake.clear.assert_called_once()
            self.assertIsNone(self.http.worker.engine)


class KitImport(unittest.TestCase):
    def test_model_binding_and_rescan(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "broken.safetensors").write_bytes(b"not a kit")
            kits = Kits(path)
            self.assertEqual(kits.scan(), [])
            meta = dict(method="tag-style-v1", base=MANIFEST_SHA256, instrument="hat")
            tensors = dict(
                delta=np.zeros(704, np.float32), style=np.zeros(64, np.float32)
            )

            def pack(items):
                return {
                    "name": "../my kit",
                    "file": base64.b64encode(save(items, metadata=meta)).decode(),
                }

            info = pack(tensors)
            result = kits.install(info)
            self.assertEqual(kits.install(info), result)
            self.assertEqual(len(result["kits"]), 1)
            key = result["selected"]
            kind, file = kits.choice(key, "hat")
            self.assertEqual(kind, "hat")
            self.assertEqual(file.parent, path)
            with self.assertRaises(ValueError):
                kits.choice(key, "clap")
            with self.assertRaises(ValueError):
                kits.install(pack(dict(tensors, extra=tensors["style"])))
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                kits.choice(key, "hat")
            self.assertEqual(kits.scan(), [])
