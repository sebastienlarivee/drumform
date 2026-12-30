"""Fast tests. These use generated signals and never need a model download."""

from hashlib import sha256
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from drumform import CLASSES, RATE, PREROLL, starter
from drumform.dsp import basis_anchor
from drumform.cli import parser, _request
from drumform.engine import Engine, Hit, encode
from drumform.finish import tuning
from drumform.prompts import settings as config
from drumform.prompts.language import parse
from drumform.weights import MANIFEST_SHA256


class Requests(unittest.TestCase):
    def test_generation_requests(self):
        args = parser().parse_args(["render", "kick", "take.wav", "--knob", "air=1.5"])
        cfg = config.settings(_request(args))
        expected = config.settings(
            dict(instrument="kick", seed=1090, knobs={"air": 1.5})
        )
        self.assertEqual(cfg, expected)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            parser().parse_args(["edit", "kick", "input.wav", "take.wav"])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(hasattr(Engine, "edit"))
        for invalid in ("source", "audio", "reference"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config.settings(dict(cfg, **{invalid: "input.wav"}))

    def test_defaults_and_round_trip(self):
        for key in CLASSES:
            with self.subTest(key=key):
                defaults = config.settings(starter(key))
                self.assertEqual(
                    config.settings(json.loads(json.dumps(defaults))), defaults
                )
                self.assertEqual(defaults["instrument"], key)
                self.assertEqual(defaults["detail"], config.DETAILS[key][0])
        self.assertEqual(
            config.settings(dict(instrument="kick", seed=0, style_seed=5))["styleSeed"],
            5,
        )

    def test_invalid_requests(self):
        base = dict(instrument="kick", seed=17)
        for bad in [
            {"seed": -1},
            {"seed": True},
            {"seed": 2**31},
            {"seed": 1.1},
            {"prompt": "?" * 241},
            {"instrument": "tom"},
            {"detail": "filament"},
            {"tail": "natural"},
            {"width": 0.002},
            {"width": float("nan")},
            {"semitones": 13},
            {"hz": 60, "semitones": 1},
            {"hz": 60, "knobs": {"pitch": 0}},
            {"knobs": {"boom": 0}},
            {"knobs": {"air": float("inf")}},
            {"knobs": {"width": 0}},
            {"timing": {"body": 101}},
            {"tone": {"air": 13}},
            {"frozen": {"pitch": 1}},
            {"style_seed": 0, "styleSeed": 1},
            {"pin": {}},
            {"linked": True},
            {"amount": 1.61},
            {"keep_envelope": 1},
            {"engine": "32k"},
            {"unused": True},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config.settings(dict(base, **bad))

    def test_phrase(self):
        cues = parse("cymbal", "dry ride without a crash", contextual=True).cues
        self.assertTrue(any(c.name == "ride" and c.magnitude > 0 for c in cues))
        self.assertTrue(any(c.name == "crash" and c.magnitude < 0 for c in cues))
        self.assertEqual(parse("snare", "TR-909").cues[0].kind, "machine")

    def test_fine_time_order(self):
        base = dict(times=dict(attack=10, body=14, decay=100), levels={})
        edits, hits = config.fine_edits(
            dict(pin=None, timing={"attack": 100, "decay": 100}, tone={}), base, 120
        )
        self.assertEqual(edits["times"], dict(attack=20, body=20, decay=120))
        self.assertEqual(hits, ["body", "decay"])


class Files(unittest.TestCase):
    def test_rate_identity_and_pitch(self):
        s = np.arange(RATE) / RATE
        v = 0.2 * np.sin(2 * np.pi * 100 * s)
        y, info = tuning.transpose(v, 0)
        self.assertTrue(np.array_equal(y, v))
        self.assertEqual(info.ratio, 1.0)
        y, info = tuning.transpose(v, 12)
        self.assertEqual(info.origin, PREROLL)
        self.assertLess(abs(len(y) - PREROLL - (len(v) - PREROLL) / 2), 1.0)
        hz = np.argmax(abs(np.fft.rfft(y, n=RATE)))
        self.assertAlmostEqual(hz, 200, delta=1)

    def test_no_overwrite(self):
        data = encode(np.linspace(-0.5, 0.5, 128))
        r = Hit(data, dict(model=MANIFEST_SHA256, digest=sha256(data).hexdigest()))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hit.wav"
            r.save(path)
            with self.assertRaises(FileExistsError):
                r.save(path)
            self.assertEqual(path.read_bytes(), data)
            with self.assertRaises(ValueError):
                r.save(Path(d) / "hit.mp3")
        with self.assertRaises(ValueError):
            r.preset()

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d, patch.object(basis_anchor, "DIM", 4):
            file = Path(d) / "test.safetensors"
            arrays = (np.eye(4), np.eye(4), np.arange(4, dtype=float))
            basis_anchor.save(file, "a", arrays)
            self.assertIsNone(basis_anchor.cached(file, "b"))
            for x, y in zip(arrays, basis_anchor.cached(file, "a"), strict=True):
                np.testing.assert_array_equal(x, y)
            with file.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\x01")
            self.assertIsNone(basis_anchor.cached(file, "a"))
            file.write_bytes(b"interrupted")
            self.assertIsNone(basis_anchor.cached(file, "a"))
