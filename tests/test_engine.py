"""Optional integration tests. Use DRUMFORM_MODEL_DIR to opt in locally."""

from io import BytesIO
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from drumform import CLASSES, Engine, RATE, starter


@unittest.skipUnless(
    os.environ.get("DRUMFORM_MODEL_DIR"),
    "Set DRUMFORM_MODEL_DIR to check the complete bundle",
)
class ModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(
            device=os.getenv("DRUMFORM_TEST_DEVICE", "cpu"), offline=True, threads=1
        )

    def test_prompts(self):
        e = self.engine
        for instrument in CLASSES:
            req = starter(instrument)
            plan = e.plan(**req)
            self.assertEqual(plan, e.handle(req, False))
            self.assertEqual(len(plan["proposal"]["inputs"]), 11)
            self.assertNotIn("audio", plan)
            json.dumps(plan, allow_nan=False)
        conga = e.plan("perc", 450, "conga")
        self.assertEqual(conga["interpretation"]["register"], "conga")
        locked = conga["proposal"]["inputs"]
        other = e.plan("perc", 450, "bongo", frozen=locked)
        self.assertEqual(locked, other["proposal"]["inputs"])
        edited = e.plan("perc", 450, "bongo", frozen=locked, knobs={"air": 1.5})
        self.assertEqual(edited["proposal"]["inputs"], dict(locked, air=1.5))
        neutral = e.plan("kick", 425, "")
        for changes in (dict(suggest=0), dict(amount=0)):
            x = e.plan("kick", 425, "heavy warehouse techno", **changes)
            self.assertEqual(x["proposal"]["inputs"], neutral["proposal"]["inputs"])

    def test_soft_attack_prompts(self):
        e = self.engine
        for key in ("kick", "perc"):
            locked = e.plan(key, 450)["proposal"]["inputs"]
            for phrase in ("pillowy attack", "padded", "not clicky"):
                with self.subTest(instrument=key, prompt=phrase):
                    p = e.plan(key, 450, phrase, frozen=locked)
                    self.assertEqual(p["proposal"]["inputs"], locked)
                    self.assertTrue(p["interpretation"]["matched"])
                    self.assertTrue(
                        any(
                            "soft, smooth and clean" in note
                            for note in p["interpretation"]["notes"]
                        )
                    )
                    json.dumps(p, allow_nan=False)

    def test_seed_cache_is_private_and_reusable(self):
        e = self.engine
        e.clear()
        req = starter("perc")
        first = e.plan(**req)
        with patch.object(
            e.prior.net, "forward", side_effect=AssertionError("Drew twice")
        ):
            _, rows = e.prior.propose("perc", [req["seed"]])
            rows.fill(99)
            moved = e.plan(**req, tone={"air": 1.5})
            self.assertEqual(first["proposal"], moved["proposal"])
        e.clear()
        with patch.object(e.prior.net, "forward", wraps=e.prior.net.forward) as model:
            self.assertEqual(first, e.plan(**req))
            model.assert_called()
        a = e.plan("kick", 50, hz=62)
        b = e.plan("kick", 50, hz=92)
        self.assertNotEqual(
            a["proposal"]["inputs"]["pitch"], b["proposal"]["inputs"]["pitch"]
        )

    def test_live_controls_and_recall(self):
        e = self.engine
        e.clear()
        first = e.render(**starter("kick"))
        preset = json.loads(json.dumps(first.preset(), allow_nan=False))
        fmt = sf.info(BytesIO(first.wav))
        self.assertEqual(
            (fmt.samplerate, fmt.channels, fmt.frames, fmt.subtype),
            (RATE, 2, 2 * RATE, "PCM_24"),
        )
        with patch.object(
            e.core, "draw", side_effect=AssertionError("Unexpected regeneration")
        ):
            again = e.recall(preset)
            self.assertEqual(again.wav, first.wav)
            self.assertEqual(
                again.info["meta"]["steps"], dict(generated=False, finished=False)
            )
            # The three fine controls operate after the neural prefix.
            changed = e.render(
                **dict(
                    first.settings,
                    semitones=3,
                    keep_envelope=True,
                    timing={"decay": 10},
                    tone={"bass": -1},
                )
            )
            self.assertNotEqual(changed.digest, first.digest)
            self.assertEqual(
                changed.info["meta"]["steps"], dict(generated=False, finished=False)
            )
            stored = json.loads(json.dumps(changed.preset(), allow_nan=False))
            self.assertEqual(e.recall(stored).wav, changed.wav)
            mono = e.render(**dict(first.settings, width=0))
            self.assertEqual(sf.info(BytesIO(mono.wav)).channels, 1)
            self.assertEqual(
                mono.info["meta"]["steps"], dict(generated=False, finished=True)
            )
            self.assertEqual(e.recall(preset).wav, first.wav)
        with self.assertRaises(ValueError):
            e.recall(dict(preset, model="incompatible"))

    def test_cymbal_and_text_at_fixed_controls(self):
        e = self.engine
        first = e.render(**starter("cymbal"))
        frozen = first.info["proposal"]["inputs"]
        other = e.render(
            **dict(first.settings, prompt="bright metallic hiss", frozen=frozen)
        )
        self.assertEqual(other.info["proposal"]["inputs"], frozen)
        self.assertNotEqual(other.digest, first.digest)
        for hit in (first, other):
            audio, sr = sf.read(BytesIO(hit.wav), always_2d=True)
            self.assertTrue(np.isfinite(audio).all())
            self.assertLess(np.max(np.abs(audio)), 1.0)
            self.assertTrue(2 * sr <= len(audio) <= 6 * sr)
            self.assertEqual(sr, RATE)
            self.assertEqual(audio.shape[1], 2)
            self.assertAlmostEqual(
                hit.settings["width"], hit.info["measured"]["width"], delta=0.00002
            )
