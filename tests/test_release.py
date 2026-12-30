import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from drumform import CLASSES
from drumform.weights import FILES, Release, resolve


def fixture(folder):
    files = {}
    for name in FILES:
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        data = name.encode()
        path.write_bytes(data)
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    packet = dict(
        format=2,
        architecture="tonal704",
        step=64000,
        rate=44100,
        preroll=256,
        classes=CLASSES,
        files=files,
    )
    data = json.dumps(packet).encode()
    (folder / "manifest.json").write_bytes(data)
    return Release("fixture/model", "1" * 40, hashlib.sha256(data).hexdigest())


@patch.dict(os.environ, {"DRUMFORM_MODEL_DIR": "", "HF_HUB_OFFLINE": "0"})
class ReleaseChecks(unittest.TestCase):
    def test_floating_revision(self):
        with self.assertRaises(ValueError):
            Release("fixture/model", "main")

    def test_cache_miss_then_offline(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("huggingface_hub.snapshot_download") as fetch,
        ):
            from huggingface_hub.errors import LocalEntryNotFoundError

            folder = Path(d)
            release = fixture(folder)
            fetch.side_effect = [LocalEntryNotFoundError("cold"), d, d]
            self.assertEqual(resolve(release=release), folder)
            self.assertEqual(resolve(release=release, offline=True), folder)
            args = [c.kwargs for c in fetch.call_args_list]
            self.assertEqual(
                [kw["local_files_only"] for kw in args], [True, False, True]
            )
            for kw in args:
                self.assertEqual(kw["revision"], release.revision)
                self.assertEqual(kw["allow_patterns"], ["manifest.json", *FILES])
                self.assertIs(kw["token"], False)

    def test_offline_miss(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("huggingface_hub.snapshot_download", return_value=d) as fetch,
        ):
            with self.assertRaises(FileNotFoundError):
                resolve(release=Release("fixture/model", "1" * 40), offline=True)
            fetch.assert_called_once()
            self.assertTrue(fetch.call_args.kwargs["local_files_only"])

    def test_git_lfs_pointer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            release = fixture(root)
            (root / FILES[0]).write_bytes(
                b"version https://git-lfs.github.com/spec/v1\noid sha256:fake\n"
            )
            with self.assertRaisesRegex(ValueError, "git lfs pull"):
                resolve(root, release=release, offline=True)

    def test_local_override_and_integrity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("huggingface_hub.snapshot_download") as fetch,
        ):
            root = Path(d)
            release = fixture(root)
            self.assertEqual(resolve(root, release=release), root)
            (root / FILES[0]).write_bytes(b"!" * len(FILES[0]))
            with self.assertRaisesRegex(ValueError, "Checksum"):
                resolve(root, release=release)
            (root / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                resolve(root, release=release)
            fetch.assert_not_called()


@unittest.skipUnless(
    os.environ.get("DRUMFORM_MODEL_DIR"),
    "Set DRUMFORM_MODEL_DIR for a real model check",
)
class LocalModel(unittest.TestCase):
    def test_offline_inference(self):
        import numpy as np
        import torch
        from drumform.core import Core

        torch.set_num_threads(2)
        model = Core(offline=True)
        self.assertEqual(sum(p.numel() for p in model.net.parameters()), 110038067)
        controls = np.zeros(12, dtype="f")
        with self.assertRaises(ValueError):
            model.draw("kick", -1)
        wave = model.render("kick", 1090, controls=controls)
        self.assertEqual(wave.shape, (32768,))
        self.assertTrue(np.isfinite(wave).all())
        self.assertAlmostEqual(float(wave @ wave), 1.0, delta=0.02)
