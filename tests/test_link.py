"""The opt-in Studio link needs neither model weights nor a browser."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from drumform.studio.link import StudioLink


class LinkTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.pool.shutdown)
        self.link = StudioLink(Path(folder.name), 3456, poll=0, timeout=3)
        self.addCleanup(self.link.close)
        self.owner = "A" * 32
        self.link.receive({"op": "poll", "window": self.owner})
        self.secret = self.link.file.read_text()

    def call(self):
        task = self.pool.submit(self.link.call, self.secret, {"op": "state"})
        with self.link.cv:
            self.assertTrue(
                self.link.cv.wait_for(lambda: self.link.pending is not None, timeout=2)
            )
        return task

    def poll(self, reply=None):
        return self.link.receive({"op": "poll", "window": self.owner, "reply": reply})

    def test_only_owner_can_see_command_and_reply(self):
        if os.name != "nt":
            self.assertEqual(self.link.file.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(PermissionError):
            self.link.call("wrong", {"op": "state"})
        task = self.call()
        self.assertIn("error", self.link.receive({"op": "poll", "window": "B" * 32}))
        self.assertIn("error", self.link.call(self.secret, {"op": "take"}))
        msg = self.poll()
        self.assertEqual(msg["data"], {"op": "state"})
        self.assertEqual(self.poll({"id": "wrong"}), {})
        self.assertFalse(task.done())
        answer = {"id": msg["id"], "result": {"ok": True}}
        self.poll(answer)
        self.assertEqual(task.result(timeout=1), answer)
        self.assertIsNone(self.link.pending)

    def test_expired_commands_never_delivered(self):
        self.link.timeout = 0
        self.assertIn("error", self.link.call(self.secret, {"op": "state"}))
        self.assertEqual(self.poll(), {})
        self.link.last -= 20
        with self.assertRaises(PermissionError):
            self.link.call(self.secret, {"op": "play"})
        self.assertFalse(self.link.file.exists())

    def test_disconnect_and_close_cancel_pending(self):
        task = self.call()
        self.link.receive({"op": "detach", "window": self.owner})
        self.assertIn("error", task.result(timeout=1))
        self.assertFalse(self.link.file.exists())
        self.assertEqual(self.poll({"id": "old"}), {"closed": True})
        self.poll()
        self.assertNotEqual(self.secret, self.link.file.read_text())
        with self.assertRaises(PermissionError):
            self.link.call(self.secret, {"op": "play"})
        self.secret = self.link.file.read_text()
        task = self.call()
        self.link.close()
        self.assertIn("error", task.result(timeout=1))
        self.assertFalse(self.link.file.exists())
        self.assertEqual(self.poll(), {"closed": True})

    def test_invalid_requests(self):
        with self.assertRaises(ValueError):
            self.link.receive({"window": "bad", "op": "poll"})
        with self.assertRaises(ValueError):
            self.link.call(self.secret, {"op": "delete"})
