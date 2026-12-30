"""Opt-in editor link for the local stdio adapter.

The renderer holds one long poll. Never occupy the inference thread with it.
There is one editor, one pending request at most, and no saved command log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import secrets
import tempfile
from threading import Condition
from time import monotonic, time


@dataclass
class Request:
    data: dict
    deadline: float
    id: str = field(default_factory=lambda: secrets.token_hex(12))
    sent: bool = False
    answer: dict | None = None


class StudioLink:
    def __init__(self, folder: Path, port: int, *, poll=12, timeout=40):
        self.file = folder / f"studio-{port}.token"
        self.poll = poll
        self.timeout = timeout
        self.cv = Condition()
        self.owner = self.secret = ""
        self.last = 0.0
        self.pending: Request | None = None
        self.closed = False

    def _attach(self, owner):
        token = secrets.token_hex(32)
        self.file.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.file.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(token.encode("ascii"))
        try:
            os.replace(tmp, self.file)
        finally:
            tmp.unlink(missing_ok=True)
        self.owner, self.secret = owner, token

    def _detach(self):
        self.owner = self.secret = ""
        if self.pending:
            self.pending.answer = {
                "error": "Studio disconnected. Check the current take."
            }
            self.pending = None
        self.cv.notify_all()
        try:
            self.file.unlink(missing_ok=True)
        except OSError:
            pass  # The old key is invalid even if the file could not be removed.

    def close(self):
        with self.cv:
            self.closed = True
            if self.owner:
                self._detach()

    def _expire(self):
        if self.owner and monotonic() - self.last > self.poll + 6 and not self.pending:
            self._detach()

    def receive(self, data):
        """Browser side. Commands go only to the window which connected."""
        owner, action = data.get("window"), data.get("op")
        if not isinstance(owner, str) or not (24 <= len(owner) <= 64):
            raise ValueError("Invalid window")
        with self.cv:
            if self.closed:
                return {"closed": True}
            self._expire()
            if action == "detach":
                if owner == self.owner:
                    self._detach()
                return {}
            if action != "poll":
                raise ValueError("Unknown link operation")
            if self.owner and self.owner != owner:
                return {
                    "error": "Another window is sharing. Turn off local agents there first."
                }
            if not self.owner:
                if data.get("reply"):
                    return {"closed": True}
                self._attach(owner)
            self.last = monotonic()
            reply, request = data.get("reply"), self.pending
            if (
                isinstance(reply, dict)
                and request
                and request.sent
                and reply.get("id") == request.id
            ):
                request.answer = reply
                self.pending = None
                self.cv.notify_all()
            until = monotonic() + self.poll
            while self.owner == owner and not self.closed:
                req = self.pending
                now = monotonic()
                if req and not req.sent and now < req.deadline:
                    req.sent = True
                    return {
                        "id": req.id,
                        "data": req.data,
                        "expires": int((time() + req.deadline - now) * 1000),
                    }
                if now >= until:
                    return {}
                self.cv.wait(until - now)
            return {"closed": True}

    def call(self, token, data):
        """Agent side. Fail explicitly instead of queuing stale edits."""
        with self.cv:
            self._expire()
            if not self.secret or not secrets.compare_digest(
                self.secret.encode(), token.encode()
            ):
                raise PermissionError
            if self.pending:
                return {
                    "error": "Studio is handling another agent command. Read state and try again."
                }
            if data.get("op") not in {
                "state",
                "take",
                "present",
                "play",
                "stop",
                "star",
                "select",
                "locks",
            }:
                raise ValueError("Unsupported Studio command")
            req = Request(data, monotonic() + self.timeout)
            self.pending = req
            self.cv.notify_all()
            self.cv.wait_for(lambda: req.answer is not None, timeout=self.timeout)
            if self.pending is req:
                self.pending = None
            return req.answer or {
                "error": "No reply. Read Studio state before retrying."
            }
