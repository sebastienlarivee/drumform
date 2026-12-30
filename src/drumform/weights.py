"""Resolve a versioned model locally first. Never execute code from a model repo."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

from . import CLASSES, PREROLL, RATE

FILES = (
    "weights/body.safetensors",
    "weights/scales.safetensors",
    "potion/model.safetensors",
    "potion/tokenizer.json",
    "vocabulary.json",
    "weights/bridge.safetensors",
    "weights/conditioning.safetensors",
    "weights/filament.safetensors",
    "weights/intent.safetensors",
    "weights/lens.safetensors",
    "weights/needle.safetensors",
    "weights/stereo.safetensors",
    "weights/style.safetensors",
    "weights/tail.safetensors",
)
MANIFEST_SHA256 = "57c3e82ecb3e56b44e0e6459d99020658a84e6e034ca24eb8b8c315e0c556045"


class ModelAccessError(PermissionError):
    """The pinned Hub model needs read access."""


@dataclass(frozen=True)
class Release:
    repo_id: str
    revision: str
    digest: str = MANIFEST_SHA256

    def __post_init__(self):
        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("Pin a full 40-character Hub commit.")
        if not re.fullmatch(r"[a-f0-9]{64}", self.digest):
            raise ValueError("Expected the SHA-256 of manifest.json.")


# Never follow a moving branch. The manifest also pins the individual files.
DEFAULT_RELEASE = Release(
    "sebastienlarivee/drumform-v1",
    "82954d8879a22158f3d300ffc2cbf0b4523b1cc8",
)


def _fetch(release, offline):
    from huggingface_hub import constants, get_token, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    def complete(root):
        return all((root / name).is_file() for name in ("manifest.json", *FILES))

    def fetch(local, *, token=False):
        return Path(
            snapshot_download(
                repo_id=release.repo_id,
                revision=release.revision,
                allow_patterns=["manifest.json", *FILES],
                local_files_only=local,
                token=token,
            )
        )

    try:
        root = fetch(True)
        if complete(root):
            return root
    except LocalEntryNotFoundError:
        pass
    if offline:
        raise FileNotFoundError(
            "Incomplete model cache. Connect once or set DRUMFORM_MODEL_DIR."
        )
    # Try anonymously first. Only the pinned, private model can use a saved
    # Hub login, and only on the official endpoint.
    for authenticated in (False, True):
        if authenticated and (
            constants.ENDPOINT != "https://huggingface.co"
            or constants.HF_HUB_DISABLE_IMPLICIT_TOKEN
            or not get_token()
        ):
            break
        try:
            root = fetch(False, token=authenticated)
            # The Hub can return a partial cache after a failed online request.
            if complete(root):
                return root
            if authenticated or release != DEFAULT_RELEASE:
                raise FileNotFoundError(
                    "Incomplete model download. Check your connection and Hub access."
                )
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if release != DEFAULT_RELEASE or status not in (401, 403, 404):
                raise
    raise ModelAccessError(
        f"Cannot access {release.repo_id}. Sign in to Hugging Face with read "
        "access, or set DRUMFORM_MODEL_DIR to a complete local model."
    )


def _check(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file missing: {path}. Check DRUMFORM_MODEL_DIR or download the matching release."
        )
    if size is not None and path.stat().st_size != size:
        # A ZIP of a Git repository may include pointers instead of LFS data.
        with path.open("rb") as handle:
            if handle.read(96).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ):
                raise ValueError(
                    f"{path.name} is a Git LFS pointer. Run git lfs pull in the "
                    "model checkout or copy the complete model files."
                )
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(
            f"Checksum mismatch for {path.name}. Download a clean copy of the pinned release."
        )


def resolve(folder=None, *, release=None, offline=False):
    """A local override is authoritative, including when the directory is incomplete."""
    folder = folder or os.getenv("DRUMFORM_MODEL_DIR") or None
    if folder is None and release is None:
        # Editable installs and source archives can keep the two repositories
        # side by side. Never search arbitrary parent directories.
        here = Path(__file__).resolve()
        for repo in (here.parents[2], Path.cwd()):
            model = repo.parent / "drumform-v1"
            if (repo / "src/drumform/weights.py").is_file() and (
                model / "manifest.json"
            ).is_file():
                folder = model
                break
    release = release or DEFAULT_RELEASE
    if folder:
        root = Path(folder).expanduser().resolve()
    else:
        offline = offline or os.getenv("HF_HUB_OFFLINE", "").lower() in (
            "true",
            "1",
            "yes",
            "on",
        )
        root = _fetch(release, offline)
    path = root / "manifest.json"
    _check(path, release.digest)
    info = json.loads(path.read_bytes())
    if (
        info.get("format") != 2
        or info.get("architecture") != "tonal704"
        or info.get("rate") != RATE
        or info.get("preroll") != PREROLL
        or info.get("classes") != list(CLASSES)
        or info.get("step") != 64000
        or set(info["files"]) != set(FILES)
    ):
        raise ValueError("Incompatible Drumform release.")
    for name in FILES:
        entry = info["files"][name]
        _check(root / name, entry["sha256"], entry["size"])
    return root
