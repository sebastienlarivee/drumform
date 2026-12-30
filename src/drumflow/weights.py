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


# Set this once the exact public snapshot exists. No floating branch fallback.
DEFAULT_RELEASE: Release | None = None


def _fetch(release, offline):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def fetch(local):
        return Path(
            snapshot_download(
                repo_id=release.repo_id,
                revision=release.revision,
                allow_patterns=["manifest.json", *FILES],
                local_files_only=local,
                token=False,
            )
        )

    try:
        root = fetch(True)
        if all((root / name).is_file() for name in ("manifest.json", *FILES)):
            return root
    except LocalEntryNotFoundError:
        pass
    if offline:
        raise FileNotFoundError(
            "Incomplete model cache. Connect once or set DRUMFLOW_MODEL_DIR."
        )
    return fetch(False)


def _check(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file missing: {path}. Check DRUMFLOW_MODEL_DIR or download the matching release."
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
    release = release or DEFAULT_RELEASE
    folder = folder or os.getenv("DRUMFLOW_MODEL_DIR") or None
    if folder is None and release is None:
        # Editable installs and source archives can keep the two repositories
        # side by side. Never search arbitrary parent directories.
        here = Path(__file__).resolve()
        for repo in (here.parents[2], Path.cwd()):
            model = repo.parent / "drumflow-v1"
            if (repo / "src/drumflow/weights.py").is_file() and (
                model / "manifest.json"
            ).is_file():
                folder = model
                break
    if folder:
        root = Path(folder).expanduser().resolve()
    elif release:
        offline = offline or os.getenv("HF_HUB_OFFLINE", "").lower() in (
            "true",
            "1",
            "yes",
            "on",
        )
        root = _fetch(release, offline)
    else:
        raise FileNotFoundError(
            "No public snapshot is pinned yet. Place drumflow-v1 beside the source repo, set DRUMFLOW_MODEL_DIR or pass --model-dir."
        )
    path = root / "manifest.json"
    _check(path, release.digest if release else MANIFEST_SHA256)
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
        raise ValueError("Incompatible Drumflow release.")
    for name in FILES:
        entry = info["files"][name]
        _check(root / name, entry["sha256"], entry["size"])
    return root
