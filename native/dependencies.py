"""Fetch the sources for native builds, pinned independently of the Python engine."""

import argparse
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
ENGINE = "be41cdb99e538b4ed94371ca4a94291d1a84704a"
SDK = "3cdf9ca5d1f5b1b21e0a86832aa4abe55607bd96"


def git(*args):
    subprocess.run(["git", "-c", "core.longpaths=true", *args], check=True)


def repo(directory, slug, tag, commit, modules):
    if not directory.exists():
        git("clone", "--depth", "1", "--branch", tag, f"https://github.com/{slug}.git", directory)
    revision = subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True)
    if revision.strip() != commit:
        raise SystemExit(f"Expected {directory} at {commit}. Use a fresh dependency directory.")
    git("-C", directory, "submodule", "update", "--init", "--depth", "1", "--jobs", "4", *modules)


def prepare(engine, sdk):
    repo(engine, "betweentwomidnights/drumform.cpp", "v0.2.0", ENGINE, ["ggml", "plugin/vendor/iPlug2"])
    repo(sdk, "steinbergmedia/vst3sdk", "v3.8.1_build_84", SDK, ["base", "pluginterfaces", "public.sdk", "cmake"])
    # iPlug2 looks for a specific SDK layout. Leave its placeholder README intact.
    folder = engine / "plugin/vendor/iPlug2/Dependencies/IPlug/VST3_SDK"
    for part in ["base", "pluginterfaces", "public.sdk/source"]:
        source = sdk / part
        target = folder / part
        if not target.exists():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=HERE / ".deps/drumform.cpp")
    parser.add_argument("--sdk", type=Path, default=HERE / ".deps/vst3sdk")
    args = parser.parse_args()
    prepare(args.engine, args.sdk)
