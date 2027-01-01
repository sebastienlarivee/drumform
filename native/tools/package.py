"""Assemble redistributable files and notices from the exact native build inputs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

here = Path(__file__).resolve().parents[1]
root = here.parent
name = "DrumformStudio"


def read(path):
    return path.read_text(encoding="utf-8-sig").strip()


def verify_binary(path, args):
    """Keep local build directories out of publicly distributed diagnostics."""
    data = path.read_bytes().lower()
    for folder in (root, args.engine, args.sdk, args.build):
        absolute = folder.resolve()
        for prefix in (str(absolute).lower(), absolute.as_posix().lower()):
            if prefix.encode() in data or prefix.encode("utf-16le") in data:
                raise ValueError(f"Embedded build path in {path.name}. Check source path trimming.")


def notices(args):
    engine = args.engine
    iplug = engine / "plugin/vendor/iPlug2"
    web = root / "src/drumform/studio/web"
    mit = read(root / "LICENSE")
    def credit(copyright):
        return "MIT License\n\n" + copyright + "\n\nPermission is hereby granted" + mit.split("Permission is hereby granted",1)[1]

    items = {
        "Drumform Studio and Drumform v1 · https://github.com/sebastienlarivee/drumform": mit,
        "drumform.cpp · https://github.com/betweentwomidnights/drumform.cpp": read(engine/"LICENSE"),
        "ggml": read(engine/"ggml/LICENSE"),
        "pocketfft": read(engine/"third_party/pocketfft/LICENSE.md"),
        "NumPy random generator tables": read(engine/"releases/licenses/NumPy.txt"),
        "iPlug2, including app host adapted for output-only use": read(iplug/"LICENSE.txt"),
        "iPlug2 WebView": read(iplug/"IPlug/Extras/WebView/LICENSE.txt"),
        "Cockos WDL": read(iplug/"WDL/heapbuf.h").split("*/",1)[0][2:].strip(),
        "RtAudio": read(iplug/"Dependencies/IPlug/RTAudio/LICENSE"),
        "RtMidi": "RtMidi: realtime" + read(iplug/"Dependencies/IPlug/RTMidi/RtMidi.h").split("RtMidi: realtime",1)[1].split("*/",1)[0].rstrip(),
        "VST3 SDK": read(args.sdk/"LICENSE.txt"),
        "JSON for Modern C++": credit("Copyright (c) 2013-2026 Niels Lohmann <https://nlohmann.me>"),
        "Manrope": read(web/"manrope-LICENSE.txt"),
        "IBM Plex Mono": read(web/"plex-mono-LICENSE.txt"),
        "Separate model download · Potion Base 8M by MinishLab (Model2Vec)":
            "Stephan Tulkens and Thomas van Dongen, Model2Vec (2024).\n"
            "https://doi.org/10.5281/zenodo.17270888\n\n" +
            credit("Copyright (c) 2024 Thomas van Dongen"),
    }
    if args.platform == "win":
        deps = args.build/"_deps"
        items.update({
            "Microsoft WebView2 SDK": read(deps/"webview2/LICENSE.txt"),
            "WebView2 notices": read(deps/"webview2/NOTICE.txt"),
            "Microsoft WIL": read(deps/"wil-src/LICENSE"),
            "WIL notices": read(deps/"wil-src/ThirdPartyNotices.txt"),
        })
    else:
        items["Cockos SWELL"] = read(iplug/"WDL/swell/swell.cpp").split("*/",1)[0][2:].strip()
    return "\n\n".join(f"{title}\n{'='*len(title)}\n\n{body}" for title,body in items.items()) + "\n"


def bundle(args):
    windows = args.platform == "win"
    suffix = "Windows-x64" if windows else "macOS-arm64"
    folder = args.dist / f"{name}-{suffix}"
    folder.mkdir(exist_ok=False, parents=True)
    contents = args.build / "out"
    (folder/"Licenses.txt").write_text(notices(args),encoding="utf-8")
    guide = read(here / "packaging" / ("Windows.txt" if windows else "Mac.txt"))
    guide += "\n\n" + read(here / "packaging" / "Using Studio.txt") + "\n"
    (folder/"Start here.txt").write_text(guide,encoding="utf-8")
    archive = folder.with_suffix(".zip")
    if windows:
        verify_binary(contents / (name+".exe"), args)
        shutil.copy2(contents / (name+".exe"), folder / (name+".exe"))
        module = Path(name+".vst3")/"Contents/x86_64-win"/(name+".vst3")
        verify_binary(contents / module, args)
        (folder/module).parent.mkdir(parents=True)
        shutil.copy2(contents/module,folder/module)
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as out:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    out.write(path,path.relative_to(folder.parent))
        print(f"Portable build ready at {archive}. Use the NSIS script for the installer.")
    else:
        for ext in (".app",".component",".vst3"):
            target = folder / (name+ext)
            verify_binary(contents / target.name / "Contents/MacOS" / name, args)
            subprocess.run(["ditto",contents/target.name,target],check=True)
            subprocess.run(["codesign","--verify","--strict",target],check=True)
        subprocess.run(["ditto","-c","-k","--keepParent",folder,archive],check=True)
        subprocess.run(["bash",here/"packaging/mac.sh",folder],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",type=Path,required=True)
    parser.add_argument("--engine",type=Path,default=here/".deps/drumform.cpp")
    parser.add_argument("--sdk",type=Path,default=here/".deps/vst3sdk")
    parser.add_argument("--dist",type=Path,required=True)
    parser.add_argument("--platform",choices=["win","mac"],default="mac" if sys.platform=="darwin" else "win")
    bundle(parser.parse_args())
