"""Make resources from the pinned iPlug2 template without editing its checkout."""
import plistlib
import struct
import sys
from pathlib import Path
from audio_host import prepare
from webview_mac import prepare_views

root = Path(__file__).resolve().parents[1]
desktop = root.parent / "desktop"
source = Path(sys.argv[1]) / "Examples/IPlugWebUI/resources"
dest = Path(sys.argv[2]) / "resources"
dest.mkdir(exist_ok=True, parents=True)
name = "DrumformStudio"
maker = "Sebastien Larivee"


def update(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


prepare(Path(sys.argv[1]), dest.parent, update)
if sys.platform == "darwin":
    prepare_views(Path(sys.argv[1]), dest.parent, update)

for item in ("resource.h", "main.rc", "main.rc_mac_dlg", "main.rc_mac_menu", "IPlugWebUI-macOS-MainMenu.xib"):
    text = (source / item).read_text(encoding="utf-8")
    for before, after in {
        "IPlugWebUI": name, "AcmeInc": maker, "2020 Acme Inc": "2027 " + maker,
        "0.0.1": "1.0.0" if item == "main.rc" else "0.0.1",
        "0,0,1,0": "1,0,0,0", 'CAPTION "DrumformStudio"': 'CAPTION "Drumform Studio"'
    }.items():
        text = text.replace(before,after)
    update(dest / item.replace("IPlugWebUI",name), text.encode("utf-8"))

for fmt, kind in (("AU","audiounit"), ("VST3","vst3"), ("macOS","app")):
    meta = {
        "CFBundleExecutable": name, "CFBundleName": name, "CFBundleDisplayName": "Drumform Studio",
        "CFBundleIdentifier": f"com.sebastienlarivee.{kind}.{name}", "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundlePackageType": "APPL" if fmt == "macOS" else "BNDL",
        "CFBundleShortVersionString": "1.0.0", "CFBundleVersion": "1.0.0",
        "CFBundleSignature": "????", "CFBundleDevelopmentRegion": "en", "LSMinimumSystemVersion": "13.3",
        "NSHighResolutionCapable": True, "NSHumanReadableCopyright": "Copyright 2027 " + maker,
    }
    if fmt == "macOS":
        meta.update(CFBundleIconFile=name+".icns", NSMainNibFile=name+"-macOS-MainMenu",
                    NSPrincipalClass="SWELLApplication", LSApplicationCategoryType="public.app-category.music")
    if fmt == "AU":
        meta.update(AudioComponents=[dict(description="Drumform Studio", factoryFunction=name+"_Factory",
            manufacturer="SLrv", name=maker + ": Drumform Studio", type="aumu", subtype="DfS1", version=65536)])
    update(dest / f"{name}-{fmt}-Info.plist", plistlib.dumps(meta))

update(dest / (name + ".ico"), (desktop/"drumform.ico").read_bytes())
png = (desktop/"drumform.png").read_bytes()
assert struct.unpack(">II", png[16:24]) == (256, 256)
update(dest / (name + ".icns"), struct.pack(">4sI4sI", b"icns", len(png)+16, b"ic08", len(png)+8) + png)
