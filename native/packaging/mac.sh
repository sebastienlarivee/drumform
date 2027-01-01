#!/bin/bash
# Package already signed bundles. Staging is unique per invocation.
set -euo pipefail
dir="$(cd "$1" && pwd)"
dest="$dir.pkg"
stage="$(mktemp -d "$(dirname "$dir")/pkg-staging-XXXXXX")"
src="$(cd "$(dirname "$0")" && pwd)"
name=DrumformStudio
prefix=com.sebastienlarivee.drumformstudio

component() {
  local ext="$1" location="$2"
  local payload="$stage/$ext"
  mkdir -p "$payload"
  ditto "$dir/$name.$ext" "$payload/$name.$ext"
  pkgbuild --analyze --root "$payload" "$stage/$ext.plist"
  # pkgbuild sometimes treats the VST3 bundle as plain files.
  python3 - "$stage/$ext.plist" <<'PY'
from pathlib import Path
import plistlib, sys
path = Path(sys.argv[1])
items = plistlib.loads(path.read_bytes())
for item in items:
    item["BundleIsRelocatable"] = False
path.write_bytes(plistlib.dumps(items))
PY
  pkgbuild --root "$payload" --component-plist "$stage/$ext.plist" --identifier "$prefix.$ext" \
    --version 1.0.0 --install-location "$location" "$stage/$ext.pkg"
}

component app /Applications
component vst3 /Library/Audio/Plug-Ins/VST3
component component /Library/Audio/Plug-Ins/Components
mkdir "$stage/info"
cp "$dir/"*.txt "$stage/info/"
pkgbuild --root "$stage/info" --identifier "$prefix.info" --version 1.0.0 \
  --install-location "/Library/Application Support/Drumform/Documentation" "$stage/info.pkg"
productbuild --distribution "$src/distribution.xml" --package-path "$stage" "$dest"
# Check installer choices and payloads without installing on the build runner.
pkgutil --expand "$dest" "$stage/expanded"
installer -showChoicesXML -pkg "$dest" -target / > "$stage/choices.plist"
plutil -lint "$stage/choices.plist"
for ext in app component vst3; do
  pkgutil --payload-files "$stage/$ext.pkg" > "$stage/$ext-files.txt"
  grep -F "DrumformStudio.$ext/Contents/MacOS/DrumformStudio" "$stage/$ext-files.txt"
done
