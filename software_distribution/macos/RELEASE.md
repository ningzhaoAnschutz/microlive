# MicroLive for macOS (Apple Silicon `arm64`) Release Guide

Builds, audits, signs, notarizes, and verifies `MicroLive-<version>-macOS-arm64.dmg` using **PyInstaller `--onedir`** with built-in Apple Silicon **MPS** GPU acceleration.

## 1. One-Time Prerequisites

- Native Apple Silicon Mac (`uname -m` == `arm64`) with Xcode Command Line Tools (`xcode-select --install`).
- Clean Python 3.10 build environment (separate from your dev env):
  ```bash
  conda create -n microlive_dist python=3.10 pip -y
  conda activate microlive_dist
  pip install -r software_distribution/shared/desktop-requirements-macos.txt
  pip install --no-deps -e .
  ```
- Existing Apple **Developer ID Application** certificate in your `login` keychain (`security find-identity -v -p codesigning`) and stored `notarytool` profile (`xcrun notarytool store-credentials "microlive-notary" ...` or reuse your existing profile name via gitignored `software_distribution/local_signing.env`).

## 2. Build & Audit `MicroLive.app`

```bash
software_distribution/macos/build_macos.sh --python "$(conda info --base)/envs/microlive_dist/bin/python"
```

Outputs `software_distribution/macos/build/arm64/dist/MicroLive.app` and runs `audit_bundle.py` (Info.plist, assets, `arm64` slice check, `otool -L` host-link audit, `--version`, `--verify-runtime`, and 12-tab `--verify-ui` into `artifacts/mac-verify-ui-<version>/`).

## 3. Sign, Notarize & Package `.dmg`

```bash
# Signed & notarized production DMG (reads defaults from gitignored local_signing.env)
software_distribution/macos/sign_and_notarize_macos.sh \
  --app software_distribution/macos/build/arm64/dist/MicroLive.app \
  --identity "Developer ID Application: <Your Name> (<TEAM_ID>)" \
  --notary-profile "<your-notary-profile>"

# Local unsigned/ad-hoc smoke test only:
# software_distribution/macos/sign_and_notarize_macos.sh --app ... --ad-hoc
```

Outputs (gitignored):
- `software_distribution/macos/dist/arm64/MicroLive-<version>-macOS-arm64.dmg`
- `software_distribution/macos/dist/arm64/MicroLive-<version>-macOS-arm64-SHA256SUMS.txt`

## 4. Clean-Mac Verification Before Uploading

```bash
DMG="software_distribution/macos/dist/arm64/MicroLive-<version>-macOS-arm64.dmg"
MNT="$(mktemp -d /tmp/microlive-dmg.XXXXXX)"
DEST="$(mktemp -d /tmp/microlive-install.XXXXXX)"
hdiutil attach "$DMG" -nobrowse -readonly -mountpoint "$MNT"
ditto "$MNT/MicroLive.app" "$DEST/MicroLive.app"
hdiutil detach "$MNT"
codesign --verify --deep --strict --verbose=2 "$DEST/MicroLive.app"
spctl --assess --type exec --verbose=4 "$DEST/MicroLive.app"
"$DEST/MicroLive.app/Contents/MacOS/MicroLive" --verify-runtime
"$DEST/MicroLive.app/Contents/MacOS/MicroLive" --verify-ui artifacts/mac-installed-ui artifacts/mac-installed-ui/report.json
rm -rf "$DEST" "$MNT"
```

Visually inspect all 12 PNGs in `artifacts/mac-installed-ui/` before uploading to GitHub Releases.
