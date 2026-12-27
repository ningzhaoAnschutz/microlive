#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENTITLEMENTS="$SCRIPT_DIR/entitlements.plist"
LOCAL_ENV="$REPO_ROOT/software_distribution/local_signing.env"

# Safely load optional local defaults without executing arbitrary shell code
load_env_key() {
  local key="$1"
  if [[ -f "$LOCAL_ENV" ]]; then
    local line
    line="$(grep -E "^${key}=" "$LOCAL_ENV" | tail -n 1 || true)"
    if [[ -n "$line" ]]; then
      local val="${line#*=}"
      val="${val#\"}"; val="${val%\"}"
      val="${val#\'}"; val="${val%\'}"
      printf '%s' "$val"
    fi
  fi
}

APP_PATH=""
IDENTITY=""
NOTARY_PROFILE=""
OUTPUT_DIR=""
SKIP_NOTARIZE=0
AD_HOC=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --app)
      APP_PATH="$2"
      shift 2
      ;;
    --identity)
      IDENTITY="$2"
      shift 2
      ;;
    --notary-profile)
      NOTARY_PROFILE="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --skip-notarize)
      SKIP_NOTARIZE=1
      shift
      ;;
    --ad-hoc)
      AD_HOC=1
      SKIP_NOTARIZE=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: $0 --app <MicroLive.app> (--identity <Developer ID Application: ...> [--notary-profile <profile>] [--skip-notarize] | --ad-hoc) [--output-dir <dir>]" >&2
      exit 2
      ;;
  esac
done

if [[ "$AD_HOC" -eq 0 ]]; then
  if [[ -z "$IDENTITY" ]]; then
    IDENTITY="$(load_env_key MACOS_SIGN_IDENTITY)"
  fi
  if [[ -z "$NOTARY_PROFILE" && "$SKIP_NOTARIZE" -eq 0 ]]; then
    NOTARY_PROFILE="$(load_env_key MACOS_NOTARY_PROFILE)"
  fi
fi

if [[ -z "$APP_PATH" || ! -d "$APP_PATH" ]]; then
  echo "Error: --app must point to an existing MicroLive.app directory." >&2
  exit 2
fi

if [[ "$AD_HOC" -eq 1 ]]; then
  if [[ -n "$IDENTITY" || -n "$NOTARY_PROFILE" ]]; then
    echo "Error: --ad-hoc cannot be combined with --identity or --notary-profile." >&2
    exit 2
  fi
else
  if [[ -z "$IDENTITY" ]]; then
    echo "Error: --identity is required (or set MACOS_SIGN_IDENTITY in software_distribution/local_signing.env), or pass --ad-hoc." >&2
    exit 2
  fi
  if [[ "$SKIP_NOTARIZE" -eq 0 && -z "$NOTARY_PROFILE" ]]; then
    echo "Error: --notary-profile is required unless --skip-notarize is passed." >&2
    exit 2
  fi
fi

APP_PATH="$(cd "$(dirname "$APP_PATH")" && pwd)/$(basename "$APP_PATH")"
BUNDLE_EXE="$(/usr/libexec/PlistBuddy -c "Print :CFBundleExecutable" "$APP_PATH/Contents/Info.plist")"
ARCH_LIST="$(lipo -archs "$APP_PATH/Contents/MacOS/$BUNDLE_EXE")"
if [[ "$ARCH_LIST" != "arm64" ]]; then
  echo "Error: expected arm64 Mach-O executable, found '$ARCH_LIST'." >&2
  exit 1
fi
VERSION="$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$APP_PATH/Contents/Info.plist")"

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$REPO_ROOT/software_distribution/macos/dist/arm64"
fi
mkdir -p "$OUTPUT_DIR"

STAGING_DIR="$(mktemp -d)"
MOUNT_DIR=""
APP_ZIP=""
cleanup() {
  if [[ -n "$MOUNT_DIR" && -d "$MOUNT_DIR" ]]; then
    hdiutil detach "$MOUNT_DIR" >/dev/null 2>&1 || true
    rmdir "$MOUNT_DIR" >/dev/null 2>&1 || true
  fi
  if [[ -n "$APP_ZIP" ]]; then
    rm -f "$APP_ZIP"
  fi
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

codesign_with_retry() {
  local attempt=1
  local delays=(2 4 6 10 15)
  while true; do
    if codesign "$@"; then
      return 0
    fi
    if [[ "$attempt" -gt "${#delays[@]}" ]]; then
      echo "Error: codesign failed after ${attempt} attempts: codesign $*" >&2
      return 1
    fi
    local wait_s="${delays[$((attempt - 1))]}"
    echo "Warning: codesign failed (attempt ${attempt}); retrying in ${wait_s}s..." >&2
    sleep "$wait_s"
    attempt=$((attempt + 1))
  done
}

sign_library() {
  local target="$1"
  if [[ "$AD_HOC" -eq 1 ]]; then
    codesign --force --sign - "$target"
  else
    codesign_with_retry --force --options runtime --timestamp --sign "$IDENTITY" "$target"
  fi
}

sign_executable() {
  local target="$1"
  if [[ "$AD_HOC" -eq 1 ]]; then
    codesign --force --sign - "$target"
  else
    codesign_with_retry --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" "$target"
  fi
}

find "$APP_PATH" \( -name ".DS_Store" -o -name "._*" \) -delete
xattr -cr "$APP_PATH" 2>/dev/null || true

if [[ "$AD_HOC" -eq 1 ]]; then
  echo "Ad-hoc signing nested Mach-O binaries deepest-first inside $APP_PATH..."
else
  echo "Developer ID signing nested Mach-O binaries deepest-first inside $APP_PATH..."
fi

NESTED_MACHO_LIST="$(python3 -c '
import os, subprocess, sys
MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
}
root = sys.argv[1]
candidates = []
for dirpath, _dirs, files in os.walk(root):
    for name in files:
        full = os.path.join(dirpath, name)
        if os.path.islink(full):
            continue
        try:
            with open(full, "rb") as fh:
                if fh.read(4) not in MACHO_MAGICS:
                    continue
        except OSError:
            continue
        desc = subprocess.check_output(["file", "-b", full]).decode("utf-8", errors="replace")
        if "Mach-O" in desc:
            kind = "exec" if "executable" in desc else "lib"
            candidates.append((full.count(os.sep), kind, full))
candidates.sort(key=lambda item: item[0], reverse=True)
for _depth, kind, item in candidates:
    print(f"{kind}\t{item}")
' "$APP_PATH/Contents")"

while IFS=$'\t' read -r kind target; do
  [[ -z "$target" ]] && continue
  [[ "$target" == "$APP_PATH/Contents/MacOS/$BUNDLE_EXE" ]] && continue
  if [[ "$kind" == "exec" ]]; then
    sign_executable "$target"
  else
    sign_library "$target"
  fi
done <<< "$NESTED_MACHO_LIST"

NESTED_FRAMEWORK_LIST="$(python3 -c '
import os, sys
root = sys.argv[1]
fws = []
for dirpath, dirs, _files in os.walk(root):
    for name in dirs:
        if name.endswith(".framework"):
            fws.append(os.path.join(dirpath, name))
fws.sort(key=lambda p: p.count(os.sep), reverse=True)
for item in fws:
    print(item)
' "$APP_PATH/Contents")"

while IFS= read -r fw; do
  [[ -z "$fw" ]] && continue
  sign_library "$fw"
done <<< "$NESTED_FRAMEWORK_LIST"

sign_executable "$APP_PATH/Contents/MacOS/$BUNDLE_EXE"
sign_executable "$APP_PATH"

echo "Verifying strict code signature..."
codesign --verify --deep --strict --verbose=2 "$APP_PATH"

if [[ "$SKIP_NOTARIZE" -eq 0 ]]; then
  echo "Notarizing and stapling MicroLive.app before creating DMG..."
  APP_ZIP="$STAGING_DIR/MicroLive.app.zip"
  ditto -c -k --keepParent "$APP_PATH" "$APP_ZIP"
  xcrun notarytool submit "$APP_ZIP" --keychain-profile "$NOTARY_PROFILE" --wait
  rm -f "$APP_ZIP"
  APP_ZIP=""
  xcrun stapler staple "$APP_PATH"
  xcrun stapler validate "$APP_PATH"
fi

DMG_NAME="MicroLive-${VERSION}-macOS-arm64.dmg"
DMG_PATH="$OUTPUT_DIR/$DMG_NAME"

ditto "$APP_PATH" "$STAGING_DIR/MicroLive.app"
ln -s /Applications "$STAGING_DIR/Applications"
cp "$REPO_ROOT/LICENSE" "$STAGING_DIR/LICENSE.txt"

rm -f "$DMG_PATH"
echo "Creating compressed disk image $DMG_PATH..."
hdiutil create \
  -volname "MicroLive" \
  -srcfolder "$STAGING_DIR" \
  -ov \
  -format UDZO \
  "$DMG_PATH"

if [[ "$AD_HOC" -eq 1 ]]; then
  echo "Skipping Developer ID DMG signing and notarization (--ad-hoc)."
else
  codesign_with_retry --force --timestamp --sign "$IDENTITY" "$DMG_PATH"
  if [[ "$SKIP_NOTARIZE" -eq 0 ]]; then
    echo "Submitting $DMG_PATH for Apple notarization..."
    xcrun notarytool submit "$DMG_PATH" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG_PATH"
    xcrun stapler validate "$DMG_PATH"

    MOUNT_DIR="$(mktemp -d)"
    hdiutil attach "$DMG_PATH" -nobrowse -readonly -mountpoint "$MOUNT_DIR" >/dev/null
    spctl --assess --type exec --verbose=4 "$MOUNT_DIR/MicroLive.app"
    hdiutil detach "$MOUNT_DIR" >/dev/null
    rmdir "$MOUNT_DIR"
    MOUNT_DIR=""
  fi
fi

(
  cd "$OUTPUT_DIR"
  shasum -a 256 "$DMG_NAME" > "MicroLive-${VERSION}-macOS-arm64-SHA256SUMS.txt"
)

if [[ "$AD_HOC" -eq 1 ]]; then
  echo "WARNING: Ad-hoc signed (unnotarized) macOS artifact ready: $DMG_PATH"
else
  echo "Signed & notarized macOS artifact ready: $DMG_PATH"
fi
