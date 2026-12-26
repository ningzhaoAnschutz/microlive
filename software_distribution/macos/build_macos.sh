#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
OUTPUT_BASE=""
MACOS_MIN_VERSION="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
SKIP_AUDIT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_BASE="$2"
      shift 2
      ;;
    --macos-min-version)
      MACOS_MIN_VERSION="$2"
      shift 2
      ;;
    --skip-audit)
      SKIP_AUDIT=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: $0 [--python <path>] [--output-dir <dir>] [--macos-min-version <ver>] [--skip-audit]" >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build_macos.sh must run on macOS." >&2
  exit 1
fi

HOST_ARCH="$(uname -m)"
if [[ "$HOST_ARCH" != "arm64" ]]; then
  echo "Error: unsupported macOS architecture '$HOST_ARCH' (targets Apple Silicon arm64)." >&2
  exit 1
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Error: pass --python <path-to-arm64-python>." >&2
    exit 1
  fi
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python interpreter not found at $PYTHON_BIN" >&2
  exit 1
fi

PY_ARCH="$("$PYTHON_BIN" -c 'import platform; print(platform.machine())')"
if [[ "$PY_ARCH" != "$HOST_ARCH" ]]; then
  echo "Error: Python architecture ($PY_ARCH) != host architecture ($HOST_ARCH)." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import PyInstaller' >/dev/null 2>&1; then
  echo "Error: PyInstaller is not installed in $PYTHON_BIN." >&2
  exit 1
fi

VERSION="$("$PYTHON_BIN" -c 'import re; from pathlib import Path; print(re.search(r"^__version__\s*=\s*[\x27\"]([^\x27\"]+)[\x27\"]", Path("microlive/__init__.py").read_text(encoding="utf-8"), re.M).group(1))')"

if [[ -z "$OUTPUT_BASE" ]]; then
  OUTPUT_BASE="$REPO_ROOT/software_distribution/macos/build/${HOST_ARCH}"
fi
OUTPUT_BASE="${OUTPUT_BASE%/}"
if [[ -z "$OUTPUT_BASE" || "$OUTPUT_BASE" == "/" || "$OUTPUT_BASE" == "." || "$OUTPUT_BASE" == "$HOME" || "$OUTPUT_BASE" == "$REPO_ROOT" ]]; then
  echo "Error: refusing unsafe --output-dir path '$OUTPUT_BASE'." >&2
  exit 2
fi

WORK_DIR="$OUTPUT_BASE/work"
DIST_DIR="$OUTPUT_BASE/dist"
rm -rf "$WORK_DIR" "$DIST_DIR"
mkdir -p "$WORK_DIR" "$DIST_DIR"

echo "Building MicroLive ${VERSION} for macOS (${HOST_ARCH}, minOS ${MACOS_MIN_VERSION}) with PyInstaller..."
export MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"

"$PYTHON_BIN" -m PyInstaller \
  --noconfirm \
  --clean \
  --workpath "$WORK_DIR" \
  --distpath "$DIST_DIR" \
  "$REPO_ROOT/software_distribution/shared/microlive.spec"

APP_PATH="$DIST_DIR/MicroLive.app"
if [[ ! -d "$APP_PATH" ]]; then
  echo "Error: expected app bundle not found at $APP_PATH" >&2
  exit 1
fi

find "$APP_PATH" \( -name ".DS_Store" -o -name "._*" \) -delete
xattr -cr "$APP_PATH" 2>/dev/null || true

# Normalize any host-prefixed LC_ID_DYLIBs (e.g. Homebrew/Conda) if present
"$PYTHON_BIN" - "$APP_PATH" << 'PY'
import subprocess, sys
from pathlib import Path

MACHO = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
}
BAD_PREFIXES = ("/opt/homebrew/", "/usr/local/", "/opt/anaconda3/", "/Users/", "/private/var/")

app = Path(sys.argv[1])
contents = app / "Contents"
for p in sorted(contents.rglob("*")):
    if not p.is_file() or p.is_symlink():
        continue
    try:
        with p.open("rb") as fh:
            if fh.read(4) not in MACHO:
                continue
    except OSError:
        continue
    out = subprocess.check_output(["/usr/bin/otool", "-D", str(p)], text=True).splitlines()
    if len(out) >= 2:
        cur_id = out[1].strip()
        if cur_id.startswith(BAD_PREFIXES):
            rel = p.relative_to(contents / "Frameworks") if (contents / "Frameworks") in p.parents else p.name
            new_id = f"@rpath/{rel.as_posix()}" if isinstance(rel, Path) else f"@rpath/{rel}"
            p.chmod(p.stat().st_mode | 0o200)
            subprocess.check_call(["/usr/bin/install_name_tool", "-id", new_id, str(p)])
            subprocess.check_call(["/usr/bin/codesign", "--force", "--sign", "-", str(p)])
PY

# Ad-hoc sign so Apple Silicon permits pre-signing audit execution
codesign --force --sign - "$APP_PATH/Contents/MacOS/MicroLive"
codesign --force --sign - "$APP_PATH"

if [[ "$SKIP_AUDIT" -eq 0 ]]; then
  SHOTS_DIR="$REPO_ROOT/artifacts/mac-verify-ui-${VERSION}"
  mkdir -p "$SHOTS_DIR"
  "$PYTHON_BIN" "$REPO_ROOT/software_distribution/shared/audit_bundle.py" \
    --platform "macos-${HOST_ARCH}" \
    --bundle "$APP_PATH" \
    --screenshots-dir "$SHOTS_DIR"
fi

echo "macOS build ready: $APP_PATH"
