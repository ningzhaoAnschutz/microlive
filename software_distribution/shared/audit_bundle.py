#!/usr/bin/env python3
"""Audit compiled MicroLive macOS (.app) and Windows (onedir) bundles before signing."""

import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile


_REPO_ROOT = Path(__file__).resolve().parents[2]
_REQUIRED_ICONS = (
    "icon_aurora_app.icns",
    "icon_aurora_app.ico",
    "icon_aurora_app.png",
    "icon_gui.png",
    "icon_micro.png",
)
_FORBIDDEN_FILENAMES = frozenset({
    "security_app.py",
    "micro_mac.command",
    "micro_windows.bat",
    ".ds_store",
})
_MACHO_MAGICS = frozenset({
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
})
_FORBIDDEN_MACOS_LINK_PREFIXES = (
    "/opt/homebrew/",
    "/usr/local/",
    "/opt/anaconda3/",
    "/Users/",
    "/private/var/",
)


def _read_expected_version() -> str:
    text = (_REPO_ROOT / "microlive" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    if not match:
        raise RuntimeError("Could not read __version__ from microlive/__init__.py")
    return match.group(1)


def _is_macho(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(4) in _MACHO_MAGICS
    except OSError:
        return False


def _find_first_file(roots: list[Path], rel_path: str) -> Path | None:
    for root in roots:
        candidate = root / rel_path
        if candidate.is_file():
            return candidate
    return None


def _check_forbidden_files(root: Path, errors: list[str]) -> None:
    for path in root.rglob("*"):
        if path.name.lower() in _FORBIDDEN_FILENAMES:
            errors.append(f"Forbidden file inside bundle: {path}")


def _check_required_assets(roots: list[Path], errors: list[str]) -> None:
    if _find_first_file(roots, "LICENSE") is None:
        errors.append(f"Missing bundled LICENSE under {roots}")
    model = _find_first_file(roots, "microlive/data/models/spot_detection_cnn.pth")
    if model is None or model.stat().st_size < 100_000:
        errors.append(f"Missing or undersized spot_detection_cnn.pth under {roots}")
    for icon in _REQUIRED_ICONS:
        if _find_first_file(roots, f"microlive/data/icons/{icon}") is None:
            errors.append(f"Missing bundled icon {icon!r} under {roots}")


def _check_macos_macho(contents_dir: Path, expected_arch: str, errors: list[str]) -> None:
    if sys.platform != "darwin":
        return
    macho_count = 0
    for path in sorted(contents_dir.rglob("*")):
        if not _is_macho(path):
            continue
        macho_count += 1
        try:
            lipo = subprocess.run(
                ["lipo", "-archs", str(path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if lipo.returncode != 0:
                errors.append(f"lipo failed for {path}: {lipo.stderr.strip()}")
            else:
                archs = lipo.stdout.strip().split()
                if expected_arch not in archs:
                    errors.append(f"Binary {path} missing {expected_arch} slice (found {archs})")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"lipo error for {path}: {exc}")

        try:
            otool = subprocess.run(
                ["otool", "-L", str(path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if otool.returncode != 0:
                errors.append(f"otool -L failed for {path}: {otool.stderr.strip()}")
            else:
                for raw_line in otool.stdout.splitlines()[1:]:
                    dep = raw_line.strip().split(" (", 1)[0].strip()
                    if any(dep.startswith(prefix) for prefix in _FORBIDDEN_MACOS_LINK_PREFIXES):
                        errors.append(f"Binary {path} links non-portable host library {dep!r}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"otool -L error for {path}: {exc}")
    if macho_count == 0:
        errors.append(f"No Mach-O binaries found under {contents_dir}")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH")}
    if extra:
        env.update(extra)
    return env


def _run_bundle_self_checks(
    executable: Path,
    expected_version: str,
    errors: list[str],
    *,
    screenshots_dir: Path | None = None,
) -> None:
    if not executable.is_file():
        errors.append(f"Executable missing for self-checks: {executable}")
        return

    # 1. --version
    try:
        ver_proc = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_env(),
            timeout=60,
        )
        if ver_proc.returncode != 0:
            errors.append(f"--version failed (exit {ver_proc.returncode}): {ver_proc.stderr.strip()}")
        elif ver_proc.stdout.strip() != f"microlive {expected_version}":
            errors.append(
                f"--version mismatch: expected 'microlive {expected_version}', got {ver_proc.stdout.strip()!r}"
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"--version execution failed: {exc}")

    # 2. --verify-runtime
    with tempfile.TemporaryDirectory(prefix="microlive-audit-rt-") as tmp_raw:
        rt_report = Path(tmp_raw) / "runtime_report.json"
        try:
            rt_proc = subprocess.run(
                [str(executable), "--verify-runtime", str(rt_report)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_env({"QT_QPA_PLATFORM": "offscreen"}),
                timeout=120,
            )
            if not rt_report.is_file():
                errors.append(
                    f"--verify-runtime did not write report (exit {rt_proc.returncode}): "
                    f"{(rt_proc.stderr or rt_proc.stdout).strip()}"
                )
            else:
                payload = json.loads(rt_report.read_text(encoding="utf-8"))
                if rt_proc.returncode != 0 or payload.get("ok") is not True:
                    errors.append(f"--verify-runtime failed: {payload}")
                if payload.get("frozen") is not True:
                    errors.append(f"--verify-runtime did not report frozen=True: {payload}")
                for key in ("truststore", "qt_platforms_present", "cnn_model_exists", "icons_present", "gui_import_ok"):
                    if payload.get(key) is not True:
                        errors.append(f"--verify-runtime check {key!r} failed: {payload}")
                readers = payload.get("bioio_readers") or []
                for req in ("bioio-lif", "bioio-czi"):
                    if req not in readers:
                        errors.append(f"--verify-runtime missing bioio reader {req!r}: {readers}")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            errors.append(f"--verify-runtime execution failed: {exc}")

    # 3. --verify-ui (all 12 tabs)
    with tempfile.TemporaryDirectory(prefix="microlive-audit-ui-") as tmp_raw:
        tmp_path = Path(tmp_raw)
        shots_dir = screenshots_dir if screenshots_dir is not None else tmp_path / "tabs"
        shots_dir.mkdir(parents=True, exist_ok=True)
        ui_report = tmp_path / "ui_report.json"
        try:
            ui_proc = subprocess.run(
                [str(executable), "--verify-ui", str(shots_dir), str(ui_report)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_env({"QT_QPA_PLATFORM": "offscreen"}),
                timeout=180,
            )
            if not ui_report.is_file():
                errors.append(
                    f"--verify-ui did not write report (exit {ui_proc.returncode}): "
                    f"{(ui_proc.stderr or ui_proc.stdout).strip()}"
                )
            else:
                payload = json.loads(ui_report.read_text(encoding="utf-8"))
                if ui_proc.returncode != 0 or payload.get("ok") is not True:
                    errors.append(f"--verify-ui failed: {payload}")
                if payload.get("tab_count") != 12:
                    errors.append(f"--verify-ui expected 12 tabs, got {payload.get('tab_count')}")
                if payload.get("frozen") is not True:
                    errors.append(f"--verify-ui did not report frozen=True: {payload}")
                shots = payload.get("screenshots") or []
                if len(shots) != 12:
                    errors.append(f"--verify-ui expected 12 screenshots, got {len(shots)}")
                for raw_shot in shots:
                    sp = Path(str(raw_shot))
                    if not sp.is_file() or sp.stat().st_size <= 5000:
                        errors.append(f"Missing or undersized UI screenshot: {sp}")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            errors.append(f"--verify-ui execution failed: {exc}")

    # 4. Zero-arg default GUI launch (mimics Finder/Explorer double-click)
    with tempfile.TemporaryDirectory(prefix="microlive-audit-zero-") as tmp_raw:
        launch_cwd = "/" if sys.platform == "darwin" else tmp_raw
        try:
            zero_proc = subprocess.run(
                [str(executable)],
                cwd=launch_cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_env({
                    "QT_QPA_PLATFORM": "offscreen",
                    "MICROLIVE_TEST_AUTO_CLOSE_MS": "1500",
                }),
                timeout=90,
            )
            combined = f"{zero_proc.stdout}\n{zero_proc.stderr}"
            if zero_proc.returncode != 0:
                errors.append(f"Zero-arg GUI launch failed (exit {zero_proc.returncode}): {combined[-1000:]}")
            elif "Traceback (most recent call last):" in combined or "[PYI-" in combined:
                errors.append(f"Zero-arg GUI launch emitted crash output: {combined[-1000:]}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"Zero-arg GUI launch execution failed: {exc}")


def audit_macos_bundle(
    app_path: Path, expected_version: str, errors: list[str], *, screenshots_dir: Path | None = None
) -> None:
    contents = app_path / "Contents"
    plist_path = contents / "Info.plist"
    main_exe = contents / "MacOS" / "MicroLive"
    if not app_path.is_dir() or not contents.is_dir():
        errors.append(f"Invalid macOS .app bundle: {app_path}")
        return
    if not plist_path.is_file():
        errors.append(f"Missing Info.plist: {plist_path}")
    else:
        with plist_path.open("rb") as fh:
            plist = plistlib.load(fh)
        for key in (
            "CFBundleIdentifier",
            "CFBundleName",
            "CFBundleShortVersionString",
            "CFBundleExecutable",
            "LSMinimumSystemVersion",
        ):
            if not str(plist.get(key, "")).strip():
                errors.append(f"Info.plist missing required key {key!r}")
        if plist.get("CFBundleExecutable") != "MicroLive":
            errors.append(f"Expected CFBundleExecutable='MicroLive', got {plist.get('CFBundleExecutable')!r}")
        if plist.get("CFBundleShortVersionString") != expected_version:
            errors.append(
                f"Info.plist version mismatch: expected {expected_version!r}, got {plist.get('CFBundleShortVersionString')!r}"
            )

    roots = [contents / "Resources", contents / "Frameworks", contents / "MacOS"]
    _check_required_assets(roots, errors)
    _check_forbidden_files(app_path, errors)
    _check_macos_macho(contents, "arm64", errors)
    _run_bundle_self_checks(main_exe, expected_version, errors, screenshots_dir=screenshots_dir)


def audit_windows_bundle(
    dist_dir: Path, expected_version: str, errors: list[str], *, screenshots_dir: Path | None = None
) -> None:
    main_exe = dist_dir / "MicroLive.exe"
    if not dist_dir.is_dir():
        errors.append(f"Missing Windows dist directory: {dist_dir}")
        return
    if not main_exe.is_file():
        errors.append(f"Missing Windows executable: {main_exe}")
    roots = [dist_dir, dist_dir / "_internal"]
    _check_required_assets(roots, errors)
    _check_forbidden_files(dist_dir, errors)
    _run_bundle_self_checks(main_exe, expected_version, errors, screenshots_dir=screenshots_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit compiled MicroLive desktop bundles")
    parser.add_argument("--platform", choices=("macos-arm64", "windows-x64"), required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--screenshots-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    expected_version = _read_expected_version()
    errors: list[str] = []
    if args.platform == "macos-arm64":
        audit_macos_bundle(args.bundle, expected_version, errors, screenshots_dir=args.screenshots_dir)
    else:
        audit_windows_bundle(args.bundle, expected_version, errors, screenshots_dir=args.screenshots_dir)

    if errors:
        print("BUNDLE AUDIT FAILED:", file=sys.stderr)
        for item in errors:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"Bundle checks passed for {args.platform} (version={expected_version}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
