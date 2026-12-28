"""Regression tests for release metadata, frozen-runtime helpers, and CLI diagnostics."""

import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import pytest

import microlive
from microlive.utils import model_downloader, resources, runtime


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_citation_cff():
    """CITATION.cff version must stay synchronized with microlive.__version__."""
    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r'^version:\s*"?([^"\s]+)"?\s*$', cff_text, re.MULTILINE)
    assert match is not None, "Missing version field in CITATION.cff"
    assert match.group(1) == microlive.__version__


def test_pyproject_excludes_private_and_repo_only_paths():
    """pyproject.toml must exclude security_app.py and repo-only directories from distributions."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert any(d.startswith("truststore") for d in deps)

    wheel_excludes = set(data["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"])
    assert "microlive/gui/security_app.py" in wheel_excludes

    sdist_excludes = set(data["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"])
    for expected in (
        "microlive/gui/security_app.py",
        "/software_distribution",
        "/artifacts",
        "/releases",
        "/docs",
        "/notebooks",
        "/tests",
    ):
        assert expected in sdist_excludes


def test_frozen_runtime_resource_resolution(monkeypatch, tmp_path):
    """Frozen PyInstaller _MEIPASS layout must resolve icons and CNN model weights."""
    data_dir = tmp_path / "microlive" / "data"
    icons_dir = data_dir / "icons"
    models_dir = data_dir / "models"
    icons_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    for name in (
        "icon_aurora_app.icns",
        "icon_aurora_app.ico",
        "icon_aurora_app.png",
        "icon_gui.png",
        "icon_micro.png",
    ):
        (icons_dir / name).write_bytes(b"icon")
    (models_dir / "spot_detection_cnn.pth").write_bytes(b"weights")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert runtime.is_frozen_bundle() is True
    assert runtime.bundle_root() == tmp_path
    assert resources.get_package_data_dir() == data_dir
    assert resources.get_model_path() == models_dir / "spot_detection_cnn.pth"
    assert resources.get_icon_path("icon_gui.png") == icons_dir / "icon_gui.png"
    aurora_icon = resources.get_aurora_app_icon_path()
    assert aurora_icon is not None and aurora_icon.is_file()


def test_model_downloader_tls_prefers_truststore_with_certifi_fallback(monkeypatch):
    """TLS verification must remain enabled for both truststore and certifi fallback."""
    calls = []

    class FakeTruststore:
        @staticmethod
        def SSLContext(protocol):
            calls.append(("truststore", protocol))
            return ssl.create_default_context()

    monkeypatch.setattr(model_downloader, "truststore", FakeTruststore)
    seen_contexts = []

    class DummyResponse:
        def info(self):
            class _Headers:
                def get_all(self, _name):
                    return []
            return _Headers()

        def read(self, _n):
            return b""

        def close(self):
            pass

    def fake_urlopen(url, context=None, timeout=60):
        seen_contexts.append(context)
        return DummyResponse()

    monkeypatch.setattr(model_downloader, "urlopen", fake_urlopen)

    dst = REPO_ROOT / ".pytest_cache" / "_tls_test_dummy.bin"
    try:
        model_downloader.download_url_to_file("https://example.invalid/model.bin", str(dst), progress=False)
        assert calls == [("truststore", ssl.PROTOCOL_TLS_CLIENT)]
        assert seen_contexts[-1].verify_mode == ssl.CERT_REQUIRED

        calls.clear()
        monkeypatch.setattr(model_downloader, "truststore", None)
        model_downloader.download_url_to_file("https://example.invalid/model.bin", str(dst), progress=False)
        assert calls == []
        assert seen_contexts[-1].verify_mode == ssl.CERT_REQUIRED
    finally:
        dst.unlink(missing_ok=True)
        Path(f"{dst}.provenance.json").unlink(missing_ok=True)


def test_cli_version_flag():
    """microlive.gui.main --version must print the active package version and exit 0."""
    proc = subprocess.run(
        [sys.executable, "-m", "microlive.gui.main", "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"microlive {microlive.__version__}"


def test_cli_verify_runtime(tmp_path):
    """--verify-runtime must validate core imports, bioio entry points, icons, and model."""
    report_path = tmp_path / "runtime_report.json"
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(
        [sys.executable, "-m", "microlive.gui.main", "--verify-runtime", str(report_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    # Dev conda envs may not have optional truststore installed yet; desktop dist envs do.
    non_truststore_errors = [e for e in payload["errors"] if "truststore" not in e]
    assert non_truststore_errors == [], f"Unexpected runtime errors: {payload['errors']}"
    assert payload["version"] == microlive.__version__
    assert "bioio-lif" in payload["bioio_readers"]
    assert "bioio-czi" in payload["bioio_readers"]
    assert payload["qt_platforms_present"] is True
    assert payload["cnn_model_exists"] is True
    assert payload["icons_present"] is True
    assert payload["gui_import_ok"] is True
    if payload["truststore"]:
        assert proc.returncode == 0


def test_cli_verify_ui_12_tabs(tmp_path):
    """--verify-ui must capture all 12 tabs offscreen using an explicitly synthetic fixture."""
    shots_dir = tmp_path / "ui_shots"
    report_path = tmp_path / "ui_report.json"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "microlive.gui.main",
            "--verify-ui",
            str(shots_dir),
            str(report_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["synthetic_fixture"] is True
    assert payload["tab_count"] == 12
    assert len(payload["screenshots"]) == 12
    for shot in payload["screenshots"]:
        shot_path = Path(shot)
        assert shot_path.is_file() and shot_path.stat().st_size > 5000


def test_cli_verify_e2e_synthetic(tmp_path):
    """--verify-e2e must exercise all 12 tabs, buttons, Dark/Light quality, and teardown."""
    out_dir = tmp_path / "e2e_out"
    report_path = out_dir / "e2e_report.json"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "microlive.gui.main",
            "--verify-e2e",
            "--output-dir",
            str(out_dir),
            "--report",
            str(report_path),
            "--qpa",
            "offscreen",
            "--skip-cellpose",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True, payload["errors"]
    assert payload["synthetic_fixture"] is True
    assert payload["button_audit"]["buttons_failed"] == 0
    assert payload["gui_quality"]["zero_size_widgets_total"] == 0
    assert payload["teardown"]["figs_after_close"] == 0
    assert len(payload["gui_quality"]["dark_screenshots"]) == 12
    assert len(payload["gui_quality"]["light_screenshots"]) == 12


def test_cli_direct_script_launch_zero_args():
    """Executing main.py directly with zero args must match frozen __main__ startup."""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["MICROLIVE_TEST_AUTO_CLOSE_MS"] = "500"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "microlive" / "gui" / "main.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, combined[-1500:]
    assert "ImportError" not in combined
    assert "Traceback (most recent call last):" not in combined
