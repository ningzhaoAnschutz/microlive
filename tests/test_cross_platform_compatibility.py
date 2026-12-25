"""Cross-platform (Windows + macOS) compatibility regression tests.

All image/mask/metadata fixtures used in this module are strictly synthetic.
"""

import ast
import gc
import hashlib
import importlib.util
import io
import logging
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from microlive.gui import app as gui_app
from microlive.microscopy import Cellpose, CellposeTimeSeries, Utilities
from microlive.pipelines import pipeline_FISH, pipeline_FRAP, pipeline_folding_efficiency
from microlive.utils import model_downloader
from microlive.utils.frame_range import FrameRange

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyLabel:
    def __init__(self, text):
        self._text = text

    def text(self):
        return self._text


class _DummyExportOwner:
    """Minimal harness to exercise GUI.get_default_export_filename without Qt."""

    get_default_export_filename = gui_app.MicroLiveGUI.get_default_export_filename

    def __init__(self, file_text, scene_name="", active_frame_range=None):
        self.file_label = _DummyLabel(file_text)
        self.selected_image_name = scene_name
        self.active_frame_range = active_frame_range


def test_same_local_path_handles_path_and_str_and_windows_separators():
    """Path vs str must compare equal on POSIX, and PureWindowsPath handles / vs \\."""
    sample = Path.home() / "synthetic_cell.tif"
    assert gui_app._same_local_path(sample, str(sample))
    assert gui_app._same_local_path(sample, "~/synthetic_cell.tif")
    assert not gui_app._same_local_path(None, str(sample))
    assert not gui_app._same_local_path("", str(sample))
    assert PureWindowsPath("C:/Users/alice/cell.tif") == PureWindowsPath(r"C:\Users\alice\cell.tif")


def test_ensure_dialog_extension_appends_when_missing():
    """Save dialog helper must supply missing extensions from the active filter."""
    assert gui_app._ensure_dialog_extension("C:/out/plot", "PNG Files (*.png);;PDF Files (*.pdf)") == "C:/out/plot.png"
    assert gui_app._ensure_dialog_extension("C:/out/plot", "All Files (*)", default_ext="csv") == "C:/out/plot.csv"
    assert gui_app._ensure_dialog_extension("C:/out/plot.pdf", "PNG Files (*.png)") == "C:/out/plot.pdf"


def test_sanitize_name_and_export_filename_windows_safety():
    """Sanitizers must strip trailing dots/spaces, guard Win32 reserved names, and bound length."""
    for raw in ("Pos 1.", "Cell 2 ", "a/b:c*d?e<f>g|h\x07"):
        cleaned = pipeline_FISH.sanitize_name(raw)
        assert cleaned == cleaned.strip(" .")
        assert not any(ch in cleaned for ch in '/\\:*?"<>|\x00\x07')
    assert pipeline_FISH.sanitize_name("CON").startswith("_")
    assert pipeline_FISH.sanitize_name("nul.ome.tif").startswith("_")
    assert pipeline_FISH.sanitize_name("COM1").startswith("_")
    long_name = "scene_" + ("A" * 250)
    bounded = pipeline_FISH.sanitize_name(long_name)
    assert len(bounded) <= 80

    # GUI export filenames preserve internal dots, prefix, frame range, and Win32 legality.
    owner_dots = _DummyExportOwner("2026.07.11_cell1.ome.tif", "Pos 1. ")
    assert owner_dots.get_default_export_filename(prefix="tracking", extension="csv") == (
        "tracking_2026.07.11_cell1_Pos 1.csv"
    )
    owner_reserved = _DummyExportOwner("CON.tif", "")
    assert owner_reserved.get_default_export_filename(extension="csv").startswith("_CON")
    owner_long = _DummyExportOwner("x" * 180 + ".tif", "y" * 180, FrameRange(10, 1, 2))
    out_long = owner_long.get_default_export_filename(prefix="tracking", extension="csv")
    assert out_long.startswith("tracking_")
    assert "frames_001-002" in out_long
    assert out_long.endswith(".csv")
    assert len(out_long) < 130


def test_get_one_drive_dir_and_convert_str_to_path(monkeypatch, tmp_path):
    """OneDrive lookup must not raise when env var or CloudStorage folder is absent."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("OneDrive", raising=False)
    monkeypatch.delenv("OneDriveCommercial", raising=False)
    monkeypatch.delenv("OneDriveConsumer", raising=False)
    assert Utilities.get_one_drive_dir() is None

    fake_od = tmp_path / "OneDriveComm"
    monkeypatch.setenv("OneDriveCommercial", str(fake_od))
    assert Utilities.get_one_drive_dir() == fake_od

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")
    assert Utilities.get_one_drive_dir() is None

    expanded = Utilities.convert_str_to_path("~/synthetic_test.tif")
    assert isinstance(expanded, Path)
    assert "~" not in str(expanded)


def test_cellpose_and_frap_coerce_path_pretrained_model_to_str(tmp_path):
    """CellposeModel must receive a str path (not Path) to avoid subscript TypeError."""
    fake_model_file = tmp_path / "custom_cellpose_model"
    fake_model_file.write_bytes(b"synthetic")

    synthetic_img = np.zeros((16, 16), dtype=np.uint16)
    mock_instance = MagicMock()
    mock_instance.eval.return_value = (np.zeros((16, 16), dtype=np.uint16), None, None)

    with patch("microlive.microscopy.models.CellposeModel", return_value=mock_instance) as mock_cls, \
            patch("microlive.microscopy.is_gpu_available", return_value=False):
        Cellpose(
            image=synthetic_img,
            pretrained_model=fake_model_file,
            selection_method=None,
            NUMBER_OF_CORES=1,
        ).calculate_masks()
        assert mock_cls.called
        assert isinstance(mock_cls.call_args.kwargs["pretrained_model"], str)
        assert mock_cls.call_args.kwargs["pretrained_model"] == os.fspath(fake_model_file)

    synthetic_txy = np.zeros((1, 16, 16), dtype=np.uint16)
    with patch("microlive.pipelines.pipeline_FRAP.models.CellposeModel", return_value=mock_instance) as mock_frap_cls, \
            patch("microlive.pipelines.pipeline_FRAP.is_gpu_available", return_value=False):
        pipeline_FRAP.segment_image(
            synthetic_txy,
            step_size=1,
            pretrained_model_segmentation=fake_model_file,
        )
        assert mock_frap_cls.called
        first_kwargs = mock_frap_cls.call_args_list[0].kwargs
        assert isinstance(first_kwargs["pretrained_model"], str)
        assert first_kwargs["pretrained_model"] == os.fspath(fake_model_file)


def test_cellpose_timeseries_memmap_closes_mmap_before_remove(monkeypatch):
    """On Windows, os.remove fails with WinError 32 if mmap is still open."""
    cts = CellposeTimeSeries(
        image=np.zeros((3, 1, 8, 8, 1), dtype=np.uint16),
        use_memmap=True,
    )
    m0 = np.ones((8, 8), dtype=np.uint16)
    full = cts._expand_to_full_time([m0], [0])
    memmap_path = full.filename
    mmap_ref = full._mmap
    assert Path(memmap_path).exists()

    closed_at_remove = []
    real_remove = os.remove

    def _spy_remove(path):
        if str(path) == str(memmap_path):
            closed_at_remove.append(mmap_ref.closed)
        return real_remove(path)

    monkeypatch.setattr(os, "remove", _spy_remove)
    del full
    gc.collect()
    assert closed_at_remove == [True]
    assert not Path(memmap_path).exists()


def test_utf8_metadata_writers_handle_unicode_under_cp1252(tmp_path):
    """Metadata writers must succeed with Greek/Unicode symbols even if default encoding is cp1252."""
    # 1. Utilities.metadata_decorator
    @Utilities().metadata_decorator(
        metadata_folder_func=lambda *a, **kw: tmp_path / "meta_dec",
        metadata_filename="unicode_meta",
    )
    def _dummy_fn(label):
        return label

    _dummy_fn("synthetic_10μm²_s⁻¹_✅")
    dec_text = (tmp_path / "meta_dec" / "unicode_meta.txt").read_text(encoding="utf-8")
    assert "synthetic_10μm²_s⁻¹_✅" in dec_text

    # 2. metadata_folding_efficiency
    fold_meta = tmp_path / "fold_meta.txt"
    pipeline_folding_efficiency.metadata_folding_efficiency(
        fold_meta, "user_µ", "lif_μm", 1, 1, 1, 1, 3, False, 0, 0, False,
        10, [0], [1], 100, 300, 0, 1, 11, 5, 0, ["scene_μm²_✅"], 4, 0.5, True,
    )
    fold_text = fold_meta.read_text(encoding="utf-8")
    assert "scene_μm²_✅" in fold_text


def test_no_unencoded_text_file_io_in_python_sources():
    """AST regression guard: text open()/read_text()/write_text() must specify encoding."""
    skip_parts = {".git", "__trash", "__pycache__", ".pytest_cache", ".agent"}
    violations = []
    for root_name in ("microlive", "simulations", "tests", "modeling"):
        for py_path in sorted((REPO_ROOT / root_name).rglob("*.py")):
            if set(py_path.parts) & skip_parts:
                continue
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                func = node.func
                if isinstance(func, ast.Name) and func.id == "open":
                    mode = "r"
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode = str(kw.value.value)
                    if "b" not in mode and "encoding" not in kw_names:
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: open({mode!r})")
                elif isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
                    if "encoding" not in kw_names:
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: {func.attr}()")
    assert not violations, "Unencoded text I/O found:\n" + "\n".join(violations)


def test_launchers_and_packaging_invariants():
    """Windows launcher must use CRLF, macOS launcher must use LF, and pyproject bundles all assets."""
    bat_bytes = (REPO_ROOT / "microlive" / "gui" / "micro_windows.bat").read_bytes()
    assert b"\r\n" in bat_bytes
    assert b"\n" not in bat_bytes.replace(b"\r\n", b"")

    cmd_bytes = (REPO_ROOT / "microlive" / "gui" / "micro_mac.command").read_bytes()
    assert b"\r" not in cmd_bytes
    assert cmd_bytes.endswith(b"\n")

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10,<3.13"' in pyproject
    assert '"PyQt5>=5.15,<5.15.12"' in pyproject
    assert '"PyQt5-sip>=12.15,<12.20"' in pyproject
    expected_assets = (
        "spot_detection_cnn.pth",
        "icon_gui.png",
        "icon_aurora_app.png",
        "icon_aurora_app.icns",
        "icon_aurora_app.ico",
        "icon_micro.png",
    )
    for asset in expected_assets:
        assert asset in pyproject

    if importlib.util.find_spec("hatchling") is not None:
        from collections import Counter
        from hatchling.builders.sdist import SdistBuilder
        from hatchling.builders.wheel import WheelBuilder

        for builder_cls in (WheelBuilder, SdistBuilder):
            files = [f.distribution_path for f in builder_cls(str(REPO_ROOT)).recurse_included_files()]
            dups = {k: v for k, v in Counter(files).items() if v > 1}
            assert dups == {}, f"Duplicate files in {builder_cls.__name__}: {dups}"
            for asset in expected_assets:
                matches = [f for f in files if f.endswith(f"/{asset}") or f == asset]
                assert len(matches) == 1, f"Expected exactly 1 {asset} in {builder_cls.__name__}, got {matches}"


def test_model_downloader_enforces_https_and_sha256(tmp_path, monkeypatch):
    """Model downloader must require HTTPS, never disable TLS, and verify SHA-256."""
    src = (REPO_ROOT / "microlive" / "utils" / "model_downloader.py").read_text(encoding="utf-8")
    assert "CERT_NONE" not in src
    assert "check_hostname = False" not in src

    dst = tmp_path / "synthetic_model.bin"
    with pytest.raises(ValueError, match="HTTPS required"):
        model_downloader.download_url_to_file("http://example.com/model", str(dst), progress=False)
    with pytest.raises(ValueError, match="HTTPS required"):
        model_downloader.download_url_to_file("file:///etc/passwd", str(dst), progress=False)

    payload = b"synthetic_weights_" * 64
    good_sha = hashlib.sha256(payload).hexdigest()

    class _FakeResponse(io.BytesIO):
        def info(self):
            class _Headers:
                def get_all(self, name):
                    return [str(len(payload))] if name == "Content-Length" else None
            return _Headers()

        def close(self):
            super().close()

    monkeypatch.setattr(model_downloader, "urlopen", lambda *a, **kw: _FakeResponse(payload))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        model_downloader.download_url_to_file(
            "https://example.com/model", str(dst), progress=False, expected_sha256="0" * 64
        )
    assert not dst.exists()
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(model_downloader, "urlopen", lambda *a, **kw: _FakeResponse(payload))
    model_downloader.download_url_to_file(
        "https://example.com/model", str(dst), progress=False, expected_sha256=good_sha
    )
    assert dst.read_bytes() == payload

    # Bare filename without directory component must succeed without FileNotFoundError
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model_downloader, "urlopen", lambda *a, **kw: _FakeResponse(payload))
    model_downloader.download_url_to_file(
        "https://example.com/model", "bare_model.bin", progress=False, expected_sha256=good_sha
    )
    assert (tmp_path / "bare_model.bin").read_bytes() == payload


def test_gui_logging_survives_readonly_home(monkeypatch, capsys):
    """BUG-31: read-only ~/.microlive/micro_gui.log warns to stderr without crashing startup."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    try:
        root.handlers.clear()
        monkeypatch.setattr(gui_app.logging, "FileHandler", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("read-only home")))
        gui_app.configure_logging_and_styles()
        captured = capsys.readouterr()
        assert "Could not open log file" in captured.err
        assert any(isinstance(h, logging.StreamHandler) for h in root.handlers)
    finally:
        root.handlers[:] = saved_handlers


def test_utils_lazy_torch_and_imports_getuser_fallback():
    """Importing pure-stdlib utils skips torch, lazy device exports work, and imports survives getuser() failure."""
    res_lazy = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; "
                "import microlive.utils.frame_range; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
                "from microlive.utils import is_gpu_available, is_mps_available; "
                "assert callable(is_gpu_available) and callable(is_mps_available)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_lazy.returncode == 0, res_lazy.stderr

    res_user = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import getpass; "
                "getpass.getuser = lambda: (_ for _ in ()).throw(KeyError('no passwd')); "
                "import microlive.imports as mi_imp; "
                "assert mi_imp.computer_user_name == 'unknown'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_user.returncode == 0, res_user.stderr

