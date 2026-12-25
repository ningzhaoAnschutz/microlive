"""Cross-platform (Windows + macOS) compatibility regression tests.

All image/mask/metadata fixtures used in this module are strictly synthetic.
"""

import ast
import gc
import hashlib
import importlib
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import tifffile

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


def test_wave_d_scripts_and_helpers_regressions(tmp_path):
    """Wave D regressions across simulations/, modeling/TASEP/, and notebooks/ scripts."""
    def _load_module_from_path(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    repo_str = str(REPO_ROOT)
    added_root = repo_str not in sys.path
    if added_root:
        sys.path.insert(0, repo_str)
    try:
        # 1. simulations.run_simulation package-aware import
        run_sim = importlib.import_module("simulations.run_simulation")
        assert callable(run_sim.main)

        # 2. simulations.visualize_results zero-range uint8 + modern colormap save_mask_png
        viz = importlib.import_module("simulations.visualize_results")
        normed = viz.normalize_to_uint8(np.full((4, 4), 5.0, dtype=np.float32))
        assert normed.dtype == np.uint8 and np.all(normed == 0)
        mask_png = tmp_path / "synthetic_mask.png"
        viz.save_mask_png(np.array([[0, 1], [2, 0]], dtype=np.int32), mask_png, title="Synthetic")
        assert mask_png.exists() and mask_png.stat().st_size > 0

        # 3. SpotSimulator fails loudly on unsupported cell layout
        sim_mod = importlib.import_module("simulations.spot_simulator")
        bad_cfg = tmp_path / "synthetic_bad_layout.yaml"
        bad_cfg.write_text(
            "cell_geometry:\n  num_cells: 2\n  layout: invalid_layout\n",
            encoding="utf-8",
        )
        sim = sim_mod.SpotSimulator(str(bad_cfg))
        with pytest.raises(ValueError, match="Unsupported cell layout"):
            sim._calculate_cell_positions()

        # 4. human_codon_weights.py loads JSON directly & sliding_window_cai handles interior ATG
        weights_mod = _load_module_from_path(
            "_wave_d_codon_weights", REPO_ROOT / "modeling" / "TASEP" / "human_codon_weights.py"
        )
        json_weights = json.loads(
            (REPO_ROOT / "modeling" / "TASEP" / "human_codon_weights.json").read_text(encoding="utf-8")
        )
        assert len(weights_mod.HUMAN_CODON_WEIGHTS) == 64
        assert weights_mod.HUMAN_CODON_WEIGHTS == json_weights

        tasep_mod = _load_module_from_path(
            "_wave_d_tasep_models", REPO_ROOT / "modeling" / "TASEP" / "TASEP_models.py"
        )
        seq = "ATGGCTATGAAA"  # codons: ATG, GCT, ATG, AAA
        positions, cai_vals = tasep_mod.sliding_window_cai(seq, window_size=2, step=1)
        assert len(positions) == 3
        assert np.isclose(cai_vals[0], tasep_mod.compute_CAI(seq[0:6], skip_start=True))
        assert np.isclose(cai_vals[2], tasep_mod.compute_CAI(seq[6:12], skip_start=False))

        # 5. frap_utilities: TIFF calibration/axis order, colormap helper, deterministic CSV load
        frap_utils = _load_module_from_path(
            "_wave_d_frap_utilities", REPO_ROOT / "notebooks" / "FRAP_examples" / "frap_utilities.py"
        )
        arr_tzyxc = np.arange(60, dtype=np.uint16).reshape(1, 1, 6, 10, 1)
        out_tif = frap_utils.save_image_as_tiff(arr_tzyxc, tmp_path / "synthetic_frap.tif", pixel_xy_um=0.2)
        with tifffile.TiffFile(out_tif) as tif:
            read_arr = tif.asarray()
            assert read_arr.shape == (6, 10)
            tags = tif.pages[0].tags
            xres = tags["XResolution"].value
            yres = tags["YResolution"].value
            assert (xres[0] / xres[1]) == pytest.approx(5.0)
            assert (yres[0] / yres[1]) == pytest.approx(5.0)
            assert int(tags["ResolutionUnit"].value) == 1  # NONE
            ij_meta = tif.imagej_metadata or {}
            assert ij_meta.get("unit") == "um"

        cmap = frap_utils._get_colormap("Greens")
        assert len(cmap(0.5)) == 4

        frap_root = tmp_path / "frap_results"
        sub = frap_root / "exp_condA"
        sub.mkdir(parents=True)
        pd.DataFrame({"frame": [0, 1], "mean_roi_frap": [1.0, 0.2], "image_name": ["wrong", "wrong"]}).to_csv(
            sub / "results_quantification_frap_cell1.csv", index=False
        )
        pd.DataFrame({"frame": [0, 1], "mean_roi_frap": [1.0, 0.2], "image_name": ["good", "good"]}).to_csv(
            sub / "df_data.csv", index=False
        )
        combined_df, n_cells = frap_utils.load_frap_datasets(
            frap_root,
            subfolder_strings={"condA": ["condA"]},
            list_datasets=["condA"],
            apply_quality_check=False,
        )
        assert n_cells == 1
        assert set(combined_df["image_name"].unique()) == {"good"}

        # 6. export_lif_data & montage: no import-time backend mutation, -O ValueError, corrupt TIFF fails loudly
        env = os.environ.copy()
        env["MPLBACKEND"] = "svg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        export_dir = str(REPO_ROOT / "notebooks" / "export_data")
        res_backend = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {export_dir!r}); "
                    "import matplotlib, export_lif_data, montage; "
                    "assert matplotlib.get_backend().lower() == 'svg', matplotlib.get_backend()"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_backend.returncode == 0, res_backend.stderr

        res_opt = subprocess.run(
            [
                sys.executable,
                "-B",
                "-O",
                "-c",
                (
                    f"import sys\nsys.path.insert(0, {export_dir!r})\n"
                    "import montage\n"
                    "data = {'C': 2, 'channel_names': ['Ch0', 'Ch1']}\n"
                    "try:\n"
                    "    montage.resolve_config(data, channel_order=[0, 0])\n"
                    "    raise AssertionError('Expected ValueError')\n"
                    "except ValueError:\n"
                    "    pass"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_opt.returncode == 0, res_opt.stderr

        export_lif = _load_module_from_path(
            "_wave_d_export_lif", REPO_ROOT / "notebooks" / "export_data" / "export_lif_data.py"
        )
        corrupt_src = tmp_path / "corrupt.ome.tif"
        corrupt_dst = tmp_path / "corrupt_out.ome.tif"
        corrupt_src.write_bytes(b"not a valid tiff file")
        with pytest.raises(Exception):
            export_lif._copy_with_max_projection(corrupt_src, corrupt_dst)
        assert not corrupt_dst.exists()
    finally:
        if added_root and repo_str in sys.path:
            sys.path.remove(repo_str)


def test_audit_8917da0_scripts_and_tasep_regressions(tmp_path):
    """Regressions for Audit 8917da0 scripts, provenance, exporters, FRAP utils, and TASEP fixes."""
    import hashlib
    import tifffile
    from microlive.utils import model_downloader

    def _load_module_from_path(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    repo_str = str(REPO_ROOT)
    added_root = repo_str not in sys.path
    if added_root:
        sys.path.insert(0, repo_str)
    try:
        # #32: download_url_to_file writes durable .provenance.json sidecar
        dst = tmp_path / "weights.pt"
        payload = b"synthetic-weights-bytes"
        expected_sha = hashlib.sha256(payload).hexdigest()

        class _OkStream:
            def __init__(self):
                self.done = False

            def info(self):
                return SimpleNamespace(get_all=lambda _k: None)

            def read(self, _n):
                if self.done:
                    return b""
                self.done = True
                return payload

            def close(self):
                pass

        with patch.object(model_downloader, "urlopen", return_value=_OkStream()):
            model_downloader.download_url_to_file(
                "https://example.invalid/weights.pt", dst, expected_sha256=expected_sha, progress=False
            )
        prov_path = Path(f"{dst}.provenance.json")
        assert prov_path.exists()
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        assert prov["sha256"] == expected_sha and prov["expected_sha256"] == expected_sha

        # #01 & #12: export_lif_data _copy_with_max_projection, TimeIncrement<=0 omitted, scalebar guard
        export_lif = _load_module_from_path(
            "_audit_export_lif", REPO_ROOT / "notebooks" / "export_data" / "export_lif_data.py"
        )
        tzyx_src = tmp_path / "tzyx.ome.tif"
        tzyx_dst = tmp_path / "tzyx_max.ome.tif"
        arr_tzyx = np.zeros((2, 3, 8, 10), dtype=np.uint16)
        arr_tzyx[:, 2, 3, 4] = 777
        tifffile.imwrite(
            str(tzyx_src), arr_tzyx, ome=True,
            metadata={"axes": "TZYX", "PhysicalSizeX": 0.13, "PhysicalSizeY": 0.13, "PhysicalSizeZ": 0.30},
        )
        export_lif._copy_with_max_projection(tzyx_src, tzyx_dst)
        with tifffile.TiffFile(str(tzyx_dst)) as tif:
            out_arr = tif.asarray()
            assert out_arr.shape == (2, 8, 10) and int(out_arr[0, 3, 4]) == 777
            assert "SizeZ=\"1\"" in (tif.ome_metadata or "")

        tzcyx_src = tmp_path / "tzcyx.ome.tif"
        tzcyx_dst = tmp_path / "tzcyx_max.ome.tif"
        arr_tzcyx = np.zeros((2, 3, 2, 8, 10), dtype=np.uint16)
        arr_tzcyx[:, 1, 1, 2, 3] = 555
        tifffile.imwrite(str(tzcyx_src), arr_tzcyx, ome=True, metadata={"axes": "TZCYX"})
        export_lif._copy_with_max_projection(tzcyx_src, tzcyx_dst)
        with tifffile.TiffFile(str(tzcyx_dst)) as tif:
            out_tzcyx = tif.asarray()
            assert out_tzcyx.shape == (2, 2, 8, 10) and int(out_tzcyx[0, 1, 2, 3]) == 555

        no_z_src = tmp_path / "tyx.ome.tif"
        no_z_dst = tmp_path / "tyx_copy.ome.tif"
        arr_tyx = np.arange(48, dtype=np.uint16).reshape(2, 4, 6)
        tifffile.imwrite(str(no_z_src), arr_tyx, ome=True, metadata={"axes": "TYX"})
        export_lif._copy_with_max_projection(no_z_src, no_z_dst)
        assert np.array_equal(tifffile.imread(str(no_z_dst)), arr_tyx)

        dt0_tif = tmp_path / "dt0.ome.tif"
        export_lif.export_ome_tif(
            np.zeros((2, 1, 8, 8, 1), dtype=np.uint16), dt0_tif,
            voxel_yx_nm=130.0, voxel_z_nm=300.0, time_interval=0.0,
            bit_depth=16, channel_names=["Ch0"], max_projection=True,
        )
        with tifffile.TiffFile(str(dt0_tif)) as tif:
            assert "TimeIncrement=" not in (tif.ome_metadata or "")

        with pytest.raises(ValueError, match="voxel_yx_nm"):
            export_lif.export_avi(
                np.zeros((2, 1, 8, 8, 1), dtype=np.uint16),
                tmp_path / "no_cal.avi",
                voxel_yx_nm=None,
                time_interval=1.0,
                show_timestamp=False,
                show_scalebar=True,
            )

        montage_mod = _load_module_from_path(
            "_audit_montage", REPO_ROOT / "notebooks" / "export_data" / "montage.py"
        )
        with pytest.raises(ValueError, match="voxel_yx_nm"):
            montage_mod._render_single_frame(
                np.zeros((1, 8, 8, 1), dtype=np.uint16), 0, [0], ["gray"],
                ["Ch0"], 1, None, 1.0, True, False,
                [0.0], [100.0], 0.0, 0.0, 4.0, 4.0, 100,
            )

        # #02, #06, #18, #34: frap_utilities spacing metadata, strict loading, plot_mean_trajectories_all, shift_for_top
        frap_utils = _load_module_from_path(
            "_audit_frap_utilities", REPO_ROOT / "notebooks" / "FRAP_examples" / "frap_utilities.py"
        )
        frap_3d = tmp_path / "frap_3d.tif"
        frap_utils.save_image_as_tiff(
            np.zeros((1, 3, 8, 10, 1), dtype=np.uint16), frap_3d,
            pixel_xy_um=0.2, voxel_z_um=0.30,
        )
        with tifffile.TiffFile(str(frap_3d)) as tif:
            ij = tif.imagej_metadata or {}
            assert ij.get("unit") == "um" and ij.get("spacing") == pytest.approx(0.30)

        amb_root = tmp_path / "amb_frap"
        amb_sub = amb_root / "condA_condB"
        amb_sub.mkdir(parents=True)
        pd.DataFrame({"frame": [0], "mean_roi_frap": [1.0], "image_name": ["c1"]}).to_csv(
            amb_sub / "df_data.csv", index=False
        )
        with pytest.raises(ValueError, match="multiple|ambiguous|Ambiguous"):
            frap_utils.load_frap_datasets(
                amb_root, {"condA": ["condA"], "condB": ["condB"]}, ["condA", "condB"],
                apply_quality_check=False,
            )

        dup_root = tmp_path / "dup_frap"
        dup_sub = dup_root / "only_condA"
        dup_sub.mkdir(parents=True)
        for fn in ("a.csv", "b.csv"):
            pd.DataFrame({"frame": [0], "mean_roi_frap": [1.0], "image_name": ["c1"]}).to_csv(
                dup_sub / fn, index=False
            )
        with pytest.raises(ValueError, match="Multiple|multiple|eligible"):
            frap_utils.load_frap_datasets(
                dup_root, {"condA": ["condA"]}, ["condA"], apply_quality_check=False
            )

        import matplotlib.pyplot as plt
        df_plot = pd.DataFrame({
            "frame": [0, 1, 2, 0, 1, 2],
            "mean_roi_frap": [1.0, 0.3, 0.7, 1.0, 0.4, 0.8],
            "dataset_type": ["A", "A", "A", "A", "A", "A"],
            "cell_id": ["c1", "c1", "c1", "c2", "c2", "c2"],
            "subfolder_id": ["s1", "s1", "s1", "s1", "s1", "s1"],
            "image_name": ["c1", "c1", "c1", "c2", "c2", "c2"],
        })
        with patch.object(plt, "show"):
            frap_utils.plot_mean_trajectories_all(
                df_plot, selected_datasets=["A"], selected_field="mean_roi_frap",
                apply_quality_check=False, apply_min_max_normalization=False,
                results_folder=tmp_path,
            )
        plt.close("all")

        # #20: run_test_gui.generate_report tolerates missing Photobleaching/MSD keys without TypeError
        sim_tests_dir = str(REPO_ROOT / "simulations" / "tests")
        added_sim_tests = sim_tests_dir not in sys.path
        if added_sim_tests:
            sys.path.insert(0, sim_tests_dir)
        try:
            rtg = _load_module_from_path(
                "_audit_rtg", REPO_ROOT / "simulations" / "tests" / "run_test_gui.py"
            )
        finally:
            if added_sim_tests and sim_tests_dir in sys.path:
                sys.path.remove(sim_tests_dir)
        rep = rtg.generate_report(
            {
                "Photobleaching": {"passed": False, "missing_key": "k_decay"},
                "MSD": {"passed": False, "error": "missing_data"},
            },
            tmp_path / "gui_rep.md",
            {},
        )
        assert "k_decay" in rep and "MSD" in rep

        # #07, #08/#39, #29, #30: TASEP_models direct local checks (no network)
        tasep = _load_module_from_path(
            "_audit_tasep", REPO_ROOT / "modeling" / "TASEP" / "TASEP_models.py"
        )
        with pytest.raises(ValueError, match="multiple of 3"):
            tasep.compute_CAI("ATGGC")
        with pytest.raises(ValueError, match="invalid nucleotide"):
            tasep.compute_CAI("ATGNNN")
        assert np.isnan(tasep.compute_CAI("ATGTGG", skip_start=True))
        with pytest.raises(ValueError, match="finite"):
            tasep.simulate_TASEP_SSA(ki=float("nan"), ke=1.0, gene_length=10, t_max=2.0, number_repetitions=1)
        with pytest.raises(ValueError, match="constant_elongation_rate"):
            tasep.simulate_TASEP_SSA(
                ki=0.5, ke=np.ones(10), gene_length=10, t_max=2.0,
                constant_elongation_rate=1.0, pause_location=2, pause_elongation_rate=0.1,
                number_repetitions=1,
            )
        # Verify t=0 starts strictly empty (càdlàg) with scalar ke and pause_location=0 valid
        _, list_occ_0, _, _ = tasep.simulate_TASEP_SSA(
            ki=1.0, ke=2.0, gene_length=10, t_max=3.0, time_interval_in_seconds=1.0,
            number_repetitions=2, pause_location=0, pause_elongation_rate=0.5,
            n_jobs=1, fast_output=0,
        )
        assert len(list_occ_0) == 2
        assert np.all(list_occ_0[0][:, 0] == 0.0) and np.all(list_occ_0[1][:, 0] == 0.0)

        # #19: run_test.test_position_accuracy defines cytosol_2d without NameError on 3D masks
        sim_tests_dir = str(REPO_ROOT / "simulations" / "tests")
        added_sim_tests = sim_tests_dir not in sys.path
        if added_sim_tests:
            sys.path.insert(0, sim_tests_dir)
        try:
            rt_mod = _load_module_from_path(
                "_audit_rt", REPO_ROOT / "simulations" / "tests" / "run_test.py"
            )
        finally:
            if added_sim_tests and sim_tests_dir in sys.path:
                sys.path.remove(sim_tests_dir)
        m3d_cyto = np.ones((2, 16, 16), dtype=np.uint8)
        m3d_nuc = np.zeros((2, 16, 16), dtype=np.uint8)
        gt_min = pd.DataFrame({
            "frame": [0, 1], "particle": [0, 0], "cell_id": [1, 1],
            "ch": [0, 0], "spot_type": [0, 0], "x": [8.0, 8.2], "y": [8.0, 8.1], "z": [1.0, 1.0],
        })
        trk_min = pd.DataFrame({
            "frame": [0, 1], "particle": [0, 0], "cell_id": [1, 1],
            "x": [8.0, 8.2], "y": [8.0, 8.1], "z": [1.0, 1.0],
        })
        res_pos = rt_mod.test_position_accuracy(
            np.zeros((2, 2, 16, 16, 1), dtype=np.uint16),
            gt_min, (m3d_cyto, m3d_nuc),
            {"image": {"voxel_size_z_nm": 300.0, "voxel_size_yx_nm": 130.0}},
            df_tracked=trk_min,
        )
        assert res_pos["n_tracked"] == 2

        # #26: run_filter_and_rename cleans staged TIF on AVI failure & removes stale manifest
        rfr = _load_module_from_path(
            "_audit_rfr", REPO_ROOT / "notebooks" / "export_data" / "run_filter_and_rename.py"
        )
        lif_dir = tmp_path / "rfr_lifs"
        res_dir = tmp_path / "rfr_results"
        out_base = tmp_path / "rfr_out"
        lif_dir.mkdir()
        rfr_scene_dir = res_dir / "results_sample_scene0"
        rfr_scene_dir.mkdir(parents=True)
        (rfr_scene_dir / "tracking_results.csv").write_text("frame,x,y\n0,1,1\n", encoding="utf-8")
        (lif_dir / "sample.lif").write_bytes(b"fake")
        tag_out = out_base / "tagA"
        tag_out.mkdir(parents=True)
        stale_manifest = tag_out / "export_manifest.csv"
        stale_manifest.write_text("Seq\n1\n", encoding="utf-8")

        class _FakeRfrLif:
            def __init__(self, *args, **kwargs):
                pass

            def read(self):
                return (None, ["scene0"], 0.13, 0.30, ["Ch0"], 1, [1.0], 16, None, None, None)

            def get_scene_pixel_sizes_um(self, idx):
                return (0.13, 0.30)

            def read_scene(self, idx):
                return np.zeros((2, 1, 8, 8, 1), dtype=np.uint16)

        def _fake_export_tif(image_stack, out_path, **kwargs):
            Path(out_path).write_bytes(b"staged-tif")

        with (
            patch.object(rfr.mi, "ReadLif", _FakeRfrLif),
            patch.object(rfr, "export_ome_tif", side_effect=_fake_export_tif),
            patch.object(rfr, "export_avi", side_effect=RuntimeError("avi boom")),
        ):
            kept, skipped, manifest = rfr._process_tag(
                "tagA",
                {"lif_folder": str(lif_dir), "results_folder": str(res_dir), "rename_prefix": "S"},
                str(out_base),
                start_index=1, zero_pad=3,
                should_export_tif=True, should_export_video=True,
                should_max_project=False, is_dry_run=False, video_options={},
            )
        assert kept == 0 and skipped == 1 and manifest is None
        assert not stale_manifest.exists()
        assert list(tag_out.rglob("*.ome.tif")) == []
        assert list(tag_out.rglob("*.tmp*")) == []

        # #34: plot_merged_image with ROI near top edge preserves crop without error
        img_pm = np.zeros((2, 1, 40, 40, 2), dtype=np.uint16)
        img_pm[:, :, 4:10, 18:24, :] = 500
        m_pm = np.zeros((2, 40, 40), dtype=np.uint8)
        m_pm[:, 2:12, 16:26] = 1
        roi_pm = np.array([[20.0, 5.0], [20.0, 5.0]])
        with patch.object(plt, "show"):
            out_pm = frap_utils.plot_merged_image(
                img_pm, roi_pm, length_kymograph_line=10,
                cmap_list_imagej=["Greens", "Reds"],
                masks_TXY=m_pm, min_size_image=32,
                frame=0, results_folder=tmp_path,
            )
        plt.close("all")
        assert Path(out_pm).exists()
    finally:
        if added_root and repo_str in sys.path:
            sys.path.remove(repo_str)


def test_wave4_notebook_helpers_and_packaging_regressions(tmp_path):
    """Wave 4: frap_utilities 5D/channel_order fixes, montage None-metadata guard, and direct torch dep."""
    import importlib.util

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"torch>=2.0"' in pyproject

    spec_frap = importlib.util.spec_from_file_location(
        "wave4_frap_utilities",
        REPO_ROOT / "notebooks" / "FRAP_examples" / "frap_utilities.py",
    )
    frap_utils = importlib.util.module_from_spec(spec_frap)
    spec_frap.loader.exec_module(frap_utils)

    # Default list_selected_frames=None & selected_color_channel=None stays 5D and writes PNG
    img_5d = np.full((15, 1, 20, 20, 2), 100, dtype=np.uint16)
    img_5d[:, 0, 8:12, 8:12, 0] = 500
    out_rep = frap_utils.plot_images_frap_all_channels_representative(
        img_5d, plot_name="wave4_rep", results_folder=tmp_path
    )
    assert Path(out_rep).exists()

    # 2-channel plot_merged_image with channel_order=[0, 1] succeeds cleanly
    roi_pm = np.array([[10.0, 10.0], [10.0, 10.0]])
    out_m = frap_utils.plot_merged_image(
        img_5d, roi_pm, length_kymograph_line=6,
        cmap_list_imagej=["Greens", "Reds"],
        channel_order=[0, 1], frame=0, plot_name="wave4_merge", results_folder=tmp_path,
    )
    assert Path(out_m).exists()

    # montage.py launch_viewer handles None metadata safely without TypeError
    montage_src = (REPO_ROOT / "notebooks" / "export_data" / "montage.py").read_text(encoding="utf-8")
    assert "voxel_yx_nm is not None else 'N/A'" in montage_src
    assert "time_interval is not None else 'N/A'" in montage_src



