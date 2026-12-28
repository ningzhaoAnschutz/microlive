"""Comprehensive end-to-end GUI, button, synthetic, and real-data verification.

Invoked via ``MicroLive --verify-e2e ...`` (works identically inside frozen
PyInstaller bundles on macOS/Windows and from source environments).

All generated image/mask fixtures in Phase A are explicitly **synthetic**
software-test inputs, never experimental observations. Real experimental
datasets passed via ``--real-*`` are opened strictly read-only.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback
from typing import Any, Callable

import numpy as np
import pandas as pd
import tifffile

from microlive import __version__
from microlive.utils.device import get_device_info
from microlive.utils.resources import get_aurora_app_icon_path
from microlive.utils.runtime import is_frozen_bundle


EXPECTED_TAB_COUNT = 12


def _slugify(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or "tab"


def _pump_events(app, iterations: int = 4, sleep_s: float = 0.015) -> None:
    for _ in range(iterations):
        app.processEvents()
        if sleep_s > 0:
            time.sleep(sleep_s)


def _write_synthetic_2cell_fixture(out_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Generate explicitly synthetic 2-cell 2-channel 5D OME-TIFF + non-contiguous masks.

    Labels are ``{0: background, 1: cell A, 5: cell B}`` to exercise FLOW-02
    non-contiguous label preservation across overlays, tracking, and exports.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    t_len, z_len, y_len, x_len, c_len = 12, 2, 160, 160, 2
    yy, xx = np.mgrid[0:y_len, 0:x_len]

    cyto_mask = np.zeros((y_len, x_len), dtype=np.uint16)
    nuc_mask = np.zeros((y_len, x_len), dtype=np.uint16)

    cells = [
        (1, 54.0, 54.0, 34.0, 14.0),
        (5, 108.0, 108.0, 34.0, 14.0),
    ]
    for label, cy, cx, r_cyto, r_nuc in cells:
        c_region = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r_cyto ** 2
        n_region = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r_nuc ** 2
        cyto_mask[c_region] = label
        nuc_mask[n_region] = label

    # 3 cytosolic + 1 nuclear spot per cell; 3 colocalized (Ch0+Ch1), 1 Ch0-only
    spot_specs = []
    for label, cy, cx, _rc, _rn in cells:
        offsets = [
            (-18.0, -14.0, True),   # cytosolic, colocalized
            (18.0, -14.0, True),    # cytosolic, colocalized
            (-16.0, 18.0, False),   # cytosolic, Ch0-only
            (2.0, -2.0, True),      # nuclear, colocalized
        ]
        for dy, dx, coloc in offsets:
            pos_y = np.zeros(t_len, dtype=np.float64)
            pos_x = np.zeros(t_len, dtype=np.float64)
            pos_y[0] = cy + dy
            pos_x[0] = cx + dx
            for t in range(1, t_len):
                pos_y[t] = pos_y[t - 1] + rng.normal(0.0, 0.35)
                pos_x[t] = pos_x[t - 1] + rng.normal(0.0, 0.35)
            spot_specs.append((label, pos_y, pos_x, coloc))

    # Mild stage drift so Registration performs measurable alignment
    drift_y = [0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.0, 1.5, 1.0, 0.5, 0.0, 0.0]
    drift_x = [0.0, 0.5, 1.0, 1.5, 2.0, 2.0, 1.5, 1.0, 0.5, 0.0, 0.0, 0.5]

    k_rates = (0.025, 0.035)
    movie = np.zeros((t_len, c_len, z_len, y_len, x_len), dtype=np.float32)

    for t in range(t_len):
        dy_t, dx_t = drift_y[t], drift_x[t]
        yy_s = yy - dy_t
        xx_s = xx - dx_t
        cyto_shift = np.zeros((y_len, x_len), dtype=bool)
        nuc_shift = np.zeros((y_len, x_len), dtype=bool)
        for _label, cy, cx, r_cyto, r_nuc in cells:
            cyto_shift |= ((yy_s - cy) ** 2 + (xx_s - cx) ** 2) <= r_cyto ** 2
            nuc_shift |= ((yy_s - cy) ** 2 + (xx_s - cx) ** 2) <= r_nuc ** 2

        for c in range(c_len):
            decay = float(np.exp(-k_rates[c] * t))
            plane_base = np.full((y_len, x_len), 120.0, dtype=np.float32)
            plane_base[cyto_shift] += 260.0 * decay
            plane_base[nuc_shift] += 180.0 * decay

            for z in range(z_len):
                z_factor = 1.0 if z == 0 else 0.72
                frame_plane = plane_base.copy()
                for _label, py_arr, px_arr, coloc in spot_specs:
                    if c == 1 and not coloc:
                        continue
                    sy = py_arr[t] + dy_t
                    sx = px_arr[t] + dx_t
                    amp = (2200.0 if c == 0 else 1900.0) * decay * z_factor
                    frame_plane += (
                        amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.45 ** 2))
                    ).astype(np.float32)
                noise = rng.normal(loc=0.0, scale=10.0, size=(y_len, x_len)).astype(np.float32)
                movie[t, c, z] = np.clip(frame_plane + noise, 0, 65535)

    tif_path = out_dir / "synthetic_e2e_2cell.ome.tif"
    tifffile.imwrite(
        tif_path,
        movie.astype(np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.13,
            "PhysicalSizeY": 0.13,
            "PhysicalSizeZ": 0.30,
            "TimeIncrement": 1.0,
            "Channel": {"Name": ["SyntheticCh0", "SyntheticCh1"]},
        },
    )

    cyto_path = out_dir / "synthetic_cyto_mask.tif"
    nuc_path = out_dir / "synthetic_nuc_mask.tif"
    tifffile.imwrite(cyto_path, cyto_mask, photometric="minisblack")
    tifffile.imwrite(nuc_path, nuc_mask, photometric="minisblack")

    # 2-frame synthetic TYX mask used solely to verify Segmentation Play button
    tyx_cyto_path = out_dir / "synthetic_cyto_mask_tyx.tif"
    tifffile.imwrite(
        tyx_cyto_path,
        np.stack([cyto_mask, cyto_mask], axis=0),
        photometric="minisblack",
    )
    return tif_path, cyto_path, nuc_path, tyx_cyto_path


class _DialogController:
    """Programmable queue for QFileDialog/QMessageBox/QInputDialog interception."""

    def __init__(self) -> None:
        self.open_file_queue: list[str] = []
        self.open_files_queue: list[list[str]] = []
        self.save_file_queue: list[str] = []
        self.existing_dir_queue: list[str] = []
        self.question_default = None
        self.modal_messages: list[dict[str, str]] = []
        self.critical_count = 0

    def reset_queues(self) -> None:
        self.open_file_queue.clear()
        self.open_files_queue.clear()
        self.save_file_queue.clear()
        self.existing_dir_queue.clear()


@contextmanager
def _patched_qt_dialogs(controller: _DialogController):
    from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMenu, QMessageBox

    orig = {
        "mb_info": QMessageBox.information,
        "mb_warn": QMessageBox.warning,
        "mb_crit": QMessageBox.critical,
        "mb_quest": QMessageBox.question,
        "mb_exec": QMessageBox.exec_,
        "menu_exec": QMenu.exec_,
        "fd_open": QFileDialog.getOpenFileName,
        "fd_opens": QFileDialog.getOpenFileNames,
        "fd_save": QFileDialog.getSaveFileName,
        "fd_dir": QFileDialog.getExistingDirectory,
        "id_dbl": QInputDialog.getDouble,
        "id_int": QInputDialog.getInt,
        "id_txt": QInputDialog.getText,
    }

    def _record_mb(kind: str, _parent, title, text, *_args, **_kwargs):
        msg = {"level": kind, "title": str(title), "text": str(text)}
        controller.modal_messages.append(msg)
        if kind == "critical":
            controller.critical_count += 1
        if kind == "question":
            return controller.question_default if controller.question_default is not None else QMessageBox.Yes
        return QMessageBox.Ok

    def _fd_open(*_args, **_kwargs):
        val = controller.open_file_queue.pop(0) if controller.open_file_queue else ""
        return (val, "All Files (*)")

    def _fd_opens(*_args, **_kwargs):
        val = controller.open_files_queue.pop(0) if controller.open_files_queue else []
        return (val, "All Files (*)")

    def _fd_save(_parent, _caption="", _dir="", filt="", *_args, **_kwargs):
        val = controller.save_file_queue.pop(0) if controller.save_file_queue else ""
        chosen_filter = filt.split(";;")[0] if isinstance(filt, str) and filt else "All Files (*)"
        return (val, chosen_filter)

    def _fd_dir(*_args, **_kwargs):
        return controller.existing_dir_queue.pop(0) if controller.existing_dir_queue else ""

    def _mb_exec(self_box):
        controller.modal_messages.append(
            {"level": "exec_", "title": str(self_box.windowTitle()), "text": str(self_box.text())}
        )
        return QMessageBox.Ok

    QMessageBox.information = staticmethod(lambda *a, **kw: _record_mb("information", *a, **kw))
    QMessageBox.warning = staticmethod(lambda *a, **kw: _record_mb("warning", *a, **kw))
    QMessageBox.critical = staticmethod(lambda *a, **kw: _record_mb("critical", *a, **kw))
    QMessageBox.question = staticmethod(lambda *a, **kw: _record_mb("question", *a, **kw))
    QMessageBox.exec_ = _mb_exec
    QMenu.exec_ = lambda self_menu, *a, **kw: None
    QFileDialog.getOpenFileName = staticmethod(_fd_open)
    QFileDialog.getOpenFileNames = staticmethod(_fd_opens)
    QFileDialog.getSaveFileName = staticmethod(_fd_save)
    QFileDialog.getExistingDirectory = staticmethod(_fd_dir)
    QInputDialog.getDouble = staticmethod(lambda _p, _t, _l, val=1.0, *a, **kw: (float(val), True))
    QInputDialog.getInt = staticmethod(lambda _p, _t, _l, val=1, *a, **kw: (int(val), True))
    QInputDialog.getText = staticmethod(lambda _p, _t, _l, *a, **kw: ("e2e_test", True))
    try:
        yield controller
    finally:
        QMessageBox.information = orig["mb_info"]
        QMessageBox.warning = orig["mb_warn"]
        QMessageBox.critical = orig["mb_crit"]
        QMessageBox.question = orig["mb_quest"]
        QMessageBox.exec_ = orig["mb_exec"]
        QMenu.exec_ = orig["menu_exec"]
        QFileDialog.getOpenFileName = orig["fd_open"]
        QFileDialog.getOpenFileNames = orig["fd_opens"]
        QFileDialog.getSaveFileName = orig["fd_save"]
        QFileDialog.getExistingDirectory = orig["fd_dir"]
        QInputDialog.getDouble = orig["id_dbl"]
        QInputDialog.getInt = orig["id_int"]
        QInputDialog.getText = orig["id_txt"]


def _find_button_by_text(container, exact_text: str):
    from PyQt5.QtWidgets import QPushButton

    target = exact_text.strip().lower()
    for btn in container.findChildren(QPushButton):
        if btn.text().replace("\n", " ").strip().lower() == target:
            return btn
    return None


def _measure_tab_widgets(tab_widget) -> dict[str, Any]:
    from PyQt5.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QPushButton,
        QSlider,
        QSpinBox,
        QToolButton,
    )

    zero_size: list[str] = []
    clipped_buttons: list[str] = []
    checked = 0
    for widget in tab_widget.findChildren(
        (QPushButton, QToolButton, QCheckBox, QComboBox, QSlider, QSpinBox, QDoubleSpinBox)
    ):
        if not widget.isVisible():
            continue
        checked += 1
        w = widget.width()
        h = widget.height()
        label = widget.objectName() or (widget.text() if hasattr(widget, "text") else type(widget).__name__)
        label = str(label).replace("\n", " ").strip()
        if w <= 0 or h <= 0:
            zero_size.append(f"{type(widget).__name__}:{label}({w}x{h})")
        elif isinstance(widget, QPushButton):
            txt = widget.text().replace("&&", "&").strip()
            if txt:
                fm_w = widget.fontMetrics().horizontalAdvance(txt)
                if fm_w > w + 4:
                    clipped_buttons.append(f"{txt}(text={fm_w}px>w={w}px)")
    return {
        "visible_controls": checked,
        "zero_size": zero_size,
        "clipped_buttons": clipped_buttons,
    }


def _build_qapplication(qpa_mode: str):
    import matplotlib.pyplot as plt
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication

    from microlive.gui.app import _configure_windows_high_dpi_scaling
    from microlive.gui.styles import build_aurora_palette

    if qpa_mode == "offscreen":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    elif sys.platform == "darwin":
        os.environ.setdefault("QT_MAC_WANTS_LAYER", "1")

    _configure_windows_high_dpi_scaling()
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI", 9))
    elif sys.platform == "darwin":
        mac_font = QFont()
        mac_font.setPointSize(10)
        app.setFont(mac_font)
    else:
        app.setFont(QFont("Inter", 10))
    plt.style.use("dark_background")
    app.setPalette(build_aurora_palette(True))
    return app


def _font_metrics_snapshot(app, window) -> dict[str, Any]:
    from PyQt5.QtGui import QFontInfo, QFontMetrics

    font = app.font()
    info = QFontInfo(font)
    fm = QFontMetrics(font)
    sample_btn = getattr(window, "open_button", None)
    sample_btn_w = sample_btn.fontMetrics().horizontalAdvance("Export DataFrame") if sample_btn else 0
    return {
        "requested_family": font.family(),
        "resolved_family": info.family(),
        "point_size": float(info.pointSizeF()),
        "pixel_size": int(info.pixelSize()),
        "line_height_px": int(fm.height()),
        "sample_text_width_px": int(sample_btn_w),
        "device_pixel_ratio": float(window.devicePixelRatioF()),
        "qpa_platform": str(app.platformName()),
    }


def _check_spot_ring_overest(window) -> dict[str, Any]:
    result: dict[str, Any] = {}
    fig = getattr(window, "figure_tracking", None)
    if getattr(window, "canvas_tracking", None) is None or fig is None:
        return result
    axes = fig.get_axes()
    if not axes:
        return result
    ax = axes[0]
    for mode, w_px, h_px in (("full", 160.0, 160.0), ("zoom", 48.0, 48.0)):
        metrics = window._compute_spot_marker_metrics(fig, ax, w_px, h_px, spot_px=5.0)
        # Recompute expected limiting-axis diameter
        ax_pos = ax.get_position(original=True)
        avail_w = max(120.0, float(fig.get_figwidth()) * float(ax_pos.width) * 72.0)
        avail_h = max(120.0, float(fig.get_figheight()) * float(ax_pos.height) * 72.0)
        pts_per_px = min(avail_w / max(w_px, 1.0), avail_h / max(h_px, 1.0))
        expected = float(np.clip(7.0 * pts_per_px, 4.8, max(4.8, min(72.0, 0.35 * min(avail_w, avail_h)))))
        actual = float(metrics[0]) if isinstance(metrics, tuple) else float(metrics["spot_diameter_pts"])
        ratio = actual / expected if expected > 0 else float("nan")
        result[mode] = {
            "actual_pts": round(actual, 4),
            "expected_pts": round(expected, 4),
            "overest": round(ratio, 4),
        }
    return result


def _validate_real_paths(
    real_tif: Path | None,
    real_mask: Path | None,
    real_csv: Path | None,
    real_csv_mask: Path | None,
    real_lif: Path | None,
) -> None:
    for label, path in (
        ("--real-tif", real_tif),
        ("--real-mask", real_mask),
        ("--real-csv", real_csv),
        ("--real-csv-mask", real_csv_mask),
        ("--real-lif", real_lif),
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Required input for {label} not found: {path}")


def _extract_msd_normal_d(window) -> float | None:
    """Return the overall normal-diffusion D (µm²/s) from window.msd_fit_summary."""
    summary = getattr(window, "msd_fit_summary", None)
    if summary is None or len(summary) == 0:
        return None
    df = summary if isinstance(summary, pd.DataFrame) else pd.DataFrame(summary)
    if "D_um2_s" not in df.columns:
        return None
    if "scope" in df.columns:
        overall = df[df["scope"].astype(str).str.lower() == "overall"]
        if len(overall) > 0:
            df = overall
    if "model" in df.columns:
        normal = df[df["model"].astype(str).str.lower().str.contains("normal", na=False)]
        if len(normal) > 0:
            df = normal
    vals = pd.to_numeric(df["D_um2_s"], errors="coerce").dropna()
    if len(vals) == 0:
        return None
    return float(vals.iloc[0])


def _switch_subtab(widget, idx: int, app) -> None:
    if widget is not None and 0 <= idx < widget.count():
        widget.setCurrentIndex(idx)
        _pump_events(app, iterations=4, sleep_s=0.02)


def run_e2e_verification(
    output_dir: Path,
    report_path: Path | None = None,
    *,
    qpa_mode: str = "native",
    real_tif: Path | None = None,
    real_mask: Path | None = None,
    real_csv: Path | None = None,
    real_csv_mask: Path | None = None,
    real_lif: Path | None = None,
    max_real_frames: int = 10,
    include_cellpose: bool = True,
) -> int:
    """Execute complete synthetic + real-data QA directly inside MicroLive GUI."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path).resolve() if report_path else output_dir / "e2e_report.json"

    _validate_real_paths(real_tif, real_mask, real_csv, real_csv_mask, real_lif)

    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import LocationEvent, MouseEvent
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QPushButton

    from microlive.gui.app import GUI

    app = _build_qapplication(qpa_mode)

    errors: list[str] = []
    button_results: list[dict[str, Any]] = []
    mouse_results: list[dict[str, Any]] = []
    tested_button_ids: set[int] = set()
    synthetic_metrics: dict[str, Any] = {}
    real_metrics: dict[str, Any] = {}
    gui_quality: dict[str, Any] = {}
    teardown_info: dict[str, Any] = {}
    device_type = "unknown"

    controller = _DialogController()
    exports_dir = output_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    shots_dark_dir = output_dir / "shots_dark"
    shots_light_dir = output_dir / "shots_light"
    shots_real_dir = output_dir / "shots_real"
    for d in (shots_dark_dir, shots_light_dir, shots_real_dir):
        d.mkdir(parents=True, exist_ok=True)

    window = None
    with tempfile.TemporaryDirectory(prefix="microlive-e2e-synth-") as tmp_raw:
        synth_dir = Path(tmp_raw)
        synth_tif, synth_cyto, synth_nuc, synth_tyx = _write_synthetic_2cell_fixture(synth_dir)

        with _patched_qt_dialogs(controller):
            try:
                device_type = str(get_device_info().get("type", "unknown"))
                window = GUI(icon_path=get_aurora_app_icon_path())
                window.setAttribute(Qt.WA_ShowWithoutActivating, True)
                if qpa_mode == "offscreen":
                    window.setAttribute(Qt.WA_DontShowOnScreen, True)
                window.resize(1440, 900)
                window.show()
                _pump_events(app, iterations=6, sleep_s=0.03)

                # Discover all 74 QPushButtons across all 12 tabs
                all_tab_buttons: list[tuple[int, str, Any]] = []
                for ti in range(window.tabs.count()):
                    tname = window.tabs.tabText(ti)
                    for btn in window.tabs.widget(ti).findChildren(QPushButton):
                        all_tab_buttons.append((ti, tname, btn))

                def _click_btn(
                    btn,
                    name: str,
                    tab_idx: int,
                    *,
                    subtab_widget=None,
                    subtab_idx: int | None = None,
                    open_file: str | None = None,
                    open_files: list[str] | None = None,
                    save_file: str | None = None,
                    existing_dir: str | None = None,
                    expect_file: Path | None = None,
                    allow_disabled: bool = False,
                    skip_reason: str | None = None,
                    verify_fn: Callable[[], str | None] | None = None,
                    wait_iters: int = 5,
                ) -> bool:
                    if btn is None:
                        msg = f"Missing button widget: {name}"
                        errors.append(msg)
                        button_results.append(
                            {"name": name, "tab": tab_idx, "ok": False, "elapsed_ms": 0.0, "detail": msg}
                        )
                        return False

                    tested_button_ids.add(id(btn))
                    if skip_reason:
                        button_results.append(
                            {
                                "name": name,
                                "tab": tab_idx,
                                "ok": True,
                                "skipped": True,
                                "elapsed_ms": 0.0,
                                "detail": skip_reason,
                            }
                        )
                        return True

                    window.tabs.setCurrentIndex(tab_idx)
                    _pump_events(app, iterations=3, sleep_s=0.015)
                    if subtab_widget is not None and subtab_idx is not None:
                        _switch_subtab(subtab_widget, subtab_idx, app)

                    if not btn.isEnabled():
                        if allow_disabled:
                            button_results.append(
                                {
                                    "name": name,
                                    "tab": tab_idx,
                                    "ok": True,
                                    "skipped": True,
                                    "elapsed_ms": 0.0,
                                    "detail": "disabled_in_current_context",
                                }
                            )
                            return True
                        msg = f"Button {name!r} on tab {tab_idx} unexpectedly disabled"
                        errors.append(msg)
                        button_results.append(
                            {"name": name, "tab": tab_idx, "ok": False, "elapsed_ms": 0.0, "detail": msg}
                        )
                        return False

                    controller.reset_queues()
                    if open_file is not None:
                        controller.open_file_queue.append(open_file)
                    if open_files is not None:
                        controller.open_files_queue.append(open_files)
                    if save_file is not None:
                        controller.save_file_queue.append(save_file)
                    if existing_dir is not None:
                        controller.existing_dir_queue.append(existing_dir)

                    crit_before = controller.critical_count
                    t0 = time.perf_counter()
                    detail = ""
                    ok = True
                    try:
                        btn.click()
                        _pump_events(app, iterations=wait_iters, sleep_s=0.02)
                        if controller.critical_count > crit_before:
                            ok = False
                            recent = [m for m in controller.modal_messages if m["level"] == "critical"][-1]
                            detail = f"QMessageBox.critical: {recent['title']}: {recent['text']}"
                        elif expect_file is not None and (not expect_file.is_file() or expect_file.stat().st_size == 0):
                            ok = False
                            detail = f"Expected non-empty output file missing: {expect_file}"
                        elif verify_fn is not None:
                            err_txt = verify_fn()
                            if err_txt:
                                ok = False
                                detail = err_txt
                    except Exception as exc:
                        ok = False
                        detail = f"{type(exc).__name__}: {exc}"
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    if not ok:
                        errors.append(f"[{name}] {detail}")
                    button_results.append(
                        {"name": name, "tab": tab_idx, "ok": ok, "elapsed_ms": elapsed_ms, "detail": detail}
                    )
                    return ok

                def _click_toolbutton(tb, name: str, tab_idx: int) -> None:
                    tested_button_ids.add(id(tb))
                    window.tabs.setCurrentIndex(tab_idx)
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    t0 = time.perf_counter()
                    ok = True
                    detail = ""
                    try:
                        if tb.menu() is not None:
                            label_boxes = [
                                getattr(window, attr, None)
                                for attr in (
                                    "show_cluster_size_checkbox",
                                    "show_intensity_checkbox",
                                    "show_particle_id_checkbox",
                                    "tracking_time_text_checkbox",
                                )
                            ]
                            live_boxes = [cb for cb in label_boxes if cb is not None]
                            if not live_boxes:
                                raise RuntimeError("Labels popup menu has no associated checkboxes")
                            saved_states = [cb.isChecked() for cb in live_boxes]
                            for cb in live_boxes:
                                cb.setChecked(True)
                            if hasattr(window, "_sync_tracking_labels_button"):
                                window._sync_tracking_labels_button()
                            _pump_events(app, iterations=2, sleep_s=0.01)
                            checked_when_on = tb.isChecked()
                            for cb in live_boxes:
                                cb.setChecked(False)
                            if hasattr(window, "_sync_tracking_labels_button"):
                                window._sync_tracking_labels_button()
                            _pump_events(app, iterations=2, sleep_s=0.01)
                            checked_when_off = tb.isChecked()
                            for cb, st in zip(live_boxes, saved_states):
                                cb.setChecked(st)
                            if hasattr(window, "_sync_tracking_labels_button"):
                                window._sync_tracking_labels_button()
                            _pump_events(app, iterations=2, sleep_s=0.01)
                            detail = f"menu_checkboxes={len(live_boxes)}, on={checked_when_on}, off={checked_when_off}"
                        else:
                            was_checked = tb.isChecked()
                            tb.click()
                            _pump_events(app, iterations=3, sleep_s=0.015)
                            tb.click()
                            _pump_events(app, iterations=3, sleep_s=0.015)
                            if tb.isCheckable() and tb.isChecked() != was_checked:
                                tb.setChecked(was_checked)
                                _pump_events(app, iterations=2, sleep_s=0.01)
                    except Exception as exc:
                        ok = False
                        detail = f"{type(exc).__name__}: {exc}"
                    if not ok:
                        errors.append(f"[{name}] {detail}")
                    button_results.append(
                        {
                            "name": name,
                            "tab": tab_idx,
                            "ok": ok,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "detail": detail,
                        }
                    )

                def _fire_mouse(canvas, ev_name: str, ax, xdata, ydata, button=1, dblclick=False):
                    if ax is not None and xdata is not None and ydata is not None:
                        xd, yd = ax.transData.transform((float(xdata), float(ydata)))
                    else:
                        xd, yd = 5.0, 5.0
                    ev = MouseEvent(
                        ev_name,
                        canvas,
                        int(round(xd)),
                        int(round(yd)),
                        button=button,
                        dblclick=dblclick,
                    )
                    ev.inaxes = ax
                    ev.xdata = xdata
                    ev.ydata = ydata
                    canvas.callbacks.process(ev_name, ev)
                    return ev

                def _drag_selector(canvas, ax, x1: float, y1: float, x2: float, y2: float):
                    _fire_mouse(canvas, "button_press_event", ax, x1, y1, button=1)
                    _fire_mouse(canvas, "motion_notify_event", ax, x2, y2, button=1)
                    _fire_mouse(canvas, "button_release_event", ax, x2, y2, button=1)

                def _record_mouse(name: str, tab_idx: int, fn: Callable[[], str | None]) -> None:
                    t0 = time.perf_counter()
                    ok = True
                    detail = ""
                    try:
                        err_txt = fn()
                        if err_txt:
                            ok = False
                            detail = err_txt
                    except Exception as exc:
                        ok = False
                        detail = f"{type(exc).__name__}: {exc}"
                    if not ok:
                        errors.append(f"[MOUSE/{name}] {detail}")
                    mouse_results.append(
                        {
                            "name": name,
                            "tab": tab_idx,
                            "ok": ok,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "detail": detail,
                        }
                    )

                # ==========================================================
                # PHASE A: Synthetic 2-Cell Pipeline & Complete Button Audit
                # ==========================================================
                # --- Tab 0: Import ---
                _click_btn(
                    window.open_button,
                    "tab0.open_button",
                    0,
                    open_files=[str(synth_tif)],
                    verify_fn=lambda: None if window.image_stack is not None else "image_stack is None after open",
                )
                synthetic_metrics["shape"] = list(window.image_stack.shape) if window.image_stack is not None else None
                _click_btn(window.merge_color_channels_button, "tab0.merge_color_channels_button", 0)
                _click_btn(window.merge_color_channels_button, "tab0.merge_color_channels_off", 0)
                _click_btn(window.play_button_display, "tab0.play_button_display", 0, wait_iters=4)
                if getattr(window, "is_playing_display", False):
                    window.play_button_display.click()
                    _pump_events(app, iterations=3)
                if hasattr(window, "auto_stretch_display_button"):
                    _click_btn(window.auto_stretch_display_button, "tab0.auto_stretch_display_button", 0, wait_iters=3)
                    if not window.auto_stretch_display_button.isChecked():
                        window.auto_stretch_display_button.click()
                        _pump_events(app, iterations=2)
                if hasattr(window, "display_time_button"):
                    _click_btn(
                        window.display_time_button,
                        "tab0.display_time_button",
                        0,
                        wait_iters=2,
                        verify_fn=lambda: None if window.display_time_text_checkbox.isChecked() else "display_time_text_checkbox did not turn ON",
                    )
                    if window.display_time_button.isChecked():
                        window.display_time_button.click()
                        _pump_events(app, iterations=2)
                    if window.display_time_text_checkbox.isChecked():
                        errors.append("tab0.display_time_text_checkbox stayed ON after toggling off")
                if hasattr(window, "display_remove_bg_button"):
                    _click_btn(
                        window.display_remove_bg_button,
                        "tab0.display_remove_bg_button",
                        0,
                        wait_iters=2,
                        verify_fn=lambda: None if window.display_remove_background_checkbox.isChecked() else "display_remove_background_checkbox did not turn ON",
                    )
                    if window.display_remove_bg_button.isChecked():
                        window.display_remove_bg_button.click()
                        _pump_events(app, iterations=2)
                    if window.display_remove_background_checkbox.isChecked():
                        errors.append("tab0.display_remove_background_checkbox stayed ON after toggling off")

                # Frame range crop 0..9 + Apply + Full movie
                if hasattr(window, "frame_crop_start_spin") and hasattr(window, "frame_crop_end_spin"):
                    window.frame_crop_start_spin.setValue(0)
                    window.frame_crop_end_spin.setValue(9)
                    _pump_events(app, iterations=2)
                    _click_btn(
                        window.apply_frame_range_button,
                        "tab0.apply_frame_range_button",
                        0,
                        verify_fn=lambda: None if window.image_stack.shape[0] == 10 else f"Expected 10 frames, got {window.image_stack.shape[0]}",
                    )
                    _click_btn(
                        window.use_full_movie_button,
                        "tab0.use_full_movie_button",
                        0,
                        verify_fn=lambda: None if window.image_stack.shape[0] == 12 else f"Expected 12 frames, got {window.image_stack.shape[0]}",
                    )

                out_disp_png = exports_dir / "synth_display.png"
                out_disp_tif = exports_dir / "synth_raw.ome.tif"
                out_disp_vid = exports_dir / "synth_display.mp4"
                _click_btn(window.export_displayed_image_button, "tab0.export_displayed_image_button", 0, save_file=str(out_disp_png), expect_file=out_disp_png)
                _click_btn(window.export_tif_button, "tab0.export_tif_button", 0, save_file=str(out_disp_tif), expect_file=out_disp_tif)
                _click_btn(window.export_video_button, "tab0.export_video_button", 0, save_file=str(out_disp_vid), expect_file=out_disp_vid)

                # --- Tab 1: Registration ---
                _click_btn(
                    window.perform_registration_btn,
                    "tab1.perform_registration_btn",
                    1,
                    verify_fn=lambda: None if getattr(window, "registered_image", None) is not None else "registered_image is None",
                )
                _click_btn(window.play_button_reg, "tab1.play_button_reg", 1, wait_iters=3)
                if getattr(window, "is_playing_reg", False):
                    window.play_button_reg.click()
                    _pump_events(app, iterations=2)
                _click_btn(
                    window.remove_registration_btn,
                    "tab1.remove_registration_btn",
                    1,
                    verify_fn=lambda: None if getattr(window, "registered_image", None) is None else "registered_image not cleared",
                )

                # --- Tab 2: Segmentation (all 5 subtabs) ---
                seg_sub = window.segmentation_method_tabs
                _switch_subtab(seg_sub, 0, app)  # Watershed
                if hasattr(window, "watershed_threshold_slider"):
                    cur_v = window.watershed_threshold_slider.value()
                    window.watershed_threshold_slider.setValue(max(window.watershed_threshold_slider.minimum(), cur_v))
                    _pump_events(app, iterations=3)

                # Subtab 1: Cellpose
                if include_cellpose:
                    _click_btn(window.btn_run_cyto, "tab2.btn_run_cyto", 2, subtab_widget=seg_sub, subtab_idx=1, wait_iters=6)
                    _click_btn(window.btn_run_nuc, "tab2.btn_run_nuc", 2, subtab_widget=seg_sub, subtab_idx=1, wait_iters=6)
                    synthetic_metrics["cellpose_cyto_present"] = getattr(window, "cellpose_masks_cyto", None) is not None
                    synthetic_metrics["cellpose_nuc_present"] = getattr(window, "cellpose_masks_nuc", None) is not None
                else:
                    _click_btn(window.btn_run_cyto, "tab2.btn_run_cyto", 2, subtab_widget=seg_sub, subtab_idx=1, skip_reason="skip_cellpose flag")
                    _click_btn(window.btn_run_nuc, "tab2.btn_run_nuc", 2, subtab_widget=seg_sub, subtab_idx=1, skip_reason="skip_cellpose flag")
                _click_btn(window.btn_clear_cellpose, "tab2.btn_clear_cellpose", 2, subtab_widget=seg_sub, subtab_idx=1)

                # Subtab 2: Manual polygon (buttons + live mouse click & dblclick close)
                _switch_subtab(seg_sub, 2, app)

                def _mouse_manual_polygon():
                    window.canvas_segmentation.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    window.manual_polygon_points = []
                    _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 25, 25, button=1)
                    _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 85, 25, button=1)
                    _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 85, 85, button=1)
                    if len(window.manual_polygon_points) != 3:
                        return f"Expected 3 polygon points after 3 clicks, got {len(window.manual_polygon_points)}"
                    _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 25, 85, button=1, dblclick=True)
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    if window.segmentation_mask is None or int(np.sum(window.segmentation_mask > 0)) == 0:
                        return "Double-click failed to close polygon into a non-empty segmentation_mask"
                    return None

                _record_mouse("tab2.manual_polygon_click_and_dblclick_close", 2, _mouse_manual_polygon)
                _click_btn(window.btn_clear_manual_mask, "tab2.btn_clear_manual_mask_after_mouse", 2, subtab_widget=seg_sub, subtab_idx=2)
                window.manual_polygon_points = [(20, 20), (80, 20), (80, 80), (20, 80)]
                window.btn_finish_polygon.setEnabled(True)
                _click_btn(window.btn_finish_polygon, "tab2.btn_finish_polygon", 2, subtab_widget=seg_sub, subtab_idx=2)
                _click_btn(window.btn_clear_manual_mask, "tab2.btn_clear_manual_mask", 2, subtab_widget=seg_sub, subtab_idx=2)

                # Subtab 3: Import (test TYX play button briefly, then clear and import paired 2D non-contiguous masks)
                _click_btn(window.btn_import_cyto_mask, "tab2.btn_import_cyto_mask_tyx", 2, subtab_widget=seg_sub, subtab_idx=3, open_file=str(synth_tyx))
                _click_btn(window.play_button_segmentation, "tab2.play_button_segmentation", 2, subtab_widget=seg_sub, subtab_idx=3, allow_disabled=True, wait_iters=3)
                if getattr(window, "is_playing_segmentation", False):
                    window.play_button_segmentation.click()
                    _pump_events(app, iterations=2)
                _click_btn(window.btn_clear_imported_masks, "tab2.btn_clear_imported_masks", 2, subtab_widget=seg_sub, subtab_idx=3)

                # Re-import paired 2D masks with non-contiguous labels {1, 5}
                _click_btn(window.btn_import_cyto_mask, "tab2.btn_import_cyto_mask", 2, subtab_widget=seg_sub, subtab_idx=3, open_file=str(synth_cyto))
                _click_btn(window.btn_import_nuc_mask, "tab2.btn_import_nuc_mask", 2, subtab_widget=seg_sub, subtab_idx=3, open_file=str(synth_nuc))

                def _check_noncontig_labels():
                    c_mask = getattr(window, "cellpose_masks_cyto", None)
                    n_mask = getattr(window, "cellpose_masks_nuc", None)
                    if c_mask is None or n_mask is None:
                        return "Imported cytosol or nucleus mask is None"
                    c_labels = sorted(int(x) for x in np.unique(c_mask) if x > 0)
                    n_labels = sorted(int(x) for x in np.unique(n_mask) if x > 0)
                    synthetic_metrics["imported_cyto_labels"] = c_labels
                    synthetic_metrics["imported_nuc_labels"] = n_labels
                    if c_labels != [1, 5] or n_labels != [1, 5]:
                        return f"Expected non-contiguous labels [1, 5], got cyto={c_labels}, nuc={n_labels}"
                    return None

                err_lbl = _check_noncontig_labels()
                if err_lbl:
                    errors.append(f"[FLOW-02] {err_lbl}")

                # Subtab 4: Edit (Knife, Eraser, Undo, Reset, Apply && Save)
                _switch_subtab(seg_sub, 4, app)
                if hasattr(window, "edit_mask_selector") and window.edit_mask_selector.count() > 1:
                    window.edit_mask_selector.setCurrentIndex(1)
                    _pump_events(app, iterations=3)
                _click_btn(window.btn_tool_knife, "tab2.btn_tool_knife", 2, subtab_widget=seg_sub, subtab_idx=4)
                _click_btn(window.btn_tool_eraser, "tab2.btn_tool_eraser", 2, subtab_widget=seg_sub, subtab_idx=4)
                if getattr(window, "edit_working_mask", None) is not None:
                    window._push_undo("e2e eraser stroke 1")
                    window._apply_eraser_at(24, 54)
                    window._update_edit_buttons_state()
                    _pump_events(app, iterations=2)
                    _click_btn(window.btn_undo_edit, "tab2.btn_undo_edit", 2, subtab_widget=seg_sub, subtab_idx=4)

                    window._push_undo("e2e eraser stroke 2")
                    window._apply_eraser_at(24, 54)
                    window._update_edit_buttons_state()
                    _pump_events(app, iterations=2)
                    _click_btn(window.btn_reset_edits, "tab2.btn_reset_edits", 2, subtab_widget=seg_sub, subtab_idx=4)

                    window._push_undo("e2e harmless border edit")
                    window._apply_eraser_at(20, 54)
                    window._update_edit_buttons_state()
                    _pump_events(app, iterations=2)
                    _click_btn(window.btn_apply_edits, "tab2.btn_apply_edits", 2, subtab_widget=seg_sub, subtab_idx=4)

                    def _mouse_edit_knife_and_eraser():
                        window.canvas_segmentation.draw()
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        # Knife mouse clicks + double-click cut across cell 1
                        window.btn_tool_knife.click()
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        px_before = int(np.sum(window.edit_working_mask > 0))
                        _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 54, 15, button=1)
                        _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 54, 95, button=1)
                        _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 54, 95, button=1, dblclick=True)
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        # Eraser press -> drag -> release inside cell 1
                        window.btn_tool_eraser.click()
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        px_pre_erase = int(np.sum(window.edit_working_mask > 0))
                        _fire_mouse(window.canvas_segmentation, "button_press_event", window.ax_segmentation, 68, 54, button=1)
                        _fire_mouse(window.canvas_segmentation, "motion_notify_event", window.ax_segmentation, 74, 54, button=1)
                        _fire_mouse(window.canvas_segmentation, "button_release_event", window.ax_segmentation, 74, 54, button=1)
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        px_post_erase = int(np.sum(window.edit_working_mask > 0))
                        if px_post_erase >= px_pre_erase:
                            return f"Eraser mouse drag did not remove pixels: pre={px_pre_erase}, post={px_post_erase} (knife_pre={px_before})"
                        window.btn_undo_edit.click()
                        _pump_events(app, iterations=2, sleep_s=0.01)
                        px_after_undo = int(np.sum(window.edit_working_mask > 0))
                        if px_after_undo != px_pre_erase:
                            return f"Undo after eraser mouse drag mismatch: expected {px_pre_erase}, got {px_after_undo}"
                        return None

                    _record_mouse("tab2.edit_knife_and_eraser_mouse", 2, _mouse_edit_knife_and_eraser)
                else:
                    errors.append("[tab2.edit_mode] edit_working_mask was None when entering Edit subtab")

                # Re-import clean synthetic masks for deterministic downstream tracking
                _switch_subtab(seg_sub, 3, app)
                controller.open_file_queue.append(str(synth_cyto))
                window.btn_import_cyto_mask.click()
                _pump_events(app, iterations=3)
                controller.open_file_queue.append(str(synth_nuc))
                window.btn_import_nuc_mask.click()
                _pump_events(app, iterations=3)

                # Toggle Max Projection and Show Mask buttons OFF -> back ON
                _click_btn(window.seg_show_mask_button, "tab2.seg_show_mask_button_off", 2, subtab_widget=seg_sub, subtab_idx=3)
                _click_btn(window.seg_show_mask_button, "tab2.seg_show_mask_button_on", 2, subtab_widget=seg_sub, subtab_idx=3)
                _click_btn(window.seg_max_proj_button, "tab2.seg_max_proj_button_off", 2, subtab_widget=seg_sub, subtab_idx=3)
                _click_btn(window.seg_max_proj_button, "tab2.seg_max_proj_button_on", 2, subtab_widget=seg_sub, subtab_idx=3)

                out_seg_png = exports_dir / "synth_segmentation.png"
                out_seg_tif = exports_dir / "synth_mask.tif"
                out_seg_cyto = exports_dir / "synth_mask_cytosol.tif"
                out_seg_nuc = exports_dir / "synth_mask_nucleus.tif"
                _click_btn(window.export_segmentation_image_button, "tab2.export_segmentation_image_button", 2, save_file=str(out_seg_png), expect_file=out_seg_png)

                def _check_exported_masks():
                    if out_seg_cyto.is_file() and out_seg_cyto.stat().st_size > 0 and out_seg_nuc.is_file() and out_seg_nuc.stat().st_size > 0:
                        return None
                    if out_seg_tif.is_file() and out_seg_tif.stat().st_size > 0:
                        return None
                    return f"Expected mask export TIFFs missing under {exports_dir}"

                _click_btn(window.export_mask_button, "tab2.export_mask_button", 2, save_file=str(out_seg_tif), verify_fn=_check_exported_masks)

                # --- Tab 3: Photobleaching ---
                _click_btn(
                    window.run_photobleaching_button,
                    "tab3.run_photobleaching_button",
                    3,
                    verify_fn=lambda: None if getattr(window, "corrected_image", None) is not None else "corrected_image is None",
                )
                out_pb_png = exports_dir / "synth_photobleaching.png"
                _click_btn(window.export_photobleaching_button, "tab3.export_photobleaching_button", 3, save_file=str(out_pb_png), expect_file=out_pb_png)

                # --- Tab 4: Tracking (both channels Ch0 & Ch1) ---
                window.tabs.setCurrentIndex(4)
                _pump_events(app, iterations=4)
                if hasattr(window, "min_length_input"):
                    window.min_length_input.setValue(4)
                    window.min_length_trajectory = 4
                _click_btn(window.fixed_threshold_btn, "tab4.fixed_threshold_btn", 4)
                _click_btn(window.auto_threshold_btn, "tab4.auto_threshold_btn", 4)
                _click_btn(
                    window.threshold_step_up_btn,
                    "tab4.threshold_step_up_btn",
                    4,
                    verify_fn=(
                        lambda _before=int(window.threshold_slider.value()): (
                            None
                            if int(window.threshold_slider.value()) >= _before
                            else f"threshold_step_up decreased slider from {_before} to {window.threshold_slider.value()}"
                        )
                    ),
                )
                _click_btn(
                    window.threshold_step_down_btn,
                    "tab4.threshold_step_down_btn",
                    4,
                    verify_fn=(
                        lambda _before=int(window.threshold_slider.value()): (
                            None
                            if int(window.threshold_slider.value()) <= _before
                            else f"threshold_step_down increased slider from {_before} to {window.threshold_slider.value()}"
                        )
                    ),
                )
                # Nudge intensity sliders off defaults, then verify Reset button restores 0.1% / 99.95%
                window.min_percentile_slider_tracking.setValue(120)
                window.max_percentile_slider_tracking.setValue(1950)
                _pump_events(app, iterations=2)

                def _verify_contrast_reset():
                    mn = float(window.min_percentile_spinbox_tracking.value())
                    mx = float(window.max_percentile_spinbox_tracking.value())
                    if abs(mn - 0.1) > 0.05 or abs(mx - 99.95) > 0.05:
                        return f"Expected contrast reset to (0.1%, 99.95%), got ({mn}%, {mx}%)"
                    return None

                _click_btn(
                    window.tracking_reset_contrast_btn,
                    "tab4.tracking_reset_contrast_btn",
                    4,
                    verify_fn=_verify_contrast_reset,
                )
                _click_btn(window.detect_spots_button, "tab4.detect_spots_button", 4)
                _click_btn(window.detect_all_spots_button, "tab4.detect_all_spots_button", 4)

                # Track Ch0 and Ch1
                for ch_idx in range(2):
                    if hasattr(window, "channel_buttons_tracking") and ch_idx < len(window.channel_buttons_tracking):
                        window.channel_buttons_tracking[ch_idx].click()
                        _pump_events(app, iterations=3)
                    window.auto_threshold_btn.click()
                    _pump_events(app, iterations=3)
                    _click_btn(window.tracking_button, f"tab4.tracking_button_ch{ch_idx}", 4, wait_iters=8)

                def _check_synth_tracking():
                    df = getattr(window, "df_tracking", None)
                    if df is None or len(df) == 0:
                        return "df_tracking is empty after tracking Ch0 & Ch1"
                    ch_col = "spot_type" if "spot_type" in df.columns else ("channel" if "channel" in df.columns else None)
                    nuc_col = "is_nuc" if "is_nuc" in df.columns else ("is_nuclear" if "is_nuclear" in df.columns else None)
                    chs = sorted(int(x) for x in df[ch_col].dropna().unique()) if ch_col else []
                    cells = sorted(int(x) for x in df["cell_id"].dropna().unique()) if "cell_id" in df.columns else []
                    nuc_vals = sorted(bool(int(x)) for x in df[nuc_col].dropna().unique()) if nuc_col else []
                    synthetic_metrics["tracked_rows"] = int(len(df))
                    synthetic_metrics["tracked_channels"] = chs
                    synthetic_metrics["tracked_cell_ids"] = cells
                    synthetic_metrics["tracked_is_nuclear_values"] = nuc_vals
                    if chs != [0, 1]:
                        return f"Expected tracked channels [0, 1], got {chs}"
                    if len(cells) < 2:
                        return f"Expected 2 cells tracked, got cell_ids={cells}"
                    if True not in nuc_vals or False not in nuc_vals:
                        return f"Expected both nuclear and cytosolic detections, got {nuc_col}={nuc_vals}"
                    return None

                err_trk = _check_synth_tracking()
                if err_trk:
                    errors.append(f"[tab4.tracking] {err_trk}")

                # Explicit multi-process parallel tracking parity check (frozen ProcessPoolExecutor(spawn))
                try:
                    import microlive.microscopy as _mi_mod
                    _par_rng = np.random.default_rng(123)
                    _pT, _pZ, _pY, _pX, _pC = 12, 1, 96, 96, 1
                    _p_img = _par_rng.normal(100.0, 8.0, size=(_pT, _pZ, _pY, _pX, _pC)).clip(0, 65535).astype(np.float32)
                    _pyy, _pxx = np.mgrid[0:_pY, 0:_pX]
                    for _pt in range(_pT):
                        for _pcy, _pcx in ((30.0 + 0.1 * _pt, 30.0), (65.0, 65.0 - 0.1 * _pt)):
                            _p_img[_pt, 0, :, :, 0] += 900.0 * np.exp(-((_pyy - _pcy) ** 2 + (_pxx - _pcx) ** 2) / (2 * 1.4 ** 2))
                    _p_mask = np.zeros((_pY, _pX), dtype=np.int32)
                    _p_mask[10:86, 10:86] = 1
                    _p_workers = min(4, max(2, os.cpu_count() or 1))
                    _p_common = dict(
                        image=_p_img,
                        channels_spots=[0],
                        list_voxels=[500, 160],
                        channels_cytosol=[0],
                        channels_nucleus=None,
                        masks=_p_mask,
                        min_length_trajectory=4,
                        threshold_for_spot_detection=None,
                        yx_spot_size_in_px=5,
                        z_spot_size_in_px=2,
                        use_fixed_threshold=True,
                        fast_gaussian_fit=False,
                    )
                    _df_seq = _mi_mod.ParticleTracking(number_cores=1, **_p_common).run()[0][0]
                    _df_par = _mi_mod.ParticleTracking(number_cores=_p_workers, **_p_common).run()[0][0]
                    _seq_s = _df_seq.sort_values(["frame", "y", "x"]).reset_index(drop=True)
                    _par_s = _df_par.sort_values(["frame", "y", "x"]).reset_index(drop=True)
                    synthetic_metrics["parallel_tracking_workers"] = _p_workers
                    synthetic_metrics["parallel_tracking_rows"] = int(len(_par_s))
                    if len(_seq_s) == 0 or len(_seq_s) != len(_par_s):
                        errors.append(f"[parallel_tracking] row mismatch: seq={len(_seq_s)} par={len(_par_s)}")
                    else:
                        for _col in ("frame", "x", "y", "spot_int_ch_0", "psf_amplitude_ch_0", "particle"):
                            if _col in _seq_s.columns and _col in _par_s.columns:
                                if not np.allclose(
                                    _seq_s[_col].to_numpy(dtype=float),
                                    _par_s[_col].to_numpy(dtype=float),
                                    rtol=1e-6,
                                    atol=1e-6,
                                    equal_nan=True,
                                ):
                                    errors.append(f"[parallel_tracking] column {_col!r} mismatch between 1-core and {_p_workers}-core")
                                    break
                    # Confirm multi-process dispatch uses >=2 distinct worker PIDs when CPU >= 2
                    if _p_workers >= 2:
                        _pids = _mi_mod._run_tracking_parallel(
                            _mi_mod._tracking_probe_pid, [0.05] * 12, _p_workers
                        )
                        _n_uniq = len(set(_pids))
                        synthetic_metrics["parallel_tracking_unique_pids"] = _n_uniq
                        if os.getpid() in set(_pids):
                            errors.append(f"[parallel_tracking] probe ran in parent PID {os.getpid()}: {_pids}")
                        if _n_uniq < 2:
                            errors.append(f"[parallel_tracking] expected >=2 worker PIDs, got {_n_uniq}: {_pids}")
                except Exception as _par_exc:
                    errors.append(f"[parallel_tracking] {type(_par_exc).__name__}: {_par_exc}")

                for tb_attr in (
                    "tracking_spots_button",
                    "tracking_trajectories_button",
                    "tracking_masks_button",
                    "tracking_all_channels_button",
                    "tracking_remove_bg_button",
                    "auto_stretch_tracking_button",
                    "tracking_labels_button",
                ):
                    tb = getattr(window, tb_attr, None)
                    if tb is not None:
                        _click_toolbutton(tb, f"tab4.{tb_attr}", 4)

                # Verify balanced tracking_overlay_bar distribution & popupButton property
                if hasattr(window, "tracking_overlay_bar") and hasattr(window, "tracking_labels_button"):
                    ov_bar = window.tracking_overlay_bar
                    ov_btns = [
                        getattr(window, a, None)
                        for a in (
                            "tracking_spots_button",
                            "tracking_trajectories_button",
                            "tracking_masks_button",
                            "tracking_all_channels_button",
                            "tracking_remove_bg_button",
                            "auto_stretch_tracking_button",
                            "tracking_labels_button",
                        )
                    ]
                    if all(b is not None for b in ov_btns):
                        ov_rects = [(b, b.mapTo(ov_bar, b.rect().topLeft()), b.width()) for b in ov_btns]
                        first_y = ov_rects[0][1].y()
                        for b, tl, _w in ov_rects:
                            if abs(tl.y() - first_y) > 6:
                                errors.append(f"[tracking_overlay_bar] {b.text()!r} misaligned vertically")
                        for (b1, tl1, w1), (b2, tl2, _w2) in zip(ov_rects, ov_rects[1:]):
                            gap = tl2.x() - (tl1.x() + w1)
                            if gap < 0 or gap > 24:
                                errors.append(f"[tracking_overlay_bar] bad gap {gap}px between {b1.text()!r} and {b2.text()!r}")
                        span = (ov_rects[-1][1].x() + ov_rects[-1][2]) - ov_rects[0][1].x()
                        if span < int(ov_bar.width() * 0.88):
                            errors.append(f"[tracking_overlay_bar] span {span}px < 88% of {ov_bar.width()}px")
                        if window.tracking_labels_button.property("popupButton") is not True:
                            errors.append("[tracking_overlay_bar] tracking_labels_button popupButton property is not True")

                _click_btn(window.play_button_tracking, "tab4.play_button_tracking", 4, wait_iters=3)
                if getattr(window, "is_playing_tracking", False):
                    window.play_button_tracking.click()
                    _pump_events(app, iterations=2)

                out_trk_csv = exports_dir / "synth_tracking.csv"
                out_trk_png = exports_dir / "synth_tracking.png"
                out_trk_vid = exports_dir / "synth_tracking.mp4"
                _click_btn(window.export_data_button, "tab4.export_data_button", 4, save_file=str(out_trk_csv), expect_file=out_trk_csv)
                _click_btn(window.export_tracking_image_button, "tab4.export_tracking_image_button", 4, save_file=str(out_trk_png), expect_file=out_trk_png)
                _click_btn(window.export_tracking_video_button, "tab4.export_tracking_video_button", 4, save_file=str(out_trk_vid), expect_file=out_trk_vid)

                # --- Tab 5: MSD ---
                _click_btn(window.calculate_msd_button, "tab5.calculate_msd_button", 5, wait_iters=6)
                msd_d = _extract_msd_normal_d(window)
                synthetic_metrics["msd_calculated"] = bool(getattr(window, "msd_data", None))
                if msd_d is not None:
                    synthetic_metrics["msd_D_um2_s"] = round(msd_d, 6)
                out_msd_csv = exports_dir / "synth_msd.csv"
                out_msd_fit = exports_dir / "synth_msd_fit.csv"
                out_msd_png = exports_dir / "synth_msd.png"
                _click_btn(window.export_msd_dataframe_button, "tab5.export_msd_dataframe_button", 5, save_file=str(out_msd_csv), expect_file=out_msd_csv)
                _click_btn(window.export_msd_fit_summary_button, "tab5.export_msd_fit_summary_button", 5, save_file=str(out_msd_fit), expect_file=out_msd_fit)
                _click_btn(window.export_msd_plot_button, "tab5.export_msd_plot_button", 5, save_file=str(out_msd_png), expect_file=out_msd_png)

                # --- Tab 6: Distribution ---
                _click_btn(window.plot_intensity_button, "tab6.plot_intensity_button", 6)
                out_dist_png = exports_dir / "synth_distribution.png"
                _click_btn(window.export_intensity_button, "tab6.export_intensity_button", 6, save_file=str(out_dist_png), expect_file=out_dist_png)

                # --- Tab 7: Time Course ---
                _click_btn(window.plot_time_course_button, "tab7.plot_time_course_button", 7)
                out_tc_png = exports_dir / "synth_time_course.png"
                _click_btn(window.export_time_course_button, "tab7.export_time_course_button", 7, save_file=str(out_tc_png), expect_file=out_tc_png)

                # --- Tab 8: Correlation ---
                _click_btn(window.compute_correlations_button, "tab8.compute_correlations_button", 8, wait_iters=6)
                out_corr_png = exports_dir / "synth_correlation.png"
                _click_btn(window.export_correlation_image_button, "tab8.export_correlation_image_button", 8, save_file=str(out_corr_png), expect_file=out_corr_png)

                # --- Tab 9: Colocalization (all 4 subtabs) ---
                coloc_sub = window.coloc_subtabs
                # Subtab 0: Visual (ML CNN)
                _click_btn(window.compute_colocalization_button, "tab9.compute_colocalization_button", 9, subtab_widget=coloc_sub, subtab_idx=0, wait_iters=8)
                out_coloc_csv = exports_dir / "synth_coloc_visual.csv"
                out_coloc_png = exports_dir / "synth_coloc_visual.png"
                _click_btn(window.export_colocalization_data_button, "tab9.export_colocalization_data_button", 9, subtab_widget=coloc_sub, subtab_idx=0, save_file=str(out_coloc_csv), expect_file=out_coloc_csv)
                _click_btn(window.export_colocalization_image_button, "tab9.export_colocalization_image_button", 9, subtab_widget=coloc_sub, subtab_idx=0, save_file=str(out_coloc_png), expect_file=out_coloc_png)

                # Subtab 1: Verify Visual
                _click_btn(window.verify_visual_populate_button, "tab9.verify_visual_populate_button", 9, subtab_widget=coloc_sub, subtab_idx=1)
                vv_boxes = getattr(window, "verify_visual_checkboxes", []) or []
                synthetic_metrics["verify_visual_count"] = len(vv_boxes)
                if vv_boxes:
                    vv_boxes[0].setChecked(not vv_boxes[0].isChecked())
                    _pump_events(app, iterations=2)
                out_vv_csv = exports_dir / "synth_verify_visual.csv"
                _click_btn(window.verify_visual_export_button, "tab9.verify_visual_export_button", 9, subtab_widget=coloc_sub, subtab_idx=1, save_file=str(out_vv_csv), expect_file=out_vv_csv, allow_disabled=(len(vv_boxes) == 0))
                _click_btn(window.verify_visual_cleanup_button, "tab9.verify_visual_cleanup_button", 9, subtab_widget=coloc_sub, subtab_idx=1)
                window.verify_visual_populate_button.click()
                _pump_events(app, iterations=3)

                # Subtab 2: Distance
                _click_btn(window.dist_run_button, "tab9.dist_run_button", 9, subtab_widget=coloc_sub, subtab_idx=2, wait_iters=6)
                _click_btn(window.dist_play_button, "tab9.dist_play_button", 9, subtab_widget=coloc_sub, subtab_idx=2, wait_iters=3)
                if getattr(window, "is_playing_dist", False):
                    window.dist_play_button.click()
                    _pump_events(app, iterations=2)
                out_dist_c_csv = exports_dir / "synth_coloc_distance.csv"
                out_dist_c_png = exports_dir / "synth_coloc_distance.png"
                _click_btn(window.dist_export_data_button, "tab9.dist_export_data_button", 9, subtab_widget=coloc_sub, subtab_idx=2, save_file=str(out_dist_c_csv), expect_file=out_dist_c_csv)
                _click_btn(window.dist_export_image_button, "tab9.dist_export_image_button", 9, subtab_widget=coloc_sub, subtab_idx=2, save_file=str(out_dist_c_png), expect_file=out_dist_c_png)

                # Subtab 3: Verify Distance
                _click_btn(window.verify_distance_populate_button, "tab9.verify_distance_populate_button", 9, subtab_widget=coloc_sub, subtab_idx=3)
                vd_boxes = getattr(window, "verify_distance_checkboxes", []) or []
                synthetic_metrics["verify_distance_count"] = len(vd_boxes)
                if vd_boxes:
                    vd_boxes[0].setChecked(not vd_boxes[0].isChecked())
                    _pump_events(app, iterations=2)
                out_vd_csv = exports_dir / "synth_verify_distance.csv"
                _click_btn(window.verify_distance_export_button, "tab9.verify_distance_export_button", 9, subtab_widget=coloc_sub, subtab_idx=3, save_file=str(out_vd_csv), expect_file=out_vd_csv, allow_disabled=(len(vd_boxes) == 0))
                _click_btn(window.verify_distance_cleanup_button, "tab9.verify_distance_cleanup_button", 9, subtab_widget=coloc_sub, subtab_idx=3)
                window.verify_distance_populate_button.click()
                _pump_events(app, iterations=3)

                # --- Tab 10: Visualization ---
                _click_btn(window.clear_particles_btn, "tab10.clear_particles_btn", 10)
                _click_btn(window.select_all_particles_btn, "tab10.select_all_particles_btn", 10)
                _click_btn(window.merge_tracking_vis_button, "tab10.merge_tracking_vis_button", 10)
                _click_btn(window.merge_tracking_vis_button, "tab10.merge_tracking_vis_off", 10)
                if hasattr(window, "checkbox_show_3d_profile"):
                    window.checkbox_show_3d_profile.setChecked(False)
                    _pump_events(app, iterations=3)
                    window.checkbox_show_3d_profile.setChecked(True)
                    _pump_events(app, iterations=3)
                _click_btn(window.play_button_tracking_vis, "tab10.play_button_tracking_vis", 10, wait_iters=3)
                if getattr(window, "is_playing_tracking_vis", False):
                    window.play_button_tracking_vis.click()
                    _pump_events(app, iterations=2)
                out_vis_png = exports_dir / "synth_vis.png"
                out_vis_vid = exports_dir / "synth_vis.mp4"
                _click_btn(window.export_tracking_vis_image_button, "tab10.export_tracking_vis_image_button", 10, save_file=str(out_vis_png), expect_file=out_vis_png)
                _click_btn(window.export_tracking_vis_video_button, "tab10.export_tracking_vis_video_button", 10, save_file=str(out_vis_vid), expect_file=out_vis_vid)

                # --- Tab 11: Export ---
                btn_exp_clear = _find_button_by_text(window.tabs.widget(11), "Clear selection")
                btn_exp_all = _find_button_by_text(window.tabs.widget(11), "Select all")
                btn_exp_run = _find_button_by_text(window.tabs.widget(11), "Export selected items")
                _click_btn(btn_exp_clear, "tab11.clear_selection", 11)
                _click_btn(btn_exp_all, "tab11.select_all", 11)
                batch_dir = output_dir / "synthetic_batch_export"
                batch_dir.mkdir(parents=True, exist_ok=True)
                _click_btn(btn_exp_run, "tab11.export_selected_items", 11, existing_dir=str(batch_dir), wait_iters=8)

                meta_files = list(batch_dir.rglob("Metadata_*.txt"))
                batch_files = [p for p in batch_dir.rglob("*") if p.is_file()]
                synthetic_metrics["batch_export_file_count"] = len(batch_files)
                if meta_files:
                    meta_txt = meta_files[0].read_text(encoding="utf-8", errors="replace")
                    has_count_1 = bool(re.search(r"Number of Images\.*\s*:?\s*1\b", meta_txt))
                    synthetic_metrics["metadata_has_num_images_1"] = has_count_1
                    if not has_count_1:
                        errors.append("Metadata_*.txt missing 'Number of Images ... 1'")
                else:
                    synthetic_metrics["metadata_has_num_images_1"] = False
                    errors.append("Batch export produced no Metadata_*.txt")

                # ==========================================================
                # PHASE A2: Interactive Mouse-Event Audit Across Tabs
                # ==========================================================
                def _mouse_tab0_zoom():
                    window.tabs.setCurrentIndex(0)
                    window.plot_image()
                    window.canvas_display.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    _drag_selector(window.canvas_display, window.ax_display, 20, 20, 100, 100)
                    if window.display_zoom_roi != (20.0, 100.0, 20.0, 100.0):
                        return f"Expected display_zoom_roi (20,100,20,100), got {window.display_zoom_roi}"
                    _fire_mouse(window.canvas_display, "button_press_event", window.ax_display, 60, 60, button=3, dblclick=True)
                    if window.display_zoom_roi != (20.0, 100.0, 20.0, 100.0):
                        return "Right double-click unexpectedly reset display zoom"
                    _fire_mouse(window.canvas_display, "button_press_event", window.ax_display, 60, 60, button=1, dblclick=True)
                    if window.display_zoom_roi is not None:
                        return f"Left double-click did not reset display_zoom_roi: {window.display_zoom_roi}"
                    return None

                def _mouse_tab1_reg_roi():
                    window.tabs.setCurrentIndex(1)
                    window.canvas_reg_original.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    _fire_mouse(window.canvas_reg_original, "button_press_event", window.ax_reg_original, 20, 20, button=1)
                    _fire_mouse(window.canvas_reg_original, "motion_notify_event", window.ax_reg_original, 100, 100, button=1)
                    if window.reg_roi_rect is None:
                        return "reg_roi_rect preview missing during drag"
                    _fire_mouse(window.canvas_reg_original, "button_release_event", window.ax_reg_original, 100, 100, button=1)
                    if window.registration_roi != (20, 100, 20, 100):
                        return f"Expected registration_roi (20,100,20,100), got {window.registration_roi}"
                    _fire_mouse(window.canvas_reg_original, "button_press_event", window.ax_reg_original, 25, 25, button=1)
                    _fire_mouse(window.canvas_reg_original, "motion_notify_event", window.ax_reg_original, 80, 80, button=1)
                    _fire_mouse(window.canvas_reg_original, "button_release_event", None, None, None, button=1)
                    if window.reg_roi_rect is not None or window.reg_roi_start is not None:
                        return "Out-of-axes release left stale registration ROI preview"
                    return None

                def _mouse_tab4_tracking_zoom():
                    window.tabs.setCurrentIndex(4)
                    window.canvas_tracking.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    _drag_selector(window.canvas_tracking, window.ax_tracking, 20, 20, 100, 100)
                    if window.tracking_zoom_roi != (20.0, 100.0, 20.0, 100.0):
                        return f"Expected tracking_zoom_roi (20,100,20,100), got {window.tracking_zoom_roi}"
                    _fire_mouse(window.canvas_tracking, "button_press_event", window.ax_tracking, 60, 60, button=3, dblclick=True)
                    if window.tracking_zoom_roi != (20.0, 100.0, 20.0, 100.0):
                        return "Right double-click unexpectedly reset tracking zoom"
                    _fire_mouse(window.canvas_tracking, "button_press_event", window.ax_tracking, 60, 60, button=1, dblclick=True)
                    if window.tracking_zoom_roi is not None:
                        return f"Left double-click did not reset tracking_zoom_roi: {window.tracking_zoom_roi}"
                    return None

                def _mouse_tab9_coloc_hover():
                    window.tabs.setCurrentIndex(9)
                    _switch_subtab(window.coloc_subtabs, 0, app)
                    window.canvas_colocalization.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    if not window.figure_colocalization.axes or not window.figure_colocalization.axes[0].images:
                        return "Colocalization visual canvas has no plotted image"
                    ax_c = window.figure_colocalization.axes[0]
                    arr = np.asarray(ax_c.images[0].get_array())
                    nz_mask = (np.nanmax(arr, axis=-1) > 0) if arr.ndim == 3 else (arr > 0)
                    ys_nz, xs_nz = np.where(nz_mask)
                    if len(xs_nz) == 0:
                        return "Colocalization visual image has no non-zero pixels"
                    _fire_mouse(window.canvas_colocalization, "motion_notify_event", ax_c, float(xs_nz[0]), float(ys_nz[0]), button=None)
                    if getattr(window, "ax_inset", None) is None:
                        return "Hover motion_notify_event did not create ax_inset zoom box"
                    window.canvas_colocalization.callbacks.process(
                        "figure_leave_event", LocationEvent("figure_leave_event", window.canvas_colocalization, 0, 0)
                    )
                    if getattr(window, "ax_inset", None) is not None or getattr(window, "rect_zoom", None) is not None:
                        return "figure_leave_event did not clear ax_inset/rect_zoom"
                    return None

                def _mouse_tab9_dist_zoom():
                    window.tabs.setCurrentIndex(9)
                    _switch_subtab(window.coloc_subtabs, 2, app)
                    window.canvas_dist_coloc.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    _drag_selector(window.canvas_dist_coloc, window.ax_dist_coloc, 20, 20, 100, 100)
                    if window.dist_coloc_zoom_roi != (20.0, 100.0, 20.0, 100.0):
                        return f"Expected dist_coloc_zoom_roi (20,100,20,100), got {window.dist_coloc_zoom_roi}"
                    _fire_mouse(window.canvas_dist_coloc, "button_press_event", window.ax_dist_coloc, 60, 60, button=1, dblclick=True)
                    if window.dist_coloc_zoom_roi is not None:
                        return f"Left double-click did not reset dist_coloc_zoom_roi: {window.dist_coloc_zoom_roi}"
                    return None

                def _mouse_tab10_vis_zoom():
                    window.tabs.setCurrentIndex(10)
                    window.canvas_tracking_vis.draw()
                    _pump_events(app, iterations=2, sleep_s=0.01)
                    _drag_selector(window.canvas_tracking_vis, window.ax_tracking_vis_main, 20, 20, 100, 100)
                    if window.tracking_vis_zoom_roi is None:
                        return "Visualization drag did not set tracking_vis_zoom_roi"
                    roi_vis = window.tracking_vis_zoom_roi
                    axes_3d = [a for a in window.figure_tracking_vis.axes if getattr(a, "name", "") == "3d"]
                    if axes_3d:
                        _fire_mouse(window.canvas_tracking_vis, "button_press_event", axes_3d[0], 0.5, 0.5, button=1, dblclick=True)
                        if window.tracking_vis_zoom_roi != roi_vis:
                            return "3D subplot double-click unexpectedly reset main visualization zoom"
                    _fire_mouse(window.canvas_tracking_vis, "button_press_event", window.ax_tracking_vis_main, 60, 60, button=1, dblclick=True)
                    if window.tracking_vis_zoom_roi is not None:
                        return f"Left double-click did not reset tracking_vis_zoom_roi: {window.tracking_vis_zoom_roi}"
                    return None

                _record_mouse("tab0.display_drag_zoom_and_dblclick_reset", 0, _mouse_tab0_zoom)
                _record_mouse("tab1.registration_roi_drag", 1, _mouse_tab1_reg_roi)
                _record_mouse("tab4.tracking_drag_zoom_and_dblclick_reset", 4, _mouse_tab4_tracking_zoom)
                _record_mouse("tab9.coloc_visual_hover_zoom", 9, _mouse_tab9_coloc_hover)
                _record_mouse("tab9.coloc_distance_drag_zoom_and_dblclick_reset", 9, _mouse_tab9_dist_zoom)
                _record_mouse("tab10.visualization_drag_zoom_and_dblclick_reset", 10, _mouse_tab10_vis_zoom)

                # ==========================================================
                # PHASE B: GUI Quality & Full 12-Tab Screenshots (Dark/Light)
                # ==========================================================
                zero_size_total = 0
                clipped_total = 0
                dark_shots: list[str] = []
                light_shots: list[str] = []
                per_tab_quality: dict[str, Any] = {}

                for theme_name, shots_folder in (("dark", shots_dark_dir), ("light", shots_light_dir)):
                    if theme_name == "light":
                        tested_button_ids.add(id(window.themeToggle))
                        window.themeToggle.click()
                        _pump_events(app, iterations=5, sleep_s=0.03)
                    for idx in range(window.tabs.count()):
                        label = window.tabs.tabText(idx)
                        window.tabs.setCurrentIndex(idx)
                        _pump_events(app, iterations=5, sleep_s=0.025)
                        q = _measure_tab_widgets(window.tabs.widget(idx))
                        zero_size_total += len(q["zero_size"])
                        clipped_total += len(q["clipped_buttons"])
                        if q["zero_size"]:
                            errors.append(f"[GUI/{theme_name}/tab{idx}] Zero-size controls: {q['zero_size']}")
                        per_tab_quality[f"{theme_name}_tab{idx:02d}"] = q
                        shot = shots_folder / f"{idx + 1:02d}_{_slugify(label)}.png"
                        pixmap = window.grab()
                        if not pixmap.save(str(shot), "PNG") or shot.stat().st_size <= 5000:
                            errors.append(f"Failed/undersized screenshot: {shot}")
                        elif theme_name == "dark":
                            dark_shots.append(str(shot))
                        else:
                            light_shots.append(str(shot))

                # Toggle theme back to Dark
                if not window.themeToggle.isChecked():
                    window.themeToggle.click()
                    _pump_events(app, iterations=4, sleep_s=0.02)

                # Spot ring aspect parity check on Tab 4
                window.tabs.setCurrentIndex(4)
                _pump_events(app, iterations=4, sleep_s=0.02)
                spot_ring_check = _check_spot_ring_overest(window)

                gui_quality = {
                    "fonts": _font_metrics_snapshot(app, window),
                    "zero_size_widgets_total": zero_size_total,
                    "clipped_buttons_total": clipped_total,
                    "pyplot_fignums_after_synth": len(plt.get_fignums()),
                    "spot_ring_metrics": spot_ring_check,
                    "dark_screenshots": dark_shots,
                    "light_screenshots": light_shots,
                    "per_tab": per_tab_quality,
                }
                if gui_quality["pyplot_fignums_after_synth"] > 0:
                    errors.append(
                        f"Expected 0 leaked pyplot figures after Phase A/B, found {gui_quality['pyplot_fignums_after_synth']}"
                    )

                # Deferred destructive buttons
                _click_btn(window.clear_channel_button, "tab4.clear_channel_button", 4)
                _click_btn(window.clear_all_tracking_button, "tab4.clear_all_tracking_button", 4)
                _click_btn(window.close_file_button, "tab0.close_file_button", 0)
                _click_btn(window.close_all_files_button, "tab0.close_all_files_button", 0)

                # Audit button coverage across all 12 tabs
                untested = []
                for ti, tname, btn in all_tab_buttons:
                    if id(btn) not in tested_button_ids:
                        untested.append(f"tab{ti}({tname}):{btn.text().replace(chr(10), ' ').strip()!r}")
                if untested:
                    errors.append(f"Untested QPushButtons ({len(untested)}): {untested}")

                # ==========================================================
                # PHASE C: Real Experimental Datasets (Strictly Read-Only)
                # ==========================================================
                if real_tif is not None:
                    t_real = time.perf_counter()
                    r1: dict[str, Any] = {"file": str(real_tif), "read_only_source": True}
                    try:
                        window.load_tif_image(str(real_tif))
                        _pump_events(app, iterations=5, sleep_s=0.02)
                        orig_shape = list(window.image_stack.shape)
                        end_f = min(max_real_frames - 1, orig_shape[0] - 1)
                        window.frame_crop_start_spin.setValue(0)
                        window.frame_crop_end_spin.setValue(end_f)
                        _pump_events(app, iterations=2)
                        window.apply_frame_range_button.click()
                        _pump_events(app, iterations=4)
                        r1["orig_shape"] = orig_shape
                        r1["cropped_shape"] = list(window.image_stack.shape)
                        r1["voxel_yx_nm"] = round(float(window.voxel_size_x_nm or 0.0), 4)
                        r1["voxel_z_nm"] = round(float(window.voxel_size_z_nm or 0.0), 4)

                        window.tabs.setCurrentIndex(0)
                        _pump_events(app, iterations=4)
                        window.grab().save(str(shots_real_dir / "real_01_import.png"), "PNG")

                        if real_mask is not None:
                            controller.open_file_queue.append(str(real_mask))
                            window.tabs.setCurrentIndex(2)
                            _switch_subtab(window.segmentation_method_tabs, 3, app)
                            window.btn_import_cyto_mask.click()
                            _pump_events(app, iterations=5)
                            window.grab().save(str(shots_real_dir / "real_03_segmentation.png"), "PNG")

                        # Photobleaching
                        window.tabs.setCurrentIndex(3)
                        _pump_events(app, iterations=3)
                        window.run_photobleaching_button.click()
                        _pump_events(app, iterations=5)
                        if window.corrected_image is not None:
                            r1["corrected_mean_ch0"] = round(float(np.mean(window.corrected_image[..., 0])), 4)

                        # Tracking Ch0
                        window.tabs.setCurrentIndex(4)
                        _pump_events(app, iterations=4)
                        min_len = min(5, max(2, int(window.image_stack.shape[0]) // 2))
                        window.min_length_trajectory = min_len
                        if hasattr(window, "min_length_input"):
                            window.min_length_input.setValue(min_len)
                        if hasattr(window, "channel_buttons_tracking") and window.channel_buttons_tracking:
                            window.channel_buttons_tracking[0].click()
                            _pump_events(app, iterations=2)
                        window.auto_threshold_btn.click()
                        _pump_events(app, iterations=3)
                        auto_thr = getattr(window, "user_selected_threshold", None)
                        r1["auto_threshold"] = round(float(auto_thr), 4) if auto_thr is not None else None
                        window.tracking_button.click()
                        _pump_events(app, iterations=6)
                        if window.df_tracking is not None and len(window.df_tracking) > 0:
                            r1["tracked_rows"] = int(len(window.df_tracking))
                            r1["unique_particles"] = int(window.df_tracking["unique_particle"].nunique()) if "unique_particle" in window.df_tracking.columns else int(window.df_tracking["particle"].nunique())
                        else:
                            r1["tracked_rows"] = 0
                            r1["unique_particles"] = 0
                        window.grab().save(str(shots_real_dir / "real_05_tracking.png"), "PNG")

                        # MSD
                        if window.calculate_msd_button.isEnabled():
                            window.tabs.setCurrentIndex(5)
                            _pump_events(app, iterations=3)
                            window.calculate_msd_button.click()
                            _pump_events(app, iterations=5)
                            msd_d = _extract_msd_normal_d(window)
                            if msd_d is not None:
                                r1["msd_D_um2_s"] = round(msd_d, 6)
                            window.grab().save(str(shots_real_dir / "real_06_msd.png"), "PNG")

                        # Distribution, Time Course, Correlation
                        window.tabs.setCurrentIndex(6)
                        window.plot_intensity_button.click()
                        _pump_events(app, iterations=4)
                        window.tabs.setCurrentIndex(7)
                        window.plot_time_course_button.click()
                        _pump_events(app, iterations=4)
                        window.tabs.setCurrentIndex(8)
                        window.compute_correlations_button.click()
                        _pump_events(app, iterations=5)

                        # Colocalization (only when >1 channel)
                        if window.image_stack.shape[-1] >= 2 and r1["tracked_rows"] > 0:
                            window.tabs.setCurrentIndex(9)
                            _switch_subtab(window.coloc_subtabs, 0, app)
                            window.compute_colocalization_button.click()
                            _pump_events(app, iterations=6)
                            r1["ml_coloc_rows"] = int(len(getattr(window, "colocalization_results", None) or []))
                            _switch_subtab(window.coloc_subtabs, 2, app)
                            window.dist_run_button.click()
                            _pump_events(app, iterations=5)
                            r1["dist_coloc_rows"] = int(len(getattr(window, "distance_coloc_results", None) or []))
                            window.grab().save(str(shots_real_dir / "real_10_coloc.png"), "PNG")

                        # Visualization
                        window.tabs.setCurrentIndex(10)
                        window.select_all_particles_btn.click()
                        _pump_events(app, iterations=5)
                        window.grab().save(str(shots_real_dir / "real_11_vis.png"), "PNG")

                        # Batch export
                        real_batch_dir = output_dir / "real_test_ts_export"
                        real_batch_dir.mkdir(parents=True, exist_ok=True)
                        window.tabs.setCurrentIndex(11)
                        _pump_events(app, iterations=3)
                        btn_r_exp = _find_button_by_text(window.tabs.widget(11), "Export selected items")
                        controller.existing_dir_queue.append(str(real_batch_dir))
                        btn_r_exp.click()
                        _pump_events(app, iterations=6)
                        r_metas = list(real_batch_dir.rglob("Metadata_*.txt"))
                        if r_metas:
                            mt = r_metas[0].read_text(encoding="utf-8", errors="replace")
                            r1["metadata_num_images_1"] = bool(re.search(r"Number of Images\.*\s*:?\s*1\b", mt))
                        r1["elapsed_s"] = round(time.perf_counter() - t_real, 2)
                        r1["ok"] = True
                    except Exception as exc:
                        r1["ok"] = False
                        r1["error"] = f"{type(exc).__name__}: {exc}"
                        errors.append(f"[real_tif] {r1['error']}")
                    finally:
                        try:
                            window.close_all_files()
                            _pump_events(app, iterations=3)
                        except Exception:
                            pass
                    real_metrics["test_ts"] = r1

                if real_csv is not None:
                    t_zhao = time.perf_counter()
                    r2: dict[str, Any] = {"file": str(real_csv), "read_only_source": True}
                    try:
                        df_zhao = pd.read_csv(real_csv)
                        mask_zhao = tifffile.imread(real_csv_mask) if real_csv_mask is not None else None
                        ch_col_z = "spot_type" if "spot_type" in df_zhao.columns else "channel"
                        window.df_tracking = df_zhao
                        window.multi_channel_tracking_data = {
                            int(ch): df_zhao[df_zhao[ch_col_z] == ch].copy()
                            for ch in sorted(df_zhao[ch_col_z].dropna().unique())
                        }
                        window.has_tracked = True
                        window.voxel_size_x_nm = 130.0
                        window.voxel_size_y_nm = 130.0
                        window.voxel_size_z_nm = 100.0
                        window.time_interval_value = 0.0438
                        if mask_zhao is not None:
                            window.cellpose_masks_cyto = mask_zhao
                            window._active_mask_source = "cellpose"
                        window._update_tracked_channels_list()
                        window.tabs.setCurrentIndex(5)
                        _pump_events(app, iterations=3)
                        window.calculate_msd_button.setEnabled(True)
                        window.calculate_msd_button.click()
                        _pump_events(app, iterations=6)
                        msd_d = _extract_msd_normal_d(window)
                        r2["rows"] = int(len(df_zhao))
                        r2["unique_particles"] = int(df_zhao["unique_particle"].nunique()) if "unique_particle" in df_zhao.columns else int(df_zhao["particle"].nunique())
                        if msd_d is not None:
                            r2["msd_D_um2_s"] = round(msd_d, 6)
                        window.grab().save(str(shots_real_dir / "real_zhao_msd.png"), "PNG")
                        window.tabs.setCurrentIndex(6)
                        window.plot_intensity_button.click()
                        _pump_events(app, iterations=3)
                        window.tabs.setCurrentIndex(7)
                        window.plot_time_course_button.click()
                        _pump_events(app, iterations=3)
                        window.tabs.setCurrentIndex(8)
                        window.compute_correlations_button.click()
                        _pump_events(app, iterations=4)
                        r2["elapsed_s"] = round(time.perf_counter() - t_zhao, 2)
                        r2["ok"] = True
                    except Exception as exc:
                        r2["ok"] = False
                        r2["error"] = f"{type(exc).__name__}: {exc}"
                        errors.append(f"[real_csv] {r2['error']}")
                    real_metrics["zhao_2019"] = r2

                if real_lif is not None:
                    t_lif = time.perf_counter()
                    r3: dict[str, Any] = {"file": str(real_lif), "read_only_source": True}
                    try:
                        from bioio import BioImage

                        img = BioImage(str(real_lif))
                        scenes = list(img.scenes)
                        img.set_scene(scenes[0])
                        r3["reader"] = type(img.reader).__name__
                        r3["scene_count"] = len(scenes)
                        r3["first_scene"] = str(scenes[0])
                        r3["dims"] = str(img.dims.order)
                        r3["shape"] = [int(x) for x in img.shape]
                        plane = np.asarray(img.get_image_data("YX", T=0, C=0, Z=0))
                        r3["frame0_shape"] = [int(x) for x in plane.shape]
                        r3["frame0_mean"] = round(float(np.mean(plane)), 4)
                        r3["frame0_max"] = int(np.max(plane))
                        r3["frame0_finite"] = bool(np.all(np.isfinite(plane)))
                        r3["elapsed_s"] = round(time.perf_counter() - t_lif, 2)
                        r3["ok"] = r3["frame0_finite"]
                    except Exception as exc:
                        r3["ok"] = False
                        r3["error"] = f"{type(exc).__name__}: {exc}"
                        errors.append(f"[real_lif] {r3['error']}")
                    real_metrics["lif_container"] = r3

            except Exception as exc:
                errors.append(f"E2E verification crashed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            finally:
                if window is not None:
                    try:
                        if hasattr(window, "stop_all_playback"):
                            window.stop_all_playback()
                        window.close()
                    except Exception as exc:
                        errors.append(f"close() raised {type(exc).__name__}: {exc}")
                _pump_events(app, iterations=4, sleep_s=0.02)
                figs_after_close = len(plt.get_fignums())
                try:
                    plt.close("all")
                except Exception:
                    pass
                teardown_info = {
                    "figs_after_close": figs_after_close,
                    "image_stack_cleared": getattr(window, "image_stack", None) is None if window is not None else True,
                    "df_tracking_cleared": getattr(window, "df_tracking", None) is None if window is not None else True,
                }
                if figs_after_close != 0:
                    errors.append(f"Expected 0 pyplot figures after close(), found {figs_after_close}")

    buttons_failed = sum(1 for r in button_results if not r["ok"])
    buttons_skipped = sum(1 for r in button_results if r.get("skipped"))
    mouse_passed = sum(1 for r in mouse_results if r["ok"])
    mouse_failed = sum(1 for r in mouse_results if not r["ok"])
    payload = {
        "ok": len(errors) == 0,
        "synthetic_fixture": True,
        "version": __version__,
        "frozen": is_frozen_bundle(),
        "platform": sys.platform,
        "qpa_mode": qpa_mode,
        "device_type": device_type,
        "button_audit": {
            "total_tab_pushbuttons_discovered": len(all_tab_buttons) if window is not None else 0,
            "total_actions_recorded": len(button_results),
            "buttons_passed": sum(1 for r in button_results if r["ok"] and not r.get("skipped")),
            "buttons_skipped": buttons_skipped,
            "buttons_failed": buttons_failed,
            "results": button_results,
        },
        "mouse_audit": {
            "passed": mouse_passed,
            "failed": mouse_failed,
            "results": mouse_results,
        },
        "synthetic_2cell": synthetic_metrics,
        "gui_quality": gui_quality,
        "real_data": real_metrics,
        "teardown": teardown_info,
        "modal_messages": controller.modal_messages,
        "errors": errors,
    }
    encoded = json.dumps(payload, indent=2)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": payload["ok"],
                "version": payload["version"],
                "frozen": payload["frozen"],
                "device_type": payload["device_type"],
                "buttons_passed": payload["button_audit"]["buttons_passed"],
                "buttons_skipped": buttons_skipped,
                "buttons_failed": buttons_failed,
                "mouse_passed": mouse_passed,
                "mouse_failed": mouse_failed,
                "zero_size_widgets_total": gui_quality.get("zero_size_widgets_total"),
                "figs_after_close": teardown_info.get("figs_after_close"),
                "report_path": str(report_path),
                "errors": errors,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if payload["ok"] else 1


def main_from_cli(argv: list[str]) -> int:
    """Parse ``--verify-e2e`` CLI arguments and run verification."""
    parser = argparse.ArgumentParser(prog="microlive --verify-e2e")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--qpa", choices=("native", "offscreen"), default="native")
    parser.add_argument("--real-tif", type=Path, default=None)
    parser.add_argument("--real-mask", type=Path, default=None)
    parser.add_argument("--real-csv", type=Path, default=None)
    parser.add_argument("--real-csv-mask", type=Path, default=None)
    parser.add_argument("--real-lif", type=Path, default=None)
    parser.add_argument("--max-real-frames", type=int, default=10)
    parser.add_argument("--skip-cellpose", action="store_true")
    args = parser.parse_args(argv)
    return run_e2e_verification(
        output_dir=args.output_dir,
        report_path=args.report,
        qpa_mode=args.qpa,
        real_tif=args.real_tif,
        real_mask=args.real_mask,
        real_csv=args.real_csv,
        real_csv_mask=args.real_csv_mask,
        real_lif=args.real_lif,
        max_real_frames=args.max_real_frames,
        include_cellpose=not args.skip_cellpose,
    )
