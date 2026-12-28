"""Regression coverage for the modern GUI's widget ownership and Import flow."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from joblib import parallel_backend
from matplotlib_scalebar.scalebar import ScaleBar
from PyQt5.QtCore import QCoreApplication, QEvent, Qt
from PyQt5.QtGui import QFont, QFontMetrics, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidgetItem,
    QMessageBox,
    QTextEdit,
    QTreeWidgetItem,
)
from scipy.ndimage import gaussian_filter

# Import cv2 after PyQt5 so OpenCV's DLL path setup cannot affect Qt plugins on Windows.
import cv2

from microlive import microscopy as mi
from microlive.gui import app as gui_app
from microlive.gui.app import GUI, get_aurora_app_icon_path
from microlive.utils.frame_range import FrameRange


@contextmanager
def _standalone_gui_window(qapp, width=1350, height=920, show=False):
    """Create a standalone GUI window and guarantee teardown and QApplication state restoration."""
    prev_font = QFont(qapp.font())
    prev_palette = QPalette(qapp.palette())
    prev_stylesheet = qapp.styleSheet()
    prev_style = qapp.style().objectName() if qapp.style() is not None else None
    win = GUI(icon_path=get_aurora_app_icon_path())
    try:
        win.resize(width, height)
        if show:
            win.show()
        qapp.processEvents()
        yield win
    finally:
        if hasattr(win, "_correlation_recompute_timer") and win._correlation_recompute_timer is not None:
            win._correlation_recompute_timer.stop()
        win.close()
        win.deleteLater()
        plt.close("all")
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()
        if prev_style and qapp.style() is not None and qapp.style().objectName().lower() != prev_style.lower():
            qapp.setStyle(prev_style)
        qapp.setFont(prev_font)
        qapp.setPalette(prev_palette)
        qapp.setStyleSheet(prev_stylesheet)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="module")
def _shared_gui_window(qapp):
    window = GUI(icon_path=get_aurora_app_icon_path())
    window.resize(1350, 920)
    window.show()
    qapp.processEvents()
    window.activateWindow()
    yield window
    if hasattr(window, "_correlation_recompute_timer") and window._correlation_recompute_timer is not None:
        window._correlation_recompute_timer.stop()
    window.close()
    window.deleteLater()
    plt.close("all")
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()


@pytest.fixture
def design_window(_shared_gui_window, qapp):
    window = _shared_gui_window
    window.applyTheme(True)
    window.edit_mode_active = False
    window.image_stack = None
    window.source_image_stack = None
    window.registered_image = None
    window.corrected_image = None
    window.active_frame_range = None
    window.segmentation_mask = None
    window.cellpose_masks_cyto = None
    window.cellpose_masks_nuc = None
    window.cellpose_masks_cyto_tyx = None
    window.cellpose_masks_nuc_tyx = None
    window.distance_coloc_results = None
    window.display_zoom_roi = None
    window.tracking_zoom_roi = None
    window.tracking_vis_zoom_roi = None
    window.total_frames = 1
    window.number_color_channels = 1
    window.merged_mode = False
    window.masks_imported = False
    window.use_tyx_masks = False
    window.voxel_yx_nm = None
    window.voxel_z_nm = None
    window.time_interval_value = None
    window.random_mode_enabled = False
    window._threshold_slider_scale = 1.0
    window.channel_names = []
    if hasattr(window, "loaded_lif_files") and isinstance(window.loaded_lif_files, dict):
        window.loaded_lif_files.clear()
    if hasattr(window, "image_tree") and window.image_tree is not None:
        window.image_tree.clear()
    if hasattr(window, "_correlation_recompute_timer") and window._correlation_recompute_timer is not None:
        window._correlation_recompute_timer.stop()
    if hasattr(window, "tracking_mode_toggle"):
        was_blocked = window.tracking_mode_toggle.blockSignals(True)
        window.tracking_mode_toggle.setChecked(False)
        window.tracking_mode_toggle.setText("2D")
        window.tracking_mode_toggle.blockSignals(was_blocked)
    window.use_maximum_projection = True
    window.reset_all_state()
    window.select_all_exports()
    window.export_items_map["ome_tif"].setChecked(False)
    was_tabs_blocked = window.tabs.blockSignals(True)
    window.tabs.setCurrentIndex(0)
    window.tabs.blockSignals(was_tabs_blocked)
    if hasattr(window, "segmentation_method_tabs"):
        was_seg_blocked = window.segmentation_method_tabs.blockSignals(True)
        window.segmentation_method_tabs.setCurrentIndex(0)
        window.segmentation_method_tabs.blockSignals(was_seg_blocked)
    qapp.processEvents()
    window.activateWindow()
    try:
        yield window
    finally:
        if hasattr(window, "_correlation_recompute_timer") and window._correlation_recompute_timer is not None:
            window._correlation_recompute_timer.stop()
        if hasattr(window, "stop_all_playback"):
            window.stop_all_playback()
        plt.close("all")
        qapp.processEvents()


def test_import_survives_deferred_deletes_and_updates_range(
    design_window, qapp, synthetic_ome_tiff_path
):
    """Loading must still work after Qt finalizes widgets removed by the redesign."""
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()

    design_window.load_tif_image(str(synthetic_ome_tiff_path))
    qapp.processEvents()

    assert design_window.image_stack.shape == (4, 2, 24, 32, 2)
    assert design_window.source_image_stack.shape == design_window.image_stack.shape
    assert len(design_window.ax_display.images) == 1
    assert design_window.import_range_bar.isEnabled()
    assert design_window.frame_crop_start_spin.isEnabled()
    assert design_window.frame_crop_end_spin.isEnabled()
    assert design_window.frame_crop_end_spin.maximum() == 3
    assert design_window.frame_range_available_label.text() == "Frames: 0–3"

    design_window.frame_crop_end_spin.setValue(2)
    assert design_window.apply_frame_range_button.isEnabled()
    design_window.apply_frame_range_button.click()
    assert design_window.image_stack.shape[0] == 3
    assert design_window.use_full_movie_button.isEnabled()
    design_window.use_full_movie_button.click()
    assert design_window.image_stack.shape[0] == 4


def test_ome_import_honors_explicit_space_and_time_units(
    design_window, synthetic_unit_ome_tiff_path
):
    """OME values in nm/ms must be normalized to the GUI's nm/s units."""
    design_window.load_tif_image(str(synthetic_unit_ome_tiff_path))

    assert design_window.voxel_yx_nm == pytest.approx(130.0)
    assert design_window.voxel_z_nm == pytest.approx(500.0)
    assert design_window.time_interval_value == pytest.approx(0.5)


def test_import_footer_sections_are_vertically_aligned(design_window, qapp):
    """Range and Quick export controls should share the same footer alignment."""
    design_window.show()
    qapp.processEvents()

    range_bar = design_window.import_range_bar
    export_card = design_window.import_export_card
    assert abs(range_bar.geometry().center().y() - export_card.geometry().center().y()) <= 1


def test_export_checkboxes_remain_live_after_deferred_delete(design_window, qapp):
    """The redesigned table must not retain references to Qt-deleted checkboxes."""
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()

    assert len(design_window.export_items_map) == 23
    assert sum(box.isChecked() for box in design_window.export_items_map.values()) == 22
    design_window.deselect_all_exports()
    assert not any(box.isChecked() for box in design_window.export_items_map.values())
    design_window.select_all_exports()
    assert all(box.isChecked() for box in design_window.export_items_map.values())


def test_export_selected_items_handles_wrapped_checkboxes(design_window, tmp_path):
    """The redesigned table's centered checkbox holders must still trigger exports."""
    design_window.deselect_all_exports()
    design_window.export_items_map["display"].setChecked(True)
    design_window.active_frame_range = FrameRange(4, 1, 2)

    with (
        patch("microlive.gui.app.QFileDialog.getExistingDirectory", return_value=str(tmp_path)),
        patch("microlive.gui.app.QMessageBox.information"),
        patch.object(design_window, "_export_displayed_image") as export_image,
    ):
        design_window.export_selected_items()

    export_image.assert_called_once()
    output_path = export_image.call_args.args[0]
    assert output_path.name.endswith(".png")
    assert "frames_001-002" in output_path.name


def test_tracking_threshold_buttons_have_separate_readable_geometry(design_window, qapp):
    """Fixed and Auto threshold actions must have room for their labels."""
    design_window.tabs.setCurrentIndex(4)
    design_window.show()
    qapp.processEvents()
    fixed = design_window.fixed_threshold_btn
    auto = design_window.auto_threshold_btn

    for button in (fixed, auto):
        assert button.width() >= 72
        assert button.height() >= button.fontMetrics().height() + 8
        assert button.width() >= button.fontMetrics().horizontalAdvance(button.text()) + 16

    assert not fixed.geometry().intersects(auto.geometry())


def test_fixed_threshold_defaults_on_and_tracks_user_toggle(design_window, qapp):
    """Fixed mode must be safe by default and follow both toggle directions."""
    design_window.image_stack = None
    design_window.tabs.setCurrentIndex(
        design_window.tabs.indexOf(design_window.tracking_tab)
    )
    qapp.processEvents()

    assert design_window.fixed_threshold_btn.isChecked()
    assert design_window.use_fixed_threshold is True

    design_window.fixed_threshold_btn.setChecked(False)
    assert design_window.use_fixed_threshold is False

    design_window.fixed_threshold_btn.setChecked(True)
    assert design_window.use_fixed_threshold is True


def test_tracking_reset_preserves_user_fixed_choice_until_new_dataset(
    design_window,
):
    """Mask resets preserve user intent; dataset resets restore the default."""
    design_window.fixed_threshold_btn.setChecked(False)

    design_window.reset_tracking_tab()
    assert not design_window.fixed_threshold_btn.isChecked()
    assert design_window.use_fixed_threshold is False

    design_window.reset_tracking_tab(restore_fixed_threshold_default=True)
    assert design_window.fixed_threshold_btn.isChecked()
    assert design_window.use_fixed_threshold is True


def test_tracking_reset_does_not_emit_threshold_change(design_window):
    """Clearing a dataset must not run detection through the threshold slider."""
    slider = design_window.threshold_slider
    signals_were_blocked = slider.blockSignals(True)
    slider.setValue(25)
    slider.blockSignals(signals_were_blocked)
    emitted_values = []
    slider.valueChanged.connect(emitted_values.append)
    try:
        design_window.image_stack = np.zeros((1, 1, 4, 4, 1), dtype=np.uint16)
        design_window.source_image_stack = design_window.image_stack
        design_window.current_frame = 10
        design_window.reset_tracking_tab()
    finally:
        slider.valueChanged.disconnect(emitted_values.append)

    assert emitted_values == []
    assert slider.value() == 0
    assert design_window.user_selected_threshold is None


def test_fixed_threshold_toggle_reaches_tracking_engine(design_window):
    """Tracking runs must receive the user's current Fixed selection."""
    image = np.zeros((2, 1, 4, 4, 1), dtype=np.uint16)
    mask = np.ones((4, 4), dtype=np.int32)
    parameters = {
        'channels_spots': [0],
        'channels_cytosol': [0],
        'channels_nucleus': [None],
        'min_length_trajectory': 1,
        'threshold_for_spot_detection': 10,
        'yx_spot_size_in_px': 5,
        'z_spot_size_in_px': 2,
        'cluster_radius_nm': 500,
        'maximum_spots_cluster': None,
        'separate_clusters_and_spots': False,
        'maximum_range_search_pixels': 7,
        'memory': 0,
        'list_voxels': [500, 160],
        'use_fixed_size_for_intensity_calculation': True,
        'link_using_3d_coordinates': True,
    }

    with patch('microlive.gui.app.mi.ParticleTracking') as tracking:
        tracking.return_value.run.return_value = ([pd.DataFrame()], image)
        for checked in (True, False):
            design_window.fixed_threshold_btn.setChecked(checked)
            design_window.track_particles(
                image, mask, None, None, parameters, use_maximum_projection=True
            )
            assert tracking.call_args.kwargs['use_fixed_threshold'] is checked


def test_fast_gaussian_fit_defaults_off_and_reset_restores_full_fit(design_window):
    """The GUI must use nonlinear Gaussian fitting unless the user opts into moments."""
    assert design_window.fast_gaussian_fit is False
    assert not design_window.fast_gaussian_fit_checkbox.isChecked()

    design_window.fast_gaussian_fit_checkbox.setChecked(True)
    assert design_window.fast_gaussian_fit is True

    design_window.reset_tracking_tab()
    assert design_window.fast_gaussian_fit is False
    assert not design_window.fast_gaussian_fit_checkbox.isChecked()


def test_threshold_histogram_initial_render_keeps_axis_labels_visible(design_window):
    """The first histogram render must show the x-axis before slider interaction."""
    design_window.image_stack = np.array(
        [[[[[10], [20], [30], [40]], [[15], [25], [35], [45]]]]], dtype=np.uint16
    )
    design_window.source_image_stack = design_window.image_stack
    design_window.current_frame = 0
    design_window.current_channel = 0
    design_window.segmentation_mask = None
    design_window.cellpose_masks_cyto = None
    design_window.cellpose_masks_nuc = None
    design_window._active_mask_source = "none"
    design_window.user_selected_threshold = None

    design_window.update_threshold_histogram()

    assert design_window.ax_threshold_hist.get_visible()
    assert design_window.ax_threshold_hist.xaxis.get_visible()
    assert design_window.ax_threshold_hist.get_xlabel() == "Intensity"
    assert len(design_window.ax_threshold_hist.get_xticks()) > 0


def test_tracking_mode_toggle_controls_projection_and_removes_legacy_controls(
    design_window,
):
    """The compact switch must drive the shared 2D/3D state directly."""
    assert design_window.use_maximum_projection is True
    assert design_window.tracking_mode_toggle.isChecked() is False
    assert design_window.tracking_mode_toggle.text() == "2D"
    assert not hasattr(design_window, "btn_mode_2d")
    assert not hasattr(design_window, "btn_mode_3d")
    assert not hasattr(design_window, "use_2d_projection_checkbox")

    design_window.df_tracking = pd.DataFrame(
        {"spot_type": [0], "frame": [0], "particle": [1]}
    )
    design_window.multi_channel_tracking_data = {0: design_window.df_tracking.copy()}
    design_window.tracked_channels = [0]
    design_window.msd_data = {"is_3d": False}
    design_window.image_stack = np.zeros((2, 3, 8, 8, 1), dtype=np.uint16)
    with (
        patch.object(design_window, "update_threshold_histogram"),
        patch.object(design_window, "plot_tracking"),
        patch.object(design_window, "reset_colocalization_tab"),
    ):
        design_window.tracking_mode_toggle.setChecked(True)
        assert design_window.use_maximum_projection is False
        assert design_window.tracking_mode_toggle.text() == "3D"
        assert design_window.df_tracking.empty
        assert design_window.multi_channel_tracking_data == {}
        assert design_window.msd_data is None
        design_window.tracking_mode_toggle.setChecked(False)

    assert design_window.use_maximum_projection is True
    assert design_window.tracking_mode_toggle.text() == "2D"


def test_msd_fit_slider_tracks_valid_lags_and_recalculates_live(design_window):
    """MSD fit lag points must follow tracking support and refresh on user changes."""
    slider = design_window.msd_fit_points_slider

    assert not hasattr(design_window, "msd_fit_points_spinbox")
    assert slider.minimum() == 2

    # A loaded movie without tracked trajectories cannot provide a valid MSD
    # lag range, so the control remains safely disabled at its minimum.
    design_window.total_frames = 12
    design_window.image_stack = np.zeros((12, 1, 4, 4, 1), dtype=np.uint16)
    design_window._sync_msd_fit_points_slider(12, reset_value=True)
    assert slider.maximum() == 2
    assert slider.value() == 2
    assert not slider.isEnabled()

    rows = [
        {
            "spot_type": 0,
            "frame": frame,
            "particle": particle,
            "x": float(frame + particle),
            "y": float(particle),
        }
        for particle in range(5)
        for frame in range(12)
    ]
    design_window.df_tracking = pd.DataFrame(
        rows
    )
    design_window.msd_tracking_channel_combo.clear()
    design_window.msd_tracking_channel_combo.addItem("Ch 0", 0)
    design_window._sync_msd_fit_points_slider(12, reset_value=True)
    assert slider.maximum() == 11
    assert slider.value() == 5
    assert slider.isEnabled()

    design_window.msd_data = {"D_um2_s": 1.0}
    design_window.tracking_D_um2_s = 1.0
    design_window.tracking_msd_channel = 0
    with patch.object(design_window, "calculate_msd_from_gui") as calculate_msd:
        slider.setValue(7)
    calculate_msd.assert_called_once_with()
    assert design_window.msd_data is None
    assert design_window.tracking_D_um2_s is None

    # A crop to five frames clamps the selected fit length, while a movie
    # shorter than the required minimum disables the control safely.
    design_window._sync_msd_fit_points_slider(5)
    assert slider.maximum() == 4
    assert slider.value() == 4
    design_window._sync_msd_fit_points_slider(2)
    assert slider.maximum() == 2
    assert slider.value() == 2
    assert not slider.isEnabled()
    assert not design_window.calculate_msd_button.isEnabled()

    # Three complete tracked frames provide two lag points and are sufficient.
    design_window._sync_msd_fit_points_slider(3)
    assert design_window.calculate_msd_button.isEnabled()


def test_msd_results_invalidate_when_tracking_changes(design_window):
    """MSD survives tab navigation but clears when its tracking input changes."""
    design_window.total_frames = 10
    design_window.image_stack = np.zeros((10, 1, 4, 4, 1), dtype=np.uint16)
    design_window.msd_data = {"D_um2_s": 1.0}
    design_window.msd_per_trajectory = pd.DataFrame({"time_lag_s": [1.0]})
    design_window.msd_per_cell = {0: {"D_values": [1.0]}}
    design_window.tracking_D_um2_s = 1.0
    design_window.tracking_D_px2_s = 2.0
    design_window.tracking_msd_mode = "2D"
    design_window.tracking_msd_channel = 0
    design_window.tracked_channels = [0]
    design_window.multi_channel_tracking_data = {
        0: pd.DataFrame({"spot_type": [0], "frame": [0], "particle": [1]})
    }

    design_window.clear_channel_tracking(channel=0)

    assert design_window.msd_data is None
    assert design_window.msd_per_trajectory is None
    assert design_window.msd_per_cell is None
    assert design_window.tracking_D_um2_s is None
    assert design_window.tracking_D_px2_s is None
    assert design_window.tracking_msd_mode is None
    assert design_window.tracking_msd_channel is None


def test_msd_metadata_records_fit_range_and_displayed_summary(design_window, tmp_path):
    """Metadata must distinguish the ensemble fit from the result shown in the GUI."""
    design_window.fast_gaussian_fit = False
    design_window.snr_method = "disk_doughnut"
    design_window.tracking_parameters_per_channel = {
        0: {
            "fast_gaussian_fit": False,
            "snr_method": "disk_doughnut",
        }
    }
    design_window.tracking_D_um2_s = 1.25
    design_window.tracking_D_px2_s = 2.5
    design_window.tracking_msd_mode = "2D"
    design_window.tracking_msd_channel = 0
    design_window.tracking_msd_fit_points_requested = 4
    design_window.tracking_msd_fit_points_used = 3
    design_window.tracking_msd_fit_lag_start_s = 2.0
    design_window.tracking_msd_fit_lag_end_s = 6.0
    design_window.tracking_msd_display_D_um2_s = 1.5
    design_window.tracking_msd_display_D_px2_s = 3.0
    design_window.tracking_msd_display_D_std_um2_s = 0.2
    design_window.tracking_msd_display_D_std_px2_s = 0.4
    design_window.tracking_msd_summary_method = "Per-trajectory test summary"

    metadata_path = tmp_path / "metadata.txt"
    design_window._export_metadata(metadata_path)
    metadata_text = metadata_path.read_text(encoding="utf-8")

    assert "Fit Lag Points Requested" in metadata_text and "4" in metadata_text
    assert "Fit Lag Points Used" in metadata_text and "3" in metadata_text
    assert "Fitted Lag-Time Range (s)" in metadata_text and "2 - 6" in metadata_text
    assert "Ensemble Diffusion Coefficient (µm²/s)" in metadata_text
    assert "Displayed Summary Method" in metadata_text
    assert "Per-trajectory test summary" in metadata_text
    assert "Displayed Diffusion Coefficient (µm²/s)" in metadata_text
    assert "Fast Gaussian Fit....................... False" in metadata_text
    assert "Channel 0 Fast Gaussian Fit............. No" in metadata_text
    assert "Channel 0 SNR Method.................... disk_doughnut" in metadata_text


def test_msd_calculation_records_actual_fit_provenance(design_window):
    """A real MSD calculation must retain the requested and actual fitted lag range."""
    rows = [
        {
            "spot_type": 0,
            "frame": frame,
            "particle": particle,
            "x": float(frame + particle),
            "y": float(particle),
        }
        for particle in range(5)
        for frame in range(4)
    ]
    design_window.total_frames = 4
    design_window.image_stack = np.zeros((4, 1, 4, 4, 1), dtype=np.uint16)
    design_window.df_tracking = pd.DataFrame(rows)
    design_window.tracked_channels = [0]
    design_window.voxel_yx_nm = 100.0
    design_window.time_interval_value = 2.0
    design_window.msd_tracking_channel_combo.clear()
    design_window.msd_tracking_channel_combo.addItem("Ch 0", 0)
    design_window._sync_msd_fit_points_slider(4, reset_value=True)
    design_window.msd_fit_points_slider.setValue(2)

    assert design_window.msd_data is not None
    assert design_window.msd_data["fit_points_requested"] == 2
    assert design_window.msd_data["fit_points_used"] == 2
    assert design_window.msd_data["fit_lag_start_s"] == pytest.approx(2.0)
    assert design_window.msd_data["fit_lag_end_s"] == pytest.approx(4.0)
    assert design_window.tracking_msd_fit_points_requested == 2
    assert design_window.tracking_msd_fit_points_used == 2
    assert design_window.tracking_msd_summary_method == "Ensemble MSD linear fit"


def test_tracking_parameter_panel_uses_compact_untitled_groups(design_window):
    """Redundant panel captions must not consume vertical layout space."""
    for object_name in (
        "trackingSourceGroup",
        "trackingThresholdGroup",
        "trackingActionGroup",
        "trackingParametersGroup",
    ):
        group = design_window.findChild(QGroupBox, object_name)
        assert group is not None
        assert group.title() == ""

    assert not any(
        label.text() == "Tracking Parameters"
        for label in design_window.findChildren(QLabel)
    )
    assert not any(
        label.text() == "Run tracking in each channel to add:"
        for label in design_window.findChildren(QLabel)
    )


def test_tracking_zoom_status_row_is_removed(design_window):
    """The Tracking panel should not reserve space for redundant zoom text."""
    assert not hasattr(design_window, "tracking_zoom_label")
    assert not any(
        label.text() == "Click-drag to zoom, Double-click to reset"
        for label in design_window.tracking_tab.findChildren(QLabel)
    )


def test_all_tabs_remain_available(design_window, qapp):
    expected_tabs = [
        "Import",
        "Registration",
        "Segmentation",
        "Photobleaching",
        "Tracking",
        "MSD",
        "Distribution",
        "Time Course",
        "Correlation",
        "Colocalization",
        "Visualization",
        "Export",
    ]
    assert [design_window.tabs.tabText(i) for i in range(design_window.tabs.count())] == expected_tabs
    for index in range(design_window.tabs.count()):
        design_window.tabs.setCurrentIndex(index)
        qapp.processEvents()
        assert design_window.tabs.currentIndex() == index


def test_export_metadata_includes_distance_coloc_and_imported_masks_without_truncation(
    design_window, tmp_path, capsys
):
    """Metadata export must include distance colocalization stats, imported TYX masks,
    fixed threshold, and image source provenance without AttributeError truncation."""
    design_window.masks_imported = True
    design_window.use_tyx_masks = True
    cyto_tyx = np.zeros((4, 8, 8), dtype=np.uint16)
    cyto_tyx[:, 1:3, 1:3] = 1
    cyto_tyx[:, 4:6, 4:6] = 2
    design_window.cellpose_masks_cyto_tyx = cyto_tyx
    design_window.cellpose_masks_cyto = cyto_tyx[0]
    design_window.cellpose_masks_nuc_tyx = None
    design_window.cellpose_masks_nuc = None
    design_window.use_fixed_threshold = True
    design_window.photobleaching_calculated = True
    design_window.tracking_parameters_per_channel = {}
    if design_window.image_source_combo.findText("Photobleaching Corrected") < 0:
        design_window.image_source_combo.addItem("Photobleaching Corrected")
    design_window.image_source_combo.setCurrentText("Photobleaching Corrected")
    design_window.distance_coloc_results = {
        "channel_0": 0,
        "channel_1": 1,
        "threshold_distance_px": 3.0,
        "threshold_distance_nm": 300.0,
        "use_3d": False,
        "cell_selection": 1,
    }
    design_window.df_tracking = pd.DataFrame(
        [
            {"spot_type": 0, "cell_id": 1, "is_colocalized_distance": True},
            {"spot_type": 0, "cell_id": 1, "is_colocalized_distance": True},
            {"spot_type": 0, "cell_id": 1, "is_colocalized_distance": False},
            {"spot_type": 1, "cell_id": 1, "is_colocalized_distance": False},
            {"spot_type": 1, "cell_id": 1, "is_colocalized_distance": True},
            {"spot_type": 0, "cell_id": 2, "is_colocalized_distance": True},
            {"spot_type": 0, "cell_id": 2, "is_colocalized_distance": True},
            {"spot_type": 0, "cell_id": 1, "is_colocalized_distance": None},
        ]
    )

    metadata_path = tmp_path / "metadata_full.txt"
    design_window._export_metadata(metadata_path)
    captured = capsys.readouterr()
    assert "Error writing metadata" not in captured.out
    assert "Error writing metadata" not in captured.err

    metadata_text = metadata_path.read_text(encoding="utf-8")
    assert metadata_text.rstrip().endswith("END OF METADATA\n" + "=" * 70)
    assert "Imported Masks" in metadata_text
    assert "Cytosol Mask............................ Yes (2 cells, 4 frames)" in metadata_text
    assert "Use Fixed Threshold..................... True" in metadata_text
    assert "Using Photobleaching Corrected Image.... Yes" in metadata_text
    assert "Colocalized Spots....................... 2" in metadata_text
    assert "Ch0 Only................................ 1" in metadata_text
    assert "Ch1 Only................................ 1" in metadata_text
    assert "Total Unique Spots...................... 4" in metadata_text
    assert "Colocalization %........................ 50.00%" in metadata_text


def test_analysis_subtab_labels_fit_bold_font_without_clipping(design_window, qapp):
    """Analysis sub-tab bars must use bold font metrics matching ::tab so labels
    like 'Verify Distance' are never clipped in either dark or light themes."""
    subtab_groups = (
        (2, design_window.segmentation_method_tabs),
        (9, design_window.coloc_subtabs),
    )

    for dark in (True, False):
        design_window.applyTheme(dark)
        for tab_index, tabs in subtab_groups:
            design_window.tabs.setCurrentIndex(tab_index)
            qapp.processEvents()
            tab_bar = tabs.tabBar()
            assert tab_bar.font().bold(), (
                f"Expected bold font on tab bar for tab index {tab_index} (dark={dark})"
            )
            bold_font = QFont(tab_bar.font())
            bold_font.setBold(True)
            fm = QFontMetrics(bold_font)
            for i in range(tab_bar.count()):
                label = tab_bar.tabText(i)
                bold_advance = fm.horizontalAdvance(label)
                # 31px = 12px left + 12px right padding + 2px borders + 5px margin-right
                content_box = tab_bar.tabRect(i).width() - 31
                assert content_box >= bold_advance, (
                    f"Sub-tab {label!r} (dark={dark}) clipped: "
                    f"content_box={content_box}px < bold_advance={bold_advance}px"
                )


def _make_parity_test_movie():
    """Build a deterministic 3-frame bleached 3D movie with nuclear-edge, high-Z, and border spots."""
    rng = np.random.default_rng(20261224)
    t_len, z_len, h, w = 3, 7, 96, 96
    mask_cyto = np.zeros((h, w), dtype=np.int32)
    mask_cyto[12:84, 12:84] = 1
    mask_nuc = np.zeros((h, w), dtype=np.int32)
    mask_nuc[36:60, 36:60] = 1
    # Ensure a spot sits right at the nuclear boundary (x=36) and on high Z planes {4, 5}
    spots_zyx = [
        (4, 48, 36),  # nuclear envelope boundary (must NOT be dropped in dual cyto+nuc mode)
        (5, 28, 28),  # cytosolic high-Z (z=5 >= n_z=2!)
        (4, 68, 68),  # cytosolic high-Z (z=4 >= n_z=2!)
        (5, 48, 48),  # nuclear interior
    ]
    baselines = [2200.0, 1800.0, 1500.0]
    vol = np.zeros((t_len, z_len, h, w, 1), dtype=np.uint16)
    zz, yy, xx = np.mgrid[0:z_len, 0:h, 0:w]
    cell_profile = gaussian_filter((mask_cyto > 0).astype(np.float32) * 200.0, sigma=4.0)
    for t_idx, base in enumerate(baselines):
        frame = (base + cell_profile)[None] + rng.normal(0.0, 12.0, size=(z_len, h, w)).astype(np.float32)
        for sz, sy, sx in spots_zyx:
            frame += 1400.0 * np.exp(
                -((zz - sz) ** 2 / (2.0 * 1.0 ** 2) + (yy - sy) ** 2 / (2.0 * 1.5 ** 2) + (xx - sx) ** 2 / (2.0 * 1.5 ** 2))
            )
        vol[t_idx, ..., 0] = np.clip(frame, 0, 65535).astype(np.uint16)
    return vol, mask_cyto, mask_nuc


@pytest.fixture(scope="module")
def _parity_movie_cache():
    return _make_parity_test_movie()


@pytest.fixture
def parity_test_movie(_parity_movie_cache):
    vol, mask_cyto, mask_nuc = _parity_movie_cache
    return vol.copy(), mask_cyto.copy(), mask_nuc.copy()


@pytest.mark.parametrize("is_2d", [True, False])
@pytest.mark.parametrize("use_fixed", [True, False])
def test_preview_and_full_detection_match_across_2d_3d_fixed_and_dynamic_modes(
    design_window, parity_test_movie, is_2d, use_fixed
):
    vol, mask_cyto, mask_nuc = parity_test_movie
    design_window.image_stack = vol
    design_window.source_image_stack = vol
    design_window.corrected_image = None
    design_window.registered_image = None
    design_window.total_frames = vol.shape[0]
    design_window.current_channel = 0
    design_window.voxel_z_nm = 300.0
    design_window.voxel_yx_nm = 130.0
    design_window.yx_spot_size_in_px = 5
    design_window.z_spot_size_in_px = 2
    design_window.channels_cytosol = [0]
    design_window.channels_nucleus = [0]
    design_window.cellpose_masks_cyto = mask_cyto
    design_window.cellpose_masks_nuc = mask_nuc
    design_window.use_tyx_masks = False
    design_window._active_mask_source = "cellpose"
    design_window.use_maximum_projection = is_2d
    design_window._set_fixed_threshold_mode(use_fixed)
    design_window.maximum_spots_cluster = None
    design_window.random_mode_enabled = False
    # Choose a mid-movie threshold so Fixed=ON vs Fixed=OFF differ across bleached frames
    thr = 2150.0 if is_2d else 2350.0
    design_window.user_selected_threshold = thr
    design_window.threshold_spot_detection = thr

    with (
        parallel_backend("threading"),
        patch.object(design_window, "plot_tracking"),
        patch.object(design_window, "populate_colocalization_channels"),
    ):
        design_window.detect_spots_all_frames()
    df_det = design_window.df_tracking.copy()
    assert not df_det.empty

    # Verify the nuclear-envelope spot at (y=48, x=36) was NOT dropped by a 4px dead zone
    dists_nuc = np.hypot(df_det["y"].to_numpy() - 48.0, df_det["x"].to_numpy() - 36.0)
    assert np.min(dists_nuc) <= 2.5

    # Compare Single-Frame Preview against full Detection on every frame t = 0, 1, 2
    design_window._clear_all_tracking_data()
    design_window.user_selected_threshold = thr
    design_window.threshold_spot_detection = thr
    for t_idx in range(vol.shape[0]):
        design_window.current_frame = t_idx
        with patch.object(design_window, "plot_tracking"):
            design_window.detect_spots_in_current_frame()
        prev_df = (
            design_window.detected_spots_frame.copy()
            if design_window.detected_spots_frame is not None
            else pd.DataFrame(columns=["z", "y", "x"])
        )
        det_t = df_det[df_det["frame"] == t_idx]
        prev_coords = prev_df[["z", "y", "x"]].to_numpy(dtype=float) if len(prev_df) else np.empty((0, 3))
        det_coords = det_t[["z", "y", "x"]].to_numpy(dtype=float) if len(det_t) else np.empty((0, 3))
        if len(prev_coords):
            prev_coords = prev_coords[np.lexsort((prev_coords[:, 2], prev_coords[:, 1], prev_coords[:, 0]))]
        if len(det_coords):
            det_coords = det_coords[np.lexsort((det_coords[:, 2], det_coords[:, 1], det_coords[:, 0]))]
        assert len(prev_coords) == len(det_coords), f"Frame {t_idx} mismatch: prev={len(prev_coords)} vs det={len(det_coords)}"
        if len(prev_coords):
            np.testing.assert_allclose(prev_coords, det_coords, atol=1e-6)


def test_time_slider_and_fixed_toggle_refresh_untracked_preview(
    design_window, parity_test_movie
):
    vol, mask_cyto, _ = parity_test_movie
    design_window.image_stack = vol
    design_window.source_image_stack = vol
    design_window.corrected_image = None
    design_window.registered_image = None
    design_window.total_frames = vol.shape[0]
    design_window.current_frame = 0
    design_window.current_channel = 0
    design_window.voxel_z_nm = 300.0
    design_window.voxel_yx_nm = 130.0
    design_window.yx_spot_size_in_px = 5
    design_window.z_spot_size_in_px = 2
    design_window.channels_cytosol = [0]
    design_window.channels_nucleus = [None]
    design_window.segmentation_mask = mask_cyto
    design_window._active_mask_source = "watershed"
    design_window.use_maximum_projection = True
    design_window.multi_channel_tracking_data = {}
    design_window.tabs.setCurrentIndex(design_window.tabs.indexOf(design_window.tracking_tab))
    design_window.time_slider_tracking.setMaximum(vol.shape[0] - 1)
    design_window._set_fixed_threshold_mode(True)
    # Threshold sits below Frame 0 background (2400) so Fixed=ON detects 0..4, vs Dynamic detects clearly on Frame 2 (1700)
    design_window.user_selected_threshold = 2150.0
    design_window.threshold_spot_detection = 2150.0

    with (
        patch.object(design_window, "plot_tracking"),
        patch.object(design_window, "update_threshold_histogram"),
    ):
        design_window.time_slider_tracking.setValue(2)
        assert design_window.detected_spots_frame is not None
        assert int(design_window.detected_spots_frame["frame"].iloc[0]) == 2

        design_window.detected_spots_frame = None
        orig_detect = design_window.detect_spots_in_current_frame
        detect_calls = 0

        def _spy_detect(*args, **kwargs):
            nonlocal detect_calls
            detect_calls += 1
            return orig_detect(*args, **kwargs)

        with patch.object(design_window, "detect_spots_in_current_frame", side_effect=_spy_detect):
            design_window.fixed_threshold_btn.setChecked(False)
        assert design_window.use_fixed_threshold is False
        assert detect_calls >= 1
        assert design_window.detected_spots_frame is not None
        assert int(design_window.detected_spots_frame["frame"].iloc[0]) == 2


def test_segmentation_tab_defaults_maxproj_on_and_auto_computes_watershed(design_window):
    """Synthetic multi-frame stack verifies T+Z default ON, auto watershed, toggle, and mask protection."""
    rng = np.random.default_rng(20261225)
    t_dim, z_dim, h, w, c_dim = 4, 3, 128, 128, 1
    yy, xx = np.ogrid[:h, :w]
    cell = ((yy - 64.0) ** 2 + (xx - 64.0) ** 2) <= 32.0 ** 2
    vol = np.zeros((t_dim, z_dim, h, w, c_dim), dtype=np.uint16)
    for t in range(t_dim):
        lam = np.where(cell, 180.0 - 20.0 * t, 2.0)
        for z in range(z_dim):
            vol[t, z, :, :, 0] = rng.poisson(lam).astype(np.uint16)

    design_window.reset_segmentation_tab()
    assert design_window.use_max_proj_for_segmentation is True
    assert design_window.use_max_proj_checkbox.isChecked() is True
    assert design_window.segmentation_time_slider.isEnabled() is False
    assert design_window.segmentation_z_slider.isEnabled() is False

    design_window.image_stack = vol
    design_window.source_image_stack = vol
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.total_frames = t_dim
    design_window.number_color_channels = c_dim
    design_window.reset_segmentation_z_slider()
    assert design_window.segmentation_z_slider.isEnabled() is False

    # Switch to Segmentation tab (index 2) without touching the threshold slider
    seg_idx = design_window.tabs.indexOf(design_window.segmentation_tab)
    design_window.segmentation_method_tabs.setCurrentIndex(0)
    with patch.object(design_window, "plot_segmentation"):
        design_window.tabs.setCurrentIndex(seg_idx)
    assert design_window.segmentation_mask is not None
    assert int(np.sum(design_window.segmentation_mask > 0)) > 0
    assert design_window.segmentation_mode == "watershed"
    assert design_window.segmentation_maxproj is not None

    # Unchecking max projection re-enables time/Z controls and re-segments single frame
    with patch.object(design_window, "plot_segmentation"):
        design_window.use_max_proj_checkbox.setChecked(False)
    assert design_window.use_max_proj_for_segmentation is False
    assert design_window.segmentation_time_slider.isEnabled() is True
    assert design_window.segmentation_z_slider.isEnabled() is True
    assert design_window.segmentation_mask is not None
    assert int(np.sum(design_window.segmentation_mask > 0)) > 0

    # Active Cellpose/imported mask must NOT be overwritten when switching back to Watershed sub-tab
    sentinel = cell.astype(np.int32)
    design_window.segmentation_mask = None
    design_window.cellpose_masks_cyto = sentinel
    with (
        patch.object(design_window, "plot_cellpose_results"),
        patch.object(design_window, "plot_segmentation"),
    ):
        design_window.segmentation_method_tabs.setCurrentIndex(1)
        design_window.segmentation_method_tabs.setCurrentIndex(0)
    assert design_window.segmentation_mask is None
    assert design_window.cellpose_masks_cyto is sentinel


def _setup_knife_edit_session(design_window, mask):
    vol = np.zeros((2, 1, mask.shape[0], mask.shape[1], 1), dtype=np.uint16)
    design_window.image_stack = vol
    design_window.source_image_stack = vol
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.total_frames = 2
    design_window.number_color_channels = 1
    design_window.segmentation_current_channel = 0
    design_window.segmentation_current_frame = 0
    design_window.segmentation_mask = mask.astype(np.int32).copy()
    design_window.segmentation_mode = "watershed"
    design_window.cellpose_masks_cyto = None
    design_window.cellpose_masks_nuc = None
    design_window.edit_mode_active = True
    design_window.edit_current_mask_key = "watershed"
    design_window.edit_source_is_tyx = False
    design_window.edit_original_mask = mask.astype(np.int32).copy()
    design_window.edit_original_2d = mask.astype(np.int32).copy()
    design_window.edit_working_mask = mask.astype(np.int32).copy()
    design_window.edit_undo_stack = []
    design_window._knife_just_cut = False
    design_window._set_edit_tool("knife")
    design_window.plot_edit_mode()
    design_window.canvas_segmentation.draw()


def test_knife_double_click_near_border_extends_and_separates_cell(design_window):
    """Real Qt double-click order (with 1 px inward tremor) must still seal both ends to border."""
    mask = np.zeros((512, 512), dtype=np.int32)
    mask[120:400, 0:512] = 1
    initial_area = int(mask.sum())
    _setup_knife_edit_session(design_window, mask)
    ax = design_window.ax_segmentation

    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=ax, xdata=18.0, ydata=220.0, button=1, dblclick=False)
    )
    # Double-click fires single-click then dblclick with slight 1 px inward tremor
    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=ax, xdata=494.0, ydata=230.0, button=1, dblclick=False)
    )
    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=ax, xdata=493.0, ydata=230.0, button=1, dblclick=True)
    )

    out = design_window.segmentation_mask
    assert out is not None
    assert 0 < int(out.sum()) < initial_area
    # Smaller top piece (y=120..215) removed; larger bottom piece (y=235..399) preserved
    assert int(out[120:215, :].sum()) == 0
    assert int(out[235:399, :].sum()) > 70000
    assert "Saved" in design_window.statusBar().currentMessage() or "Edited mask saved" in design_window.statusBar().currentMessage()


def test_knife_parallel_near_border_and_mask_aware_margin_cut_cleanly(design_window):
    """Shallow/parallel start snaps to top border and 38 px mask-bridged end seals to top border."""
    mask = np.zeros((512, 512), dtype=np.int32)
    mask[0:360, 100:420] = 1
    _setup_knife_edit_session(design_window, mask)
    ax = design_window.ax_segmentation

    # Start 14 px from top border, next point slightly higher (parallel/shallow angle),
    # dip down around a lobe, and finish 38 px inside mask bridged to the top border.
    for x, y, dbl in [
        (180.0, 14.0, False),
        (230.0, 10.0, False),
        (250.0, 75.0, False),
        (320.0, 38.0, False),
        (320.0, 38.0, True),
    ]:
        design_window._on_edit_mouse_press(
            SimpleNamespace(inaxes=ax, xdata=x, ydata=y, button=1, dblclick=dbl)
        )

    out = design_window.segmentation_mask
    assert out is not None
    # Lobe bounded by top border y=0 and cut (180,0)-(180,14)-(230,10)-(250,75)-(320,38)-(320,0) removed
    assert int(out[2, 200:310].sum()) == 0
    # Left main body touching top border must NOT be slashed sideways to x=0
    assert int(out[10, 105:170].sum()) > 0
    assert int(out[200:350, 110:410].sum()) > 40000


def test_knife_accepts_click_slightly_outside_axes_spine(design_window):
    """Knife clicks just outside ax_segmentation.bbox clamp onto the exact image border."""
    mask = np.zeros((512, 512), dtype=np.int32)
    mask[120:400, 0:512] = 1
    initial_area = int(mask.sum())
    _setup_knife_edit_session(design_window, mask)
    ax = design_window.ax_segmentation
    bbox = ax.bbox
    _, y_disp = ax.transData.transform((0.0, 220.0))

    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=None, xdata=None, ydata=None, x=bbox.x0 - 8.0, y=y_disp, button=1, dblclick=False)
    )
    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=None, xdata=None, ydata=None, x=bbox.x1 + 8.0, y=y_disp, button=1, dblclick=False)
    )
    design_window._on_edit_mouse_press(
        SimpleNamespace(inaxes=None, xdata=None, ydata=None, x=bbox.x1 + 8.0, y=y_disp, button=1, dblclick=True)
    )

    out = design_window.segmentation_mask
    assert out is not None
    assert 0 < int(out.sum()) < initial_area
    assert int(out[120:215, :].sum()) == 0
    assert int(out[235:399, :].sum()) > 70000


def _read_avi_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open exported AVI: {path}"
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _read_first_rgb_frame(path: Path, ext: str):
    """Decode the first frame of a GIF, AVI, or MP4 file as RGB."""
    if ext == ".gif":
        return imageio.imread(str(path))[..., :3]
    frames = _read_avi_frames(path)
    assert frames, f"Failed to decode frame from {path}"
    return frames[0][..., ::-1]  # BGR -> RGB


def test_video_export_locks_contrast_restores_state_and_single_scalebar(
    design_window, tmp_path, monkeypatch
):
    """Display & Tracking AVI exports lock contrast across bursts, keep 1 ScaleBar, and restore state."""
    stack = np.full((4, 1, 128, 128, 1), 10, dtype=np.uint16)
    stack[:, 0, 20:108, 20:108, 0] = 500
    # Transient spot burst (10x10 = 100 px = 0.61% > 0.05% top tail) on middle frames only
    stack[1:3, 0, 58:68, 58:68, 0] = 5000

    design_window.image_stack = stack
    design_window.source_image_stack = stack
    design_window.total_frames = 4
    design_window.number_color_channels = 1
    design_window.current_channel = 0
    design_window.merged_mode = False
    design_window.voxel_yx_nm = 130.0
    design_window.time_interval_value = 1.0
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.display_zoom_roi = None
    design_window.tracking_zoom_roi = None
    design_window.display_time_text_checkbox.setChecked(False)
    design_window.tracking_time_text_checkbox.setChecked(False)
    design_window.channelDisplayParams[0] = {
        "min_percentile": 0.1,
        "max_percentile": 99.95,
        "sigma": 0.0,
        "low_sigma": 0.0,
    }
    design_window.tracking_min_percentile = 0.1
    if hasattr(design_window, "min_percentile_spinbox_tracking"):
        design_window.min_percentile_spinbox_tracking.setValue(0.1)
    if hasattr(design_window, "max_percentile_spinbox_tracking"):
        design_window.max_percentile_spinbox_tracking.setValue(99.95)

    # Interactive mode still rescales per-frame (frame 0 bright cytosol vs burst frame 2 dim cytosol)
    design_window.current_frame = 0
    design_window.plot_image()
    f0_img = np.asarray(design_window.ax_display.images[0].get_array())
    design_window.current_frame = 2
    design_window.plot_image()
    f4_img = np.asarray(design_window.ax_display.images[0].get_array())
    assert float(f0_img[30, 30]) > 0.9
    assert float(f4_img[30, 30]) < 0.2

    design_window.current_frame = 0
    design_window.plot_tracking()
    t0_img = np.asarray(design_window.ax_tracking.images[0].get_array())
    design_window.current_frame = 2
    design_window.plot_tracking()
    t4_img = np.asarray(design_window.ax_tracking.images[0].get_array())
    assert float(t0_img[30, 30]) > 0.9
    assert float(t4_img[30, 30]) < 0.2

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)

    disp_avi = tmp_path / "display.avi"
    track_avi = tmp_path / "tracking.avi"

    design_window.current_frame = 1
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(disp_avi), "AVI Video (*.avi)"))
    design_window.export_displayed_video()

    assert design_window.current_frame == 1
    assert len(design_window.ax_display.images) == 1
    assert sum(isinstance(a, ScaleBar) for a in design_window.ax_display.artists) == 1

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(track_avi), "AVI Video (*.avi)"))
    design_window.export_tracking_video()

    assert design_window.current_frame == 1
    assert len(design_window.ax_tracking.images) == 1
    assert sum(isinstance(a, ScaleBar) for a in design_window.ax_tracking.artists) == 1

    for avi_path in (disp_avi, track_avi):
        frames = _read_avi_frames(avi_path)
        assert len(frames) == 4
        # Sample quiet cytosol patch far from center burst and corners/scalebar
        h, w = frames[0].shape[:2]
        cytosol_means = np.array([
            float(f[int(h * 0.28):int(h * 0.36), int(w * 0.28):int(w * 0.36)].mean())
            for f in frames
        ])
        assert float(cytosol_means.max() - cytosol_means.min()) < 4.0, (
            f"{avi_path.name} cytosol brightness flickered: {cytosol_means}"
        )


def test_display_video_export_source_prompt(design_window, tmp_path, monkeypatch):
    """Tab 1 prompts Corrected vs Original only when processed image exists, defaulting to Corrected."""
    raw_stack = np.full((2, 1, 64, 64, 1), 10, dtype=np.uint16)
    raw_stack[:, 0, 10:54, 10:54, 0] = 200
    corr_stack = raw_stack.copy()
    corr_stack[:, 0, 22:42, 22:42, 0] = 10000  # Bright marker unique to Corrected

    design_window.image_stack = raw_stack
    design_window.source_image_stack = raw_stack
    design_window.total_frames = 2
    design_window.number_color_channels = 1
    design_window.current_channel = 0
    design_window.merged_mode = False
    design_window.voxel_yx_nm = None
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.display_time_text_checkbox.setChecked(False)
    design_window.channelDisplayParams[0] = {
        "min_percentile": 0.1,
        "max_percentile": 99.95,
        "sigma": 0.0,
        "low_sigma": 0.0,
    }

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)

    # 1) No processed image -> no prompt
    prompt_calls = []
    monkeypatch.setattr(
        QInputDialog,
        "getItem",
        lambda *args, **kwargs: (prompt_calls.append((args, kwargs)) or ("Original (raw image)", True)),
    )
    raw_only_avi = tmp_path / "raw_only.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(raw_only_avi), "AVI Video (*.avi)"))
    design_window.export_displayed_video()
    assert len(prompt_calls) == 0
    assert raw_only_avi.exists()

    # 2) Processed image exists -> prompt defaults to "Corrected"
    design_window.corrected_image = corr_stack
    chosen = {"value": ("Corrected", True)}

    def fake_get_item(parent, title, label, items, current=0, editable=False):
        prompt_calls.append((items, current))
        return chosen["value"]

    monkeypatch.setattr(QInputDialog, "getItem", fake_get_item)

    # Cancel -> no file written
    cancel_avi = tmp_path / "cancel.avi"
    chosen["value"] = ("", False)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(cancel_avi), "AVI Video (*.avi)"))
    design_window.export_displayed_video()
    assert not cancel_avi.exists()
    assert prompt_calls[-1] == (["Corrected", "Original (raw image)"], 0)

    # Select "Corrected" vs "Original (raw image)" and verify center vs outer-image brightness differs
    corr_avi = tmp_path / "corrected.avi"
    orig_avi = tmp_path / "original.avi"

    chosen["value"] = ("Corrected", True)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(corr_avi), "AVI Video (*.avi)"))
    design_window.export_displayed_video()

    chosen["value"] = ("Original (raw image)", True)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(orig_avi), "AVI Video (*.avi)"))
    design_window.export_displayed_video()

    # Sample strictly inside the displayed image box (centered square in the figure canvas)
    corr_f = _read_avi_frames(corr_avi)[0]
    orig_f = _read_avi_frames(orig_avi)[0]
    h, w = corr_f.shape[:2]
    side = min(h, w)
    cy, cx = h // 2, w // 2
    corr_center = float(corr_f[cy - side // 16:cy + side // 16, cx - side // 16:cx + side // 16].mean())
    corr_ring = float(corr_f[cy - side // 4:cy - side // 5, cx - side // 16:cx + side // 16].mean())
    orig_center = float(orig_f[cy - side // 16:cy + side // 16, cx - side // 16:cx + side // 16].mean())
    orig_ring = float(orig_f[cy - side // 4:cy - side // 5, cx - side // 16:cx + side // 16].mean())
    assert corr_center - corr_ring > 50.0
    assert abs(orig_center - orig_ring) < 5.0


def test_tracking_vis_video_export_monotonic_frames_without_jump(
    design_window, tmp_path, monkeypatch
):
    """Tab 11 video export must render frames 0..T-1 without jumping back to a particle's first frame."""
    stack = np.full((5, 1, 64, 64, 1), 100, dtype=np.uint16)
    stack[:, 0, 10:54, 10:54, 0] = 500
    design_window.image_stack = stack
    design_window.total_frames = 5
    design_window.number_color_channels = 1
    design_window.current_channel = 0
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.has_tracked = True
    design_window.tracking_vis_merged = False
    design_window.tracking_vis_zoom_roi = None
    design_window.df_tracking = pd.DataFrame({
        "particle": [1, 1, 1],
        "unique_particle": [1, 1, 1],
        "frame": [1, 2, 3],
        "y": [30.0, 31.0, 32.0],
        "x": [30.0, 32.0, 34.0],
        "spot_type": [0, 0, 0],
    })
    design_window.tracked_particles_list.clear()
    item = QListWidgetItem("P1")
    item.setData(Qt.UserRole, 1)
    design_window.tracked_particles_list.addItem(item)
    design_window.tracked_particles_list.setCurrentRow(0)

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)

    orig_display = design_window.display_tracking_visualization
    seen_frames = []

    def spy_display(*args, **kwargs):
        if getattr(design_window, "_is_exporting_video", False):
            seen_frames.append(int(design_window.current_frame))
        return orig_display(*args, **kwargs)

    monkeypatch.setattr(design_window, "display_tracking_visualization", spy_display)

    out_avi = tmp_path / "tracking_vis.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out_avi), "AVI Video (*.avi)"))
    design_window.current_frame = 2
    design_window.export_tracking_visualization_video()

    assert seen_frames == list(range(5))
    assert design_window.current_frame == 2
    assert len(_read_avi_frames(out_avi)) == 5


def test_video_export_preserves_true_colors_across_avi_mp4_and_gif(
    design_window, tmp_path, monkeypatch
):
    """Exported AVI, MP4, and GIF frames must preserve RGB order without Red<->Blue swap."""
    stack = np.zeros((2, 1, 128, 128, 3), dtype=np.uint16)
    stack[:, 0, 20:108, 20:108, 0] = 1000  # Ch0: Green
    stack[:, 0, 20:108, 20:108, 1] = 1000  # Ch1: Magenta
    stack[:, 0, 20:108, 20:108, 2] = 1000  # Ch2: Yellow

    design_window.image_stack = stack
    design_window.source_image_stack = stack
    design_window.total_frames = 2
    design_window.number_color_channels = 3
    design_window.current_frame = 0
    design_window.merged_mode = False
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.voxel_yx_nm = None
    design_window.display_zoom_roi = None
    design_window.tracking_zoom_roi = None
    design_window.tracking_vis_zoom_roi = None
    design_window.display_time_text_checkbox.setChecked(False)
    design_window.tracking_time_text_checkbox.setChecked(False)
    for ch in range(3):
        design_window.channelDisplayParams[ch] = {
            "min_percentile": 0.0,
            "max_percentile": 100.0,
            "sigma": 0.0,
            "low_sigma": 0.0,
        }
    design_window.tracking_min_percentile = 0.0
    if hasattr(design_window, "min_percentile_spinbox_tracking"):
        design_window.min_percentile_spinbox_tracking.setValue(0.0)
    if hasattr(design_window, "max_percentile_spinbox_tracking"):
        design_window.max_percentile_spinbox_tracking.setValue(100.0)
    if hasattr(design_window, "min_percentile_spinbox_tracking_vis"):
        design_window.min_percentile_spinbox_tracking_vis.setValue(0.0)
    if hasattr(design_window, "max_percentile_spinbox_tracking_vis"):
        design_window.max_percentile_spinbox_tracking_vis.setValue(100.0)

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)

    def _median_center_rgb(path: Path, ext: str):
        arr = _read_first_rgb_frame(path, ext)
        h, w = arr.shape[:2]
        patch = arr[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
        return tuple(float(v) for v in np.median(patch.reshape(-1, 3), axis=0))

    # 1) Tab 1 Display export: cover all 3 channel palettes and all 3 containers (5 encodes)
    def _is_green(r, g, b):
        return r < 25 and g > 200 and b < 25

    def _is_magenta(r, g, b):
        return r > 200 and g < 25 and b > 200

    def _is_yellow(r, g, b):
        return r > 200 and g > 200 and b < 25

    for ch, ext, pred in (
        (0, ".avi", _is_green),
        (1, ".avi", _is_magenta),
        (2, ".avi", _is_yellow),
        (2, ".mp4", _is_yellow),
        (2, ".gif", _is_yellow),
    ):
        design_window.current_channel = ch
        out = tmp_path / f"disp_ch{ch}{ext}"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _o=out, **kw: (str(_o), ""))
        design_window.export_displayed_video()
        rgb = _median_center_rgb(out, ext)
        assert pred(*rgb), f"Display Ch{ch} {ext} wrong RGB: {rgb}"

    # 2) Tab 5 Tracking export: cyan mask boundary contour must stay Cyan (R<25, G>120, B>120)
    mask = np.zeros((128, 128), dtype=np.int32)
    mask[30:98, 30:98] = 1
    design_window.segmentation_mask = mask
    design_window._active_mask_source = "segmentation"
    design_window.tracking_show_masks_checkbox.setChecked(True)
    design_window.current_channel = 0
    for ext in (".avi", ".mp4", ".gif"):
        out = tmp_path / f"track_cyan{ext}"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _o=out, **kw: (str(_o), ""))
        design_window.export_tracking_video()
        arr = _read_first_rgb_frame(out, ext).astype(float)
        # Cyan boundary pixels have low Red and high Green+Blue
        cyan_px = arr[(arr[..., 0] < 40) & (arr[..., 1] > 120) & (arr[..., 2] > 120)]
        yellow_px = arr[(arr[..., 0] > 120) & (arr[..., 1] > 120) & (arr[..., 2] < 40)]
        assert len(cyan_px) > 100, f"Tracking {ext} missing cyan boundary (yellow={len(yellow_px)})"
        assert len(yellow_px) < len(cyan_px) // 4, f"Tracking {ext} swapped cyan to yellow ({len(yellow_px)} vs {len(cyan_px)})"

    # 3) Tab 11 Tracking Visualization export: Ch2 Yellow stays Yellow across .avi/.mp4/.gif
    design_window.has_tracked = True
    design_window.tracking_vis_merged = False
    design_window.tracking_vis_channels = [False, False, True]
    design_window.current_channel = 2
    design_window.df_tracking = pd.DataFrame({
        "particle": [1, 1],
        "unique_particle": [1, 1],
        "frame": [0, 1],
        "y": [64.0, 64.0],
        "x": [64.0, 64.0],
        "spot_type": [2, 2],
    })
    design_window.tracked_particles_list.clear()
    item = QListWidgetItem("P1")
    item.setData(Qt.UserRole, 1)
    design_window.tracked_particles_list.addItem(item)
    design_window.tracked_particles_list.setCurrentRow(0)
    for ext in (".avi", ".mp4", ".gif"):
        out = tmp_path / f"vis_ch2{ext}"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _o=out, **kw: (str(_o), ""))
        design_window.export_tracking_visualization_video()
        arr = _read_first_rgb_frame(out, ext).astype(float)
        yellow_px = arr[(arr[..., 0] > 180) & (arr[..., 1] > 180) & (arr[..., 2] < 40)]
        cyan_px = arr[(arr[..., 0] < 40) & (arr[..., 1] > 180) & (arr[..., 2] > 180)]
        assert len(yellow_px) > 1000, f"TrackingVis Ch2 {ext} missing yellow (cyan={len(cyan_px)})"
        assert len(cyan_px) < len(yellow_px) // 10, f"TrackingVis Ch2 {ext} swapped yellow to cyan"


def _setup_parity_window(design_window, stack):
    """Install a synthetic 5D stack directly onto design_window for display/tracking parity tests."""
    T, Z, _Y, _X, C = stack.shape
    design_window.image_stack = stack
    design_window.source_image_stack = stack
    design_window.total_frames = T
    design_window.number_color_channels = C
    design_window.current_frame = 0
    design_window.current_channel = 0
    design_window.merged_mode = False
    design_window.registered_image = None
    design_window.corrected_image = None
    design_window.display_zoom_roi = None
    design_window.tracking_zoom_roi = None
    design_window.segmentation_mask = None
    design_window.cellpose_masks_cyto = None
    design_window.cellpose_masks_nuc = None
    design_window._active_mask_source = "segmentation"
    design_window.display_remove_background_checkbox.setChecked(False)
    design_window.tracking_remove_background_checkbox.setChecked(False)
    design_window.display_time_text_checkbox.setChecked(False)
    design_window.tracking_time_text_checkbox.setChecked(False)
    design_window.tracking_show_masks_checkbox.setChecked(False)
    design_window.channelDisplayParams.clear()
    design_window.display_min_percentile = 0.1
    design_window.display_max_percentile = 99.95
    design_window.display_sigma = 0.7
    design_window.low_display_sigma = 0.15
    design_window.tracking_min_percentile = 0.1
    design_window.tracking_max_percentile = 99.95
    if hasattr(design_window, "z_slider_display"):
        design_window.z_slider_display.setMinimum(0)
        design_window.z_slider_display.setMaximum(Z if Z > 1 else 0)
        design_window.z_slider_display.setValue(Z if Z > 1 else 0)
    if hasattr(design_window, "z_slider_tracking"):
        design_window.z_slider_tracking.setMinimum(0)
        design_window.z_slider_tracking.setMaximum(Z if Z > 1 else 0)
        design_window.z_slider_tracking.setValue(Z if Z > 1 else 0)
    if hasattr(design_window, "channelControlsTabs"):
        design_window.channelControlsTabs.clear()
        for ch in range(C):
            widget = design_window.create_channel_visualization_controls(
                ch, design_window._get_channel_display_params(ch)
            )
            design_window.channelControlsTabs.addTab(widget, f"Ch {ch}")
        design_window.channelControlsTabs.setCurrentIndex(0)
    if hasattr(design_window, "min_percentile_spinbox_tracking"):
        design_window.update_tracking_sliders()


def test_display_and_tracking_render_identical_pixels_for_same_source(design_window):
    """Tab 1 Display and Tab 5 Tracking render identical float32 pixels with default smoothing."""
    rng = np.random.default_rng(42)
    stack = rng.integers(10, 60, size=(2, 3, 96, 96, 2), dtype=np.uint16)
    # Add bright cytosol patch (large enough to stay near 1.0 after sigma=0.7) and a spot
    stack[:, :, 20:50, 20:50, 0] = 2000
    stack[:, 1, 70, 70, 0] = 2200
    stack[:, :, 40:70, 40:70, 1] = 1500
    _setup_parity_window(design_window, stack)

    for ch in (0, 1):
        design_window.update_channel(ch)
        disp_arr = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
        trk_arr = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
        assert np.allclose(disp_arr, trk_arr, atol=1e-6), f"Ch{ch} mismatch: max diff {np.max(np.abs(disp_arr - trk_arr))}"
        # Ensure no 3D dummy-channel dimming (bright plateau should reach ~1.0, not ~0.75)
        assert float(disp_arr.max()) > 0.98, f"Ch{ch} display peak dimmed to {disp_arr.max()}"


def test_display_and_tracking_bidirectional_channel_param_sync(design_window):
    """Per-channel percentile and sigma edits sync bidirectionally between Display and Tracking."""
    rng = np.random.default_rng(7)
    stack = rng.integers(20, 200, size=(2, 2, 80, 80, 2), dtype=np.uint16)
    stack[:, :, 15:40, 15:40, 0] = 1200
    stack[:, :, 35:60, 35:60, 1] = 1800
    _setup_parity_window(design_window, stack)

    # 1) Display -> Tracking (including sigma/low_sigma)
    design_window.onChannelParamsChanged(0, {
        "min_percentile": 5.0,
        "max_percentile": 99.0,
        "sigma": 0.0,
        "low_sigma": 0.0,
    })
    assert design_window.min_percentile_spinbox_tracking.value() == pytest.approx(5.0)
    assert design_window.max_percentile_spinbox_tracking.value() == pytest.approx(99.0)
    disp_arr = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
    trk_arr = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    assert np.allclose(disp_arr, trk_arr, atol=1e-6)

    # 2) Switch to Ch 1, edit Tracking spinboxes, switch to Ch 0 and back to Ch 1
    design_window.update_channel(1)
    assert design_window.min_percentile_spinbox_tracking.value() == pytest.approx(0.1)
    assert design_window.max_percentile_spinbox_tracking.value() == pytest.approx(99.95)
    design_window.min_percentile_spinbox_tracking.setValue(8.0)
    design_window.max_percentile_spinbox_tracking.setValue(97.5)
    assert design_window.channelDisplayParams[1]["min_percentile"] == pytest.approx(8.0)
    assert design_window.channelDisplayParams[1]["max_percentile"] == pytest.approx(97.5)

    design_window.update_channel(0)
    assert design_window.min_percentile_spinbox_tracking.value() == pytest.approx(5.0)
    assert design_window.max_percentile_spinbox_tracking.value() == pytest.approx(99.0)

    design_window.update_channel(1)
    assert design_window.min_percentile_spinbox_tracking.value() == pytest.approx(8.0)
    assert design_window.max_percentile_spinbox_tracking.value() == pytest.approx(97.5)
    design_window.plot_image()
    disp_ch1 = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
    trk_ch1 = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    assert np.allclose(disp_ch1, trk_ch1, atol=1e-6)


def test_remove_background_matches_between_display_and_tracking(design_window):
    """Remove Background masks outside pixels after normalization in both Display and Tracking."""
    rng = np.random.default_rng(13)
    stack = rng.integers(50, 120, size=(1, 2, 96, 96, 1), dtype=np.uint16)
    stack[:, :, 24:72, 24:72, 0] = rng.integers(300, 600, size=(1, 2, 48, 48), dtype=np.uint16)
    stack[:, :, 40:56, 40:56, 0] = 2000
    _setup_parity_window(design_window, stack)

    mask = np.zeros((96, 96), dtype=np.int32)
    mask[24:72, 24:72] = 1
    design_window.segmentation_mask = mask
    design_window._active_mask_source = "segmentation"

    # Capture unmasked interior first
    design_window.plot_image()
    unmasked_disp = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)

    design_window.display_remove_background_checkbox.setChecked(True)
    design_window.tracking_remove_background_checkbox.setChecked(True)
    design_window.plot_image()
    design_window.plot_tracking()

    disp_arr = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
    trk_arr = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    assert np.allclose(disp_arr, trk_arr, atol=1e-6)
    assert float(trk_arr[mask == 0].max()) == 0.0
    assert np.allclose(trk_arr[mask > 0], unmasked_disp[mask > 0], atol=1e-6)


def test_tracking_zoom_roi_recomputes_local_contrast_in_float32(design_window):
    """Tracking zoom ROI stretches dim local regions in float32 and restores parity on reset."""
    stack = np.full((1, 1, 100, 100, 1), 100, dtype=np.uint16)
    # Bright region outside the zoom ROI
    stack[0, 0, 5:20, 5:20, 0] = 10000
    # Dim gradient inside the zoom ROI [40:90, 40:90]
    stack[0, 0, 60:80, 60:80, 0] = 300
    _setup_parity_window(design_window, stack)
    design_window.onChannelParamsChanged(0, {
        "min_percentile": 0.0,
        "max_percentile": 100.0,
        "sigma": 0.0,
        "low_sigma": 0.0,
    })

    full_trk = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    assert float(full_trk[70, 70]) < 0.05

    design_window.tracking_zoom_roi = (40, 90, 40, 90)
    design_window.plot_tracking()
    zoom_trk = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    assert float(zoom_trk[70, 70]) == pytest.approx(1.0, abs=1e-5)
    assert float(zoom_trk[45, 45]) == pytest.approx(0.0, abs=1e-5)

    design_window.tracking_zoom_roi = None
    design_window.plot_tracking()
    reset_trk = np.asarray(design_window.ax_tracking.images[0].get_array(), dtype=np.float32)
    disp_arr = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
    assert np.allclose(reset_trk, disp_arr, atol=1e-6)


def test_tracking_overlay_bar_geometry_and_deferred_delete_safety(design_window, qapp):
    """Tracking overlay bar uses Aurora's compact toolbar with live backing checkboxes."""
    design_window.resize(1350, 920)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    design_window.tabs.setCurrentIndex(design_window.tabs.indexOf(design_window.tracking_tab))
    qapp.processEvents()

    bar = design_window.tracking_overlay_bar
    assert bar.objectName() == "compactCanvasToolbar"
    assert bar.isVisible()

    # All 9 backing QCheckBox attributes must remain live and properly defaulted.
    checkbox_attrs = (
        ("tracking_show_spots_checkbox", True),
        ("show_trajectories_checkbox", False),
        ("tracking_show_masks_checkbox", True),
        ("tracking_show_all_channels_checkbox", False),
        ("tracking_remove_background_checkbox", False),
        ("show_cluster_size_checkbox", False),
        ("show_intensity_checkbox", False),
        ("show_particle_id_checkbox", False),
        ("tracking_time_text_checkbox", False),
    )
    for attr, expected in checkbox_attrs:
        cb = getattr(design_window, attr)
        assert cb.isChecked() is expected, f"{attr} default mismatch"

    buttons = [
        design_window.tracking_spots_button,
        design_window.tracking_trajectories_button,
        design_window.tracking_masks_button,
        design_window.tracking_all_channels_button,
        design_window.tracking_remove_bg_button,
        design_window.tracking_labels_button,
    ]
    assert "▾" not in design_window.tracking_labels_button.text()
    assert design_window.tracking_labels_button.text() == "Labels"
    assert not design_window.tracking_labels_button.isChecked()

    for i, btn in enumerate(buttons):
        assert btn.isVisible()
        rect = btn.geometry()
        fm = btn.fontMetrics()
        assert rect.width() >= fm.horizontalAdvance(btn.text()) + 8, (
            f"Button {btn.text()!r} too narrow: {rect.width()}px"
        )
        assert bar.rect().contains(rect), f"Button {btn.text()!r} escapes overlay bar"
        for other in buttons[i + 1 :]:
            assert not rect.intersects(other.geometry()), (
                f"Buttons {btn.text()!r} and {other.text()!r} overlap"
            )


def test_tracking_spots_toggle_blinks_detections_non_destructively(design_window, qapp):
    """Spots toggle and S shortcut hide/show spots & per-spot labels without losing data."""
    rng = np.random.default_rng(20261223)
    stack = rng.integers(100, 140, size=(3, 1, 96, 96, 1), dtype=np.uint16)
    stack[:, 0, 40:44, 40:44, 0] = 2000
    _setup_parity_window(design_window, stack)
    design_window.tabs.setCurrentIndex(design_window.tabs.indexOf(design_window.tracking_tab))
    design_window.current_frame = 1
    design_window.current_channel = 0
    design_window.yx_spot_size_in_px = 5
    design_window.tracking_zoom_roi = None

    df_trk = pd.DataFrame([
        {"frame": 0, "x": 42.0, "y": 42.0, "particle": 7, "unique_particle": "0_1_7", "spot_type": 0, "cluster_size": 1},
        {"frame": 1, "x": 44.0, "y": 43.0, "particle": 7, "unique_particle": "0_1_7", "spot_type": 0, "cluster_size": 1},
        {"frame": 2, "x": 46.0, "y": 44.0, "particle": 7, "unique_particle": "0_1_7", "spot_type": 0, "cluster_size": 1},
    ])
    design_window.df_tracking = df_trk.copy()
    design_window.multi_channel_tracking_data = {0: df_trk.copy()}
    design_window.tracked_channels = [0]
    design_window.detected_spots_frame = df_trk[df_trk["frame"] == 1].copy()

    design_window.show_particle_id_checkbox.setChecked(True)
    design_window.show_trajectories_checkbox.setChecked(True)
    design_window.tracking_show_masks_checkbox.setChecked(False)
    design_window.tracking_time_text_checkbox.setChecked(False)
    qapp.processEvents()

    assert design_window.tracking_labels_button.text() == "Labels (1)"
    assert design_window.tracking_labels_button.isChecked() is True
    assert design_window.tracking_trajectories_button.isChecked() is True
    assert design_window.tracking_spots_button.isChecked() is True

    # Spots ON in full view: markers, legend, Particle ID text, and trajectory line are drawn.
    ax = design_window.ax_tracking
    assert len(ax.collections) > 0
    assert ax.get_legend() is not None
    assert any(t.get_text() == "7" for t in ax.texts)
    assert len(ax.lines) > 0

    # Click Spots pill OFF: hide markers, legend, and per-spot text; keep data, checkbox state, and trajectories.
    design_window.tracking_spots_button.click()
    qapp.processEvents()
    ax = design_window.ax_tracking
    assert design_window.tracking_show_spots_checkbox.isChecked() is False
    assert design_window.tracking_spots_button.isChecked() is False
    assert len(ax.collections) == 0
    assert ax.get_legend() is None
    assert not any(t.get_text() == "7" for t in ax.texts)
    assert len(ax.lines) > 0
    assert design_window.show_particle_id_checkbox.isChecked() is True
    assert len(design_window.df_tracking) == 3
    assert len(design_window.detected_spots_frame) == 1

    # Also verify zoomed ROI view keeps trajectories visible while spots are hidden.
    design_window.tracking_zoom_roi = (20, 70, 20, 70)
    design_window.plot_tracking()
    assert len(design_window.ax_tracking.collections) == 0
    assert len(design_window.ax_tracking.lines) > 0

    # Shortcut handler is a no-op when a QLineEdit or QTextEdit has focus.
    line_edit = QLineEdit(design_window.tracking_tab)
    line_edit.show()
    line_edit.setFocus()
    qapp.processEvents()
    design_window._toggle_tracking_spots_shortcut()
    assert design_window.tracking_show_spots_checkbox.isChecked() is False

    text_edit = QTextEdit(design_window.tracking_tab)
    text_edit.show()
    text_edit.setFocus()
    qapp.processEvents()
    design_window._toggle_tracking_spots_shortcut()
    assert design_window.tracking_show_spots_checkbox.isChecked() is False

    line_edit.clearFocus()
    text_edit.clearFocus()
    line_edit.deleteLater()
    text_edit.deleteLater()
    qapp.processEvents()

    # Restore full view and toggle Spots back ON via shortcut helper.
    design_window.tracking_zoom_roi = None
    design_window._toggle_tracking_spots_shortcut()
    qapp.processEvents()
    ax = design_window.ax_tracking
    assert design_window.tracking_show_spots_checkbox.isChecked() is True
    assert design_window.tracking_spots_button.isChecked() is True
    assert len(ax.collections) > 0
    assert ax.get_legend() is not None
    assert any(t.get_text() == "7" for t in ax.texts)

    # Toggle Spots OFF, then reset_tracking_tab() restores ON without overwriting placeholder text.
    design_window.tracking_spots_button.click()
    assert design_window.tracking_show_spots_checkbox.isChecked() is False
    design_window.reset_tracking_tab()
    assert design_window.tracking_show_spots_checkbox.isChecked() is True
    assert design_window.tracking_spots_button.isChecked() is True
    assert any(t.get_text() == "No tracking data available." for t in design_window.ax_tracking.texts)


def test_distance_colocalization_zero_spots_no_zero_division(design_window):
    """display_distance_colocalization must not raise ZeroDivisionError when total_unique == 0."""
    empty_class = pd.DataFrame(columns=['cell_id', 'num_0_1', 'num_0_only', 'num_1_only'])
    empty_coords = pd.DataFrame(columns=['z', 'y', 'x', 'cell_id'])
    design_window.df_tracking = pd.DataFrame(
        columns=['cell_id', 'frame', 'spot_type', 'z', 'y', 'x', 'is_colocalized_distance']
    )
    design_window.distance_coloc_results = {
        'channel_0': 0,
        'channel_1': 1,
        'threshold_distance_px': 2.0,
        'threshold_distance_nm': 260.0,
        'use_3d': False,
        'cell_selection': -1,
        'df_classification': empty_class,
        'df_colocalized': empty_coords,
        'df_ch0_only': empty_coords,
        'df_ch1_only': empty_coords,
    }
    design_window.display_distance_colocalization()
    assert "0/0 (0.0%)" in design_window.dist_results_label.text()


def test_display_colocalization_plot_does_not_leak_leave_callbacks(design_window):
    """Repeated redraws of the colocalization plot must not accumulate hover/leave handlers."""
    design_window.colocalization_results = None
    design_window.display_colocalization_plot()
    zoom_before = len(
        design_window.canvas_colocalization.callbacks.callbacks.get(
            'motion_notify_event', {}
        )
    )
    leave_before = len(
        design_window.canvas_colocalization.callbacks.callbacks.get(
            'figure_leave_event', {}
        )
    )
    for _ in range(4):
        design_window.display_colocalization_plot()
    leave_cbs = design_window.canvas_colocalization.callbacks.callbacks.get(
        'figure_leave_event', {}
    )
    zoom_cbs = design_window.canvas_colocalization.callbacks.callbacks.get(
        'motion_notify_event', {}
    )
    assert leave_before == 1 and len(leave_cbs) == 1
    assert len(zoom_cbs) == zoom_before


def test_ml_threshold_spinbox_calibrated_range_and_reset(design_window):
    """ML threshold spinbox spans calibrated [0.05, 0.99] probabilities with default 0.50."""
    spin = design_window.ml_threshold_input
    assert np.isclose(spin.minimum(), 0.05)
    assert np.isclose(spin.maximum(), 0.99)
    assert np.isclose(spin.value(), 0.50)

    spin.setValue(0.25)
    design_window.reset_colocalization_tab()
    assert np.isclose(spin.value(), 0.50)


def test_gui_close_event_closes_pyplot_figures(qapp):
    """OO Figure init leaks no pyplot managers, and closeEvent still closes attached pyplot figures."""
    before_fignums = set(plt.get_fignums())
    extra_fig = None
    with _standalone_gui_window(qapp) as temp_win:
        for attr in (
            'figure_display',
            'figure_segmentation',
            'figure_tracking',
            'figure_threshold_hist',
            'figure_msd',
            'figure_distribution',
            'figure_time_course',
            'figure_tracking_vis',
        ):
            fig = getattr(temp_win, attr, None)
            assert fig is not None, f"Missing {attr}"
            assert getattr(fig, 'number', None) is None, f"{attr} should not be registered with pyplot"
        assert set(plt.get_fignums()) == before_fignums

        extra_fig = plt.figure()
        assert extra_fig.number in set(plt.get_fignums())
        temp_win.figure_display = extra_fig
    assert extra_fig.number not in set(plt.get_fignums())


def test_windows_spot_scaling_and_playback_fast_path(design_window, monkeypatch):
    """Windows must use consistent spot scale, 100ms playback, balanced legend icons, and in-place frame updates."""
    monkeypatch.setattr(sys, "platform", "win32")
    assert design_window.scale_spots() == 1

    stack = np.zeros((3, 1, 64, 64, 1), dtype=np.uint16)
    stack[0, 0, 20:25, 20:25, 0] = 1000
    stack[1, 0, 30:35, 30:35, 0] = 1000
    stack[2, 0, 40:45, 40:45, 0] = 1000
    _setup_parity_window(design_window, stack)
    design_window.onChannelParamsChanged(0, {
        "min_percentile": 0.0,
        "max_percentile": 100.0,
        "sigma": 0.0,
        "low_sigma": 0.0,
    })

    design_window.playing_display = False
    design_window.play_pause_display()
    try:
        assert design_window.timer_display.interval() == 100
    finally:
        design_window.play_pause_display()

    design_window.current_frame = 0
    design_window.plot_image()
    first_artist = design_window.ax_display.images[0]
    first_arr = np.asarray(first_artist.get_array(), dtype=np.float32).copy()

    design_window.current_frame = 1
    design_window.plot_image()
    assert design_window.ax_display.images[0] is first_artist
    second_arr = np.asarray(design_window.ax_display.images[0].get_array(), dtype=np.float32)
    assert not np.allclose(first_arr, second_arr)
    assert float(second_arr[32, 32]) > 0.9

    design_window.current_frame = 0
    design_window.df_tracking = pd.DataFrame([
        {"frame": 0, "x": 22.0, "y": 22.0, "spot_type": 0, "cluster_size": 1, "particle": 0},
        {"frame": 0, "x": 42.0, "y": 42.0, "spot_type": 0, "cluster_size": 2, "particle": 1},
    ])
    design_window.tracked_channels = [0]
    design_window.plot_tracking()
    legend = design_window.ax_tracking.get_legend()
    assert legend is not None
    assert max(legend.get_frame().get_facecolor()[:3]) < 0.15
    handles_by_label = {t.get_text(): h for t, h in zip(legend.get_texts(), legend.legend_handles)}
    assert "Spots: 1" in handles_by_label and "Clusters: 1" in handles_by_label
    assert float(handles_by_label["Spots: 1"].get_sizes()[0]) == pytest.approx(36.0)
    assert float(handles_by_label["Clusters: 1"].get_sizes()[0]) == pytest.approx(36.0)
    non_empty_collections = [c for c in design_window.ax_tracking.collections if len(c.get_offsets()) > 0]
    assert non_empty_collections
    assert all(float(c.get_linewidths()[0]) >= 1.1 for c in non_empty_collections)


def test_cross_platform_gui_visual_quality_invariants(qapp):
    """Verify dark/light visual quality, Export checkboxes, toolbar icons, and clipped-text guards."""
    with _standalone_gui_window(qapp, width=1440, height=900, show=True) as win:
        # 1. No ghost checkboxes in #exportTable even BEFORE DeferredDelete runs
        win.tabs.setCurrentIndex(11)
        qapp.processEvents()
        visible_cbs = [
            cb for cb in win.export_table.findChildren(QCheckBox)
            if cb.isVisibleTo(win.export_table)
        ]
        assert len(visible_cbs) == 23
        assert win.export_table.cellWidget(0, 1).objectName() == "exportCheckboxHolder"

        # 2. Dark figure facecolors on startup and after resets
        for fig_attr in ("figure_photobleaching", "figure_colocalization", "figure_threshold_hist"):
            rgb = getattr(win, fig_attr).patch.get_facecolor()[:3]
            assert max(rgb) < 0.15, f"{fig_attr} patch too bright on startup: {rgb}"
        win.reset_photobleaching_tab()
        win.reset_colocalization_tab()
        for fig_attr in ("figure_photobleaching", "figure_colocalization"):
            rgb = getattr(win, fig_attr).patch.get_facecolor()[:3]
            assert max(rgb) < 0.15, f"{fig_attr} patch too bright after reset: {rgb}"

        # 3. Time Course title stays completely inside figure bounds after reset
        win.tabs.setCurrentIndex(7)
        qapp.processEvents()
        assert not win.time_course_tracking_channel_combo.geometry().intersects(
            win.time_course_channel_combo.geometry()
        )
        assert (
            win.time_course_tracking_channel_combo.geometry().right()
            < win.time_course_channel_combo.geometry().left() - 20
        )
        win.reset_time_course_tab()
        win.canvas_time_course.draw()
        renderer = win.canvas_time_course.get_renderer()
        title_bbox = win.ax_time_course.title.get_window_extent(renderer=renderer)
        fig_bbox = win.figure_time_course.bbox
        assert title_bbox.y1 <= fig_bbox.y1 + 1.0, (
            f"Time Course title clipped at top: title_y1={title_bbox.y1}, fig_y1={fig_bbox.y1}"
        )
        assert title_bbox.y0 >= fig_bbox.y0 - 1.0

        # 4. manual_status_label does not collapse on macOS CoreText shaping
        win.tabs.setCurrentIndex(2)
        win.segmentation_method_tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert win.manual_status_label.sizeHint().width() >= 120

        # 5. themeToggle fits its label and applyTheme updates QPalette (no legacy toolbars)
        if sys.platform != "win32" or qapp.platformName() != "offscreen":
            assert win.themeToggle.width() >= win.themeToggle.sizeHint().width()
        assert not hasattr(win, "compact_canvas_toolbars")

        win.applyTheme(False)
        qapp.processEvents()
        assert qapp.palette().color(QPalette.Window).lightness() > 200
        assert not hasattr(win, "compact_canvas_toolbars")

        win.applyTheme(True)
        qapp.processEvents()
        assert qapp.palette().color(QPalette.Window).lightness() < 60

        # 6. Watershed instructions banner follows Dark/Light theme without inline dark box
        win.tabs.setCurrentIndex(2)
        win.segmentation_method_tabs.setCurrentIndex(0)
        qapp.processEvents()
        ws_lbl = win.watershed_instructions_label
        assert ws_lbl.objectName() == "watershedInstructions"
        assert ws_lbl.styleSheet() == ""

        win.applyTheme(False)
        qapp.processEvents()
        assert ws_lbl.grab().toImage().pixelColor(4, 4).lightness() > 220

        win.applyTheme(True)
        qapp.processEvents()
        assert ws_lbl.grab().toImage().pixelColor(4, 4).lightness() < 60


def test_pass1_audit_fixes_regressions(qapp, tmp_path, monkeypatch):
    """Verify Pass-1 multi-agent Mac + Windows UI audit fixes."""
    warnings = []
    saved_dialogs = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[1:3]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (saved_dialogs.append(a[1]) or (str(tmp_path / "out.png"), "PNG (*.png)")),
    )

    if sys.platform == "win32" and qapp.platformName() != "offscreen":
        qapp.setStyle("Fusion")
        qapp.setFont(QFont("Segoe UI", 11))

    with _standalone_gui_window(qapp, width=1280, height=800, show=True) as win:
        # 1. Window fits cleanly inside 1280px width (when OS fonts are available)
        if sys.platform != "win32" or qapp.platformName() != "offscreen":
            assert win.minimumSizeHint().width() <= 1280, (
                f"minimumSizeHint width too large: {win.minimumSizeHint().width()}"
            )

        # 2. Empty-state guards on Export Image buttons (including Photobleaching)
        for fn in (
            win.export_photobleaching_button.click,
            win.export_segmentation_image,
            win.export_tracking_image,
            win.export_intensity_image,
            win.export_time_course_image,
            win.export_correlation_image,
        ):
            before_w = len(warnings)
            before_d = len(saved_dialogs)
            fn()
            assert len(warnings) == before_w + 1, f"{fn} did not warn on empty state"
            assert len(saved_dialogs) == before_d, f"{fn} opened save dialog on empty state"

        # 3. Export Photobleaching Image writes PNG without blanking canvas when calculated
        win.image_stack = np.zeros((4, 1, 16, 16, 1), dtype=np.uint16)
        win.photobleaching_calculated = True
        win.figure_photobleaching.clear()
        ax = win.figure_photobleaching.add_subplot(111)
        ax.plot([0, 1, 2], [1, 0.5, 0.25])
        win.canvas_photobleaching.draw()
        before_d = len(saved_dialogs)
        win.export_photobleaching_button.click()
        assert len(saved_dialogs) == before_d + 1
        assert (tmp_path / "out.png").exists()
        assert len(win.figure_photobleaching.axes) == 1

        # 4. update_channel handles tracking_thresholds[ch] = None without TypeError
        win.tracking_thresholds = {0: None}
        win.update_channel(0)

        # 5. applyTheme syncs themeToggle and styles banners/indicators cleanly
        win.applyTheme(False)
        qapp.processEvents()
        assert win.themeToggle.isChecked() is False
        assert "check_white.svg" in qapp.styleSheet()
        assert "chevron_down_light.svg" in qapp.styleSheet()
        assert "spin_up_light.svg" in qapp.styleSheet()

        win.applyTheme(True)
        qapp.processEvents()
        assert win.themeToggle.isChecked() is True
        assert "chevron_down_dark.svg" in qapp.styleSheet()

        # 6. apply_and_save_edits preserves Saved status after selector refresh
        win.segmentation_mask = np.zeros((16, 16), dtype=np.int32)
        win.segmentation_mask[4:12, 4:12] = 1
        win.edit_working_mask = win.segmentation_mask.copy()
        win.edit_original_mask = win.segmentation_mask.copy()
        win.edit_original_2d = win.segmentation_mask.copy()
        win.edit_current_mask_key = "watershed"
        win.edit_source_is_tyx = False
        win.apply_and_save_edits()
        assert "Saved!" in win.edit_status_label.text()

        # 7. Photobleaching Radius controls enabled only in use_circular_region mode
        win.mode_combo.setCurrentText("entire_image")
        assert not win.radius_slider.isEnabled()
        win.mode_combo.setCurrentText("use_circular_region")
        assert win.radius_slider.isEnabled()

        # 8. Tracking button has no leading space and fixed-unset shows '--'
        win.use_fixed_threshold = True
        win._reset_threshold_for_new_channel()
        assert win.threshold_value_label.text() == "Value: --"
        win.use_fixed_threshold = False
        win._reset_threshold_for_new_channel()
        assert win.threshold_value_label.text() == "Value: Auto"
        assert win.tracking_button.text() == "Tracking"

        # 9. Pass-2 polish regressions
        win.applyTheme(False)
        qapp.processEvents()
        win.image_stack = np.zeros((4, 3, 16, 16, 2), dtype=np.uint16)
        win.z_slider_display.setRange(0, 3)
        win.update_z(3)
        assert "cyan" not in win.z_label_display.styleSheet().lower()
        assert "Calculate MSD Fits" in "".join(t.get_text() for t in win.ax_msd.texts)
        assert win.colocalization_tracking_channel_combo.minimumWidth() >= 150
        win.reset_correlation_tab()
        assert win.decorr_value_label.text() == "0.010"

        # 10. Cross-correlation with SNR threshold > 0 does not crash on shift_trajectories
        win.total_frames = 12
        win.time_interval_value = 1.0
        win.has_tracked = True
        win.number_color_channels = 2
        win.create_correlation_channel_checkboxes()
        win.correlation_tracking_channel_combo.clear()
        win.correlation_tracking_channel_combo.addItem("Ch 0", 0)
        win.cross_corr_radio.setChecked(True)
        for cb in win.channel_checkboxes:
            cb.setChecked(True)
        win.snr_threshold_for_acf_value = 0.1
        rows = []
        for pid in (0, 1):
            for f in range(12):
                rows.append({
                    "particle": pid,
                    "unique_particle": pid,
                    "cell_id": 0,
                    "spot_type": 0,
                    "frame": f,
                    "spot_int_ch_0": 100.0 + 10.0 * np.sin(f * 0.5 + pid),
                    "spot_int_ch_1": 80.0 + 8.0 * np.sin(f * 0.5 + pid + 0.3),
                    "snr_ch_0": 3.0,
                    "snr_ch_1": 2.5,
                })
        win.df_tracking = pd.DataFrame(rows)
        win.compute_correlations()
        assert len(win.correlation_results) == 1
        assert win.correlation_results[0]["type"] == "crosscorrelation"


def test_loading_new_image_clears_colocalization_export_dataframes(
    design_window, tmp_path, synthetic_ome_tiff_path
):
    """Loading a new image must clear cached colocalization export tables so Tab 11
    cannot write stale 2-channel results under the new image's filename."""
    win = design_window
    win.load_tif_image(str(synthetic_ome_tiff_path))
    win.df_colocalization = pd.DataFrame(
        [
            {
                "file name": "synthetic_2ch_source",
                "image name": "scene_0",
                "reference channel": 1,
                "colocalize channel": 0,
                "number of spots reference": 10,
                "number of spots colocalize": 7,
                "colocalization percentage": 70.0,
                "threshold value": 0.5,
                "method": "ML",
            }
        ]
    )
    win.df_manual_colocalization = pd.DataFrame(
        [
            {
                "file name": "synthetic_2ch_source",
                "manual_colocalization_percentage": 60.0,
            }
        ]
    )
    win._verify_visual_sorted_crop = np.zeros((15, 15, 2), dtype=np.float32)
    win.verify_distance_mean_crop = np.zeros((15, 15, 2), dtype=np.float32)

    one_ch_path = tmp_path / "synthetic_1ch_target.ome.tif"
    arr = np.zeros((3, 1, 2, 16, 16), dtype=np.uint16)
    tifffile.imwrite(
        one_ch_path,
        arr,
        imagej=False,
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.13,
            "PhysicalSizeY": 0.13,
            "PhysicalSizeZ": 0.30,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeZUnit": "µm",
            "TimeIncrement": 5.0,
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["Synthetic_Ch0"]},
        },
    )

    win.load_tif_image(str(one_ch_path))

    assert win.df_colocalization is None
    assert win.df_manual_colocalization is None
    assert win._verify_visual_sorted_crop is None
    assert win.verify_distance_mean_crop is None

    coloc_csv = tmp_path / "colocalization_data_target.csv"
    manual_csv = tmp_path / "colocalization_manual_data_target.csv"
    win._export_colocalization_data_to_csv(coloc_csv)
    win._export_manual_colocalization_data_to_csv(manual_csv)
    assert not coloc_csv.exists()
    assert not manual_csv.exists()


def test_p0_segmentation_source_isolation_and_metadata_provenance(
    design_window, tmp_path, parity_test_movie
):
    """Tab 2 Watershed must stay pinned to raw/registered stack after Photobleaching,
    reset_photobleaching_tab clears photobleaching_data, and exported metadata reports
    threshold units, SNR method, and accurate PB usage without slider truncation."""
    vol, _, _ = parity_test_movie
    win = design_window
    win.image_stack = vol.copy()
    win.source_image_stack = win.image_stack
    win.registered_image = None
    win.corrected_image = None
    win.total_frames = vol.shape[0]
    win.segmentation_current_channel = 0
    win.segmentation_current_frame = 0
    win.use_max_proj_for_segmentation = True
    win.segmentation_maxproj = None
    win._segmentation_maxproj_src_key = None

    win.run_watershed_segmentation()
    mask_before_pb = win.segmentation_mask.copy()

    # Simulate a drastically altered photobleaching-corrected stack
    win.corrected_image = np.clip(vol.astype(np.float32) * 3.0, 0, 65535).astype(np.uint16)
    win.corrected_image[:, :, 40:56, 40:56, 0] = 0
    win.run_watershed_segmentation()
    mask_after_pb = win.segmentation_mask.copy()
    assert np.array_equal(mask_before_pb, mask_after_pb)

    # reset_photobleaching_tab clears photobleaching_data and provenance attributes
    win.photobleaching_data = {"decay_rates": [0.001, 1000.0]}
    win.photobleaching_applied_to_source = "original"
    win.photobleaching_fit_parameters_source = "original"
    win.reset_photobleaching_tab()
    assert win.photobleaching_data is None
    assert win.photobleaching_applied_to_source is None
    assert win.photobleaching_fit_parameters_source is None

    # Metadata reports Threshold Units, SNR Method, actual float threshold, and PB='No' when uncomputed
    win.photobleaching_calculated = False
    win.tracking_parameters_per_channel = {}
    win.user_selected_threshold = 0.725
    win._threshold_slider_scale = 0.001
    win.snr_method = "disk_doughnut"
    if win.image_source_combo.findText("Photobleaching Corrected") < 0:
        win.image_source_combo.addItem("Photobleaching Corrected")
    win.image_source_combo.setCurrentText("Photobleaching Corrected")

    meta_path = tmp_path / "metadata_p0.txt"
    win._export_metadata(meta_path)
    text = meta_path.read_text(encoding="utf-8")
    assert "Threshold Units......................... raw_intensity" in text
    assert "SNR Method.............................. disk_doughnut" in text
    assert "Using Photobleaching Corrected Image.... No" in text


def test_audit_regressions_crop_cancel_scene_fail_reg_and_verify(
    design_window, tmp_path, monkeypatch
):
    """BUG-02, BUG-03, BUG-05, BUG-08, BUG-09, BUG-11, BUG-18, BUG-20, BUG-22 GUI regressions."""
    win = design_window
    warnings_seen = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings_seen.append(a[1] if len(a) > 1 else ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: warnings_seen.append(a[1] if len(a) > 1 else ""))

    # BUG-02: frame-range clear removes manual verification checkboxes and blocks stale CSV/PNG export
    win.verify_visual_checkboxes = [QCheckBox("Spot 1"), QCheckBox("Spot 2")]
    win.verify_visual_checkboxes[0].setChecked(True)
    win.colocalization_results = {"ch1_index": 0, "ch2_index": 1, "method": "ML"}
    win._verify_visual_sorted_crop = np.zeros((11, 11, 2), dtype=np.float32)
    win.clear_frame_range_results_without_reset()
    assert win.verify_visual_checkboxes == []
    assert win._verify_visual_sorted_crop is None
    manual_csv = tmp_path / "stale_manual.csv"
    win._export_manual_colocalization_data_to_csv(manual_csv)
    assert not manual_csv.exists()

    # BUG-03: metadata dialog Cancel aborts load_tif_image without overwriting prior calibration
    win.voxel_yx_nm = 130.0
    win.time_interval_value = 2.0
    uncal_path = tmp_path / "uncalibrated_synthetic.tif"
    tifffile.imwrite(
        uncal_path,
        np.zeros((3, 1, 16, 16), dtype=np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TZYX"},
    )
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *a, **kw: (999.0, False))
    res_cancel = win.load_tif_image(str(uncal_path))
    assert res_cancel == "cancelled"
    assert win.voxel_yx_nm == 130.0
    assert win.time_interval_value == 2.0

    # BUG-05: failed LIF scene read resets cleanly to empty state (no mixed metadata or stale tracking)
    class _FailReader:
        def read_scene(self, idx):
            raise RuntimeError("corrupt synthetic scene")

    win.loaded_lif_files["/fake.lif"] = (
        _FailReader(), ["s0"], 0.13, 0.30, ["Ch0"], 1, [5.0], 16, [[488]], [[10]], [[(500, 550)]]
    )
    win.df_tracking = pd.DataFrame([{"frame": 0, "particle": 0, "x": 1, "y": 1, "z": 0}])
    assert win.load_lif_image("/fake.lif", 0) is False
    assert win.image_stack is None
    assert win.voxel_yx_nm is None
    assert win.time_interval_value is None
    assert win.df_tracking.empty

    # BUG-08: float32 [0, 1] Auto threshold preserves fractional value (does not floor to 1.0)
    yy, xx = np.mgrid[0:48, 0:64]
    p_field = np.exp(-((yy - 24) ** 2 + (xx - 16) ** 2) / 8.0) + np.exp(-((yy - 24) ** 2 + (xx - 48) ** 2) / 8.0)
    vol_f = np.repeat((0.1 + 0.4 * p_field).astype(np.float32)[None, None, :, :, None], 4, axis=0)
    win.image_stack = vol_f
    win.source_image_stack = vol_f
    win.total_frames = 4
    win.current_frame = 0
    win.current_channel = 0
    win.voxel_yx_nm = 130.0
    win.voxel_z_nm = 300.0
    win.use_maximum_projection = True
    win.yx_spot_size_in_px = 5
    win.z_spot_size_in_px = 2
    win.on_auto_threshold_clicked()
    assert win.user_selected_threshold is not None
    assert 0.1 < win.user_selected_threshold < 1.0

    # BUG-20: unset threshold aborts Preview, Detect All, and Tracking uniformly
    win.user_selected_threshold = None
    before_warn = len(warnings_seen)
    win.detect_spots_in_current_frame()
    win.detect_spots_all_frames()
    win.perform_particle_tracking()
    assert len(warnings_seen) == before_warn + 3

    # BUG-09: model_ML=None fails loudly in _compute_coloc_flags
    monkeypatch.setattr(gui_app, "model_ML", None)
    with pytest.raises(FileNotFoundError, match="unavailable"):
        win._compute_coloc_flags(np.zeros((11, 11, 2), dtype=np.float32), 11, 1, "ML", 0.5)

    # BUG-11: remove_registration invalidates masks, photobleaching, tracking, and bumps generation
    gen0 = win._registration_generation
    win.registered_image = vol_f
    win.corrected_image = vol_f
    win.photobleaching_calculated = True
    win.cellpose_masks_cyto = np.ones((48, 64), dtype=np.uint16)
    win.df_tracking = pd.DataFrame([{"frame": 0, "particle": 0, "x": 10, "y": 10, "z": 0}])
    win.remove_registration(confirm=False)
    assert win.registered_image is None
    assert win.corrected_image is None
    assert win.cellpose_masks_cyto is None
    assert win.df_tracking.empty
    assert win._registration_generation == gen0 + 1

    # BUG-18 & BUG-22: Verify Distance resolves recorded MIP source and isolates cell/frame flags
    vol_z = np.zeros((2, 3, 48, 64, 2), dtype=np.float32)
    vol_z[0, 2, 24, 16, 0] = 100.0
    win.image_stack = vol_z
    win.registered_image = None
    win.corrected_image = None
    win.tracking_parameters_per_channel = {
        0: {"actual_image_source": "original", "use_maximum_projection": True}
    }
    win.df_tracking = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 0, "unique_particle": "0_0_0", "frame": 0, "z": 0, "y": 24, "x": 16, "is_colocalized_distance": True},
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 1, "unique_particle": "0_0_1", "frame": 1, "z": 0, "y": 24, "x": 16, "is_colocalized_distance": False},
        {"image_id": 0, "cell_id": 0, "spot_type": 1, "particle": 0, "unique_particle": "0_1_0", "frame": 0, "z": 0, "y": 24, "x": 16, "is_colocalized_distance": True},
        {"image_id": 0, "cell_id": 1, "spot_type": 1, "particle": 0, "unique_particle": "1_1_0", "frame": 1, "z": 0, "y": 24, "x": 16, "is_colocalized_distance": False},
    ])
    win.distance_coloc_results = {
        "channel_0": 0, "channel_1": 1, "threshold_distance_px": 2.0,
        "threshold_distance_nm": 260.0, "use_3d": False, "cell_selection": 0,
    }
    win.populate_verify_distance()
    sorted_pids = list(win._verify_distance_particle_ids)
    assert sorted_pids[0] == "0_0_0"
    assert np.isfinite(win.verify_distance_values[0])
    assert not np.isfinite(win.verify_distance_values[1])


def test_round2_audit_gui_registration_acf_slider_tree_and_masks(
    design_window, tmp_path, monkeypatch
):
    """Regressions for Round-2 GUI fixes (R2-BUG-02, 06, 07, 12, 13, 14, 15, 16, 17, 19, 28 + CCF sibling)."""
    win = design_window
    warnings_seen = []
    questions_seen = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings_seen.append(a[1] if len(a) > 1 else ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: warnings_seen.append(a[1] if len(a) > 1 else ""))
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: (questions_seen.append(a[1] if len(a) > 1 else ""), QMessageBox.No)[1],
    )

    # R2-BUG-06 & 07: perform_registration_btn runs cleanly; remove_registration_btn prompts and respects No
    rng = np.random.default_rng(0)
    reg_vol = rng.uniform(50.0, 150.0, size=(5, 1, 64, 64, 2)).astype(np.float32)
    reg_vol[:, 0, 28:36, 28:36, :] += 500.0
    win.image_stack = reg_vol
    win.total_frames = 5
    win.number_color_channels = 2
    win.current_channel = 0
    win.current_frame = 0
    win.voxel_yx_nm = 130.0
    win.voxel_z_nm = 300.0
    win.time_interval_value = 1.0
    win.channel_names = ["Ch 0", "Ch 1"]
    win.registration_roi = (10, 54, 10, 54)
    win.registered_image = None
    win.perform_registration_btn.click()
    assert win.registered_image is not None
    assert not warnings_seen

    win.segmentation_mask = np.ones((64, 64), dtype=np.uint16)
    questions_seen.clear()
    win.remove_registration_btn.click()
    assert questions_seen == ["Remove Registration"]
    assert win.segmentation_mask is not None
    assert win.registered_image is not None

    # R2-BUG-12: dragging threshold_slider to 0 on uint16 emits no "Threshold Required" modal
    win.image_stack = np.clip(reg_vol, 0, 65535).astype(np.uint16)
    win.registered_image = None
    win.corrected_image = None
    win.update_threshold_histogram()
    warnings_seen.clear()
    win.update_threshold_value(50)
    win.update_threshold_value(0)
    assert "Threshold Required" not in warnings_seen

    # R2-BUG-13: channel restore on signed float32 preserves _threshold_slider_offset
    signed_vol = np.linspace(-80.0, 80.0, 2 * 1 * 32 * 32 * 2, dtype=np.float32).reshape(2, 1, 32, 32, 2)
    win.image_stack = signed_vol
    win.total_frames = 2
    if hasattr(win, "z_slider_display"):
        win.z_slider_display.setMaximum(0)
        win.z_slider_display.setValue(0)
    if hasattr(win, "z_slider_tracking"):
        win.z_slider_tracking.setMaximum(0)
        win.z_slider_tracking.setValue(0)
    win.tracking_thresholds = {0: 30.0}
    win.current_channel = 1
    win.update_threshold_histogram()
    win.update_channel(0)
    assert win.user_selected_threshold == pytest.approx(30.0)
    expected_pos = int(np.clip(round((30.0 - win._threshold_slider_offset) / win._threshold_slider_scale),
                               win.threshold_slider.minimum(), win.threshold_slider.maximum()))
    assert abs(win.threshold_slider.value() - expected_pos) <= 1

    # R2-BUG-02 + missed siblings: per-cell ACF respects SNR gate, does not mutate index_max, CCF forwards multi_tau
    rows = []
    for pid in range(10):
        snr_val = 5.0 if pid < 5 else 0.5
        for t in range(25):
            rows.append({
                "image_id": 0, "cell_id": 1, "spot_type": 0, "particle": pid, "unique_particle": f"1_0_{pid}",
                "frame": t, "x": 20.0, "y": 20.0, "z": 0.0,
                "spot_int_ch_0": float(100.0 + 10.0 * np.sin(t / 2.0) + rng.normal(0, 1)),
                "spot_int_ch_1": float(80.0 + 8.0 * np.cos(t / 2.0) + rng.normal(0, 1)),
                "snr_ch_0": snr_val, "snr_ch_1": snr_val,
            })
    win.df_tracking = pd.DataFrame(rows)
    win.has_tracked = True
    win.number_color_channels = 2
    win.total_frames = 25
    win.time_interval_value = 0.5
    win.min_percentage_data_in_trajectory = 0.5
    win.snr_threshold_for_acf_value = 2.0
    if hasattr(win, "correlation_tracking_channel_combo"):
        win.correlation_tracking_channel_combo.clear()
        win.correlation_tracking_channel_combo.addItem("Ch 0", 0)
        win.correlation_tracking_channel_combo.setCurrentIndex(0)
    win.create_correlation_channel_checkboxes()
    for i, cb in enumerate(win.channel_checkboxes):
        cb.setChecked(i == 0)
    win.auto_corr_radio.setChecked(True)
    win.compute_correlations()
    assert len(win.correlation_results) == 1
    assert win.correlation_results[0]["n_trajectories"] == 5

    # CCF forwards multi_tau & start_lag
    seen_ccf = {}
    orig_init = mi.Correlation.__init__
    def _spy_init(self, *args, **kwargs):
        seen_ccf.update(kwargs)
        return orig_init(self, *args, **kwargs)

    win.cross_corr_radio.setChecked(True)
    if hasattr(win, "multiTauCheck"):
        win.multiTauCheck.setChecked(True)
    for i, cb in enumerate(win.channel_checkboxes):
        cb.setChecked(i in (0, 1))
    with patch.object(mi.Correlation, "__init__", _spy_init):
        win.compute_correlations()
    assert seen_ccf.get("multi_tau") is True
    assert "start_lag" in seen_ccf

    # R2-BUG-14 & 28: single load per LIF click & selection restore on cancel
    load_calls = []
    monkeypatch.setattr(win, "load_lif_image", lambda fp, idx: (load_calls.append((fp, idx)), "cancelled")[1])
    win.image_tree.clear()
    it0 = QTreeWidgetItem(win.image_tree)
    it0.setText(0, "scene0")
    it0.setData(0, Qt.UserRole, {"file": str(tmp_path / "a.lif"), "index": 0})
    it1 = QTreeWidgetItem(win.image_tree)
    it1.setText(0, "scene1")
    it1.setData(0, Qt.UserRole, {"file": str(tmp_path / "a.lif"), "index": 1})
    prev_block = win.image_tree.blockSignals(True)
    win.image_tree.setCurrentItem(it0)
    win.image_tree.blockSignals(prev_block)
    win.image_tree.setCurrentItem(it1)
    win.on_tree_item_clicked(it1, 0)
    assert len(load_calls) == 1
    assert win.image_tree.currentItem() is it0

    # R2-BUG-15 & 17: _invalidate_colocalization_results preserves ml_threshold_input; N/A nm label
    win.ml_threshold_input.setValue(0.73)
    win.distance_coloc_results = {"dummy": True}
    win._invalidate_colocalization_results()
    assert win.distance_coloc_results is None
    assert win.ml_threshold_input.value() == pytest.approx(0.73)

    win.voxel_yx_nm = None
    win.update_distance_nm_label()
    assert win.dist_nm_label.text() == "= N/A nm"

    # R2-BUG-16: compute_colocalization resolves provenance from tracking_ch, not ch1
    resolved_chs = []
    win.tracking_parameters_per_channel = {
        0: {"actual_image_source": "original", "use_maximum_projection": True},
        1: {"actual_image_source": "registered", "use_maximum_projection": True},
    }
    win.channel_combo_box_1.clear()
    win.channel_combo_box_2.clear()
    win.channel_combo_box_1.addItem("Ch 0", 0)
    win.channel_combo_box_1.addItem("Ch 1", 1)
    win.channel_combo_box_2.addItem("Ch 0", 0)
    win.channel_combo_box_2.addItem("Ch 1", 1)
    win.channel_combo_box_1.setCurrentIndex(1)
    win.channel_combo_box_2.setCurrentIndex(0)
    win.colocalization_tracking_channel_combo.clear()
    win.colocalization_tracking_channel_combo.addItem("Ch 0", 0)
    win.colocalization_tracking_channel_combo.setCurrentIndex(0)
    win.has_tracked = True
    win.df_tracking = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 0, "frame": 0, "z": 0, "y": 16, "x": 16}
    ])
    monkeypatch.setattr(
        win, "_resolve_tracked_channel_image_source",
        lambda ch: (resolved_chs.append(ch), (None, False))[1],
    )
    win.compute_colocalization()
    assert resolved_chs == [0]

    # R2-BUG-19: importing cytosol (label=2) and nucleus (label=9) synchronizes nucleus label to 2
    win.image_stack = np.zeros((2, 1, 20, 20, 2), dtype=np.uint16)
    cyto_path = tmp_path / "cyto_mask.tif"
    nuc_path = tmp_path / "nuc_mask.tif"
    c_arr = np.zeros((20, 20), dtype=np.int32)
    c_arr[4:16, 4:16] = 2
    n_arr = np.zeros((20, 20), dtype=np.int32)
    n_arr[7:13, 7:13] = 9
    tifffile.imwrite(cyto_path, c_arr)
    tifffile.imwrite(nuc_path, n_arr)
    win.cellpose_masks_cyto = None
    win.cellpose_masks_nuc = None
    win.cellpose_masks_cyto_tyx = None
    win.cellpose_masks_nuc_tyx = None
    win.use_tyx_masks = False
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(cyto_path), ""))
    win.import_mask_from_tiff("cytosol")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(nuc_path), ""))
    win.import_mask_from_tiff("nucleus")
    assert set(np.unique(win.cellpose_masks_cyto)) == {0, 2}
    assert set(np.unique(win.cellpose_masks_nuc)) == {0, 2}
    if hasattr(win, "_correlation_recompute_timer") and win._correlation_recompute_timer is not None:
        win._correlation_recompute_timer.stop()


def test_wave_b_gui_regressions(design_window, monkeypatch):
    """Regressions for Wave B GUI state, TYX mask, provenance, timer, and math fixes."""
    win = design_window

    # 1. _resolve_tracking_image_source prefers registered_image over raw image_stack
    raw_arr = np.zeros((2, 1, 16, 16, 1), dtype=np.uint16)
    reg_arr = np.ones((2, 1, 16, 16, 1), dtype=np.uint16)
    win.image_stack = raw_arr
    win.registered_image = reg_arr
    win.corrected_image = None
    win.image_source_combo.setCurrentText("Original Image")
    src, actual, _ = win._resolve_tracking_image_source()
    assert src is reg_arr and actual == "registered"

    # 2. compute_merged_image handles 4D ZYXC arrays without shape[2] crash
    stack_4d = np.zeros((2, 16, 16, 2), dtype=np.uint16)
    stack_4d[..., 0] = 500
    stack_4d[..., 1] = 800
    win.image_stack = stack_4d
    win.registered_image = None
    win.number_color_channels = 2
    merged_4d = win.compute_merged_image(use_brightness_slider=False)
    assert merged_4d is not None and merged_4d.shape == (16, 16, 3)

    # 3. on_remove_unpaired_cells_changed remaps cyto & nuc TYX with ONE shared ID map
    cyto_tyx = np.zeros((2, 24, 24), dtype=np.uint16)
    nuc_tyx = np.zeros((2, 24, 24), dtype=np.uint16)
    cyto_tyx[:, 2:6, 2:6] = 1     # unpaired cyto
    cyto_tyx[:, 10:18, 10:18] = 2 # paired cell 2
    nuc_tyx[:, 12:16, 12:16] = 2  # paired nuc 2
    win.use_tyx_masks = True
    win.cellpose_masks_cyto_tyx = cyto_tyx.copy()
    win.cellpose_masks_nuc_tyx = nuc_tyx.copy()
    win.cellpose_masks_cyto = cyto_tyx[0].copy()
    win.cellpose_masks_nuc = nuc_tyx[0].copy()
    with patch.object(win, "plot_cellpose_results"):
        win.on_remove_unpaired_cells_changed(Qt.Checked)
    assert set(np.unique(win.cellpose_masks_cyto_tyx)) == {0, 1}
    assert set(np.unique(win.cellpose_masks_nuc_tyx)) == {0, 1}

    # 4. Edit sub-tab loads and saves back to *_tyx when use_tyx_masks is True
    win._refresh_edit_mask_selector()
    idx_cyto = win.edit_mask_selector.findData("cellpose_cyto")
    assert idx_cyto > 0
    with patch.object(win, "plot_edit_mode"):
        win.on_edit_mask_selector_changed(idx_cyto)
    assert win.edit_source_is_tyx is True
    assert win.edit_original_mask.ndim == 3
    win.edit_working_mask[0, 0] = 0
    with patch.object(win, "plot_edit_mode"):
        win.apply_and_save_edits()
    assert win.cellpose_masks_cyto_tyx.ndim == 3
    assert win.edit_original_mask.ndim == 3

    # 5. update_multi_tau stores bool (not Qt.CheckState int 2)
    win.update_multi_tau(Qt.Checked)
    assert win.use_multi is True and type(win.use_multi) is bool
    win.update_multi_tau(Qt.Unchecked)
    assert win.use_multi is False and type(win.use_multi) is bool
    if hasattr(win, "_correlation_recompute_timer") and win._correlation_recompute_timer is not None:
        win._correlation_recompute_timer.stop()

    # 6. Correlation hidden spinboxes accept negative slider values and reset cleanly
    assert win.de_correlation_threshold_input.minimum() == pytest.approx(-0.5)
    assert win.correlation_min_percentile_input.minimum() == pytest.approx(-5.0)
    win.de_correlation_threshold_input.setValue(-0.2)
    win.correlation_min_percentile_input.setValue(-2.0)
    win.reset_correlation_tab()
    assert win.de_correlation_threshold_input.value() == pytest.approx(0.01)
    assert win.correlation_min_percentile_input.value() == pytest.approx(0.0)

    # 7. reset_tracking_visualization_tab stops timer_tracking_vis & resets button label
    win.timer_tracking_vis.start(100)
    win.playing_tracking_vis = True
    win.play_button_tracking_vis.setText("Pause")
    win.reset_tracking_visualization_tab()
    assert not win.timer_tracking_vis.isActive()
    assert win.playing_tracking_vis is False
    assert win.play_button_tracking_vis.text() == "Play"

    # 8. plot_intensity_time_course handles float dt=0.3 with tf=7 (no np.arange overshoot)
    win.image_stack = np.zeros((7, 1, 16, 16, 1), dtype=np.uint16)
    win.time_interval_value = 0.3
    win.df_tracking = pd.DataFrame({
        "frame": [0, 1, 2, 3, 4, 5, 6],
        "particle": [0] * 7,
        "cell_id": [1] * 7,
        "spot_type": [0] * 7,
        "spot_int_ch_0": np.linspace(100, 160, 7),
    })
    win.plot_intensity_time_course()  # must not raise shape-mismatch ValueError

    # 9. _update_trajectory_stats uses frame span (last - first) when tracks have gaps
    win.time_interval_value = 2.0
    win.voxel_yx_nm = 100.0
    win.df_tracking = pd.DataFrame({
        "unique_particle": [1, 1],
        "particle": [1, 1],
        "frame": [0, 5],  # 10 s elapsed, not 2 s
        "x": [0.0, 10.0],  # 1.0 µm -> 0.100 µm/s
        "y": [0.0, 0.0],
    })
    win.tracked_particles_list.blockSignals(True)
    try:
        win.tracked_particles_list.clear()
        item_p1 = QListWidgetItem("Particle 1")
        item_p1.setData(Qt.UserRole, 1)
        win.tracked_particles_list.addItem(item_p1)
        item_p1.setSelected(True)
    finally:
        win.tracked_particles_list.blockSignals(False)
    win._update_trajectory_stats()
    stats_text = win.trajectory_stats_label.text()
    assert "0.100 µm/s" in stats_text


def test_wave_c_gui_dedup_regressions(design_window, tmp_path):
    """Regressions for Wave C GUI deduplication and cleanup fixes."""
    win = design_window

    # 1. reset_registration_tab delegates to reset_registration_state (resets _registration_generation & clears reg_roi_rect)
    win._registration_generation = 7
    dummy_rect = SimpleNamespace(remove=lambda: None)
    win.reg_roi_rect = dummy_rect
    win.registered_image = np.zeros((2, 1, 8, 8, 1), dtype=np.uint16)
    win.reset_registration_tab()
    assert win._registration_generation == 0
    assert win.reg_roi_rect is None
    assert win.registered_image is None

    # 2. export_tracking_visualization_video delegates to _export_canvas_video
    win.image_stack = np.zeros((2, 1, 16, 16, 1), dtype=np.uint16)
    win.df_tracking = pd.DataFrame({
        "frame": [0, 1], "particle": [0, 0], "cell_id": [1, 1],
        "spot_type": [0, 0], "x": [8.0, 8.0], "y": [8.0, 8.0],
    })
    with patch.object(win, "_export_canvas_video") as m_export:
        win.export_tracking_visualization_video()
    m_export.assert_called_once()
    assert m_export.call_args.kwargs["default_prefix"] == "tracking_visualization_video"

    # 3. _export_time_course_image & _export_correlation_image restore original axis font sizes
    ax_tc = win.figure_time_course.add_subplot(111)
    ax_tc.plot([0, 1], [1, 2])
    ax_tc.set_title("TC", fontsize=9)
    ax_tc.set_xlabel("X", fontsize=8)
    ax_tc.set_ylabel("Y", fontsize=7)
    ax_tc.tick_params(axis="both", labelsize=6)
    out_tc = tmp_path / "tc_export.png"
    win._export_time_course_image(str(out_tc))
    assert out_tc.exists() and out_tc.stat().st_size > 0
    assert ax_tc.title.get_fontsize() == pytest.approx(9.0)
    assert ax_tc.xaxis.label.get_fontsize() == pytest.approx(8.0)
    assert ax_tc.yaxis.label.get_fontsize() == pytest.approx(7.0)

    win.correlation_results = [{"type": "autocorrelation"}]
    ax_corr = win.figure_correlation.add_subplot(111)
    ax_corr.plot([0, 1], [1, 0.5])
    ax_corr.set_title("Corr", fontsize=10)
    ax_corr.set_xlabel("Lag", fontsize=9)
    ax_corr.set_ylabel("G", fontsize=8)
    out_corr = tmp_path / "corr_export.png"
    win._export_correlation_image(str(out_corr))
    assert out_corr.exists() and out_corr.stat().st_size > 0
    assert ax_corr.title.get_fontsize() == pytest.approx(10.0)
    assert ax_corr.xaxis.label.get_fontsize() == pytest.approx(9.0)
    assert ax_corr.yaxis.label.get_fontsize() == pytest.approx(8.0)


def test_audit_8917da0_gui_regressions(design_window):
    """Regressions for Audit 8917da0 GUI fixes (#27, #35, #36/#48)."""
    win = design_window

    # #27: on_remove_unpaired_cells_changed invalidates downstream tracking & photobleaching state
    win.cellpose_masks_cyto = np.ones((16, 16), dtype=np.int32)
    win.cellpose_masks_nuc = np.ones((16, 16), dtype=np.int32)
    win.corrected_image = np.zeros((2, 1, 16, 16, 1), dtype=np.float32)
    win.photobleaching_calculated = True
    win.df_tracking = pd.DataFrame({"frame": [0], "particle": [0], "cell_id": [1], "x": [1.0], "y": [1.0]})
    with patch.object(win, "plot_cellpose_results"):
        win.on_remove_unpaired_cells_changed(Qt.Checked)
    assert win.corrected_image is None
    assert win.photobleaching_calculated is False
    assert win.df_tracking is None or win.df_tracking.empty

    # #35: Rapid double-save preserves and restores original Apply button text
    win.edit_working_mask = np.ones((16, 16), dtype=np.int32)
    win.edit_current_mask_key = "cellpose_cyto"
    win.edit_source_is_tyx = False
    win.edit_original_mask = win.edit_working_mask.copy()
    win.edit_original_2d = win.edit_working_mask.copy()
    win.edit_target_is_3d = False
    win.edit_target_mask_type = "cyto"
    win.cellpose_masks_cyto = np.ones((16, 16), dtype=np.int32)
    win.btn_apply_edits.setText("Apply & Save Edits")
    win._apply_btn_feedback_active = False
    with (
        patch.object(win, "_refresh_edit_mask_selector"),
        patch.object(win, "plot_cellpose_results"),
        patch.object(win, "plot_edit_mode"),
        patch.object(win, "_update_edit_buttons_state"),
    ):
        win.apply_and_save_edits()
        win.apply_and_save_edits()
    assert win.btn_apply_edits.text() == "✓ Saved!"
    win._restore_apply_button()
    assert win.btn_apply_edits.text() == "Apply & Save Edits"

    # #36/#48: Hidden scatter radio controls removed; overlay draw invoked directly
    assert not hasattr(win, "dist_view_scatter_radio")
    assert not hasattr(win, "dist_view_overlay_radio")
    assert not hasattr(win, "_draw_distance_scatter")
    win.distance_coloc_results = {"dummy": True}
    with patch.object(win, "_draw_distance_overlay") as m_ov:
        win.on_distance_frame_changed(0)
    m_ov.assert_called_once()
    win.distance_coloc_results = None


def test_wave1_gui_msd_non_zero_channel(design_window):
    """BUG-01: calculate_msd_from_gui succeeds on tracking channel != 0 (spot_type=1)."""
    win = design_window
    win.image_stack = np.zeros((10, 1, 32, 32, 2), dtype=np.uint16)
    win.total_frames = 10
    win.voxel_yx_nm = 130.0
    win.time_interval_value = 1.0
    win.use_maximum_projection = True
    win.df_tracking = pd.DataFrame([
        {
            "frame": f,
            "particle": 0,
            "unique_particle": "1_1_0",
            "cell_id": 1,
            "spot_type": 1,
            "x": 10.0 + 0.5 * f,
            "y": 10.0 + 0.3 * f,
            "z": 0,
        }
        for f in range(10)
    ])
    win.msd_tracking_channel_combo.clear()
    win.msd_tracking_channel_combo.addItem("Ch 1", 1)
    win.msd_tracking_channel_combo.setCurrentIndex(0)
    critical_calls = []
    with patch.object(QMessageBox, "critical", lambda *a, **k: critical_calls.append(a)):
        win.calculate_msd_from_gui()
    assert not critical_calls
    assert win.tracking_D_um2_s is not None and win.tracking_D_um2_s > 0


def test_wave3_gui_cellpose_cache_invalidation_export_and_flag_color(design_window, tmp_path):
    """Wave 3 GUI regressions: cellpose cache, mask invalidation, tracked_channels list, flag_color, export errors."""
    win = design_window
    warnings_seen = []
    infos_seen = []
    with (
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: warnings_seen.append(a[1] if len(a) > 1 else "")),
        patch.object(QMessageBox, "information", lambda *a, **k: infos_seen.append(a[1] if len(a) > 1 else "")),
    ):
        # 1. _run_cellpose_compartment updates _original_cellpose_masks_cyto on Run 2
        win.image_stack = np.zeros((3, 1, 32, 32, 1), dtype=np.uint16)
        m1 = np.zeros((32, 32), dtype=np.uint16)
        m1[4:12, 4:12] = 1
        m2 = np.zeros((32, 32), dtype=np.uint16)
        m2[16:28, 16:28] = 1
        m2[2:8, 20:28] = 2
        win._original_cellpose_masks_cyto = m1.copy()
        win.msd_data = {"dummy": 1}
        win.tracking_D_um2_s = 0.42
        with patch.object(mi.CellSegmentation, "calculate_masks", return_value=(m2.copy(), None, None)):
            win._run_cellpose_compartment("cyto")
        assert np.array_equal(win._original_cellpose_masks_cyto, m2)
        # 2. synchronize_and_plot_cellpose cleared stale MSD state
        assert win.msd_data is None
        assert win.tracking_D_um2_s is None

        # 3. tracked_channels list cleanup on post-tracking failure
        win.tracked_channels = [0, 1]
        win.multi_channel_tracking_data = {1: pd.DataFrame([{"frame": 0, "particle": 0, "x": 1, "y": 1}])}
        win._last_tracking_run_channel = 1
        with patch.object(win, "plot_tracking"):
            win.on_tracking_finished([pd.DataFrame([{"frame": 0, "x": 1, "y": 1}])])  # missing 'particle' raises
        assert 1 not in win.tracked_channels

        # 4. app.Plots.plot_matrix_pair_crops honors flag_color="lightblue"
        mean_crop = np.full((11, 11, 2), 100.0, dtype=np.float32)
        fig = plt.Figure()
        captured_rgb = []
        orig_imshow = plt.matplotlib.axes.Axes.imshow

        def _spy_imshow(self, X, *a, **kw):
            captured_rgb.append(np.asarray(X).copy())
            return orig_imshow(self, X, *a, **kw)

        with patch.object(plt.matplotlib.axes.Axes, "imshow", _spy_imshow):
            gui_app.Plots(None).plot_matrix_pair_crops(
                mean_crop=mean_crop, crop_size=11, flag_vector=[True],
                selected_channels=(0, 1), number_columns=1, crop_spacing=0,
                figure=fig, flag_color="lightblue",
            )
        assert captured_rgb
        top_px = captured_rgb[0][0, 0]
        assert not (top_px[0] == 255 and top_px[1] == 0 and top_px[2] == 0)
        assert int(top_px[2]) > int(top_px[0])  # blue > red for lightblue

        # 5. export_selected_items surfaces helper failures as "Export Completed With Errors"
        win.deselect_all_exports()
        for row in range(win.export_table.rowCount()):
            item = win.export_table.item(row, 0)
            if item and item.text() == "Export Displayed Image":
                cb = win._export_checkbox_from_cell(win.export_table.cellWidget(row, 1))
                cb.setChecked(True)
                break
        with (
            patch.object(QFileDialog, "getExistingDirectory", return_value=str(tmp_path)),
            patch.object(win.figure_display, "savefig", side_effect=OSError("disk full")),
        ):
            win.export_selected_items()
        assert "Export Completed With Errors" in warnings_seen


def test_wave_a_gui_flow01_paired(design_window, tmp_path):
    """FLOW-01 (paired): synthetic imported cyto+nuc masks enable nuclear classification."""
    win = design_window
    msgs = []
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: msgs.append(("info", a[1:3]))),
        patch.object(QMessageBox, "warning", lambda *a, **k: msgs.append(("warn", a[1:3]))),
        patch.object(QMessageBox, "critical", lambda *a, **k: msgs.append(("crit", a[1:3]))),
    ):
        # Synthetic 3-frame, 2-channel movie with a Gaussian-like bright spot inside nucleus
        T, Z, Y, X, C = 3, 1, 64, 64, 2
        yy, xx = np.mgrid[0:Y, 0:X]
        spot = 2500.0 * np.exp(-((yy - 31.0) ** 2 + (xx - 31.0) ** 2) / (2.0 * 1.3 ** 2))
        img = np.full((T, Z, Y, X, C), 50, dtype=np.uint16)
        for t in range(T):
            img[t, 0, :, :, 0] = np.clip(50 + spot, 0, 65535).astype(np.uint16)
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = T
        win.source_total_frames = T
        win.current_frame = 0
        win.segmentation_current_frame = 0
        win.current_channel = 0
        win.number_color_channels = C
        win.voxel_yx_nm = 100.0
        win.voxel_z_nm = 300.0
        win.use_maximum_projection = True
        win.registered_image = None
        win.corrected_image = None

        cyto_mask = np.zeros((Y, X), dtype=np.uint16)
        cyto_mask[10:54, 10:54] = 1
        nuc_mask = np.zeros((Y, X), dtype=np.uint16)
        nuc_mask[20:44, 20:44] = 1
        cyto_path = tmp_path / "synthetic_cyto.tif"
        nuc_path = tmp_path / "synthetic_nuc.tif"
        tifffile.imwrite(cyto_path, cyto_mask)
        tifffile.imwrite(nuc_path, nuc_mask)

        # FLOW-01: Paired imported masks enable nuclear compartment classification
        win.clear_cellpose_masks()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cyto_path), "")):
            win.import_mask_from_tiff("cytosol")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(nuc_path), "")):
            win.import_mask_from_tiff("nucleus")
        win.user_selected_threshold = 400.0
        win.detect_spots_all_frames()
        assert not win.df_tracking.empty, f"df_tracking empty, msgs={msgs}"
        assert (win.df_tracking["nuc_area_px"] > 0).all()
        assert (win.df_tracking["cyto_area_px"] > 0).all()
        assert (win.df_tracking["is_nuc"] == 1).any()


def test_wave_a_gui_flow01_nuc_only(design_window, tmp_path):
    """FLOW-01 (nucleus-only): synthetic imported nucleus mask sets is_nuc=1, cyto_area_px=0."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        T, Z, Y, X, C = 3, 1, 64, 64, 2
        yy, xx = np.mgrid[0:Y, 0:X]
        spot = 2500.0 * np.exp(-((yy - 31.0) ** 2 + (xx - 31.0) ** 2) / (2.0 * 1.3 ** 2))
        img = np.full((T, Z, Y, X, C), 50, dtype=np.uint16)
        for t in range(T):
            img[t, 0, :, :, 0] = np.clip(50 + spot, 0, 65535).astype(np.uint16)
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = T
        win.source_total_frames = T
        win.current_frame = 0
        win.segmentation_current_frame = 0
        win.current_channel = 0
        win.number_color_channels = C
        win.voxel_yx_nm = 100.0
        win.voxel_z_nm = 300.0
        win.use_maximum_projection = True
        win.registered_image = None
        win.corrected_image = None
        nuc_mask = np.zeros((Y, X), dtype=np.uint16)
        nuc_mask[20:44, 20:44] = 1
        nuc_path = tmp_path / "synthetic_nuc_only.tif"
        tifffile.imwrite(nuc_path, nuc_mask)

        win.clear_cellpose_masks()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(nuc_path), "")):
            win.import_mask_from_tiff("nucleus")
        win.user_selected_threshold = 400.0
        ch_cyto, ch_nuc = win._get_active_compartment_channels()
        assert ch_cyto is None and ch_nuc is not None
        masks_c, masks_n, _ = win._get_tracking_masks()
        assert masks_c is None and masks_n is not None
        win.detect_spots_all_frames()
        assert not win.df_tracking.empty
        assert (win.df_tracking["is_nuc"] == 1).all()
        assert (win.df_tracking["nuc_area_px"] > 0).all()
        assert (win.df_tracking["cyto_area_px"] == 0).all()


def test_wave_a_gui_flow03_flow06_flow15_flow17(design_window, tmp_path):
    """Wave A GUI regressions (synthetic data): FLOW-03, FLOW-06, FLOW-15, FLOW-17."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        T, Z, Y, X, C = 3, 1, 64, 64, 2
        yy, xx = np.mgrid[0:Y, 0:X]
        spot = 2500.0 * np.exp(-((yy - 31.0) ** 2 + (xx - 31.0) ** 2) / (2.0 * 1.3 ** 2))
        img = np.full((T, Z, Y, X, C), 50, dtype=np.uint16)
        for t in range(T):
            img[t, 0, :, :, 0] = np.clip(50 + spot, 0, 65535).astype(np.uint16)
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = T
        win.source_total_frames = T
        win.current_frame = 0
        win.segmentation_current_frame = 0
        win.current_channel = 0
        win.number_color_channels = C
        win.voxel_yx_nm = 100.0
        win.voxel_z_nm = 300.0
        win.use_maximum_projection = True
        win.user_selected_threshold = 400.0
        win.registered_image = None
        win.corrected_image = None

        cyto_mask = np.zeros((Y, X), dtype=np.uint16)
        cyto_mask[10:54, 10:54] = 1
        cyto_path = tmp_path / "synthetic_cyto_a.tif"
        tifffile.imwrite(cyto_path, cyto_mask)

        # FLOW-15: Replacing a SINGLE compartment mask MUST invalidate stale tracking
        win.clear_cellpose_masks()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cyto_path), "")):
            win.import_mask_from_tiff("cytosol")
        win.has_tracked = True
        win.df_tracking = pd.DataFrame([{"frame": 0, "spot_type": 0, "particle": 0, "cell_id": 0}])
        win.photobleaching_calculated = True
        small_cyto = np.zeros((Y, X), dtype=np.uint16)
        small_cyto[15:45, 15:45] = 1
        small_cyto_path = tmp_path / "synthetic_cyto_small.tif"
        tifffile.imwrite(small_cyto_path, small_cyto)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(small_cyto_path), "")):
            win.import_mask_from_tiff("cytosol")
        assert not win.has_tracked
        assert win.df_tracking.empty
        assert not win.photobleaching_calculated

        # FLOW-15: Clearing imported/cellpose masks & manual mask MUST invalidate stale tracking
        win.has_tracked = True
        win.df_tracking = pd.DataFrame([{"frame": 0, "spot_type": 0, "particle": 0, "cell_id": 0}])
        win.clear_imported_masks()
        assert not win.has_tracked and win.df_tracking.empty
        win.has_tracked = True
        win.df_tracking = pd.DataFrame([{"frame": 0, "spot_type": 0, "particle": 0, "cell_id": 0}])
        win.clear_cellpose_masks()
        assert not win.has_tracked and win.df_tracking.empty
        win.has_tracked = True
        win.df_tracking = pd.DataFrame([{"frame": 0, "spot_type": 0, "particle": 0, "cell_id": 0}])
        win.clear_manual_mask()
        assert not win.has_tracked and win.df_tracking.empty

        # FLOW-03: Unchecking Improve Segmentation restores original mask & invalidates tracking
        border_cyto = np.zeros((Y, X), dtype=np.uint16)
        border_cyto[0:12, 0:12] = 1  # touches border
        border_cyto[24:40, 24:40] = 2  # interior
        border_path = tmp_path / "synthetic_border_cyto.tif"
        tifffile.imwrite(border_path, border_cyto)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(border_path), "")):
            win.import_mask_from_tiff("cytosol")
        win.has_tracked = True
        win.df_tracking = pd.DataFrame([{"frame": 0, "spot_type": 0, "particle": 0, "cell_id": 0}])
        with patch.object(win, "plot_cellpose_results"):
            win.chk_remove_border_cells.setChecked(True)
        assert not win.has_tracked and win.df_tracking.empty
        assert len([v for v in np.unique(win.cellpose_masks_cyto) if v > 0]) == 1
        with patch.object(win, "plot_cellpose_results"):
            win.chk_remove_border_cells.setChecked(False)
        assert len([v for v in np.unique(win.cellpose_masks_cyto) if v > 0]) == 2

        # FLOW-03: Edit -> Save commits baseline & resets edited compartment size slider to 0
        if hasattr(win, "cyto_size_slider"):
            win.cyto_size_slider.blockSignals(True)
            win.cyto_size_slider.setValue(3)
            win.cyto_size_slider.blockSignals(False)
            win.edit_current_mask_key = "cellpose_cyto"
            win.edit_source_is_tyx = False
            win.edit_working_mask = win.cellpose_masks_cyto.copy()
            win.edit_original_mask = win.cellpose_masks_cyto.copy()
            win.edit_original_2d = win.cellpose_masks_cyto.copy()
            with patch.object(win, "plot_edit_mode"):
                win.apply_and_save_edits()
            assert win.cyto_size_slider.value() == 0

        # FLOW-06: detect_spots_in_current_frame() must NOT pollute df_tracking or export
        win.multi_channel_tracking_data = {}
        win.df_tracking = pd.DataFrame()
        win.has_tracked = False
        win.user_selected_threshold = 400.0
        win.detect_spots_in_current_frame()
        assert win.detected_spots_frame is not None and not win.detected_spots_frame.empty
        assert win.df_tracking.empty
        assert not win.has_tracked
        out_csv = tmp_path / "should_not_exist.csv"
        win._export_tracking_data(out_csv)
        assert not out_csv.exists()

        # FLOW-17: Distance rerun clears verify_distance_checkboxes & invalid rerun leaves no stale results
        win.has_tracked = True
        win.df_tracking = pd.DataFrame(
            [
                {"frame": 0, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "z": 0.0, "y": 20.0, "x": 20.0},
                {"frame": 0, "particle": 0, "unique_particle": "0_1_0", "cell_id": 0, "spot_type": 1, "z": 0.0, "y": 21.0, "x": 20.0},
            ]
        )
        win.dist_channel_0_combo.clear()
        win.dist_channel_0_combo.addItem("Ch0", 0)
        win.dist_channel_0_combo.addItem("Ch1", 1)
        win.dist_channel_1_combo.clear()
        win.dist_channel_1_combo.addItem("Ch0", 0)
        win.dist_channel_1_combo.addItem("Ch1", 1)
        win.dist_channel_0_combo.setCurrentIndex(0)
        win.dist_channel_1_combo.setCurrentIndex(1)
        win.dist_use_3d_checkbox.setChecked(False)
        win.dist_threshold_spinbox.setValue(2.0)
        win.run_distance_colocalization()
        assert win.distance_coloc_results is not None
        win.verify_distance_checkboxes = [QCheckBox("dummy0"), QCheckBox("dummy1")]
        win.dist_threshold_spinbox.setValue(3.0)
        win.run_distance_colocalization()
        assert win.verify_distance_checkboxes == []
        # Invalid rerun (same channel twice) must clear BOTH distance_coloc_results and column
        win.dist_channel_1_combo.setCurrentIndex(0)
        win.run_distance_colocalization()
        assert win.distance_coloc_results is None
        assert "is_colocalized_distance" not in win.df_tracking.columns
        assert win._build_distance_colocalization_export_df() is None


def test_wave_b_gui_flow02_flow04_flow05_flow07_flow18(design_window, tmp_path):
    """Wave B GUI regressions (synthetic): FLOW-02, FLOW-04, FLOW-05, FLOW-07, FLOW-18."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        T, Z, Y, X, C = 4, 1, 64, 64, 2
        img = np.full((T, Z, Y, X, C), 50, dtype=np.uint16)
        for t in range(T):
            img[t, 0, :, :, 0] = int(500 * np.exp(-0.1 * t))
            img[t, 0, :, :, 1] = int(400 * np.exp(-0.05 * t))
        # Make moving cell region brighter in frame 0 vs frame 3 for FLOW-18
        img[0, 0, 5:20, 5:20, 0] = 1500
        img[3, 0, 40:55, 40:55, 0] = 800
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = T
        win.source_total_frames = T
        win.number_color_channels = C
        win.time_interval_value = 1.0
        win.current_frame = 0
        win.segmentation_current_frame = 0

        # FLOW-02: Non-contiguous Fiji mask {0, 2, 5} preserves raw labels & maps {2: 0, 5: 1}
        noncontig = np.zeros((Y, X), dtype=np.uint16)
        noncontig[8:24, 8:24] = 2
        noncontig[36:52, 36:52] = 5
        nc_path = tmp_path / "synthetic_noncontig.tif"
        tifffile.imwrite(nc_path, noncontig)
        win.clear_cellpose_masks()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(nc_path), "")):
            win.import_mask_from_tiff("cytosol")
        assert set(np.unique(win.cellpose_masks_cyto)) == {0, 2, 5}
        label_map = win._get_active_mask_label_to_cell_id_map()
        assert label_map == {2: 0, 5: 1}
        meta_path = tmp_path / "meta_noncontig.txt"
        win._export_metadata(meta_path)
        meta_text = meta_path.read_text(encoding="utf-8")
        assert "Mask Label Mapping" in meta_text

        # FLOW-04: Mixed dynamic TYX cytosol + static 2D nucleus broadcasts nucleus & keeps use_tyx_masks
        cyto_tyx = np.zeros((T, Y, X), dtype=np.uint16)
        cyto_tyx[0, 5:20, 5:20] = 1
        cyto_tyx[1, 10:25, 10:25] = 1
        cyto_tyx[2, 25:40, 25:40] = 1
        cyto_tyx[3, 40:55, 40:55] = 1
        nuc_2d = np.zeros((Y, X), dtype=np.uint16)
        nuc_2d[12:18, 12:18] = 1
        cyto_tyx_path = tmp_path / "synthetic_cyto_tyx.tif"
        nuc_2d_path = tmp_path / "synthetic_nuc_2d.tif"
        tifffile.imwrite(cyto_tyx_path, cyto_tyx)
        tifffile.imwrite(nuc_2d_path, nuc_2d)
        win.clear_cellpose_masks()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(cyto_tyx_path), "")):
            win.import_mask_from_tiff("cytosol")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(nuc_2d_path), "")):
            win.import_mask_from_tiff("nucleus")
        assert win.use_tyx_masks is True
        assert win.cellpose_masks_nuc_tyx is not None
        assert win.cellpose_masks_nuc_tyx.shape == (T, Y, X)

        # FLOW-05: update_frame() syncs TYX mask slice even on Import (0) or Tracking (4) tab
        win.tabs.setCurrentIndex(4)
        win.update_frame(3)
        assert np.array_equal(win.cellpose_masks_cyto, cyto_tyx[3])

        # FLOW-07: per-channel multi_channel_random_data rebuild & clear
        win.multi_channel_tracking_data = {
            0: pd.DataFrame([{"frame": 0, "particle": 0, "cell_id": 0, "spot_type": 0}]),
            1: pd.DataFrame([{"frame": 0, "particle": 0, "cell_id": 0, "spot_type": 1}]),
        }
        win.tracked_channels = [0, 1]
        win.multi_channel_random_data = {
            0: pd.DataFrame([{"frame": 0, "particle": 0, "cell_id": 0, "spot_type": 0}]),
            1: pd.DataFrame([{"frame": 0, "particle": 0, "cell_id": 0, "spot_type": 1}]),
        }
        win._rebuild_combined_tracking_dataframe()
        assert set(win.df_random_spots["spot_type"].unique()) == {0, 1}
        win.clear_channel_tracking(1)
        assert set(win.df_random_spots["spot_type"].unique()) == {0}

        # FLOW-18: compute_photobleaching() gives identical decay rates regardless of displayed TYX slice
        win.segmentation_mask = None
        win.use_tyx_masks = True
        win.cellpose_masks_cyto_tyx = cyto_tyx.copy()
        win.cellpose_masks_nuc_tyx = None
        win.mode_combo.setCurrentText("inside_cell")
        win.cellpose_masks_cyto = cyto_tyx[0].copy()
        win.compute_photobleaching()
        rates_f0 = list(win.photobleaching_data["decay_rates"])
        win.cellpose_masks_cyto = cyto_tyx[3].copy()
        win.compute_photobleaching()
        rates_f3 = list(win.photobleaching_data["decay_rates"])
        np.testing.assert_allclose(rates_f0, rates_f3, rtol=1e-12, atol=1e-12)


def test_wave_c_gui_flow10_flow11_flow12(design_window, tmp_path):
    """Wave C GUI regressions (synthetic): FLOW-10, FLOW-11, FLOW-12."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        T, Z, Y, X, C = 10, 1, 64, 64, 2
        win.image_stack = np.zeros((T, Z, Y, X, C), dtype=np.uint16)
        win.total_frames = T
        win.number_color_channels = C
        win.voxel_yx_nm = 100.0
        win.voxel_z_nm = 300.0
        win.has_tracked = True

        # Synthetic data:
        # Cell 0: 1 Ch0 trajectory (10 frames), colocalized with Ch1 in frames 0, 1, 2 (3/10 = 30%, 1/1 traj = 100%)
        # Cell 1: 1 Ch0 trajectory (2 frames), NOT colocalized (0/2 = 0%, 0/1 traj = 0%)
        rows = []
        for f in range(10):
            rows.append({"frame": f, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "z": 0.0, "y": 20.0, "x": 20.0})
            ch1_x = 20.5 if f < 3 else 45.0
            rows.append({"frame": f, "particle": 0, "unique_particle": "0_1_0", "cell_id": 0, "spot_type": 1, "z": 0.0, "y": 20.0, "x": ch1_x})
        for f in range(2):
            rows.append({"frame": f, "particle": 0, "unique_particle": "1_0_0", "cell_id": 1, "spot_type": 0, "z": 0.0, "y": 30.0, "x": 30.0})
            rows.append({"frame": f, "particle": 0, "unique_particle": "1_1_0", "cell_id": 1, "spot_type": 1, "z": 0.0, "y": 30.0, "x": 50.0})
        win.df_tracking = pd.DataFrame(rows)

        win.dist_channel_0_combo.clear()
        win.dist_channel_0_combo.addItem("Ch0", 0)
        win.dist_channel_0_combo.addItem("Ch1", 1)
        win.dist_channel_1_combo.clear()
        win.dist_channel_1_combo.addItem("Ch0", 0)
        win.dist_channel_1_combo.addItem("Ch1", 1)
        win.dist_channel_0_combo.setCurrentIndex(0)
        win.dist_channel_1_combo.setCurrentIndex(1)
        win.dist_use_3d_checkbox.setChecked(False)
        win.dist_threshold_spinbox.setValue(2.0)

        # FLOW-10: Select ONLY Cell 0 in combo before running; BOTH Cell 0 and Cell 1 MUST still be evaluated
        win.dist_cell_combo.clear()
        win.dist_cell_combo.addItem("All Cells (pooled)", -1)
        win.dist_cell_combo.addItem("All Cells (per-cell avg)", -2)
        win.dist_cell_combo.addItem("Cell 0", 0)
        win.dist_cell_combo.addItem("Cell 1", 1)
        win.dist_cell_combo.setCurrentIndex(2)  # Cell 0
        win.run_distance_colocalization()

        assert win.df_tracking["is_colocalized_distance"].notna().all()
        c1_flags = win.df_tracking.loc[win.df_tracking["cell_id"] == 1, "is_colocalized_distance"]
        assert (c1_flags == False).all()

        # FLOW-11: Dual trajectory-level & frame-level metrics in export DF and label
        df_exp = win._build_distance_colocalization_export_df()
        assert df_exp is not None
        assert "pct_coloc_trajectories" in df_exp.columns
        assert "pct_ch0_detections_coloc" in df_exp.columns
        row_c0 = df_exp[df_exp["cell_id"] == 0].iloc[0]
        assert int(row_c0["num_ch0_trajectories"]) == 1
        assert int(row_c0["num_coloc_trajectories"]) == 1
        assert row_c0["pct_coloc_trajectories"] == pytest.approx(100.0)
        assert row_c0["pct_ch0_detections_coloc"] == pytest.approx(30.0)
        assert "POOLED" in set(df_exp["cell_id"].astype(str))
        assert "MEAN" in set(df_exp["cell_id"].astype(str))
        assert "1/1 (100.0%)" in win.dist_results_label.text()
        assert "3/10 (30.0%)" in win.dist_results_label.text()

        # FLOW-12: Verify Distance checkbox change writes ONLY is_colocalized_distance_manual (never mutates auto!)
        win.verify_distance_checkboxes = [QCheckBox("c0"), QCheckBox("c1")]
        win.verify_distance_checkboxes[0].setChecked(False)  # override Cell 0 auto True -> manual False
        win.verify_distance_checkboxes[1].setChecked(True)   # override Cell 1 auto False -> manual True
        win._verify_distance_particle_ids = ["0_0_0", "1_0_0"]
        win._verify_distance_cell_ids = [0, 1]
        win._verify_distance_auto_flags = [True, False]

        # Switching dist_cell_combo must NOT wipe verify_distance_checkboxes (FLOW-10)
        win.dist_cell_combo.setCurrentIndex(0)  # All Cells (pooled)
        assert len(win.verify_distance_checkboxes) == 2

        win._apply_manual_distance_verification_to_tracking()
        # Automated column preserved (3 True, 7 False on Cell 0 Ch0)
        c0_ch0 = win.df_tracking[(win.df_tracking["unique_particle"] == "0_0_0")]
        assert int(c0_ch0["is_colocalized_distance"].astype(bool).sum()) == 3
        assert (c0_ch0["is_colocalized_distance_manual"] == False).all()
        c1_ch0 = win.df_tracking[(win.df_tracking["unique_particle"] == "1_0_0")]
        assert (c1_ch0["is_colocalized_distance_manual"] == True).all()
        c0_ch1 = win.df_tracking[(win.df_tracking["unique_particle"] == "0_1_0")]
        assert c0_ch1["is_colocalized_distance_manual"].isna().all()

        # Verify Distance CSV export contains colocalized_auto + colocalized_manual
        vd_csv = tmp_path / "verify_distance.csv"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(vd_csv), "CSV Files (*.csv)")):
            win.export_verify_distance_data()
        df_vd = pd.read_csv(vd_csv)
        assert "colocalized_auto" in df_vd.columns
        assert "colocalized_manual" in df_vd.columns

        # Multi-cell manual summary emits per-cell + POOLED + MEAN; single-cell stays 1 row
        win.colocalization_results = None
        if hasattr(win, "coloc_subtabs"):
            win.coloc_subtabs.setCurrentIndex(3)
        win.extract_manual_colocalization_data(save_df=False)
        assert len(win.df_manual_colocalization) == 4  # Cell 0, Cell 1, POOLED, MEAN
        assert "cell_id" in win.df_manual_colocalization.columns
        assert {"POOLED", "MEAN"}.issubset(set(win.df_manual_colocalization["cell_id"].astype(str)))

        # Single-cell manual summary MUST remain exactly 1 row
        win.verify_distance_checkboxes = [QCheckBox("c0")]
        win.verify_distance_checkboxes[0].setChecked(True)
        win._verify_distance_particle_ids = ["0_0_0"]
        win._verify_distance_cell_ids = [0]
        win._verify_distance_auto_flags = [True]
        win.extract_manual_colocalization_data(save_df=False)
        assert len(win.df_manual_colocalization) == 1


def test_wave_d_gui_flow08_flow09_flow13_flow14(design_window, tmp_path):
    """Wave D GUI regressions (synthetic): FLOW-08, FLOW-09, FLOW-13, FLOW-14."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        # FLOW-08: Time Course preserves NaN gaps & smooths contiguous finite segments independently
        T, Z, Y, X, C = 8, 1, 32, 32, 1
        win.image_stack = np.zeros((T, Z, Y, X, C), dtype=np.uint16)
        win.total_frames = T
        win.time_interval_value = 1.0
        # Particle present on frames 0, 1 and 5, 6, 7 — frames 2, 3, 4 are MISSING
        win.df_tracking = pd.DataFrame([
            {"frame": 0, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "spot_int_ch_0": 100.0},
            {"frame": 1, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "spot_int_ch_0": 120.0},
            {"frame": 5, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "spot_int_ch_0": 200.0},
            {"frame": 6, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "spot_int_ch_0": 220.0},
            {"frame": 7, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "spot_int_ch_0": 240.0},
        ])
        if hasattr(win, "time_course_smooth_spinbox"):
            win.time_course_smooth_spinbox.setValue(3)
        if hasattr(win, "time_course_normalize_checkbox"):
            win.time_course_normalize_checkbox.setChecked(False)
        if hasattr(win, "time_course_tracking_channel_combo"):
            win.time_course_tracking_channel_combo.clear()
            win.time_course_tracking_channel_combo.addItem("Ch 0", 0)
            win.time_course_tracking_channel_combo.setCurrentIndex(0)
        if hasattr(win, "data_type_combo"):
            win.data_type_combo.setCurrentText("spot_int")
        if hasattr(win, "time_course_channel_combo"):
            win.time_course_channel_combo.clear()
            win.time_course_channel_combo.addItem("0", 0)
            win.time_course_channel_combo.setCurrentIndex(0)
        win.plot_intensity_time_course()
        mean_lines = [ln for ln in win.ax_time_course.lines if ln.get_label() != "_nolegend_"]
        assert mean_lines
        y_vals = np.asarray(mean_lines[0].get_ydata(), dtype=float)
        assert np.all(np.isnan(y_vals[2:5])), f"Expected NaN gap at frames 2..4, got {y_vals}"
        assert np.isfinite(y_vals[0]) and np.isfinite(y_vals[5])

        # FLOW-09: Multi-cell autocorrelation curves on SAME channel get distinct colors
        lags = np.arange(5)
        win.correlation_results = [
            {"type": "autocorrelation", "channel": 0, "cell_id": 0, "mean_corr": np.array([1.0, 0.8, 0.5, 0.3, 0.1]),
             "std_corr": np.zeros(5), "lags": lags, "step_size_in_sec": 1.0, "correlations_array": np.ones((2, 5)),
             "normalize_plot_with_g0": False, "start_lag": 0, "index_max_lag_for_fit": 4},
            {"type": "autocorrelation", "channel": 0, "cell_id": 1, "mean_corr": np.array([1.0, 0.6, 0.3, 0.15, 0.05]),
             "std_corr": np.zeros(5), "lags": lags, "step_size_in_sec": 1.0, "correlations_array": np.ones((2, 5)),
             "normalize_plot_with_g0": False, "start_lag": 0, "index_max_lag_for_fit": 4},
        ]
        win.display_correlation_plot()
        ax_corr = win.figure_correlation.axes[0]
        # Each autocorrelation call plots data line (+ optional fit line); inspect unique colors
        curve_colors = {ln.get_color() for ln in ax_corr.lines if ln.get_label() and ("Cell 0" in ln.get_label() or "Cell 1" in ln.get_label())}
        assert len(curve_colors) >= 2, f"Expected distinct per-cell ACF colors, got {curve_colors}"

        # FLOW-13: Visualization 'Remove Background' uses active_mask (works for Cellpose/Imported masks)
        img_vis = np.full((2, 1, 32, 32, 1), 1000, dtype=np.uint16)
        win.image_stack = img_vis
        win.total_frames = 2
        win.current_frame = 0
        win.number_color_channels = 1
        win.has_tracked = True
        win.segmentation_mask = None
        cyto = np.zeros((32, 32), dtype=np.uint16)
        cyto[8:24, 8:24] = 2
        win._active_mask_source = "cellpose"
        win.use_tyx_masks = False
        win.cellpose_masks_cyto = cyto
        win.cellpose_masks_cyto_tyx = None
        win.df_tracking = pd.DataFrame([
            {"frame": 0, "particle": 0, "unique_particle": "0_0_0", "cell_id": 0, "spot_type": 0, "z": 0.0, "y": 15.0, "x": 15.0}
        ])
        if hasattr(win, "checkbox_remove_bg"):
            win.checkbox_remove_bg.setChecked(True)
        win.display_tracking_visualization()
        assert win.ax_tracking_vis_main.images
        main_arr = np.asarray(win.ax_tracking_vis_main.images[0].get_array())
        assert float(main_arr[0, 0].sum() if main_arr.ndim == 3 else main_arr[0, 0]) == 0.0

        # FLOW-14: Metadata counts unique positive labels (not np.max) & logs TYX + Visual/Manual coloc;
        # batch export skips duplicate Mask_*.tif when Cellpose Masks export is also checked.
        cyto_nc = np.zeros((3, 32, 32), dtype=np.uint16)
        cyto_nc[0, 4:10, 4:10] = 2
        cyto_nc[2, 16:22, 16:22] = 5  # appears only in frame 2!
        win.masks_imported = False
        win.use_tyx_masks = True
        win.cellpose_masks_cyto_tyx = cyto_nc
        win.cellpose_masks_cyto = cyto_nc[0]
        win.cellpose_masks_nuc_tyx = None
        win.cellpose_masks_nuc = None
        win.colocalization_results = {"colocalization_percentage": 75.0, "flag_vector": [True, True, True, False]}
        meta_path = tmp_path / "meta_flow14.txt"
        win._export_metadata(meta_path)
        meta_text = meta_path.read_text(encoding="utf-8")
        assert "Yes (2 cells, 3 frames)" in meta_text
        assert "Time-Varying (TYX)" in meta_text
        assert "Analysis Performed" in meta_text

        win.deselect_all_exports()
        for row in range(win.export_table.rowCount()):
            item = win.export_table.item(row, 0)
            if item and item.text() in ("Export Mask as TIF", "Export Cellpose Masks"):
                cb = win._export_checkbox_from_cell(win.export_table.cellWidget(row, 1))
                cb.setChecked(True)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(tmp_path)):
            win.export_selected_items()
        exported_files = [p.name for p in tmp_path.iterdir() if p.suffix.lower() in (".tif", ".tiff")]
        assert not any(n.startswith("mask_") for n in exported_files), f"Unexpected duplicate mask TIFF: {exported_files}"













def test_cellpose_v3_gui_controls_and_projection_modes(design_window):
    """Verify cyto3_no_denoise dropdown, Mean-T checkbox reset, and T+Z / Mean-T projection dispatch."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        cyto_items = [win.cellpose_cyto_model_input.itemText(i) for i in range(win.cellpose_cyto_model_input.count())]
        nuc_items = [win.cellpose_nuc_model_input.itemText(i) for i in range(win.cellpose_nuc_model_input.count())]
        assert "cyto3_no_denoise" in cyto_items and cyto_items[0] == "cyto3"
        assert "cyto3_no_denoise" in nuc_items and nuc_items[0] == "nuclei"
        assert hasattr(win, "chk_cellpose_mean_t_proj")

        # Reset clears Mean-T checkbox cleanly
        win.chk_cellpose_mean_t_proj.setChecked(True)
        win.reset_cellpose_tab()
        assert not win.chk_cellpose_mean_t_proj.isChecked()

        # Synthetic 5D stack (T=3, Z=2, Y=16, X=16, C=1) with distinct per-frame intensities
        stack = np.zeros((3, 2, 16, 16, 1), dtype=np.uint16)
        stack[0, 1] = 10
        stack[1, 1] = 20
        stack[2, 1] = 60
        win.image_stack = stack
        win.source_image_stack = stack
        win.registered_image = None
        win.segmentation_maxproj = None
        win.segmentation_current_frame = 0
        win.segmentation_current_channel = 0
        win.segmentation_current_z = -1
        win.num_masks_slider.setValue(1)
        win.cellpose_cyto_model_input.setCurrentText("cyto3_no_denoise")

        captured = {}

        class _CaptureSeg:
            def __init__(self, image, **kwargs):
                captured["image"] = np.asarray(image).copy()
                captured["kwargs"] = kwargs

            def calculate_masks(self):
                m = np.ones((16, 16), dtype=np.int32)
                return m, None, None

        # 1. T+Z Max Projection mode
        win.use_max_proj_for_segmentation = True
        win.chk_cellpose_mean_t_proj.setChecked(False)
        with (
            patch.object(mi, "CellSegmentation", _CaptureSeg),
            patch.object(win, "synchronize_and_plot_cellpose"),
        ):
            win._run_cellpose_compartment("cyto")
        assert captured["image"].shape == (16, 16, 1)
        assert float(captured["image"].mean()) == pytest.approx(60.0)
        assert captured["kwargs"]["model_cyto_segmentation"] == "cyto3_no_denoise"

        # 2. Temporal Mean-T of Z-max mode (overrides max-proj and single-frame)
        win.chk_cellpose_mean_t_proj.setChecked(True)
        with (
            patch.object(mi, "CellSegmentation", _CaptureSeg),
            patch.object(win, "synchronize_and_plot_cellpose"),
        ):
            win._run_cellpose_compartment("cyto")
        assert captured["image"].shape == (16, 16, 1)
        assert float(captured["image"].mean()) == pytest.approx(30.0)


# =============================================================================
# Wave 1 GUI Audit Regression Tests (UI-01 through UI-07, UI-09)
# All data below is explicitly synthetic.
# =============================================================================


def test_wave1_zero_pyplot_figure_managers_on_init(qapp):
    """UI-01: Instantiating GUI must not leak any global matplotlib pyplot figure managers."""
    import matplotlib._pylab_helpers as mpl_helpers

    for mgr in list(mpl_helpers.Gcf.get_all_fig_managers()):
        mpl_helpers.Gcf.destroy(mgr)

    with _standalone_gui_window(qapp):
        assert len(mpl_helpers.Gcf.get_all_fig_managers()) == 0


@pytest.mark.parametrize("fit_type", ["linear", "exponential"])
def test_wave1_decorr_slider_updates_tagged_axhline(design_window, fit_type):
    """UI-02: Decorrelation threshold lines from Plots.plot_autocorrelation are tagged and updated."""
    win = design_window
    lags = np.arange(0, 15, dtype=float)
    mean_corr = np.exp(-lags / 4.0)
    err_corr = np.full_like(mean_corr, 0.05)

    win.figure_correlation.clear()
    ax = win.figure_correlation.add_subplot(111)
    win.plots.plot_autocorrelation(
        mean_correlation=mean_corr,
        error_correlation=err_corr,
        lags=lags,
        fit_type=fit_type,
        de_correlation_threshold=0.1,
        axes=ax,
    )
    tagged = [ln for ln in ax.get_lines() if getattr(ln, "_is_decorr_line", False)]
    assert len(tagged) >= 1

    win._on_decorr_slider_label_update(250)  # 0.250
    for ln in tagged:
        ydata = np.asarray(ln.get_ydata(), dtype=float)
        assert np.allclose(ydata, [0.25, 0.25])


def test_wave1_crosscorr_x_lag_slider_preserves_negative_lags(design_window):
    """UI-03: X-axis max lag slider applies symmetric (-max_time, max_time) limits on cross-correlation."""
    win = design_window
    prev_results = getattr(win, "correlation_results", [])
    try:
        lags = np.arange(-15, 16, dtype=float)
        mean_cc = np.exp(-(lags ** 2) / 18.0)
        err_cc = np.full_like(mean_cc, 0.05)
        win.correlation_results = [
            {
                "type": "crosscorrelation",
                "channel": (0, 1),
                "mean_corr": mean_cc,
                "std_corr": err_cc,
                "lags": lags,
                "step_size_in_sec": 1.0,
                "normalize_plot_with_g0": False,
                "start_lag": 0,
            }
        ]
        win.display_correlation_plot()
        win._update_x_axis_limit(10.0)
        assert win.figure_correlation.axes[0].get_xlim() == pytest.approx((-10.0, 10.0))

        # Autocorrelation stays (0, max_time)
        lags_ac = np.arange(0, 16, dtype=float)
        win.correlation_results = [
            {
                "type": "autocorrelation",
                "channel": 0,
                "mean_corr": np.exp(-lags_ac / 4.0),
                "std_corr": np.full_like(lags_ac, 0.05),
                "lags": lags_ac,
                "step_size_in_sec": 1.0,
                "normalize_plot_with_g0": False,
                "start_lag": 0,
            }
        ]
        win.display_correlation_plot()
        win._update_x_axis_limit(10.0)
        assert win.figure_correlation.axes[0].get_xlim() == pytest.approx((0.0, 10.0))
    finally:
        win.correlation_results = prev_results


def test_wave1_negative_y_min_percentile_no_crash_and_normalized_ylim_scale(design_window):
    """UI-04: Negative y_min_percentile never raises ValueError, and _update_y_axis_limits honors normalization."""
    win = design_window
    prev_results = getattr(win, "correlation_results", [])
    prev_min_pct = win.correlation_min_percentile_input.value()
    prev_max_pct = win.correlation_max_percentile_input.value()
    try:
        lags_ac = np.arange(0, 20, dtype=float)
        raw_ac = 1e5 * np.exp(-lags_ac / 5.0)
        err_ac = 1e3 * np.ones_like(raw_ac)

        # Direct Plots helpers with y_min_percentile=-5.0
        win.figure_correlation.clear()
        ax_ac = win.figure_correlation.add_subplot(111)
        win.plots.plot_autocorrelation(
            mean_correlation=raw_ac,
            error_correlation=err_ac,
            lags=lags_ac,
            normalize_plot_with_g0=True,
            y_min_percentile=-5.0,
            y_max_percentile=95.0,
            axes=ax_ac,
        )
        lo, hi = ax_ac.get_ylim()
        assert np.isfinite(lo) and np.isfinite(hi) and lo < hi

        lags_cc = np.arange(-10, 11, dtype=float)
        raw_cc = 1e4 * np.exp(-(lags_cc ** 2) / 10.0)
        err_cc = 1e2 * np.ones_like(raw_cc)
        win.figure_correlation.clear()
        ax_cc = win.figure_correlation.add_subplot(111)
        win.plots.plot_crosscorrelation(
            mean_correlation=raw_cc,
            error_correlation=err_cc,
            lags=lags_cc,
            normalize_plot_with_g0=True,
            y_min_percentile=-5.0,
            y_max_percentile=95.0,
            axes=ax_cc,
        )
        lo, hi = ax_cc.get_ylim()
        assert np.isfinite(lo) and np.isfinite(hi) and lo < hi

        # GUI.display_correlation_plot single & multi-auto with -5%
        win.correlation_min_percentile_input.blockSignals(True)
        win.correlation_max_percentile_input.blockSignals(True)
        win.correlation_min_percentile_input.setValue(-5.0)
        win.correlation_max_percentile_input.setValue(95.0)
        win.correlation_min_percentile_input.blockSignals(False)
        win.correlation_max_percentile_input.blockSignals(False)

        res_single = {
            "type": "autocorrelation",
            "channel": 0,
            "mean_corr": raw_ac,
            "std_corr": err_ac,
            "lags": lags_ac,
            "step_size_in_sec": 1.0,
            "normalize_plot_with_g0": True,
            "start_lag": 0,
            "correlations_array": None,
        }
        win.correlation_results = [res_single]
        win.display_correlation_plot()
        win._update_y_axis_limits(5.0, 95.0)
        lo, hi = win.figure_correlation.axes[0].get_ylim()
        assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
        assert abs(hi) < 10.0  # normalized O(1) scale, not raw 1e5

        win.correlation_results = [res_single, dict(res_single, channel=1, mean_corr=0.8 * raw_ac)]
        win.display_correlation_plot()
        lo, hi = win.figure_correlation.axes[0].get_ylim()
        assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
    finally:
        win.correlation_results = prev_results
        win.correlation_min_percentile_input.blockSignals(True)
        win.correlation_max_percentile_input.blockSignals(True)
        win.correlation_min_percentile_input.setValue(prev_min_pct)
        win.correlation_max_percentile_input.setValue(prev_max_pct)
        win.correlation_min_percentile_input.blockSignals(False)
        win.correlation_max_percentile_input.blockSignals(False)


def test_wave1_reset_correlation_tab_stops_pending_recompute_timer(design_window):
    """UI-05: reset_correlation_tab must cancel any active debounce timer."""
    win = design_window
    prev_tracked = getattr(win, "has_tracked", False)
    prev_results = getattr(win, "correlation_results", [])
    try:
        win.has_tracked = True
        win.correlation_results = [{"type": "autocorrelation"}]
        win._trigger_correlation_recompute()
        assert win._correlation_recompute_timer is not None
        assert win._correlation_recompute_timer.isActive() is True

        win.reset_correlation_tab()
        assert win._correlation_recompute_timer.isActive() is False
    finally:
        if getattr(win, "_correlation_recompute_timer", None) is not None:
            win._correlation_recompute_timer.stop()
        win.has_tracked = prev_tracked
        win.correlation_results = prev_results


def test_wave1_tab_switch_preserves_selected_tracking_channel(design_window):
    """UI-06: Switching away and back to Tabs 7, 8, and 9 preserves the selected tracking channel."""
    win = design_window
    prev_tracked = getattr(win, "tracked_channels", [])
    prev_has_tracked = getattr(win, "has_tracked", False)
    prev_df = getattr(win, "df_tracking", pd.DataFrame())
    prev_tab = win.tabs.currentIndex()
    try:
        win.tracked_channels = [0, 1]
        win.has_tracked = True
        win.df_tracking = pd.DataFrame(
            {
                "frame": [0, 0],
                "particle": [0, 0],
                "unique_particle": ["0_0_0", "0_1_0"],
                "cell_id": [0, 0],
                "spot_type": [0, 1],
                "x": [8.0, 8.0],
                "y": [8.0, 8.0],
                "z": [0.0, 0.0],
            }
        )
        win.channel_names = ["Ch0", "Ch1"]
        if hasattr(win, "populate_colocalization_channels"):
            win.populate_colocalization_channels()

        for tab_idx, combo in [
            (7, win.time_course_tracking_channel_combo),
            (8, win.correlation_tracking_channel_combo),
            (9, win.colocalization_tracking_channel_combo),
        ]:
            win.tabs.setCurrentIndex(tab_idx)
            idx1 = combo.findData(1)
            assert idx1 >= 0
            combo.setCurrentIndex(idx1)
            win.tabs.setCurrentIndex(0)
            win.tabs.setCurrentIndex(tab_idx)
            assert combo.currentData() == 1
            if tab_idx == 9 and hasattr(win, "channel_combo_box_1") and win.channel_combo_box_1.count() >= 2:
                assert win.channel_combo_box_1.currentIndex() == 1
    finally:
        win.tracked_channels = prev_tracked
        win.has_tracked = prev_has_tracked
        win.df_tracking = prev_df
        win.tabs.setCurrentIndex(prev_tab)


def test_wave1_reset_all_state_sets_active_mask_source_none(design_window):
    """UI-07: reset_all_state clears _active_mask_source to 'none'."""
    win = design_window
    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
    ):
        win._active_mask_source = "cellpose"
        win.reset_all_state()
        assert win._active_mask_source == "none"


# =============================================================================
# Wave 2 GUI Deduplication & Dead-Code Removal Regression Tests
# All data below is explicitly synthetic.
# =============================================================================


def test_wave2_attach_zoom_selector_detaches_previous_without_callback_leak(design_window):
    """_attach_zoom_selector deactivates/disconnects prior selectors without leaking callbacks."""
    win = design_window
    canvas = win.canvas_display

    def _counts():
        cbs = canvas.callbacks.callbacks
        return {
            ev: len(cbs.get(ev, {}))
            for ev in ("button_press_event", "motion_notify_event", "button_release_event")
        }

    first = win._attach_zoom_selector("display_zoom_selector", win.ax_display, win._on_display_zoom_select)
    baseline = _counts()
    prev = first

    # Re-attach repeatedly on the same axes
    for _ in range(3):
        nxt = win._attach_zoom_selector("display_zoom_selector", win.ax_display, win._on_display_zoom_select)
        assert prev.get_active() is False
        assert nxt is win.display_zoom_selector
        assert _counts() == baseline
        prev = nxt

    # Re-attach repeatedly on fresh subplots
    for _ in range(3):
        win.figure_display.clear()
        win.ax_display = win.figure_display.add_subplot(111)
        nxt = win._attach_zoom_selector("display_zoom_selector", win.ax_display, win._on_display_zoom_select)
        assert prev.get_active() is False
        assert nxt is win.display_zoom_selector
        assert _counts() == baseline
        prev = nxt


def test_wave2_configure_z_sliders_sets_ranges_without_premature_replot(design_window):
    """_configure_z_sliders updates ranges/labels with signals blocked and zero premature replots."""
    win = design_window
    calls = {"display": 0, "tracking": 0}
    with (
        patch.object(win, "plot_image", lambda *a, **k: calls.__setitem__("display", calls["display"] + 1)),
        patch.object(win, "plot_tracking", lambda *a, **k: calls.__setitem__("tracking", calls["tracking"] + 1)),
    ):
        win._configure_z_sliders(5)
        for s_attr, l_attr in (("z_slider_display", "z_label_display"), ("z_slider_tracking", "z_label_tracking")):
            slider = getattr(win, s_attr)
            assert (slider.minimum(), slider.maximum(), slider.value()) == (0, 5, 5)
            assert getattr(win, l_attr).text() == "Max"
        assert calls == {"display": 0, "tracking": 0}

        win._configure_z_sliders(1)
        for s_attr, l_attr in (("z_slider_display", "z_label_display"), ("z_slider_tracking", "z_label_tracking")):
            slider = getattr(win, s_attr)
            assert (slider.minimum(), slider.maximum(), slider.value()) == (0, 0, 0)
            assert getattr(win, l_attr).text() == "Max"
        assert calls == {"display": 0, "tracking": 0}


def test_wave2_dead_code_methods_removed_and_single_rectangle_selector_site():
    """Approved dead-code methods are deleted and RectangleSelector has one shared helper site."""
    assert not hasattr(GUI, "_remove_labels_from_tyx")
    assert not hasattr(GUI, "remove_labels_and_reindex")
    assert not hasattr(GUI, "reindex_masks")
    assert hasattr(GUI, "_attach_zoom_selector")
    assert hasattr(GUI, "_configure_z_sliders")
    app_src = Path(gui_app.__file__).read_text(encoding="utf-8")
    assert app_src.count("RectangleSelector(") == 1


def test_wave3_modularized_gui_exports_and_style_parity():
    """Wave 3 modules are re-exported identically from app.py and excluded cleanly in pyproject.toml."""
    from microlive.gui import metadata as metadata_mod
    from microlive.gui import plots as plots_mod
    from microlive.gui import styles as styles_mod

    assert plots_mod.Plots is gui_app.Plots
    assert plots_mod._percentile_ylim_bounds is gui_app._percentile_ylim_bounds
    assert metadata_mod.Metadata is gui_app.Metadata

    for dark in (True, False):
        assert styles_mod.build_aurora_stylesheet(dark) == gui_app.AuroraGUI._stylesheet(dark)
        assert gui_app.GUI._stylesheet(dark) == (
            gui_app.AuroraV4GUI._stylesheet(dark)
            + styles_mod.build_export_workspace_stylesheet(dark)
        )

    assert styles_mod.build_aurora_palette(True).color(QPalette.Window).name().lower() == "#15161b"
    assert styles_mod.build_aurora_palette(False).color(QPalette.Window).name().lower() == "#f2f2f5"

    pyproject = (Path(gui_app.__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    wheel_section = pyproject.split("[tool.hatch.build.targets.wheel]", 1)[1].split("[tool.hatch.build.targets.sdist]", 1)[0]
    sdist_section = pyproject.split("[tool.hatch.build.targets.sdist]", 1)[1].split("# =============================================================================", 1)[0]
    assert "microlive/gui/security_app.py" in wheel_section
    assert "microlive/gui/security_app.py" in sdist_section


def test_gui_audit_security_and_metadata_hygiene(design_window, tmp_path, caplog):
    """Security & metadata audit regressions: user-scoped icon dir, atomic metadata, traversal guard, export errors."""
    import logging
    import os
    import stat
    from microlive.gui import metadata as metadata_mod
    from microlive.gui import styles as styles_mod

    # 1. User-scoped non-symlink QSS icon cache directory
    styles_mod._AURORA_QSS_ICON_CACHE.clear()
    icons = styles_mod._ensure_aurora_qss_icons(True)
    assert set(icons.keys()) == {"chevron_down", "spin_up", "spin_down", "check_white"}
    icon_paths = [Path(p) for p in icons.values()]
    assert all(p.exists() and not p.is_symlink() for p in icon_paths)
    icon_dir = icon_paths[0].parent
    assert not icon_dir.is_symlink()
    if hasattr(os, "getuid"):
        assert str(os.getuid()) in icon_dir.name
        assert stat.S_IMODE(icon_dir.stat().st_mode) == 0o700

    # 2. Metadata falls back to list_names for Number of Images, leaves no .tmp, and logs errors
    meta_path = tmp_path / "Metadata_test.txt"
    meta = metadata_mod.Metadata(
        file_path=meta_path,
        data_folder_path=tmp_path,
        list_images=None,
        list_names=["scene_0", "scene_1"],
        list_time_intervals=[1.0, 1.0],
        selected_image_index=0,
        time_interval_value=1.0,
        voxel_yx_nm=100.0,
        voxel_z_nm=300.0,
        channel_names=["Ch 0"],
        number_color_channels=1,
        bit_depth=16,
        image_stack=None,
        registered_image=None,
        segmentation_mask=None,
        cellpose_masks_cyto=None,
        cellpose_masks_nuc=None,
        use_maximum_projection=True,
    )
    assert meta.write_metadata() is True
    assert "Number of Images........................ 2" in meta_path.read_text(encoding="utf-8")
    assert list(tmp_path.glob("*.tmp")) == []

    bad_meta = metadata_mod.Metadata(file_path=tmp_path / "missing_dir" / "Metadata.txt")
    with caplog.at_level(logging.ERROR):
        assert bad_meta.write_metadata() is False
    assert any("Error writing metadata" in r.message for r in caplog.records)

    # 3. Export filename collapses '..' traversal while preserving single dots (e.g. Fig.5)
    win = design_window
    orig_label = win.file_label.text()
    orig_scene = getattr(win, "selected_image_name", "")
    try:
        win.file_label.setText("../../Fig.5_sample.ome.tif")
        win.selected_image_name = "..\\evil..scene"
        fname = win.get_default_export_filename(prefix="tracking", extension="csv")
        assert ".." not in fname
        assert "Fig.5" in fname
        assert fname.endswith(".csv")
    finally:
        win.file_label.setText(orig_label)
        win.selected_image_name = orig_scene

    # 4. Photobleaching image export records errors instead of printing silently
    orig_stack = win.image_stack
    orig_pb = getattr(win, "photobleaching_calculated", False)
    orig_errs = getattr(win, "_active_batch_export_errors", None)
    try:
        win.image_stack = np.zeros((2, 1, 8, 8, 1), dtype=np.uint16)
        win.photobleaching_calculated = True
        win._active_batch_export_errors = []
        with patch.object(win.figure_photobleaching, "savefig", side_effect=OSError("disk full")):
            win._export_photobleaching_image(tmp_path / "pb.png")
        assert any("Export Photobleaching Image" in e for e in win._active_batch_export_errors)
    finally:
        win.image_stack = orig_stack
        win.photobleaching_calculated = orig_pb
        if orig_errs is None and hasattr(win, "_active_batch_export_errors"):
            delattr(win, "_active_batch_export_errors")
        elif orig_errs is not None:
            win._active_batch_export_errors = orig_errs


def test_gui_audit_memory_and_efficiency(qapp):
    """Memory & efficiency audit regressions: weakref Plots, NaN xcorr, crop fast-path, full closeEvent, no df copy."""
    import gc
    import weakref
    from matplotlib.figure import Figure
    from PIL import Image as PILImage
    from microlive.gui import plots as plots_mod

    # 1. Plots holds weakref to owner GUI (no strong reference cycle)
    class _DummyOwner:
        pass

    owner = _DummyOwner()
    owner_ref = weakref.ref(owner)
    plots_helper = plots_mod.Plots(owner)
    assert plots_helper.gui is owner
    del owner
    gc.collect()
    assert owner_ref() is None
    assert plots_helper.gui is None

    # 2. plot_matrix_pair_crops skips redundant PIL resize when shape already matches
    mean_crop = np.arange(22 * 11 * 2, dtype=np.uint8).reshape(22, 11, 2)
    fig = Figure()
    with patch.object(PILImage, "fromarray", side_effect=AssertionError("resize should be skipped")):
        plots_helper.plot_matrix_pair_crops(
            mean_crop=mean_crop,
            crop_size=11,
            flag_vector=[True, False],
            selected_channels=(0, 1),
            figure=fig,
            flag_color="cyan",
        )
    assert len(fig.axes) == 1 and len(fig.axes[0].images) == 1
    fig.clear()

    # 3. plot_crosscorrelation skips invalid NaN tau_max annotation text
    fig_cc = Figure()
    ax_cc = fig_cc.add_subplot(111)
    lags = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    nan_vals = np.full(5, np.nan)
    plots_helper.plot_crosscorrelation(nan_vals, nan_vals, lags, axes=ax_cc)
    assert len(ax_cc.texts) == 0
    fig_cc.clear()

    # 4. _draw_distance_overlay avoids df_tracking.copy() and renders exact scatter counts
    with _standalone_gui_window(qapp) as temp_win:
        temp_win.image_stack = np.zeros((2, 1, 16, 16, 2), dtype=np.uint16)
        temp_win.total_frames = 2
        temp_win.number_color_channels = 2
        temp_win.distance_coloc_results = {"channel_0": 0, "channel_1": 1, "threshold_distance_px": 2.0, "use_3d": False}
        temp_win.df_tracking = pd.DataFrame({
            "frame": [0, 0, 0, 0],
            "spot_type": [0, 0, 1, 1],
            "x": [2.0, 5.0, 2.0, 10.0],
            "y": [3.0, 6.0, 3.0, 11.0],
            "z": [0.0, 0.0, 0.0, 0.0],
            "cell_id": [0, 0, 0, 0],
            "is_colocalized_distance": [True, False, True, False],
        })
        orig_copy = pd.DataFrame.copy
        copied_tracking = []

        def _spy_copy(df_self, *args, **kwargs):
            import sys
            caller = sys._getframe(1).f_code.co_name
            if df_self is temp_win.df_tracking and caller == "_draw_distance_overlay":
                copied_tracking.append(caller)
            return orig_copy(df_self, *args, **kwargs)

        with patch.object(pd.DataFrame, "copy", _spy_copy):
            temp_win._draw_distance_overlay()
        assert copied_tracking == []
        counts = [len(c.get_offsets()) for c in temp_win.figure_dist_coloc.axes[0].collections]
        assert sorted(counts) == [1, 1, 1]

        # 5. Populate heavy attrs and verify closeEvent clears ALL 14 figures and buffers
        temp_win.source_image_stack = temp_win.image_stack
        temp_win.registered_image = temp_win.image_stack
        temp_win.corrected_image = temp_win.image_stack
        fig_attrs = (
            "figure_display",
            "figure_reg_original",
            "figure_reg_result",
            "figure_segmentation",
            "figure_photobleaching",
            "figure_tracking",
            "figure_threshold_hist",
            "figure_msd",
            "figure_distribution",
            "figure_time_course",
            "figure_correlation",
            "figure_colocalization",
            "figure_dist_coloc",
            "figure_tracking_vis",
        )
        temp_win.close()
        qapp.processEvents()
        for attr in fig_attrs:
            assert len(getattr(temp_win, attr).axes) == 0, f"{attr} axes not cleared by closeEvent"
        assert temp_win.image_stack is None
        assert temp_win.source_image_stack is None
        assert temp_win.registered_image is None
        assert temp_win.corrected_image is None
        assert temp_win.df_tracking is None


def test_all_12_tabs_mouse_events_and_toolbar_interactions(qapp):
    """End-to-end mouse-event and toolbar verification across all 12 tabs (MOUSE-01 through MOUSE-08)."""
    from matplotlib.backend_bases import LocationEvent, MouseEvent

    def fire_mouse(canvas, name, ax, xdata, ydata, button=1, dblclick=False):
        if ax is not None and xdata is not None and ydata is not None:
            xd, yd = ax.transData.transform((xdata, ydata))
        else:
            xd, yd = 5.0, 5.0
        ev = MouseEvent(name, canvas, int(round(xd)), int(round(yd)), button=button, dblclick=dblclick)
        ev.inaxes = ax
        ev.xdata = xdata
        ev.ydata = ydata
        canvas.callbacks.process(name, ev)
        return ev

    def drag_selector(ax, x1, y1, x2, y2):
        canvas = ax.figure.canvas
        fire_mouse(canvas, "button_press_event", ax, x1, y1, button=1)
        fire_mouse(canvas, "motion_notify_event", ax, x2, y2, button=1)
        fire_mouse(canvas, "button_release_event", ax, x2, y2, button=1)

    with (
        patch.object(QMessageBox, "information", lambda *a, **k: None),
        patch.object(QMessageBox, "warning", lambda *a, **k: None),
        patch.object(QMessageBox, "critical", lambda *a, **k: None),
        patch.object(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes),
        _standalone_gui_window(qapp) as win,
    ):
        # Tab 1 (pre-image): drag with no image loaded must be ignored (MOUSE-01)
        win.tabs.setCurrentIndex(1)
        qapp.processEvents()
        fire_mouse(win.canvas_reg_original, "button_press_event", win.ax_reg_original, 0.2, 0.2, button=1)
        fire_mouse(win.canvas_reg_original, "motion_notify_event", win.ax_reg_original, 0.8, 0.8, button=1)
        fire_mouse(win.canvas_reg_original, "button_release_event", win.ax_reg_original, 0.8, 0.8, button=1)
        assert win.registration_roi is None
        assert win.reg_roi_rect is None

        # Tab 9 (Distance placeholder): selector tracks live placeholder axes (MOUSE-06)
        win.distance_coloc_results = None
        win.display_distance_colocalization()
        assert win.dist_coloc_zoom_selector is not None
        assert win.dist_coloc_zoom_selector.ax is win.ax_dist_coloc

        # Load synthetic 5D movie (explicitly synthetic test fixture)
        rng = np.random.default_rng(7)
        img = rng.integers(50, 150, size=(6, 2, 128, 128, 2), dtype=np.uint16)
        img[:, :, 40:90, 40:90, :] += 500
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = 6
        win.number_color_channels = 2
        win.channel_names = ["Ch 0", "Ch 1"]
        win.voxel_yx_nm = 100.0
        win.voxel_z_nm = 300.0
        win.time_interval_value = 1.0
        win.current_frame = 0
        win.current_channel = 0
        win.time_slider_display.setMaximum(5)
        win.time_slider_tracking.setMaximum(5)
        win.time_slider_reg.setMaximum(5)

        # Tab 0: Import/Display drag zoom, right-dblclick ignored, left-dblclick reset (MOUSE-07)
        win.tabs.setCurrentIndex(0)
        win.plot_image()
        win.canvas_display.draw()
        qapp.processEvents()
        drag_selector(win.ax_display, 10, 10, 90, 90)
        assert win.display_zoom_roi == (10.0, 90.0, 10.0, 90.0)
        fire_mouse(win.canvas_display, "button_press_event", win.ax_display, 50, 50, button=3, dblclick=True)
        assert win.display_zoom_roi == (10.0, 90.0, 10.0, 90.0)
        fire_mouse(win.canvas_display, "button_press_event", win.ax_display, 50, 50, button=1, dblclick=True)
        assert win.display_zoom_roi is None
        win.merged_mode = True
        win.plot_image()
        win.canvas_display.draw()
        drag_selector(win.ax_display, 15, 15, 95, 95)
        assert win.display_zoom_roi == (15.0, 95.0, 15.0, 95.0)
        win.merged_mode = False
        fire_mouse(win.canvas_display, "button_press_event", win.ax_display, 50, 50, button=1, dblclick=True)
        assert win.display_zoom_roi is None

        # Tab 1: Registration ROI drag, right-click preserved, out-of-axes release clears preview (MOUSE-01)
        win.tabs.setCurrentIndex(1)
        qapp.processEvents()
        fire_mouse(win.canvas_reg_original, "button_press_event", win.ax_reg_original, 20, 20, button=1)
        fire_mouse(win.canvas_reg_original, "motion_notify_event", win.ax_reg_original, 100, 100, button=1)
        assert win.reg_roi_rect is not None
        fire_mouse(win.canvas_reg_original, "button_release_event", win.ax_reg_original, 100, 100, button=1)
        assert win.registration_roi == (20, 100, 20, 100)
        fire_mouse(win.canvas_reg_original, "button_press_event", win.ax_reg_original, 50, 50, button=3)
        assert win.registration_roi == (20, 100, 20, 100)
        fire_mouse(win.canvas_reg_original, "button_press_event", win.ax_reg_original, 25, 25, button=1)
        fire_mouse(win.canvas_reg_original, "motion_notify_event", win.ax_reg_original, 80, 80, button=1)
        fire_mouse(win.canvas_reg_original, "button_release_event", None, None, None, button=1)
        assert win.reg_roi_rect is None and win.reg_roi_start is None

        # Tab 2: Segmentation Manual + Edit + tab-switch preservation (MOUSE-02/03/04)
        win.tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert not hasattr(win, "toolbar_segmentation")
        assert not hasattr(win, "compact_canvas_toolbars")
        win.segmentation_method_tabs.setCurrentIndex(2)  # Manual
        qapp.processEvents()
        win.manual_polygon_points = []
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 30, 30, button=1)
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 90, 30, button=1)
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 90, 90, button=1)
        win.tabs.setCurrentIndex(0)
        win.tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert len(win.ax_segmentation.lines) > 0
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 30, 90, button=1, dblclick=True)
        assert win.segmentation_mask is not None and int(np.sum(win.segmentation_mask > 0)) > 0

        mask = np.zeros((128, 128), dtype=np.uint16)
        mask[30:100, 30:100] = 1
        win.segmentation_mask = mask.copy()
        win._active_mask_source = "segmentation"
        win.segmentation_method_tabs.setCurrentIndex(4)  # Edit
        qapp.processEvents()
        if win.edit_working_mask is None and win.edit_mask_selector.count() > 1:
            win.edit_mask_selector.setCurrentIndex(1)
            qapp.processEvents()
        win.canvas_segmentation.draw()
        # Knife cuts off smaller lobe & preserves largest piece
        px_pre_cut = int(np.sum(win.edit_working_mask > 0))
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 55, 25, button=1)
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 55, 105, button=1)
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 55, 105, button=1, dblclick=True)
        assert int(np.sum(win.edit_working_mask > 0)) < px_pre_cut
        # Switch away and back preserves edit mode display
        win.tabs.setCurrentIndex(0)
        win.tabs.setCurrentIndex(2)
        qapp.processEvents()
        assert win.edit_mode_active is True
        # Eraser drag erases and stops ghost-erasing on figure_leave_event AND Qt NoButton
        win._set_edit_tool("eraser")
        px_before = int(np.sum(win.edit_working_mask > 0))
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 75, 55, button=1)
        fire_mouse(win.canvas_segmentation, "motion_notify_event", win.ax_segmentation, 80, 55, button=1)
        px_after_drag = int(np.sum(win.edit_working_mask > 0))
        assert px_after_drag < px_before
        win.canvas_segmentation.callbacks.process(
            "figure_leave_event",
            LocationEvent("figure_leave_event", win.canvas_segmentation, 0, 0),
        )
        assert win.edit_is_drawing is False
        fire_mouse(win.canvas_segmentation, "motion_notify_event", win.ax_segmentation, 90, 90, button=None)
        assert int(np.sum(win.edit_working_mask > 0)) == px_after_drag
        # Second stroke: missed OS release (Qt reports NoButton while Matplotlib caches LEFT)
        fire_mouse(win.canvas_segmentation, "button_press_event", win.ax_segmentation, 70, 70, button=1)
        px_after_press2 = int(np.sum(win.edit_working_mask > 0))
        assert win.edit_is_drawing is True
        xd, yd = win.ax_segmentation.transData.transform((95, 95))
        ev_released = MouseEvent(
            "motion_notify_event", win.canvas_segmentation, int(round(xd)), int(round(yd)),
            button=None, guiEvent=SimpleNamespace(buttons=lambda: Qt.NoButton),
        )
        ev_released.inaxes = win.ax_segmentation
        ev_released.xdata = 95
        ev_released.ydata = 95
        win.canvas_segmentation.callbacks.process("motion_notify_event", ev_released)
        assert win.edit_is_drawing is False
        assert int(np.sum(win.edit_working_mask > 0)) == px_after_press2
        win.segmentation_method_tabs.setCurrentIndex(0)

        # Tabs 3, 5, 6, 7, 8: legacy Reset/Pan/Zoom/Save toolbars removed everywhere
        assert not hasattr(win, "compact_canvas_toolbars")
        for tb_attr in (
            "toolbar_segmentation",
            "toolbar_photobleaching",
            "toolbar_msd",
            "toolbar_intensity",
            "toolbar_time_course",
            "toolbar_correlation",
            "toolbar_colocalization",
        ):
            assert not hasattr(win, tb_attr), f"Legacy toolbar {tb_attr} should be removed"

        # Shared synthetic tracking fixture for Tabs 4, 9, 10
        df_trk = pd.DataFrame({
            "frame": [0, 1, 0, 1], "particle": [0, 0, 0, 0], "unique_particle": ["0_0"] * 4,
            "cell_id": [0] * 4, "spot_type": [0, 0, 1, 1],
            "x": [62.0, 62.5, 62.2, 62.6], "y": [62.0, 62.5, 62.1, 62.4], "z": [0.0] * 4,
            "time": [0.0, 1.0, 0.0, 1.0], "spot_int_ch_0": [500.0] * 4, "spot_int_ch_1": [400.0] * 4,
            "is_colocalized_distance": [True] * 4,
        })
        win.df_tracking = df_trk
        win.has_tracked = True
        win.tracked_channels = [0, 1]
        win.multi_channel_tracking_data = {0: df_trk[df_trk["spot_type"] == 0], 1: df_trk[df_trk["spot_type"] == 1]}

        # Tab 4: Tracking zoom drag, right-dblclick ignored, left-dblclick reset (MOUSE-07)
        win.tabs.setCurrentIndex(4)
        win.canvas_tracking.draw()
        qapp.processEvents()
        drag_selector(win.ax_tracking, 10, 10, 90, 90)
        assert win.tracking_zoom_roi == (10.0, 90.0, 10.0, 90.0)
        fire_mouse(win.canvas_tracking, "button_press_event", win.ax_tracking, 50, 50, button=3, dblclick=True)
        assert win.tracking_zoom_roi == (10.0, 90.0, 10.0, 90.0)
        fire_mouse(win.canvas_tracking, "button_press_event", win.ax_tracking, 50, 50, button=1, dblclick=True)
        assert win.tracking_zoom_roi is None

        # Tab 9: Visual hover survives display_colocalization_results & pauses during Zoom (MOUSE-05)
        win.tabs.setCurrentIndex(9)
        mean_crop = rng.integers(100, 250, size=(33, 11, 2), dtype=np.uint8)
        win.colocalization_results = {
            "mean_crop_filtered": mean_crop, "crop_size": 11, "flag_vector": [True, False, True],
            "ch1_index": 0, "ch2_index": 1, "colocalization_percentage": 66.7,
        }
        win.display_colocalization_plot()
        qapp.processEvents()
        ax_c = win.figure_colocalization.axes[0]
        ys_nz, xs_nz = np.where(ax_c.images[0].get_array()[..., 0] > 0)
        fire_mouse(win.canvas_colocalization, "motion_notify_event", ax_c, float(xs_nz[0]), float(ys_nz[0]), button=None)
        assert win.ax_inset is not None and win.ax_inset in win.figure_colocalization.axes
        win.display_colocalization_results(mean_crop, 11, [True, False, True], 0, 1)
        ax_c2 = win.figure_colocalization.axes[0]
        ys_nz2, xs_nz2 = np.where(ax_c2.images[0].get_array()[..., 0] > 0)
        fire_mouse(win.canvas_colocalization, "motion_notify_event", ax_c2, float(xs_nz2[0]), float(ys_nz2[0]), button=None)
        assert win.ax_inset is not None and win.ax_inset in win.figure_colocalization.axes
        win.canvas_colocalization.callbacks.process("figure_leave_event", LocationEvent("figure_leave_event", win.canvas_colocalization, 0, 0))
        assert win.ax_inset is None and win.rect_zoom is None
        assert not hasattr(win, "toolbar_colocalization")
        assert not hasattr(win, "compact_canvas_toolbars")

        # Tab 9: Distance zoom drag + left-dblclick reset
        win.distance_coloc_results = {"channel_0": 0, "channel_1": 1, "threshold_distance_px": 2.0, "use_3d": False}
        win.display_distance_colocalization()
        win.canvas_dist_coloc.draw()
        drag_selector(win.ax_dist_coloc, 10, 10, 90, 90)
        assert win.dist_coloc_zoom_roi == (10.0, 90.0, 10.0, 90.0)
        fire_mouse(win.canvas_dist_coloc, "button_press_event", win.ax_dist_coloc, 50, 50, button=1, dblclick=True)
        assert win.dist_coloc_zoom_roi is None

        # Tab 10: Visualization zoom drag, 3D subplot dblclick preserves zoom, main dblclick resets (MOUSE-07)
        win.tabs.setCurrentIndex(10)
        qapp.processEvents()
        drag_selector(win.ax_tracking_vis_main, 20, 20, 80, 80)
        assert win.tracking_vis_zoom_roi is not None
        roi_vis = win.tracking_vis_zoom_roi
        ax_3d = [a for a in win.figure_tracking_vis.axes if a.name == "3d"][0]
        fire_mouse(win.canvas_tracking_vis, "button_press_event", ax_3d, 0.5, 0.5, button=1, dblclick=True)
        assert win.tracking_vis_zoom_roi == roi_vis
        fire_mouse(win.canvas_tracking_vis, "button_press_event", win.ax_tracking_vis_main, 50, 50, button=1, dblclick=True)
        assert win.tracking_vis_zoom_roi is None

        # Tab 11: Export checkbox click updates selection summary
        win.tabs.setCurrentIndex(11)
        qapp.processEvents()
        first_cb = next(iter(win.export_items_map.values()))
        before_chk = first_cb.isChecked()
        before_summary = win.export_selection_summary.text()
        first_cb.click(); qapp.processEvents()
        assert first_cb.isChecked() != before_chk
        assert win.export_selection_summary.text() != before_summary

        # MOUSE-08: closeEvent cleans manual/edit/coloc mouse handlers and clears all 14 figures
        win.close()
        qapp.processEvents()
        assert getattr(win, "cid_manual", None) is None
        assert getattr(win, "_edit_cid_press", None) is None
        assert getattr(win, "_edit_cid_release", None) is None
        assert getattr(win, "_edit_cid_motion", None) is None
        assert getattr(win, "_edit_cid_leave", None) is None
        assert getattr(win, "cid_zoom_coloc", None) is None
        assert getattr(win, "cid_leave_coloc", None) is None


def test_cross_platform_spot_metrics_equal_aspect_and_zoom(qapp):
    """P0: _compute_spot_marker_metrics uses equal-aspect limiting axis without 22 pt zoom cap."""
    from matplotlib.figure import Figure

    with _standalone_gui_window(qapp) as win:
        fig = Figure(figsize=(10.0, 5.0), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_position([0.0, 0.0, 1.0, 1.0])
        # Wide 2:1 figure with 512x512 square image: limiting axis is height (5 in = 360 pt)
        diam_full, s_full, lw_full = win._compute_spot_marker_metrics(fig, ax, 512.0, 512.0, spot_px=5.0)
        expected_full = (5.0 + 2.0) * (360.0 / 512.0)
        assert diam_full == pytest.approx(expected_full, rel=1e-3)
        assert s_full == pytest.approx(expected_full ** 2, rel=1e-3)
        assert lw_full >= 1.2

        # Square 5x5 figure with identical limiting height must match wide figure exactly
        fig_sq = Figure(figsize=(5.0, 5.0), dpi=100)
        ax_sq = fig_sq.add_subplot(111)
        ax_sq.set_position([0.0, 0.0, 1.0, 1.0])
        diam_sq, s_sq, _ = win._compute_spot_marker_metrics(fig_sq, ax_sq, 512.0, 512.0, spot_px=5.0)
        assert diam_full == pytest.approx(diam_sq, rel=1e-4)
        assert s_full == pytest.approx(s_sq, rel=1e-4)

        # Zoomed 80x80 ROI scales above old 22 pt ceiling (7 * 360/80 = 31.5 pt)
        diam_zoom, s_zoom, _ = win._compute_spot_marker_metrics(fig, ax, 80.0, 80.0, spot_px=5.0)
        assert diam_zoom == pytest.approx(31.5, rel=1e-3)
        assert diam_zoom > 22.0
        assert s_zoom == pytest.approx(31.5 ** 2, rel=1e-3)


def test_tab10_float_spot_coord_and_3d_profile_toggle(qapp):
    """P0/P2: Tab 10 accepts float spot_coord and toggles 3D profile axes cleanly."""
    stack = np.zeros((4, 1, 64, 64, 2), dtype=np.uint16)
    stack[:, 0, 20:30, 20:30, 0] = 800
    stack[:, 0, 20:30, 20:30, 1] = 700
    df = pd.DataFrame({
        "frame": [0, 1, 2, 3, 0, 1, 2, 3],
        "particle": [0, 0, 0, 0, 0, 0, 0, 0],
        "unique_particle": ["1_0_0"] * 4 + ["1_1_0"] * 4,
        "cell_id": [0] * 8,
        "spot_type": [0] * 4 + [1] * 4,
        "x": [25.0] * 8,
        "y": [25.0] * 8,
        "z": [0.0] * 8,
        "intensity": [800.0] * 8,
        "intensity_background": [50.0] * 8,
        "snr": [16.0] * 8,
    })
    with _standalone_gui_window(qapp) as win:
        win.image_stack = stack
        win.source_image_stack = stack
        win.total_frames = 4
        win.number_color_channels = 2
        win.has_tracked = True
        win.df_tracking = df
        win.tracked_channels = [0, 1]
        win.current_frame = 0
        win.current_channel = 0
        assert win.checkbox_show_3d_profile.isChecked() is True

        # Float spot_coord must not raise TypeError
        win.display_tracking_visualization(selected_channelIndex=0, spot_coord=(25.4, 24.6))
        axes_3d_on = [a for a in win.figure_tracking_vis.axes if a.name == "3d"]
        assert len(axes_3d_on) == 2

        # Reuse path on frame change keeps exact same main axes & selector
        ax_main_before = win.ax_tracking_vis_main
        cbs_before = len(win.canvas_tracking_vis.callbacks.callbacks.get("button_press_event", {}))
        win.current_frame = 1
        win.display_tracking_visualization(selected_channelIndex=0, spot_coord=(25.2, 25.1))
        assert win.ax_tracking_vis_main is ax_main_before
        assert len(win.canvas_tracking_vis.callbacks.callbacks.get("button_press_event", {})) == cbs_before

        # Turning off 3D profile removes 3D axes cleanly
        win.checkbox_show_3d_profile.setChecked(False)
        win.display_tracking_visualization(selected_channelIndex=0, spot_coord=(25.0, 25.0))
        axes_3d_off = [a for a in win.figure_tracking_vis.axes if a.name == "3d"]
        assert len(axes_3d_off) == 0


def test_aurora_font_size_uses_px_cross_platform(monkeypatch):
    """P1: _aurora_font_size emits logical px (never pt) on both Windows and macOS."""
    from microlive.gui import styles as styles_mod

    monkeypatch.setattr(styles_mod.sys, "platform", "win32")
    assert styles_mod._aurora_font_size(11) == "12px"
    assert styles_mod._aurora_font_size(10) == "11px"
    assert styles_mod._aurora_font_size(14) == "14px"

    monkeypatch.setattr(styles_mod.sys, "platform", "darwin")
    assert styles_mod._aurora_font_size(11) == "11px"
    assert styles_mod._aurora_font_size(10) == "10px"
    assert styles_mod._aurora_font_size(14) == "14px"


def test_tab4_and_tab9_artist_reuse_and_no_callback_leak(qapp):
    """P2: Repeated frame scrubs on Tab 4 and Tab 9 reuse AxesImage without leaking callbacks."""
    stack = np.zeros((3, 1, 32, 32, 2), dtype=np.uint16)
    stack[:, 0, 10:20, 10:20, 0] = 900
    stack[:, 0, 10:20, 10:20, 1] = 850
    df = pd.DataFrame({
        "frame": [0, 0, 1, 1, 2, 2],
        "spot_type": [0, 1, 0, 1, 0, 1],
        "particle": [0, 0, 0, 0, 0, 0],
        "unique_particle": ["1_0_0", "1_1_0", "1_0_0", "1_1_0", "1_0_0", "1_1_0"],
        "x": [12.0, 12.0, 14.0, 14.0, 16.0, 16.0],
        "y": [12.0, 12.0, 14.0, 14.0, 16.0, 16.0],
        "z": [0.0] * 6,
        "cell_id": [0] * 6,
        "is_colocalized_distance": [True, True, False, False, True, True],
    })
    with _standalone_gui_window(qapp) as win:
        win.image_stack = stack
        win.source_image_stack = stack
        win.total_frames = 3
        win.number_color_channels = 2
        win.df_tracking = df
        win.tracked_channels = [0, 1]
        win.has_tracked = True
        win.distance_coloc_results = {"channel_0": 0, "channel_1": 1, "threshold_distance_px": 2.0, "use_3d": False}

        win.current_frame = 0
        win.plot_tracking()
        im4_0 = win._tracking_im
        cbs4_0 = len(win.canvas_tracking.callbacks.callbacks.get("button_press_event", {}))
        win.current_frame = 1
        win.plot_tracking()
        win.current_frame = 2
        win.plot_tracking()
        assert win._tracking_im is im4_0
        assert len(win.canvas_tracking.callbacks.callbacks.get("button_press_event", {})) == cbs4_0

        win.dist_frame_slider.setRange(0, 2)
        win.dist_frame_slider.setValue(0)
        win._draw_distance_overlay()
        im9_0 = win._dist_coloc_im
        cbs9_0 = len(win.canvas_dist_coloc.callbacks.callbacks.get("button_press_event", {}))
        win.dist_frame_slider.setValue(1)
        win._draw_distance_overlay()
        counts_f1 = [len(c.get_offsets()) for c in win.figure_dist_coloc.axes[0].collections]
        assert sorted(counts_f1) == [1, 1]
        win.dist_frame_slider.setValue(2)
        win._draw_distance_overlay()
        assert win._dist_coloc_im is im9_0
        assert len(win.canvas_dist_coloc.callbacks.callbacks.get("button_press_event", {})) == cbs9_0


def test_apply_theme_dark_light_roundtrip(qapp):
    """P2: applyTheme toggles Dark <-> Light cleanly and restores updatesEnabled."""
    with _standalone_gui_window(qapp) as win:
        for dark in (False, True, False, True):
            win.applyTheme(dark)
            assert win._aurora_dark is dark
            assert win.updatesEnabled() is True


def test_colocalization_all_subtabs_layout_and_frame_label(qapp):
    """Colocalization subtabs stay unclipped, side-by-side, aligned, and avoid 0/-1 frame label."""
    from PyQt5.QtWidgets import QComboBox, QGroupBox, QLabel, QPushButton

    rng = np.random.default_rng(7)
    T, Z, Y, X, C = 10, 1, 96, 96, 2
    img = rng.normal(100.0, 8.0, size=(T, Z, Y, X, C)).clip(0, 65535).astype(np.float32)
    yy, xx = np.mgrid[0:Y, 0:X]
    spots = []
    for p in range(12):
        cy = 18.0 + (p // 4) * 28.0
        cx = 18.0 + (p % 4) * 20.0
        for t in range(T):
            img[t, 0, :, :, 0] += 900.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.4 ** 2))
            spots.append(dict(frame=t, z=0, y=cy, x=cx, cell_id=0, spot_type=0, particle=p, unique_particle=f"0_0_{p}", intensity=900.0, intensity_snr=15.0, is_nuc=False, is_cluster=False, cluster_size=1, time=float(t)))
            if p < 8:
                img[t, 0, :, :, 1] += 850.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.4 ** 2))
                spots.append(dict(frame=t, z=0, y=cy + 0.2, x=cx - 0.1, cell_id=0, spot_type=1, particle=p, unique_particle=f"0_1_{p}", intensity=850.0, intensity_snr=14.0, is_nuc=False, is_cluster=False, cluster_size=1, time=float(t)))
    df = pd.DataFrame(spots)

    with _standalone_gui_window(qapp) as win:
        win.show()
        coloc_idx = win.tabs.indexOf(win.colocalization_tab)
        win.tabs.setCurrentIndex(coloc_idx)

        # Empty Distance canvas hides numeric 0.0-1.0 axes
        assert win.ax_dist_coloc.axison is False

        # Empty state across both target window sizes has zero clipped controls
        for w_px, h_px in ((1200, 800), (1360, 860)):
            win.resize(w_px, h_px)
            for sub_idx in range(4):
                win.coloc_subtabs.setCurrentIndex(sub_idx)
                qapp.processEvents()
                sub = win.coloc_subtabs.widget(sub_idx)
                for cls in (QGroupBox, QPushButton, QComboBox):
                    for child in sub.findChildren(cls):
                        if child.isVisible():
                            g = child.geometry()
                            pos = child.mapTo(sub, child.rect().topLeft())
                            assert pos.x() + g.width() <= sub.width() + 2, f"{cls.__name__} clipped right at {w_px}x{h_px} subtab {sub_idx}"
                            assert g.width() >= child.sizeHint().width() - 4, f"{cls.__name__} narrower than hint at {w_px}x{h_px} subtab {sub_idx}: {g.width()} < {child.sizeHint().width()}"

        # Populated state: Distance frame label never outputs 0/-1 even when total_frames == 0
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = 0
        win.number_color_channels = 2
        win.voxel_yx_nm = 160.0
        win.voxel_z_nm = 500.0
        win.time_interval_value = 1.0
        win.channel_names = ["Ch 0", "Ch 1"]
        win.df_tracking = df
        win.has_tracked = True
        win.multi_channel_tracking_data = {0: df[df["spot_type"] == 0].copy(), 1: df[df["spot_type"] == 1].copy()}
        win.tracking_parameters_per_channel = {0: {"detection_only": False}, 1: {"detection_only": False}}
        win.populate_colocalization_channels()
        win.populate_distance_channel_combos()
        win.dist_frame_slider.setRange(0, T - 1)
        win.dist_frame_slider.setValue(0)
        win.distance_coloc_results = {"channel_0": 0, "channel_1": 1, "threshold_distance_px": 2.0, "use_3d": False}
        win._draw_distance_overlay()
        assert win.dist_frame_label.text() == "Frame: 0/9"

        # Verify Visual & Verify Distance thumbnails sit side-by-side and checkboxes align vertically
        mean_crop = np.zeros((12 * 11, 11, 2), dtype=np.float32)
        for sa, attr, sub_idx in (
            (win.verify_visual_scroll_area, "verify_visual_checkboxes", 1),
            (win.verify_distance_scroll_area, "verify_distance_checkboxes", 3),
        ):
            win.coloc_subtabs.setCurrentIndex(sub_idx)
            win._create_verification_crops(sa, attr, mean_crop, 11, [True] * 12, (0, 1))
            qapp.processEvents()
            boxes = getattr(win, attr)
            assert len(boxes) == 12
            inner = sa.widget()
            xs = {chk.mapTo(inner, chk.rect().topLeft()).x() for chk in boxes}
            assert len(xs) == 1, f"Checkboxes not aligned vertically: {xs}"
            crop_labels = [lbl for lbl in inner.findChildren(QLabel) if lbl.pixmap() is not None and not lbl.pixmap().isNull()]
            assert len(crop_labels) == 24
            for row in range(12):
                l0, l1 = crop_labels[2 * row], crop_labels[2 * row + 1]
                assert l0.size() == l0.pixmap().size()
                assert l1.size() == l1.pixmap().size()
                gap = l1.mapTo(inner, l1.rect().topLeft()).x() - (l0.mapTo(inner, l0.rect().topLeft()).x() + l0.width())
                assert 0 <= gap <= 20, f"Crop thumbnails too far apart: gap={gap}px"


def test_display_and_tracking_auto_stretch_toggle_and_fixed_contrast(qapp):
    """Synced Auto-Stretch toggle is visual-only, defaults ON, locks movie-wide contrast when OFF, and never clips."""
    from PyQt5.QtWidgets import QPushButton

    rng = np.random.default_rng(11)
    T, Z, Y, X, C = 8, 1, 64, 64, 2
    img = np.zeros((T, Z, Y, X, C), dtype=np.float32)
    yy, xx = np.mgrid[0:Y, 0:X]
    # Synthetic decaying movie: frame 0 bright (~1000), frame 7 4x dimmer (~250)
    for t in range(T):
        decay = 0.25 + 0.75 * (1.0 - t / (T - 1))
        for ch, cy, cx in ((0, 32.0, 28.0), (1, 32.0, 36.0)):
            img[t, 0, :, :, ch] = (
                20.0 * decay
                + 1000.0 * decay * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 5.0 ** 2))
                + rng.normal(0.0, 2.0, size=(Y, X))
            ).clip(0.0, 65535.0)
    img_snapshot = img.copy()

    with _standalone_gui_window(qapp) as win:
        win.show()
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = T
        win.number_color_channels = C
        win.channel_names = ["Ch 0", "Ch 1"]
        win.current_channel = 0
        win.channelDisplayParams = {
            0: {"min_percentile": 1.0, "max_percentile": 99.9, "sigma": 0.0, "low_sigma": 0.0},
            1: {"min_percentile": 1.0, "max_percentile": 99.9, "sigma": 0.0, "low_sigma": 0.0},
        }
        win.update_tracking_sliders()

        b_disp = win.auto_stretch_display_button
        b_trk = win.auto_stretch_tracking_button
        assert b_disp.isCheckable() and b_trk.isCheckable()
        assert b_disp.isChecked() is True and b_trk.isChecked() is True
        assert win.display_auto_stretch is True

        # Syncing from Import -> Tracking and Tracking -> Import
        b_disp.setChecked(False)
        assert b_trk.isChecked() is False and win.display_auto_stretch is False
        b_trk.setChecked(True)
        assert b_disp.isChecked() is True and win.display_auto_stretch is True

        # 1. Auto-Stretch ON: dim frame 7 pumps up to ~same brightness as bright frame 0
        win.merged_mode = False
        win.current_frame = 0
        win.plot_image()
        disp_on_f0 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        win.current_frame = T - 1
        win.plot_image()
        disp_on_f7 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        assert float(np.mean(disp_on_f7)) > 0.85 * float(np.mean(disp_on_f0))

        # 2. Auto-Stretch OFF (Import single channel): frame 7 stays visibly dimmer than frame 0
        b_disp.setChecked(False)
        win.current_frame = 0
        win.plot_image()
        disp_off_f0 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        win.current_frame = T - 1
        win.plot_image()
        disp_off_f7 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        assert float(np.mean(disp_off_f7)) < 0.50 * float(np.mean(disp_off_f0))
        assert len(win._fixed_display_contrast_cache) >= 1

        # 3. Auto-Stretch OFF (Import merged RGB): frame 7 stays visibly dimmer than frame 0
        win.merged_mode = True
        win.current_frame = 0
        win.plot_image()
        m_off_f0 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        win.current_frame = T - 1
        win.plot_image()
        m_off_f7 = np.asarray(win._display_im_artist.get_array(), dtype=np.float32).copy()
        assert m_off_f0.ndim == 3 and m_off_f7.ndim == 3
        assert float(np.mean(m_off_f7)) < 0.50 * float(np.mean(m_off_f0))
        win.merged_mode = False

        # 4. Auto-Stretch OFF (Tracking tab): frame 7 stays visibly dimmer than frame 0
        win.current_frame = 0
        win.plot_tracking()
        trk_off_f0 = np.asarray(win._tracking_im.get_array(), dtype=np.float32).copy()
        win.current_frame = T - 1
        win.plot_tracking()
        trk_off_f7 = np.asarray(win._tracking_im.get_array(), dtype=np.float32).copy()
        assert float(np.mean(trk_off_f7)) < 0.50 * float(np.mean(trk_off_f0))

        # 5. Adjusting Min/Max Int and sigma while OFF updates display cleanly
        win.max_percentile_spinbox_tracking.setValue(95.0)
        qapp.processEvents()
        trk_adj_f7 = np.asarray(win._tracking_im.get_array(), dtype=np.float32).copy()
        assert float(np.mean(trk_adj_f7)) > float(np.mean(trk_off_f7))

        # Underlying image_stack is completely untouched (bit-exact)
        assert np.array_equal(win.image_stack, img_snapshot)

        # 6. Zero clipping on Import and Tracking tabs at 1200x800 and 1360x860
        for tab_idx, btn in ((0, b_disp), (4, b_trk)):
            win.tabs.setCurrentIndex(tab_idx)
            tab_w = win.tabs.widget(tab_idx)
            for w_px, h_px in ((1200, 800), (1360, 860)):
                win.resize(w_px, h_px)
                qapp.processEvents()
                g = btn.geometry()
                pos = btn.mapTo(tab_w, btn.rect().topLeft())
                assert pos.x() + g.width() <= tab_w.width() + 2
                assert g.width() >= btn.sizeHint().width() - 4

        # 7. reset_all_state() restores Auto-Stretch ON and clears cache
        win.reset_all_state()
        assert win.display_auto_stretch is True
        assert b_disp.isChecked() is True and b_trk.isChecked() is True
        assert len(win._fixed_display_contrast_cache) == 0


def test_import_channel_bar_70_30_split_and_time_background_buttons(qapp):
    """Time, Background, and Auto-Stretch sit compactly beside Merge/Ch i; Play is prominent; timestamps are borderless."""
    rng = np.random.default_rng(7)
    with _standalone_gui_window(qapp) as win:
        win.show()
        win.tabs.setCurrentIndex(0)
        qapp.processEvents()

        btn_time = win.display_time_button
        btn_bg = win.display_remove_bg_button
        btn_auto = win.auto_stretch_display_button
        btn_play = win.play_button_display
        cb_time = win.display_time_text_checkbox
        cb_bg = win.display_remove_background_checkbox
        merge_btn = win.merge_color_channels_button
        ch_box = win.display_channels_container
        ov_box = win.display_overlay_toggles_container

        assert btn_time.isVisible() and btn_bg.isVisible() and btn_auto.isVisible()
        assert btn_time.isCheckable() and btn_bg.isCheckable() and btn_auto.isCheckable()
        assert not btn_time.isChecked() and not btn_bg.isChecked() and btn_auto.isChecked()
        assert not cb_time.isChecked() and not cb_bg.isChecked()
        assert not cb_time.isVisible() and not cb_bg.isVisible()
        assert btn_time.property("buttonRole") != "danger"
        assert btn_bg.property("buttonRole") != "danger"
        assert btn_auto.property("buttonRole") != "danger"

        # Time, Background, and Auto-Stretch sit on the same row as Merge Channels
        tab_w = win.tabs.widget(0)
        merge_cy = merge_btn.mapTo(tab_w, merge_btn.rect().center()).y()
        for btn in (btn_time, btn_bg, btn_auto):
            assert abs(btn.mapTo(tab_w, btn.rect().center()).y() - merge_cy) <= 2

        # Play button is standalone & prominent on the slider row below
        play_tl = btn_play.mapTo(tab_w, btn_play.rect().topLeft())
        play_cy = play_tl.y() + btn_play.height() / 2.0
        lbl_tl = win.frame_label_display.mapTo(tab_w, win.frame_label_display.rect().topLeft())
        sldr_tl = win.time_slider_display.mapTo(tab_w, win.time_slider_display.rect().topLeft())
        assert play_cy > merge_cy + 15
        assert btn_play.width() >= 90
        assert play_tl.x() >= lbl_tl.x() + win.frame_label_display.width()
        assert play_tl.x() >= sldr_tl.x() + win.time_slider_display.width()

        # Reclaimed footer height and vertical alignment preserved
        assert win.import_canvas_footer.height() <= 38
        assert abs(win.import_range_bar.geometry().center().y() - win.import_export_card.geometry().center().y()) <= 1

        # Resolution-aware timestamp formatting (no trailing .0 for integer-second intervals)
        assert win._format_time_interval(240.0, 60.0) == "240 s"
        assert win._format_time_interval(1620.0, 60.0) == "1620 s"
        assert win._format_time_interval(10.0, 10.0) == "10 s"
        assert win._format_time_interval(2.0, 1.0) == "2 s"
        assert win._format_time_interval(0.0, 1.0) == "0 s"
        assert win._format_time_interval(0.5, 0.5) == "0.5 s"
        assert win._format_time_interval(1.0, 0.5) == "1.0 s"
        assert win._format_time_interval(1.5, 1.5) == "1.5 s"
        assert win._format_time_interval(0.25, 0.25) == "0.25 s"
        assert win._format_time_interval(0.05, 0.05) == "0.05 s"
        assert win._format_time_interval(0.005, 0.005) == "5 ms"
        assert win._format_time_interval(0.0005, 0.0005) == "500 µs"

        # Bidirectional sync + immediate canvas refresh + borderless timestamp bbox
        img = rng.integers(50, 500, size=(3, 1, 64, 64, 2), dtype=np.uint16)
        mask = np.zeros((64, 64), dtype=np.int32)
        mask[16:48, 16:48] = 1
        win.image_stack = img
        win.source_image_stack = img
        win.total_frames = 3
        win.number_color_channels = 2
        win.time_interval_value = 60.0
        win.current_frame = 2
        win.current_channel = 0
        win.merged_mode = False
        win.segmentation_mask = mask
        win._active_mask_source = "segmentation"
        win.plot_image()
        assert getattr(win, "_display_time_artist", None) is None

        btn_time.click()
        qapp.processEvents()
        assert cb_time.isChecked() is True
        ts_artist = getattr(win, "_display_time_artist", None)
        assert ts_artist is not None
        assert ts_artist.get_text() == "120 s"
        assert ts_artist.get_bbox_patch().get_edgecolor()[3] == 0.0

        # Tracking tab timestamp also has no border edge
        win.tracking_time_text_checkbox.setChecked(True)
        win.plot_tracking()
        trk_ts = [t for t in win.ax_tracking.texts if t.get_text() == "120 s"]
        assert len(trk_ts) == 1
        assert trk_ts[0].get_bbox_patch().get_edgecolor()[3] == 0.0
        win.tracking_time_text_checkbox.setChecked(False)

        cb_time.setChecked(False)
        qapp.processEvents()
        assert btn_time.isChecked() is False
        assert getattr(win, "_display_time_artist", None) is None

        btn_bg.click()
        qapp.processEvents()
        assert cb_bg.isChecked() is True
        arr_masked = np.asarray(win._display_im_artist.get_array(), dtype=np.float32)
        assert float(arr_masked[mask == 0].max()) == 0.0

        cb_bg.setChecked(False)
        qapp.processEvents()
        assert btn_bg.isChecked() is False
        arr_unmasked = np.asarray(win._display_im_artist.get_array(), dtype=np.float32)
        assert float(arr_unmasked[mask == 0].max()) > 0.0

        # Compact right toggle group, compact Merge, expanding Ch i, zero cutoff, zero overlap across 0/1/2/4/6 channels
        for n_ch in (0, 1, 2, 4, 6):
            win.number_color_channels = n_ch
            win.create_channel_buttons()
            for w_px, h_px in ((1200, 800), (1360, 860)):
                win.resize(w_px, h_px)
                qapp.processEvents()
                assert ov_box.width() <= ov_box.sizeHint().width() + 4, (
                    f"ov_box expanded beyond content: {ov_box.width()} > {ov_box.sizeHint().width()}"
                )
                assert ch_box.width() > ov_box.width()
                if n_ch in (1, 2, 4):
                    assert merge_btn.width() <= merge_btn.sizeHint().width() + 8, (
                        f"Merge expanded beyond content: {merge_btn.width()} > {merge_btn.sizeHint().width()}"
                    )
                if n_ch == 2:
                    for ch_btn in win.channel_buttons_display:
                        assert ch_btn.width() > ch_btn.sizeHint().width(), (
                            f"{ch_btn.text()} ({ch_btn.width()}) should expand beyond its sizeHint ({ch_btn.sizeHint().width()})"
                        )
                        if merge_btn.sizeHint().width() <= 145:
                            assert ch_btn.width() > merge_btn.width(), (
                                f"{ch_btn.text()} ({ch_btn.width()}) should be wider than Merge ({merge_btn.width()})"
                            )

                row_buttons = [merge_btn, *win.channel_buttons_display, btn_time, btn_bg, btn_auto]
                rects = []
                for b in row_buttons:
                    g = b.geometry()
                    tl = b.mapTo(tab_w, b.rect().topLeft())
                    assert tl.x() + g.width() <= tab_w.width() + 2, f"{b.text()!r} exits tab ({w_px}x{h_px})"
                    assert g.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 12, (
                        f"{b.text()!r} text clipped: {g.width()}px"
                    )
                    assert g.width() >= b.sizeHint().width() - 2, (
                        f"{b.text()!r} narrower than sizeHint: {g.width()} < {b.sizeHint().width()}"
                    )
                    rects.append((b.text(), tl.x(), tl.y(), tl.x() + g.width(), tl.y() + g.height()))
                for i in range(len(rects)):
                    for j in range(i + 1, len(rects)):
                        n1, x1a, y1a, x1b, y1b = rects[i]
                        n2, x2a, y2a, x2b, y2b = rects[j]
                        assert not (x1a < x2b and x2a < x1b and y1a < y2b and y2a < y1b), (
                            f"Overlap between {n1!r} and {n2!r} (n_ch={n_ch} {w_px}x{h_px})"
                        )


def test_segmentation_max_proj_and_show_mask_buttons_and_propagation(design_window, qapp):
    """Segmentation Max Projection and Show Mask toggle pills are styled, unclipped, synced, and non-destructive."""
    win = design_window
    seg_tab = win.segmentation_tab
    win.tabs.setCurrentWidget(seg_tab)

    btn_mp = win.seg_max_proj_button
    btn_mask = win.seg_show_mask_button
    cb_mp = win.use_max_proj_checkbox
    exp_img = win.export_segmentation_image_button
    exp_mask = win.export_mask_button

    # Defaults, visibility, role styling (secondary -> violet :checked highlight)
    assert not hasattr(win, "toolbar_segmentation")
    assert not hasattr(win, "compact_canvas_toolbars")
    assert cb_mp.isHidden() is True
    assert not hasattr(win, "max_proj_status_label")
    assert btn_mp.isCheckable() is True and btn_mp.isChecked() is True
    assert btn_mask.isCheckable() is True and btn_mask.isChecked() is True
    assert cb_mp.isChecked() is True
    assert win.use_max_proj_for_segmentation is True
    assert win.segmentation_show_mask is True
    assert btn_mp.property("buttonRole") != "danger"
    assert btn_mask.property("buttonRole") != "danger"

    # Build a synthetic multi-frame/multi-Z stack where T+Z max != frame 0 Z=0
    t_dim, z_dim, h, w, c_dim = 3, 2, 64, 64, 1
    img = np.full((t_dim, z_dim, h, w, c_dim), 10, dtype=np.uint16)
    img[0, 0, 16:48, 16:48, 0] = 200
    img[2, 1, 8:20, 8:20, 0] = 900  # bright feature only visible in max projection
    cyto_mask = np.zeros((h, w), dtype=np.int32)
    cyto_mask[16:48, 16:48] = 1
    nuc_mask = np.zeros((h, w), dtype=np.int32)
    nuc_mask[24:40, 24:40] = 1

    win.image_stack = img
    win.source_image_stack = img
    win.registered_image = None
    win.corrected_image = None
    win.total_frames = t_dim
    win.number_color_channels = c_dim
    win.segmentation_current_channel = 0
    win.segmentation_current_frame = 0
    win.segmentation_current_z = 0
    win.segmentation_maxproj = None
    win.segmentation_mask = cyto_mask.copy()
    win.segmentation_mode = "watershed"
    win.cellpose_masks_cyto = None
    win.cellpose_masks_nuc = None
    win.reset_segmentation_z_slider()
    win.segmentation_current_z = 0

    # Geometry & non-overlap at 1200x800 and 1360x860:
    # - Wider left canvas (>= 680px at 1200x800)
    # - Single bottom-left row: ~75% channels/slider/Play, ~25% Export Image/Export Mask
    # - Large equal-width right-panel toggles directly below Watershed Size Adjust
    win.segmentation_method_tabs.setCurrentIndex(0)
    play_btn = win.play_button_segmentation
    play_box = win.seg_playback_container
    exp_box = win.seg_export_container
    for w_px, h_px in ((1200, 800), (1360, 860)):
        win.resize(w_px, h_px)
        qapp.processEvents()
        if w_px == 1200:
            assert win.canvas_segmentation.width() >= 680, (
                f"Expected expanded left canvas >= 680px at 1200x800, got {win.canvas_segmentation.width()}px"
            )
        play_y = play_btn.mapTo(seg_tab, play_btn.rect().topLeft()).y()
        exp_img_y = exp_img.mapTo(seg_tab, exp_img.rect().topLeft()).y()
        exp_mask_y = exp_mask.mapTo(seg_tab, exp_mask.rect().topLeft()).y()
        assert abs(play_y - exp_img_y) <= 6 and abs(play_y - exp_mask_y) <= 6, (
            f"Play and Export buttons should share the same row: y=({play_y}, {exp_img_y}, {exp_mask_y})"
        )
        total_row_w = play_box.width() + exp_box.width()
        playback_share = play_box.width() / float(total_row_w)
        assert 0.68 <= playback_share <= 0.80, (
            f"Expected ~75%/25% split, got playback={play_box.width()}px ({playback_share:.1%}) "
            f"export={exp_box.width()}px"
        )
        canvas_right = (
            win.canvas_segmentation.mapTo(seg_tab, win.canvas_segmentation.rect().topRight()).x()
        )
        size_bottom = (
            win.watershed_size_slider.mapTo(seg_tab, win.watershed_size_slider.rect().bottomLeft()).y()
        )
        for b in (btn_mp, btn_mask):
            g = b.geometry()
            tl = b.mapTo(seg_tab, b.rect().topLeft())
            gap_y = tl.y() - size_bottom
            assert 0 <= gap_y <= 40, (
                f"{b.text()!r} should sit directly under Size Adjust (gap={gap_y}px, {w_px}x{h_px})"
            )
            assert tl.x() > canvas_right, f"{b.text()!r} should be in right panel ({tl.x()} <= {canvas_right})"
            assert g.height() >= 34, f"{b.text()!r} height too small: {g.height()}px"
            assert g.width() >= 130, f"{b.text()!r} width too small: {g.width()}px"
            assert tl.x() + g.width() <= seg_tab.width() + 2, f"{b.text()!r} exits tab ({w_px}x{h_px})"
            assert g.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 12, (
                f"{b.text()!r} text clipped: {g.width()}px"
            )
        assert abs(btn_mp.width() - btn_mask.width()) <= 2, (
            f"Toggle widths mismatch: {btn_mp.width()} vs {btn_mask.width()}"
        )

        # Non-overlap across channel, playback, export, and toggle buttons
        rects = []
        for b in (*win.segmentation_channel_buttons, play_btn, exp_img, exp_mask, btn_mp, btn_mask):
            g = b.geometry()
            tl = b.mapTo(seg_tab, b.rect().topLeft())
            assert tl.x() + g.width() <= seg_tab.width() + 2, f"{b.text()!r} exits tab ({w_px}x{h_px})"
            assert g.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 12, (
                f"{b.text()!r} text clipped: {g.width()}px"
            )
            rects.append((b.text(), tl.x(), tl.y(), tl.x() + g.width(), tl.y() + g.height()))
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                n1, x1a, y1a, x1b, y1b = rects[i]
                n2, x2a, y2a, x2b, y2b = rects[j]
                assert not (x1a < x2b and x2a < x1b and y1a < y2b and y2a < y1b), (
                    f"Overlap between {n1!r} and {n2!r} ({w_px}x{h_px})"
                )

    # Right-panel toggles stay visible across all 5 segmentation sub-tabs
    for sub_idx in range(5):
        win.segmentation_method_tabs.setCurrentIndex(sub_idx)
        qapp.processEvents()
        assert btn_mp.isVisible() is True, f"Max Projection hidden on sub-tab {sub_idx}"
        assert btn_mask.isVisible() is True, f"Show Mask hidden on sub-tab {sub_idx}"
    win.segmentation_method_tabs.setCurrentIndex(0)
    win.segmentation_mask = cyto_mask.copy()
    win.segmentation_mode = "watershed"
    win.edit_mode_active = False

    # Show Mask hides/restores overlay on Watershed without touching mask array or export
    win.segmentation_method_tabs.setCurrentIndex(0)
    win.plot_segmentation()
    assert len(win.ax_segmentation.images) == 2
    btn_mask.click()
    qapp.processEvents()
    assert win.segmentation_show_mask is False
    assert len(win.ax_segmentation.images) == 1
    assert np.array_equal(win.segmentation_mask, cyto_mask)
    collected = win._collect_masks_for_export()
    assert collected is not None and len(collected) > 0
    btn_mask.click()
    qapp.processEvents()
    assert win.segmentation_show_mask is True
    assert len(win.ax_segmentation.images) == 2

    # Cellpose/Import sub-tab respects BOTH Show Mask and Max Projection
    win.segmentation_mask = None
    win.cellpose_masks_cyto = cyto_mask.copy()
    win.cellpose_masks_nuc = nuc_mask.copy()
    win.segmentation_method_tabs.setCurrentIndex(1)
    win.plot_cellpose_results()
    assert len(win.ax_segmentation.collections) >= 1 or len(win.ax_segmentation.texts) >= 1
    maxproj_img = np.asarray(win.ax_segmentation.images[0].get_array(), dtype=np.float32)

    btn_mask.click()
    qapp.processEvents()
    assert len(win.ax_segmentation.collections) == 0
    assert len(win.ax_segmentation.texts) == 0
    assert np.array_equal(win.cellpose_masks_cyto, cyto_mask)
    assert np.array_equal(win.cellpose_masks_nuc, nuc_mask)
    btn_mask.click()
    qapp.processEvents()

    # Toggling Max Projection button updates hidden checkbox, sliders, and Cellpose canvas
    btn_mp.click()
    qapp.processEvents()
    assert cb_mp.isChecked() is False
    assert win.use_max_proj_for_segmentation is False
    assert win.segmentation_time_slider.isEnabled() is True
    assert win.segmentation_z_slider.isEnabled() is True
    single_img = np.asarray(win.ax_segmentation.images[0].get_array(), dtype=np.float32)
    assert not np.allclose(maxproj_img, single_img)

    # Reverse sync from hidden checkbox back to button
    cb_mp.setChecked(True)
    qapp.processEvents()
    assert btn_mp.isChecked() is True
    assert win.segmentation_time_slider.isEnabled() is False
    assert win.segmentation_z_slider.isEnabled() is False

    # Edit sub-tab respects Show Mask
    win.edit_mode_active = True
    win.edit_working_mask = cyto_mask.copy()
    win.segmentation_method_tabs.setCurrentIndex(4)
    win.plot_edit_mode()
    assert len(win.ax_segmentation.images) == 2
    btn_mask.click()
    qapp.processEvents()
    assert len(win.ax_segmentation.images) == 1
    assert np.array_equal(win.edit_working_mask, cyto_mask)

    # Reset restores both buttons to ON
    win.reset_segmentation_tab()
    assert win.use_max_proj_for_segmentation is True
    assert win.segmentation_show_mask is True
    assert btn_mp.isChecked() is True
    assert btn_mask.isChecked() is True
    assert cb_mp.isChecked() is True


def test_colocalization_visual_control_bar_compact_and_method_switching(design_window, qapp):
    """Colocalization Visual uses one compact card without QGroupBoxes, switching only the active threshold."""
    from PyQt5.QtWidgets import QPushButton

    win = design_window
    win.tabs.setCurrentWidget(win.colocalization_tab)
    win.coloc_subtabs.setCurrentIndex(0)
    bar = win.coloc_visual_control_bar

    assert bar.findChildren(QGroupBox) == []
    assert not hasattr(win, "toolbar_colocalization")
    assert not hasattr(win, "compact_canvas_toolbars")
    assert win.colocalization_tracking_channel_combo.minimumWidth() >= 150

    # Method radio buttons switch both stack page and enabled state
    win.method_ml_radio.setChecked(True)
    qapp.processEvents()
    assert win.coloc_threshold_stack.currentIndex() == 0
    assert win.ml_threshold_input.isEnabled() is True
    assert win.snr_threshold_input.isEnabled() is False

    win.method_intensity_radio.setChecked(True)
    qapp.processEvents()
    assert win.coloc_threshold_stack.currentIndex() == 1
    assert win.ml_threshold_input.isEnabled() is False
    assert win.snr_threshold_input.isEnabled() is True

    win.method_ml_radio.setChecked(True)
    qapp.processEvents()

    # Compact height, containment, non-overlap, and no clipped text across themes and sizes
    for dark in (True, False):
        win.applyTheme(dark)
        for w_px, h_px in ((1200, 800), (1360, 860)):
            win.resize(w_px, h_px)
            qapp.processEvents()
            assert bar.height() <= 112, f"Control bar too tall: {bar.height()}px (dark={dark}, {w_px}x{h_px})"
            visible_widgets = [
                win.colocalization_tracking_channel_combo,
                win.coloc_cell_combo,
                win.channel_combo_box_1,
                win.channel_combo_box_2,
                win.method_ml_radio,
                win.method_intensity_radio,
                win.ml_threshold_input,
                win.columns_spinbox,
                win.compute_colocalization_button,
            ]
            rects = []
            for w in visible_widgets:
                g = w.geometry()
                tl = w.mapTo(bar, w.rect().topLeft())
                assert tl.x() >= 0 and tl.y() >= 0, f"{w} outside bar left/top ({w_px}x{h_px})"
                assert tl.x() + g.width() <= bar.width() + 2, f"{w} exits bar right ({w_px}x{h_px})"
                assert tl.y() + g.height() <= bar.height() + 2, f"{w} exits bar bottom ({w_px}x{h_px})"
                if isinstance(w, QPushButton):
                    assert g.width() >= w.fontMetrics().horizontalAdvance(w.text()) + 12
                rects.append((repr(w), tl.x(), tl.y(), tl.x() + g.width(), tl.y() + g.height()))
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    n1, x1a, y1a, x1b, y1b = rects[i]
                    n2, x2a, y2a, x2b, y2b = rects[j]
                    assert not (x1a < x2b and x2a < x1b and y1a < y2b and y2a < y1b), (
                        f"Overlap between {n1} and {n2} (dark={dark}, {w_px}x{h_px})"
                    )


def test_no_canvas_toolbars_and_clean_tab_layouts(design_window, qapp):
    """Zero Reset/Pan/Zoom/Save toolbars exist across all tabs, with clean card layouts."""
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
    import microlive.gui.app as app_mod

    win = design_window
    assert not hasattr(app_mod, "CompactCanvasToolbar")
    assert not hasattr(win, "compact_canvas_toolbars")
    assert win.findChildren(NavigationToolbar2QT) == []

    for dark in (True, False):
        win.applyTheme(dark)
        win.resize(1200, 800)

        # Correlation: unified top bar with no QGroupBoxes
        win.tabs.setCurrentWidget(win.correlation_tab)
        qapp.processEvents()
        assert win.corr_top_control_bar.findChildren(QGroupBox) == []
        assert win.corr_top_control_bar.height() <= 64

        # Colocalization Distance: unified top bar with no QGroupBoxes
        win.tabs.setCurrentWidget(win.colocalization_tab)
        win.coloc_subtabs.setCurrentIndex(2)
        qapp.processEvents()
        assert win.coloc_distance_control_bar.findChildren(QGroupBox) == []

        # Visualization: right-panel QGroupBox cards & Play/Export on the same row
        win.tabs.setCurrentWidget(win.tracking_visualization_tab)
        qapp.processEvents()
        groups = win.tracking_visualization_tab.findChildren(QGroupBox)
        titles = {g.title() for g in groups}
        assert {"Trajectory Display", "Particle Selection", "Display && Playback", "Trajectory Stats"}.issubset(titles)
        play_y = win.play_button_tracking_vis.mapTo(win.tracking_visualization_tab, win.play_button_tracking_vis.rect().topLeft()).y()
        exp_y = win.export_tracking_vis_image_button.mapTo(win.tracking_visualization_tab, win.export_tracking_vis_image_button.rect().topLeft()).y()
        assert abs(play_y - exp_y) <= 6


def test_tracking_tab_intensity_sliders_threshold_controls_and_compact_layout(design_window, qapp):
    """Tracking provides synced Min/Max sliders + Reset, +/- & exact threshold spinbox, and a compact layout."""
    win = design_window
    rng = np.random.default_rng(7)
    img = rng.poisson(20.0, size=(3, 1, 64, 64, 2)).astype(np.uint16)
    img[:, 0, 20:44, 20:44, 0] += 180
    img[:, 0, 30:34, 30:34, 0] += 900
    win.image_stack = img
    win.source_image_stack = img
    win.registered_image = None
    win.corrected_image = None
    win.total_frames = 3
    win.number_color_channels = 2
    win.current_channel = 0
    win.current_frame = 0
    win.create_channel_buttons()
    win.tabs.setCurrentWidget(win.tracking_tab)
    win.update_threshold_histogram()
    qapp.processEvents()

    # 1. Display intensity Min/Max sliders stay bidirectionally synced with spinboxes + Reset
    win.min_percentile_slider_tracking.setValue(125)  # 12.5%
    qapp.processEvents()
    assert win.min_percentile_spinbox_tracking.value() == pytest.approx(12.5)
    win.max_percentile_slider_tracking.setValue(1950)  # 97.5%
    qapp.processEvents()
    assert win.max_percentile_spinbox_tracking.value() == pytest.approx(97.5)
    win.min_percentile_spinbox_tracking.setValue(5.0)
    win.max_percentile_spinbox_tracking.setValue(99.0)
    qapp.processEvents()
    assert win.min_percentile_slider_tracking.value() == 50
    assert win.max_percentile_slider_tracking.value() == 1980
    win.tracking_reset_contrast_btn.click()
    qapp.processEvents()
    assert win.min_percentile_spinbox_tracking.value() == pytest.approx(0.1)
    assert win.max_percentile_spinbox_tracking.value() == pytest.approx(99.95)

    # 2. Exact threshold spinbox and -/+ step buttons update slider, state, and readout
    with patch.object(win, "detect_spots_in_current_frame"):
        win.threshold_value_spinbox.setValue(120.0)
        qapp.processEvents()
        assert win.user_selected_threshold == pytest.approx(120.0)
        assert win.threshold_slider.value() > 0
        assert "120" in win.threshold_value_label.text()

        prev_val = win.threshold_slider.value()
        win.threshold_step_up_btn.click()
        qapp.processEvents()
        assert win.threshold_slider.value() > prev_val
        stepped_up = win.threshold_slider.value()
        win.threshold_step_down_btn.click()
        qapp.processEvents()
        assert win.threshold_slider.value() < stepped_up

    # Reset clears spinbox to '--' sentinel without emitting slider signals
    emitted = []
    win.threshold_slider.valueChanged.connect(emitted.append)
    try:
        win.reset_tracking_tab()
    finally:
        win.threshold_slider.valueChanged.disconnect(emitted.append)
    assert emitted == []
    assert win.threshold_value_spinbox.text() == "--"

    # 3. Compact right panel and unclipped controls across Dark & Light themes at 1200x800
    for dark in (True, False):
        win.applyTheme(dark)
        win.resize(1200, 800)
        qapp.processEvents()
        for obj_name in (
            "trackingSourceGroup",
            "trackingThresholdGroup",
            "trackingActionGroup",
            "trackingParametersGroup",
        ):
            grp = win.findChild(QGroupBox, obj_name)
            assert grp is not None and grp.title() == ""
        titles = {g.title() for g in win.tracking_tab.findChildren(QGroupBox)}
        assert "Tracked Channels" in titles
        assert "Options && Controls" in titles
        bar = win.tracking_intensity_bar
        assert bar.height() <= 52
        hint_h = win.tracking_right_container.sizeHint().height()
        view_h = win.tracking_right_scroll.viewport().height()
        assert hint_h <= 760, f"Right panel regressed taller: {hint_h}px (view={view_h}px)"
        # Left-panel row order: Overlay bar (with Auto-Stretch) -> Min/Max bar -> Playback/Channels -> Export bar
        ov_y = win.tracking_overlay_bar.mapTo(win.tracking_tab, win.tracking_overlay_bar.rect().topLeft()).y()
        bar_y = bar.mapTo(win.tracking_tab, bar.rect().topLeft()).y()
        play_y = win.play_button_tracking.mapTo(win.tracking_tab, win.play_button_tracking.rect().topLeft()).y()
        exp_y = win.export_data_button.mapTo(win.tracking_tab, win.export_data_button.rect().topLeft()).y()
        assert ov_y < bar_y < play_y < exp_y, f"Unexpected Tracking row order: y=({ov_y}, {bar_y}, {play_y}, {exp_y})"

        ch0_y = win.channel_buttons_tracking[0].mapTo(win.tracking_tab, win.channel_buttons_tracking[0].rect().topLeft()).y()
        assert abs(play_y - ch0_y) <= 6

        overlay_buttons = [
            win.tracking_spots_button,
            win.tracking_trajectories_button,
            win.tracking_masks_button,
            win.tracking_all_channels_button,
            win.tracking_remove_bg_button,
            win.auto_stretch_tracking_button,
            win.tracking_labels_button,
        ]
        ov_bar = win.tracking_overlay_bar
        ov_rects = [
            (b, b.mapTo(ov_bar, b.rect().topLeft()), b.width())
            for b in overlay_buttons
        ]
        first_y = ov_rects[0][1].y()
        for btn, tl, w in ov_rects:
            assert abs(tl.y() - first_y) <= 6, f"Overlay button {btn.text()!r} misaligned vertically"
            assert tl.x() >= 0 and tl.x() + w <= ov_bar.width() + 2, f"{btn.text()!r} escapes overlay bar"
        for (b1, tl1, w1), (b2, tl2, _w2) in zip(ov_rects, ov_rects[1:]):
            gap = tl2.x() - (tl1.x() + w1)
            assert gap >= 0, f"Overlay buttons {b1.text()!r} and {b2.text()!r} overlap by {-gap}px"
            assert gap <= 24, f"Unexpected large gap ({gap}px) between {b1.text()!r} and {b2.text()!r}"
        total_span = (ov_rects[-1][1].x() + ov_rects[-1][2]) - ov_rects[0][1].x()
        assert total_span >= int(ov_bar.width() * 0.88), (
            f"Overlay buttons span only {total_span}px of {ov_bar.width()}px"
        )
        labels_btn = win.tracking_labels_button
        assert labels_btn.property("popupButton") is True
        assert labels_btn.text().startswith("Labels")
        assert "▾" not in labels_btn.text()
        assert labels_btn.width() >= labels_btn.fontMetrics().horizontalAdvance("Labels (4)") + 24


def test_sequential_dataset_switch_zero_cross_contamination(qapp, tmp_path):
    """XC-01..XC-07: Switching datasets clears all prior state, toggles, caches, and exports."""
    import tifffile
    from microlive.gui.app import GUI
    from microlive.gui.e2e_verify import (
        _DialogController,
        _find_button_by_text,
        _patched_qt_dialogs,
        _pump_events,
        _write_synthetic_2cell_fixture,
    )

    synth_a, cyto_a, nuc_a, _ = _write_synthetic_2cell_fixture(tmp_path / "ds_a")
    rng = np.random.default_rng(77)
    movie_b = np.clip(rng.normal(110.0, 9.0, size=(8, 1, 1, 128, 128)), 0, 65535).astype(np.uint16)
    synth_b = tmp_path / "ds_b_single_channel.ome.tif"
    tifffile.imwrite(
        synth_b,
        movie_b,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.13,
            "PhysicalSizeY": 0.13,
            "TimeIncrement": 1.0,
        },
    )

    controller = _DialogController()
    win = GUI()
    try:
        with _patched_qt_dialogs(controller):
            win.resize(1360, 860)
            win.show()
            _pump_events(qapp, 3)

            # Open Dataset A and Dataset B together in the tree
            controller.open_files_queue.append([str(synth_a), str(synth_b)])
            win.open_button.click()
            _pump_events(qapp, 5)
            item_a = win.image_tree.topLevelItem(0)
            item_b = win.image_tree.topLevelItem(1)
            win.image_tree.setCurrentItem(item_a)
            _pump_events(qapp, 4)

            # Tab 0 toggles ON
            win.display_time_button.click()
            win.display_remove_bg_button.click()
            win.display_zoom_roi = (10.0, 80.0, 10.0, 80.0)

            # Tab 1 registration + ROI status
            win.tabs.setCurrentIndex(1)
            win.registration_roi = (20, 140, 20, 140)
            win.perform_registration_btn.click()
            _pump_events(qapp, 4)
            assert win.registered_image is not None

            # Tab 2 imported masks (non-contiguous labels {1, 5})
            win.tabs.setCurrentIndex(2)
            win.segmentation_method_tabs.setCurrentIndex(3)
            controller.open_file_queue.append(str(cyto_a))
            win.btn_import_cyto_mask.click()
            _pump_events(qapp, 2)
            controller.open_file_queue.append(str(nuc_a))
            win.btn_import_nuc_mask.click()
            _pump_events(qapp, 2)

            # Tab 3 photobleaching
            win.tabs.setCurrentIndex(3)
            win.run_photobleaching_button.click()
            _pump_events(qapp, 4)

            # Tab 4 tracking Ch0 & Ch1 with Random Spots + overlays/labels ON
            win.tabs.setCurrentIndex(4)
            win.random_mode_enabled = True
            win.min_length_input.setValue(4)
            win.min_length_trajectory = 4
            for ch in (0, 1):
                win.channel_buttons_tracking[ch].click()
                _pump_events(qapp, 2)
                win.auto_threshold_btn.click()
                _pump_events(qapp, 2)
                win.tracking_button.click()
                _pump_events(qapp, 5)
            assert not win.df_tracking.empty
            assert not win.df_random_spots.empty
            win.show_trajectories_checkbox.setChecked(True)
            win.tracking_show_all_channels_checkbox.setChecked(True)
            win.tracking_remove_background_checkbox.setChecked(True)
            win.show_particle_id_checkbox.setChecked(True)
            win.tracking_time_text_checkbox.setChecked(True)

            # Tabs 5, 7, 8, 9, 10, 11 populated (verify Time Course keeps tracked-channel combo intact across repeated plots)
            win.tabs.setCurrentIndex(5)
            win.calculate_msd_button.click()
            _pump_events(qapp, 4)
            win.tabs.setCurrentIndex(7)
            tc_ch_before = win.time_course_tracking_channel_combo.currentText()
            win.plot_time_course_button.click()
            _pump_events(qapp, 3)
            assert win.time_course_tracking_channel_combo.currentText() == tc_ch_before
            win.plot_time_course_button.click()
            _pump_events(qapp, 3)
            assert win.time_course_tracking_channel_combo.currentText() == tc_ch_before
            win.tabs.setCurrentIndex(8)
            win.compute_correlations_button.click()
            _pump_events(qapp, 4)
            win.tabs.setCurrentIndex(9)
            win.coloc_subtabs.setCurrentIndex(0)
            win.compute_colocalization_button.click()
            _pump_events(qapp, 5)
            win.coloc_subtabs.setCurrentIndex(1)
            win.verify_visual_populate_button.click()
            _pump_events(qapp, 2)
            win.coloc_subtabs.setCurrentIndex(2)
            win.dist_run_button.click()
            _pump_events(qapp, 4)
            win.coloc_subtabs.setCurrentIndex(3)
            win.verify_distance_populate_button.click()
            _pump_events(qapp, 2)
            win.tabs.setCurrentIndex(10)
            win.select_all_particles_btn.click()
            _pump_events(qapp, 3)
            win.tabs.setCurrentIndex(11)
            win.user_comment_textedit.setPlainText("DATASET_A_SECRET_NOTE")

            # Switch to unanalyzed single-channel Dataset B via tree
            win.tabs.setCurrentIndex(0)
            win.image_tree.setCurrentItem(item_b)
            _pump_events(qapp, 5)

            # XC-01 & XC-02: random spots, thresholds, channels, manual image name
            assert win.df_random_spots.empty
            assert win.df_tracking.empty
            assert win.multi_channel_random_data == {}
            assert win.multi_channel_tracking_data == {}
            assert win.threshold_spot_detection is None
            assert win.user_selected_threshold is None
            assert win.channels_spots == [0]
            assert win.channels_cytosol == [0]
            assert win.channels_nucleus == [None]
            assert win.manual_current_image_name is None

            # XC-03: no silent Watershed auto-run on switch + clean mask status labels
            assert win.segmentation_mask is None
            assert win.cellpose_masks_cyto is None
            assert win.cellpose_masks_nuc is None
            assert win.masks_imported is False
            assert win._active_mask_source == "none"
            assert win.segmentation_mode == "None"
            assert win.segmentation_maxproj is None or np.array_equal(
                win.segmentation_maxproj, np.max(win.image_stack, axis=(0, 1))
            )
            assert "Loaded" not in win.label_cyto_mask_status.text()
            assert "Loaded" not in win.label_nuc_mask_status.text()
            assert win.edit_mask_info_label.text() == "No mask selected"

            # XC-04: manual verification caches & hover inset cleared
            assert win.colocalization_results is None
            assert win.distance_coloc_results is None
            assert win._verify_visual_sorted is False
            assert win._verify_visual_particle_ids is None
            assert win.verify_distance_values is None
            assert win._verify_distance_particle_ids is None
            assert getattr(win, "ax_inset", None) is None
            assert getattr(win, "rect_zoom", None) is None

            # XC-05: downstream selectors & trajectory stats cleared
            assert "No tracked" in win.correlation_tracking_channel_combo.currentText()
            assert "No tracked" in win.time_course_tracking_channel_combo.currentText()
            assert "No tracked" in win.distribution_tracking_channel_combo.currentText()
            assert win.vis_cell_filter_combo.count() == 1
            assert win.trajectory_stats_label.text() == "Select a trajectory"

            # XC-06: registration status & ROI labels reset
            assert win.registered_image is None
            assert win.registration_roi is None
            assert "Not Selected" in win.roi_status_label.text()
            assert win.registration_status_label.text() == ""

            # XC-07: Display & Tracking overlay toggles and Labels badge reset
            assert not win.display_time_text_checkbox.isChecked()
            assert not win.display_remove_background_checkbox.isChecked()
            assert not win.display_time_button.isChecked()
            assert not win.display_remove_bg_button.isChecked()
            assert win.display_auto_stretch is True
            assert not win.show_trajectories_checkbox.isChecked()
            assert not win.tracking_show_all_channels_checkbox.isChecked()
            assert not win.tracking_remove_background_checkbox.isChecked()
            assert not win.show_cluster_size_checkbox.isChecked()
            assert not win.show_intensity_checkbox.isChecked()
            assert not win.show_particle_id_checkbox.isChecked()
            assert not win.tracking_time_text_checkbox.isChecked()
            assert not win.tracking_labels_button.isChecked()
            assert win.tracking_labels_button.text() == "Labels"
            assert win.user_comment_textedit.toPlainText() == ""

            # Batch export unanalyzed Dataset B -> zero contaminated files or metadata
            exp_b = tmp_path / "exp_b"
            exp_b.mkdir()
            win.tabs.setCurrentIndex(11)
            _find_button_by_text(win.tabs.widget(11), "Select all").click()
            _pump_events(qapp, 2)
            controller.existing_dir_queue.append(str(exp_b))
            _find_button_by_text(win.tabs.widget(11), "Export selected items").click()
            _pump_events(qapp, 5)
            exported_names = {p.name for p in exp_b.rglob("*") if p.is_file()}
            assert not any(n.startswith("random_location_spots_") for n in exported_names)
            assert not any(n.startswith("tracking_") for n in exported_names)
            assert not any(n.startswith("mask_") for n in exported_names)
            meta_files = list(exp_b.rglob("Metadata_*.txt"))
            assert len(meta_files) == 1
            meta_txt = meta_files[0].read_text(encoding="utf-8", errors="replace")
            assert "DATASET_A_SECRET_NOTE" not in meta_txt
            assert "Active Mask Source...................... none" in meta_txt
            assert "Mask Available.......................... No" in meta_txt
            comments_files = list(exp_b.rglob("user_comments_*.txt"))
            assert comments_files and "DATASET_A_SECRET_NOTE" not in comments_files[0].read_text(encoding="utf-8")
    finally:
        win.close()
        _pump_events(qapp, 2)


def test_mixed_format_library_dedup_selection_and_close_isolation(qapp, tmp_path, monkeypatch):
    """Verify mixed LIF/TIF dedup, single-load focus, metadata clearing, T=1 xlim, and close isolation."""
    import warnings
    import tifffile
    import microlive.microscopy as mi_mod
    from microlive.gui.app import GUI
    from microlive.gui.e2e_verify import (
        _DialogController,
        _patched_qt_dialogs,
        _pump_events,
    )

    read_scene_calls = []

    class _FakeLifReader:
        def __init__(self, path, **_kwargs):
            self.path = path
            self._names = [f"Scene_{i}" for i in range(6)]
            self._aics = type("A", (), {"channel_names": ["DAPI", "AF488"]})()

        def read(self):
            return (
                None,
                self._names,
                0.13,
                0.30,
                ["DAPI", "AF488"],
                2,
                [1.0] * 6,
                16,
                [[405, 488]] * 6,
                [[10.0, 20.0]] * 6,
                [[(410, 460), (500, 550)]] * 6,
            )

        def read_scene(self, image_index):
            read_scene_calls.append(int(image_index))
            arr = np.full((3, 1, 24, 24, 2), 100 + int(image_index) * 10, dtype=np.uint16)
            return arr

        def get_scene_pixel_sizes_um(self):
            return 0.13, 0.30

    monkeypatch.setattr(mi_mod, "ReadLif", _FakeLifReader)

    fake_lif = tmp_path / "multi_scene.lif"
    fake_lif.write_bytes(b"placeholder")
    tif_2f = tmp_path / "movie_2f.ome.tif"
    tifffile.imwrite(
        tif_2f,
        np.full((2, 1, 1, 24, 24), 42, dtype=np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TCZYX", "PhysicalSizeX": 0.13, "PhysicalSizeY": 0.13, "TimeIncrement": 1.0},
    )
    tif_1f = tmp_path / "snapshot_1f.ome.tif"
    tifffile.imwrite(
        tif_1f,
        np.full((1, 1, 1, 24, 24), 77, dtype=np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TCZYX", "PhysicalSizeX": 0.13, "PhysicalSizeY": 0.13},
    )

    controller = _DialogController()
    win = GUI()
    try:
        with _patched_qt_dialogs(controller):
            win.resize(1360, 860)
            win.show()
            _pump_events(qapp, 3)

            # 1. Open mock LIF -> Scene 0 loaded once, then switch to Scene 5
            controller.open_files_queue.append([str(fake_lif)])
            win.open_button.click()
            _pump_events(qapp, 3)
            assert read_scene_calls == [0]
            assert win.selected_image_index == 0
            assert "405" in win.laser_lines_label.text()

            lif_item = win.image_tree.topLevelItem(0)
            win.image_tree.setCurrentItem(lif_item.child(5))
            _pump_events(qapp, 3)
            assert read_scene_calls == [0, 5]
            assert win.selected_image_index == 5

            # 2. Open 2-frame TIFF alongside LIF -> zero redundant row-0 LIF reload, metadata cleared
            controller.open_files_queue.append([str(tif_2f)])
            win.open_button.click()
            _pump_events(qapp, 3)
            assert read_scene_calls == [0, 5], f"Unexpected row-0 LIF reload: {read_scene_calls}"
            assert win.image_tree.topLevelItemCount() == 2
            assert win.selected_image_index == 0
            assert win.lif_reader is None
            assert win.laser_lines_label.text() == ""
            assert win.intensities_label.text() == ""
            assert win.wave_ranges_label.text() == ""
            meta_out = tmp_path / "Metadata_tif_check.txt"
            win._export_metadata(str(meta_out))
            meta_txt = meta_out.read_text(encoding="utf-8", errors="replace")
            assert "Selected Image Index.................... 0" in meta_txt

            # 3. Re-open SAME TIFF -> deduplicated, no row-0 reload, TIFF remains selected
            controller.open_files_queue.append([str(tif_2f)])
            win.open_button.click()
            _pump_events(qapp, 3)
            assert win.image_tree.topLevelItemCount() == 2
            assert read_scene_calls == [0, 5]
            assert win.image_tree.currentItem().data(0, Qt.UserRole).get("file") == str(tif_2f)

            # 4. Open T=1 TIFF -> Time Course emits zero singular-xlim warnings & keeps tracked-channel combo intact
            controller.open_files_queue.append([str(tif_1f)])
            win.open_button.click()
            _pump_events(qapp, 3)
            win.df_tracking = pd.DataFrame([
                {"frame": 0, "particle": 0, "cell_id": 0, "spot_type": 0, "x": 10.0, "y": 10.0, "spot_int_ch_0": 250.0}
            ])
            win.tracked_channels = [0]
            win.time_course_tracking_channel_combo.clear()
            win.time_course_tracking_channel_combo.addItem("Ch 0", 0)
            win.time_course_tracking_channel_combo.setCurrentIndex(0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                win.plot_intensity_time_course()
                xlim1 = win.ax_time_course.get_xlim()
                win.plot_intensity_time_course()
                xlim2 = win.ax_time_course.get_xlim()
            singular_warnings = [w for w in caught if "identical low and high xlims" in str(w.message)]
            assert not singular_warnings, f"Got singular xlim warnings: {singular_warnings}"
            assert xlim1[0] < xlim1[1] and xlim2[0] < xlim2[1]
            assert win.time_course_tracking_channel_combo.currentText() == "Ch 0"

            # 5. Close active item when another LIF parent is in the tree -> clean empty deselected state, no reload
            win.close_selected_file()
            _pump_events(qapp, 3)
            assert win.image_stack is None
            assert win.image_tree.currentItem() is None
            assert read_scene_calls == [0, 5]

            # Also verify closing LIF when a TIFF remains -> same clean empty deselected state
            lif_item = win.image_tree.topLevelItem(0)
            win.image_tree.setCurrentItem(lif_item.child(0))
            _pump_events(qapp, 3)
            assert win.image_stack is not None
            win.close_selected_file()
            _pump_events(qapp, 3)
            assert win.image_stack is None
            assert win.image_tree.currentItem() is None
            assert win.image_tree.topLevelItemCount() == 1
    finally:
        win.close()
        _pump_events(qapp, 2)


def test_gui_hygiene_qtimers_maxproj_key_msd_no_fragmentation_and_screen_none(design_window, monkeypatch):
    """Verify QTimer parenting, maxproj cache identity key, MSD single-pass build, and screen=None guard."""
    # 1. All 6 previously unparented QTimers are parented to the window
    for attr in (
        "timer_display",
        "timer_segmentation",
        "timer_tracking",
        "timer_tracking_vis",
        "reg_timer",
    ):
        timer = getattr(design_window, attr, None)
        assert timer is not None, f"Missing {attr}"
        assert timer.parent() is design_window, f"{attr} should be parented to main window"

    # Trigger lazy creation of _correlation_recompute_timer
    prev_tracked = getattr(design_window, "has_tracked", False)
    prev_corr = getattr(design_window, "correlation_results", [])
    try:
        design_window.has_tracked = True
        design_window.correlation_results = [{"dummy": True}]
        design_window._trigger_correlation_recompute()
        assert design_window._correlation_recompute_timer.parent() is design_window
        design_window._correlation_recompute_timer.stop()
    finally:
        design_window.has_tracked = prev_tracked
        design_window.correlation_results = prev_corr

    # 2. _ensure_segmentation_maxproj recomputes when image_stack is replaced with a new same-shape array
    orig_stack = design_window.image_stack
    orig_reg = design_window.registered_image
    try:
        design_window.registered_image = None
        arr_a = np.full((2, 2, 16, 16, 1), 10, dtype=np.uint16)
        arr_b = np.full((2, 2, 16, 16, 1), 250, dtype=np.uint16)
        design_window.image_stack = arr_a
        proj_a = design_window._ensure_segmentation_maxproj()
        assert int(proj_a.max()) == 10
        design_window.image_stack = arr_b
        proj_b = design_window._ensure_segmentation_maxproj()
        assert int(proj_b.max()) == 250
    finally:
        design_window.image_stack = orig_stack
        design_window.registered_image = orig_reg

    # 3. calculate_msd builds >120 trajectories without DataFrame PerformanceWarning
    import warnings
    rows = []
    for pid in range(130):
        for f in range(5):
            rows.append({
                "frame": f,
                "time": float(f),
                "particle": pid,
                "cell_id": 0,
                "spot_type": 0,
                "x": 10.0 + f * 0.2 + (pid % 5),
                "y": 10.0 + f * 0.1 + (pid // 5) * 0.1,
                "z": 0.0,
            })
    prev_df = design_window.df_tracking
    prev_chs = list(getattr(design_window, "tracked_channels", []))
    prev_msd = getattr(design_window, "msd_per_trajectory", None)
    prev_msd_data = getattr(design_window, "msd_data", None)
    try:
        design_window.df_tracking = pd.DataFrame(rows)
        design_window.tracked_channels = [0]
        design_window.tracking_msd_channel = 0
        design_window.time_interval_value = 1.0
        design_window.xy_pixel_size = 0.13
        design_window.z_pixel_size = 0.3
        design_window.msd_data = {"is_3d": False}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", pd.errors.PerformanceWarning)
            design_window._calculate_per_trajectory_msd(pd.DataFrame(rows), 0.13, 1.0)
        perf_warnings = [w for w in caught if issubclass(w.category, pd.errors.PerformanceWarning)]
        assert not perf_warnings, f"Got PerformanceWarning: {perf_warnings}"
        assert design_window.msd_per_trajectory is not None
        assert design_window.msd_per_trajectory.shape[1] == 1 + 130
    finally:
        design_window.df_tracking = prev_df
        design_window.tracked_channels = prev_chs
        design_window.msd_per_trajectory = prev_msd
        design_window.msd_data = prev_msd_data

    # 4. detect_spots_all_frames handles QGuiApplication.primaryScreen() returning None cleanly
    from PyQt5.QtGui import QGuiApplication
    from PyQt5.QtWidgets import QMessageBox
    from unittest.mock import patch as _patch
    with _patch.object(QGuiApplication, "primaryScreen", return_value=None), \
            _patch.object(QMessageBox, "information", return_value=QMessageBox.Ok), \
            _patch.object(QMessageBox, "warning", return_value=QMessageBox.Ok), \
            _patch.object(QMessageBox, "critical", return_value=QMessageBox.Ok):
        orig_stack2 = design_window.image_stack
        orig_thr = getattr(design_window, "user_selected_threshold", None)
        try:
            design_window.image_stack = np.zeros((2, 1, 16, 16, 1), dtype=np.uint16)
            design_window.user_selected_threshold = 50.0
            with _patch("microlive.gui.app.mi.ParticleTracking") as mock_pt:
                mock_pt.return_value.run.return_value = ([], None)
                design_window.detect_spots_all_frames()
            assert design_window._analysis_busy is False
        finally:
            design_window.image_stack = orig_stack2
            design_window.user_selected_threshold = orig_thr







