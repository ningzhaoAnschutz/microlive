"""Regression tests for edge cases, formats, multi-color, extreme values, and scaling.

All test arrays and metadata fixtures in this module are explicitly synthetic.
"""

import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication

from microlive import microscopy as mi
from microlive import ml_spot_detection as ML
from microlive.gui.app import GUI, Metadata, get_aurora_app_icon_path
from microlive.pipelines import pipeline_FISH


@pytest.fixture(scope="module")
def gui_window():
    """Shared offscreen GUI window for export/mask/cut regression tests."""
    app = QApplication.instance() or QApplication([])
    window = GUI(icon_path=get_aurora_app_icon_path())
    window.resize(1200, 800)
    window.show()
    app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    plt.close("all")
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


# =============================================================================
# Group A: Formats, Missing/Invalid Metadata & Validation
# =============================================================================


def test_readtif_uncalibrated_imagej_multipage_and_syx_guard(tmp_path):
    """ReadTif handles missing calibration, ImageJ spacing, uniform multipage, and SYX."""
    # Uncalibrated 2D/3D TIFF must NOT invent voxel or frame calibration
    uncal_path = tmp_path / "synthetic_uncal.tif"
    arr = np.arange(2 * 32 * 32, dtype=np.uint16).reshape(2, 32, 32)
    tifffile.imwrite(uncal_path, arr)
    reader = mi.ReadTif(str(uncal_path), show_metadata=False)
    out, meta = reader.read_tiff(allow_unmapped_axes=True)
    assert meta["voxel_x_nm"] is None
    assert meta["voxel_y_nm"] is None
    assert meta["voxel_z_nm"] is None
    assert meta["time_interval_s"] is None
    assert out is not None

    # ImageJ spacing + finterval parsed cleanly
    ij_path = tmp_path / "synthetic_ij.tif"
    ij_arr = np.zeros((2, 3, 16, 16), dtype=np.uint16)
    tifffile.imwrite(
        ij_path,
        ij_arr,
        imagej=True,
        resolution=(1.0 / 0.13, 1.0 / 0.13),
        metadata={"axes": "TZYX", "spacing": 0.4, "finterval": 2.5, "unit": "um"},
    )
    ij_reader = mi.ReadTif(str(ij_path), show_metadata=False)
    res = ij_reader.read()
    assert res[0] is not None
    assert ij_reader.metadata["voxel_z_nm"] == pytest.approx(400.0, rel=1e-2)
    assert ij_reader.metadata["time_interval_s"] == pytest.approx(2.5, rel=1e-3)

    # Leading bare 'SYX' 3D TIFF keeps axes_mapped=False
    syx_path = tmp_path / "synthetic_syx.tif"
    rgb_like = np.zeros((3, 20, 24), dtype=np.uint8)
    tifffile.imwrite(syx_path, rgb_like, photometric="minisblack")
    syx_reader = mi.ReadTif(str(syx_path), show_metadata=False)
    _, syx_meta = syx_reader.read_tiff(allow_unmapped_axes=True)
    assert syx_meta["axes_mapped"] is False

    # Unlinked uniform multi-page TIFF stacks all slices
    mp_path = tmp_path / "synthetic_multipage.tif"
    with tifffile.TiffWriter(mp_path) as tw:
        for i in range(4):
            tw.write(np.full((16, 16), i + 1, dtype=np.uint16), contiguous=False)
    mp_reader = mi.ReadTif(str(mp_path), show_metadata=False)
    mp_img, _ = mp_reader.read_tiff(allow_unmapped_axes=True)
    assert mp_img.shape[0] == 4


def test_convert_format_rejects_duplicate_source_axes():
    """ConvertFormat must fail loudly on duplicate axis labels."""
    arr = np.zeros((2, 3, 16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        mi.ConvertFormat(arr, ["T", "T", "Y", "X"], ["T", "Z", "Y", "X"])


def test_calibration_and_dt_validation_fail_loudly():
    """Invalid dt or voxel sizes raise ValueError instead of silent fallback."""
    img = np.ones((4, 1, 16, 16, 1), dtype=np.float32)
    with pytest.raises(ValueError):
        mi.Photobleaching(img, time_interval_seconds=0.0, show_plot=False)
    with pytest.raises(ValueError):
        mi.Photobleaching(img, time_interval_seconds=-1.0, show_plot=False)
    with pytest.raises(ValueError):
        mi.Correlation(np.ones((1, 20)), np.ones((1, 20)), time_interval_between_frames_in_seconds=0.0)
    with pytest.raises(ValueError):
        mi.ParticleTracking(img, channels_spots=[0], list_voxels=[0.0, 100.0], channels_cytosol=None, channels_nucleus=None)
    df = pd.DataFrame({"cell_id": [0], "image_id": [0], "spot_type": [0], "z": [0], "y": [5], "x": [5]})
    with pytest.raises(ValueError):
        mi.ColocalizationDistance(df, voxel_size_z=-1.0, psf_z=1.0, voxel_size_yx=100.0, psf_yx=100.0)


def test_spot_detection_2d_none_masks_and_empty_mask():
    """SpotDetection handles masks=None, 0-cell empty mask, and voxel_z=None in 2D mode."""
    rng = np.random.default_rng(42)
    img_zyxc = rng.normal(10.0, 1.0, size=(1, 48, 48, 1)).astype(np.float32)
    img_zyxc[0, 24, 24, 0] += 80.0

    # masks=None with voxel_z=None in 2D max-proj mode
    sd_none = mi.SpotDetection(
        image=img_zyxc,
        channels_spots=[0],
        channels_cytosol=None,
        channels_nucleus=None,
        masks_complete_cells=None,
        list_voxels=[None, 100.0],
        use_maximum_projection=True,
        threshold_for_spot_detection=15.0,
        show_plot=False,
    )
    df_none, _, _ = sd_none.get_dataframe()
    assert isinstance(df_none, pd.DataFrame)

    # 0-cell empty mask sets _empty_input_mask and does not crash
    empty_mask = np.zeros((48, 48), dtype=np.uint16)
    sd_empty = mi.SpotDetection(
        image=img_zyxc,
        channels_spots=[0],
        channels_cytosol=0,
        channels_nucleus=None,
        masks_complete_cells=empty_mask,
        list_voxels=[300.0, 100.0],
        use_maximum_projection=True,
        threshold_for_spot_detection=15.0,
        show_plot=False,
    )
    assert sd_empty._empty_input_mask is True
    df_empty, _, _ = sd_empty.get_dataframe()
    assert isinstance(df_empty, pd.DataFrame)


def test_pipeline_fish_write_metadata_strict_json(tmp_path):
    """pipeline_FISH.write_metadata emits strict RFC 8259 JSON (NaN/Inf -> null)."""
    txt_p = tmp_path / "meta.txt"
    json_p = tmp_path / "meta.json"
    pipeline_FISH.write_metadata(
        txt_p,
        json_p,
        params={"a_nan": float("nan"), "b_inf": float("inf"), "c_np": np.int64(7)},
        processed=["img_1"],
        rejected=[],
        thresholds_per_image={"img_1": [float("nan"), 12.5]},
    )
    raw = json_p.read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"bad JSON const {x}")))
    assert parsed["parameters"]["a_nan"] is None
    assert parsed["parameters"]["b_inf"] is None
    assert parsed["parameters"]["c_np"] == 7
    assert parsed["thresholds_used_per_image"]["img_1"] == [None, 12.5]


# =============================================================================
# Group B: Exports, Atomic Writes & OME XML Escaping
# =============================================================================


def test_gui_metadata_atomic_and_ome_export_escaping(gui_window, tmp_path):
    """Metadata.write_metadata is atomic and _export_ome_tif escapes XML & preserves dtype."""
    meta_path = tmp_path / "synthetic_metadata.txt"
    old_idx = gui_window.selected_image_index
    old_pb = getattr(gui_window, "photobleaching_fit_params", None)
    try:
        gui_window.selected_image_index = None
        gui_window.photobleaching_fit_params = {"k_fit": float("nan"), "I0_fit": float("inf")}
        gui_window._export_metadata(meta_path)
    finally:
        gui_window.selected_image_index = old_idx
        gui_window.photobleaching_fit_params = old_pb
    assert meta_path.exists()
    assert not meta_path.with_name(f".{meta_path.name}.tmp").exists()

    # OME-TIFF export preserves float32 dtype & escapes special XML chars in channel names
    old_stack = gui_window.image_stack
    old_names = getattr(gui_window, "channel_names", None)
    old_yx = gui_window.voxel_yx_nm
    old_z = gui_window.voxel_z_nm
    old_dt = getattr(gui_window, "time_interval_value", None)
    try:
        gui_window.image_stack = np.linspace(0.0, 1.0, 2 * 2 * 16 * 16 * 2, dtype=np.float32).reshape(2, 2, 16, 16, 2)
        gui_window.channel_names = ['GFP <488> & "A"', "mCherry >561"]
        gui_window.voxel_yx_nm = 130.0
        gui_window.voxel_z_nm = 300.0
        gui_window.time_interval_value = 1.5
        out_ome = tmp_path / "synthetic_escaped.ome.tif"
        ok = gui_window._export_ome_tif(out_folder=tmp_path, out_path=out_ome)
        assert ok is True
        with tifffile.TiffFile(out_ome) as tf:
            assert tf.asarray().dtype == np.float32
            root = ET.fromstring(tf.ome_metadata)
            ns = {"ome": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
            ch_elems = root.findall(".//ome:Channel", ns) if ns else root.findall(".//Channel")
            names = [el.attrib.get("Name") for el in ch_elems]
            assert names == ['GFP <488> & "A"', "mCherry >561"]
    finally:
        gui_window.image_stack = old_stack
        gui_window.channel_names = old_names
        gui_window.voxel_yx_nm = old_yx
        gui_window.voxel_z_nm = old_z
        gui_window.time_interval_value = old_dt


def test_gui_collect_masks_and_odd_video_export(gui_window, tmp_path):
    """_collect_masks_for_export preserves multi-label & TYX masks; video export handles odd dims."""
    old_seg = gui_window.segmentation_mask
    old_cp = gui_window.cellpose_masks_cyto_tyx
    old_use_tyx = getattr(gui_window, "use_tyx_masks", False)
    old_src = getattr(gui_window, "_active_mask_source", "segmentation")
    try:
        ml_mask = np.zeros((32, 32), dtype=np.uint16)
        ml_mask[2:10, 2:10] = 1
        ml_mask[15:25, 15:25] = 2
        gui_window._active_mask_source = "segmentation"
        gui_window.segmentation_mask = ml_mask
        items = gui_window._collect_masks_for_export(source="active", context="single")
        assert len(items) == 1
        assert items[0]["preserve_labels"] is True

        tyx_mask = np.zeros((3, 32, 32), dtype=np.uint16)
        tyx_mask[0, 4:10, 4:10] = 1
        tyx_mask[2, 12:20, 12:20] = 2
        gui_window.use_tyx_masks = True
        gui_window.cellpose_masks_cyto_tyx = tyx_mask
        batch_items = gui_window._collect_masks_for_export(source="cellpose", context="batch")
        assert any(np.asarray(item["array"]).ndim == 3 for item in batch_items)
    finally:
        gui_window.segmentation_mask = old_seg
        gui_window.cellpose_masks_cyto_tyx = old_cp
        gui_window.use_tyx_masks = old_use_tyx
        gui_window._active_mask_source = old_src

    # Odd-dimension canvas video export produces a valid non-empty MP4
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig, ax = plt.subplots(figsize=(3.01, 2.03), dpi=101)
    canvas = FigureCanvasAgg(fig)
    odd_stack = np.zeros((3, 1, 21, 31, 1), dtype=np.uint8)
    video_path = tmp_path / "synthetic_odd.mp4"
    try:
        ax.imshow(odd_stack[0, 0, :, :, 0], cmap="gray")
        with (
            patch("microlive.gui.app.QFileDialog.getSaveFileName", return_value=(str(video_path), "MP4 Video (*.mp4)")),
            patch("microlive.gui.app.QMessageBox.information"),
        ):
            gui_window._export_canvas_video(
                dialog_title="Test Odd MP4",
                default_prefix="test_odd",
                plot_fn=lambda: None,
                ax=ax,
                canvas=canvas,
                done_label="Test",
                source_stack=odd_stack,
            )
        assert video_path.exists() and video_path.stat().st_size > 0
    finally:
        plt.close(fig)


# =============================================================================
# Group C & D: Extreme/Negative/Float/NaN Values & Multi-Color (C=1..8)
# =============================================================================


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_extreme_negative_float_and_nan_resilience(dtype):
    """[0,1] float32, negative baseline, int16, and NaN/Inf survive core processing."""
    rng = np.random.default_rng(7)
    if dtype == np.float32:
        img = rng.uniform(-0.5, 0.5, size=(6, 1, 32, 32, 2)).astype(np.float32)
        img[:, 0, 16, 16, 0] += 0.9
        img[0, 0, 1, 1, 0] = np.nan
        img[0, 0, 2, 2, 0] = np.inf
    else:
        img = rng.integers(-200, 50, size=(6, 1, 32, 32, 2), dtype=np.int16)
        img[:, 0, 16, 16, 0] = 500

    # Photobleaching correction preserves dtype & avoids NaN crash
    pb_out, _ = mi.Photobleaching(img, time_interval_seconds=1.0, show_plot=False).apply_photobleaching_correction()
    assert pb_out.shape == img.shape
    assert pb_out.dtype == img.dtype

    # RemoveExtrema handles negative/float/NaN & preserves dtype
    re_out = mi.RemoveExtrema(img, min_percentile=1, max_percentile=99).remove_outliers()
    assert re_out.shape == img.shape
    assert re_out.dtype == img.dtype

    # ML preprocess_crop handles empty and non-finite crops
    assert ML.preprocess_crop(np.zeros((0, 0), dtype=np.float32)).shape == (2, 11, 11)
    nan_crop = np.full((15, 15), np.nan, dtype=np.float32)
    assert np.all(np.isfinite(ML.preprocess_crop(nan_crop)))
    mixed_crop = rng.normal(0.0, 1.0, size=(15, 15)).astype(np.float32)
    mixed_crop[0, 0] = np.inf
    mixed_crop[1, 1] = np.nan
    assert np.all(np.isfinite(ML.preprocess_crop(mixed_crop)))

    # Correlation handles negative-mean signals without division collapse
    t = np.linspace(0, 10, 40)
    a = (-5.0 + np.sin(t)).reshape(1, -1)
    b = (-3.0 + np.sin(t + 0.2)).reshape(1, -1)
    mean_corr, _, _, _, _ = mi.Correlation(
        a, b, max_lag=10, use_bootstrap=False,
        time_interval_between_frames_in_seconds=0.5, show_plot=False,
    ).run()
    assert np.any(np.isfinite(mean_corr))

    # Utilities.is_spot_in_crop handles negative/float/NaN crop
    spot_crop = rng.uniform(-0.2, 0.2, size=(15, 15, 1)).astype(np.float32)
    spot_crop[7, 7, 0] = 1.0
    spot_crop[0, 0, 0] = np.nan
    flag, snr = mi.Utilities().is_spot_in_crop(
        selected_crop_id=0, crop_size=15, selected_color_channel=0,
        array_crops_YXC=spot_crop, show_plot=False, snr_threshold=1.0,
    )
    assert isinstance(bool(flag), bool)
    assert np.isfinite(snr)


def test_multicolor_6_and_8_channels():
    """RemoveExtrema and mi.Plots handle C=6 and C=8 without IndexError."""
    rng = np.random.default_rng(123)
    for n_ch in (6, 8):
        img = rng.uniform(10.0, 50.0, size=(2, 1, 32, 32, n_ch)).astype(np.float32)
        img[:, :, 2, 2, n_ch - 1] = 1000.0
        out = mi.RemoveExtrema(img, min_percentile=1, max_percentile=99).remove_outliers()
        assert out.shape == img.shape
        # Trailing channel outlier clipped per-channel
        assert out[0, 0, 2, 2, n_ch - 1] < 1000.0

    # mi.Plots.plot_trajectories_and_mask with 6 channels
    img6 = rng.uniform(10.0, 50.0, size=(2, 1, 32, 32, 6)).astype(np.float32)
    df_tr = pd.DataFrame({
        "frame": [0, 1],
        "z": [0, 0],
        "y": [10.0, 12.0],
        "x": [15.0, 16.0],
        "particle": [0, 0],
        "cell_id": [0, 0],
        "spot_type": [4, 4],
    })
    with patch("matplotlib.pyplot.show"):
        mi.Plots().plot_trajectories_and_mask(df_tr, filtered_image=img6[0], show_plot=False)
    plt.close("all")


# =============================================================================
# Group E: Scaling, Equivalence & Large Cell/Particle Counts
# =============================================================================


def test_synchronize_masks_over_300_uint16_cells_fast():
    """synchronize_masks handles >300 uint16 cells accurately in <0.5s."""
    h, w = 256, 256
    cyto = np.zeros((h, w), dtype=np.uint16)
    nuc = np.zeros((h, w), dtype=np.uint16)
    lbl = 1
    for r in range(18):
        for c in range(18):
            y0, x0 = r * 14 + 1, c * 14 + 1
            cyto[y0:y0 + 10, x0:x0 + 10] = lbl
            # Intentionally non-contiguous reversed label in nucleus mask
            nuc[y0 + 2:y0 + 8, x0 + 2:x0 + 8] = 400 - lbl
            lbl += 1
    n_cells = lbl - 1
    assert n_cells > 300

    t0 = time.perf_counter()
    sync_c, sync_n = mi.CellSegmentation.synchronize_masks(cyto, nuc)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert int(sync_c.max()) == n_cells
    assert int(sync_n.max()) == n_cells
    # Every nucleus pixel now shares the exact label ID of its enclosing cytosol
    inside = sync_n > 0
    assert np.array_equal(sync_n[inside], sync_c[inside])


def test_dataprocessing_2d_bbox_matches_legacy_list_exactly():
    """DataProcessing 2D bbox path equals legacy list-of-masks path on multi-cell data."""
    rng = np.random.default_rng(99)
    image_zyxc = rng.normal(50.0, 5.0, size=(3, 128, 128, 2)).astype(np.float32)

    cyto = np.zeros((128, 128), dtype=np.uint16)
    nuc = np.zeros((128, 128), dtype=np.uint16)
    # Cell 1: interior cell with spots
    cyto[20:60, 20:60] = 1
    nuc[30:50, 30:50] = 1
    # Cell 2: border cell (touches x=0) with 0 spots
    cyto[70:100, 0:30] = 2
    nuc[78:92, 4:20] = 2
    # Cell 3: interior cell with 1 spot
    cyto[65:115, 70:120] = 3
    nuc[80:100, 85:105] = 3
    cyto_no_nuc = cyto.copy()
    cyto_no_nuc[nuc > 0] = 0

    # Synthetic spots [Z, Y, X, cluster_size]
    spots = np.array([
        [1, 40, 40, 1],   # cell 1 nucleus
        [1, 25, 25, 1],   # cell 1 cytosol
        [1, 90, 95, 2],   # cell 3 nucleus cluster
    ], dtype=float)
    for z, y, x, _ in spots:
        image_zyxc[int(z), int(y), int(x), 0] += 300.0

    util = mi.Utilities()
    df_2d = mi.DataProcessing(
        spots, image_zyxc, cyto, nuc, cyto_no_nuc,
        channels_cytosol=0, channels_nucleus=1, yx_spot_size_in_px=5,
        spot_type=0, number_color_channels=2, use_maximum_projection=False,
        fast_gaussian_fit=True,
    ).get_dataframe()
    df_list = mi.DataProcessing(
        spots, image_zyxc,
        util.separate_masks(cyto), util.separate_masks(nuc), util.separate_masks(cyto_no_nuc),
        channels_cytosol=0, channels_nucleus=1, yx_spot_size_in_px=5,
        spot_type=0, number_color_channels=2, use_maximum_projection=False,
        fast_gaussian_fit=True,
    ).get_dataframe()

    assert list(df_2d.columns) == list(df_list.columns)
    assert dict(df_2d.dtypes) == dict(df_list.dtypes)
    pd.testing.assert_frame_equal(df_2d, df_list, check_exact=False, rtol=1e-5, atol=1e-5)


def test_colocalization_distance_respects_frames():
    """ColocalizationDistance must not cross-colocalize spots from different frames."""
    df = pd.DataFrame({
        "cell_id": [0, 0, 0, 0],
        "image_id": [0, 0, 0, 0],
        "frame": [0, 1, 2, 2],
        "spot_type": [0, 1, 0, 1],
        "z": [0, 0, 0, 0],
        "y": [10.0, 10.0, 20.0, 20.0],
        "x": [10.0, 10.0, 20.0, 20.0],
    })
    df_class, df_coloc, df_0_only, df_1_only, _, _ = mi.ColocalizationDistance(
        df, list_spot_type_to_compare=[0, 1], threshold_distance=2.0
    ).extract_spot_classification_from_df()
    assert int(df_class.loc[0, "num_0_1"]) == 1  # only frame 2 pair
    assert int(df_class.loc[0, "num_0_only"]) == 1  # frame 0
    assert int(df_class.loc[0, "num_1_only"]) == 1  # frame 1
    assert len(df_coloc) == 1
    assert len(df_0_only) == 1
    assert len(df_1_only) == 1


def test_df_trajectories_to_array_2000_particles():
    """Vectorized df_trajectories_to_array handles 2,000+ particles accurately."""
    n_p = 2100
    frames = np.tile(np.arange(5), n_p)
    pids = np.repeat(np.arange(n_p), 5)
    vals = (pids * 10 + frames).astype(float)
    df = pd.DataFrame({"particle": pids, "frame": frames, "intensity": vals})
    arr = mi.Utilities().df_trajectories_to_array(df, "intensity", fill_value="nans", total_frames=5)
    assert arr.shape == (n_p, 5)
    assert np.allclose(arr[0], [0, 1, 2, 3, 4])
    assert np.allclose(arr[2099], [20990, 20991, 20992, 20993, 20994])


def test_gui_expand_labeled_mask_voronoi_over_300_cells(gui_window):
    """Single-pass Voronoi EDT _expand_labeled_mask preserves >300 uint16 non-overlapping labels."""
    mask = np.zeros((200, 200), dtype=np.uint16)
    lbl = 1
    for r in range(18):
        for c in range(18):
            y, x = r * 11 + 5, c * 11 + 5
            mask[y:y + 3, x:x + 3] = lbl
            lbl += 1
    assert int(mask.max()) > 300
    expanded = gui_window._expand_labeled_mask(mask, expansion_pixels=3)
    assert expanded.dtype == np.uint16
    assert int(expanded.max()) == int(mask.max())
    # Original pixels keep their exact label
    orig = mask > 0
    assert np.array_equal(expanded[orig], mask[orig])
    # Expansion increased foreground area
    assert np.count_nonzero(expanded) > np.count_nonzero(mask)


def test_gui_multipoint_cut_preserves_untouched_cells(gui_window):
    """_execute_multipoint_cut splits ONLY the intersected cell and keeps its ID."""
    old_mask = gui_window.edit_working_mask
    old_pts = list(gui_window.knife_points)
    old_undo = list(gui_window.edit_undo_stack)
    try:
        mask = np.zeros((80, 80), dtype=np.uint16)
        # Cell 1: large asymmetric block that will be cut near bottom
        mask[10:50, 10:40] = 1
        # Cell 2: completely untouched cell
        mask[15:45, 55:75] = 2
        cell2_orig = (mask == 2).copy()

        gui_window.edit_working_mask = mask.copy()
        gui_window.knife_points = [(5, 42), (45, 42)]
        with (
            patch.object(gui_window, "plot_edit_mode"),
            patch.object(gui_window, "apply_and_save_edits"),
        ):
            gui_window._execute_multipoint_cut()

        out = gui_window.edit_working_mask
        # Untouched cell 2 is 100% preserved with label 2
        assert np.array_equal(out == 2, cell2_orig)
        # Cell 1 kept its label ID (1) and discarded the smaller bottom strip
        assert np.any(out == 1)
        assert not np.any(out[45:50, 10:40] == 1)
    finally:
        gui_window.edit_working_mask = old_mask
        gui_window.knife_points = old_pts
        gui_window.edit_undo_stack = old_undo
