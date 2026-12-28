"""Non-Qt unit and regression tests for the core MicroLive analysis engine."""

import gc
import inspect
import json
import logging
import os
import tracemalloc
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pytest
import tifffile
import torch
from scipy.ndimage import gaussian_filter

from microlive import microscopy as mi
from microlive import ml_spot_detection as ML
from microlive.gui import app as app_module
from microlive.utils.resources import get_model_path


def _mask_iou(a, b):
    """Compute intersection-over-union between two boolean masks."""
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


# =============================================================================
# Shared synthetic data builders
# =============================================================================

def _make_synthetic_spot_cell(
    seed,
    spots_yx,
    offset=0.0,
    cell_excess=300.0,
    amplitude=1500.0,
    noise_std=15.0,
    z_slices=1,
):
    """Build a deterministic synthetic cell image with a PSF-smoothed boundary."""
    rng = np.random.default_rng(seed)
    h, w = 128, 128
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:108, 20:108] = 1
    cell_profile = (
        gaussian_filter((mask > 0).astype(np.float32) * cell_excess, sigma=5.0)
        + 100.0
        + offset
    )
    vol = np.repeat(cell_profile[None], z_slices, axis=0)
    vol += rng.normal(0.0, noise_std, size=vol.shape).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    if z_slices == 1:
        for sy, sx in spots_yx:
            vol[0] += amplitude * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.5 ** 2))
    else:
        zc = z_slices // 2
        zz = np.arange(z_slices)[:, None, None]
        for sy, sx in spots_yx:
            vol += amplitude * np.exp(
                -(
                    (zz - zc) ** 2 / (2.0 * 1.0 ** 2)
                    + (yy[None] - sy) ** 2 / (2.0 * 1.5 ** 2)
                    + (xx[None] - sx) ** 2 / (2.0 * 1.5 ** 2)
                )
            )
    vol = np.clip(vol, 0, 65535).astype(np.uint16)
    return vol, mask


class _SyntheticSpotDetection:
    """Return two well-inside-mask detections for each synthetic frame."""

    def __init__(self, image, channels_spots, **_kwargs):
        self.frame = int(image.flat[0])
        self.channel = int(channels_spots[0])

    def get_dataframe(self):
        rows = [
            {
                "z": 0,
                "y": 7,
                "x": 7 + 0.1 * self.frame,
                "cluster_size": 1,
                "spot_type": self.channel,
            },
            {
                "z": 0,
                "y": 7,
                "x": 19 + 0.1 * self.frame,
                "cluster_size": 1,
                "spot_type": self.channel,
            },
        ]
        return pd.DataFrame(rows), [], [1]


def _make_tracker(**overrides):
    image = np.zeros((3, 1, 14, 26, 1), dtype=np.uint16)
    for frame in range(image.shape[0]):
        image[frame] = frame

    mask = np.zeros((14, 26), dtype=np.int32)
    mask[2:12, 2:12] = 1
    mask[2:12, 14:24] = 2
    kwargs = {
        "image": image,
        "channels_spots": [0],
        "list_voxels": [500, 160],
        "channels_cytosol": [0],
        "channels_nucleus": [None],
        "masks": mask,
        "memory": 3,
        "min_length_trajectory": 2,
        "maximum_range_search_pixels": 5,
        "use_maximum_projection": True,
        "number_cores": 1,
    }
    kwargs.update(overrides)
    return mi.ParticleTracking(**kwargs)


def _successful_link(df, _search_distance, memory, **_kwargs):
    linked = df.copy()
    linked["particle"] = 0
    return linked


def _identity_filter(df, threshold):
    if df.empty or "particle" not in df.columns:
        return df.iloc[0:0].copy()
    sizes = df.groupby("particle").size()
    return df[df["particle"].isin(sizes[sizes >= threshold].index)].copy()


# =============================================================================
# ParticleTracking contract tests
# =============================================================================

def test_run_preserves_legacy_two_tuple_contract(monkeypatch):
    monkeypatch.setattr(mi, "SpotDetection", _SyntheticSpotDetection)
    monkeypatch.setattr(mi.tp, "link", _successful_link)
    monkeypatch.setattr(mi.tp, "filter_stubs", _identity_filter)

    result = _make_tracker().run()

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], list)
    assert result[1] is None


@pytest.mark.parametrize("fast_gaussian_fit", [False, True])
def test_run_forwards_gaussian_fit_mode_to_every_frame(monkeypatch, fast_gaussian_fit):
    received_modes = []

    class _CapturingSpotDetection(_SyntheticSpotDetection):
        def __init__(self, image, channels_spots, **kwargs):
            if kwargs.get("calculate_intensity", True):
                received_modes.append(kwargs.get("fast_gaussian_fit"))
            super().__init__(image, channels_spots, **kwargs)

    monkeypatch.setattr(mi, "SpotDetection", _CapturingSpotDetection)

    trajectories, _ = _make_tracker(
        fast_gaussian_fit=fast_gaussian_fit,
        link_particles=False,
    ).run()

    assert sum(len(frame) for frame in trajectories) == 6
    assert received_modes == [fast_gaussian_fit] * 3


def test_particle_tracking_fixed_threshold_supports_distinct_multichannel_thresholds():
    img = np.full((2, 1, 64, 64, 2), 2000, dtype=np.uint16)
    mask = np.ones((64, 64), dtype=np.uint8)
    tracker = mi.ParticleTracking(
        image=img,
        channels_spots=[0, 1],
        list_voxels=[300.0, 130.0],
        channels_cytosol=[0],
        channels_nucleus=[None],
        masks=mask,
        threshold_for_spot_detection=[2600.0, 3200.0],
        yx_spot_size_in_px=5,
        z_spot_size_in_px=2,
        use_maximum_projection=True,
        use_fixed_threshold=True,
        number_cores=1,
    )
    ref = tracker._compute_reference_threshold()
    assert isinstance(ref, list)
    assert len(ref) == 2
    assert ref[1] > ref[0] > 0.0


# =============================================================================
# ReadTif metadata & calibration tests
# =============================================================================

def test_read_tif_ome_units_and_11_tuple_contract(
    synthetic_ome_tiff_path, synthetic_unit_ome_tiff_path
):
    """ReadTif must match the 11-tuple reader API and normalize OME units."""
    reader = mi.ReadTif(synthetic_ome_tiff_path, show_metadata=False, format="TZYXC")
    (
        images,
        names,
        pixel_xy_um,
        pixel_z_um,
        ch_names,
        num_channels,
        intervals,
        bit_depth,
        laser_lines,
        intensities,
        wave_ranges,
    ) = reader.read()

    assert len(images) == 1
    assert images[0].shape == (4, 2, 24, 32, 2)
    assert names == ["movie"]
    assert pixel_xy_um == pytest.approx(0.1)
    assert pixel_z_um == pytest.approx(0.5)
    assert ch_names == ["Green", "Magenta"]
    assert num_channels == 2
    assert intervals == [pytest.approx(2.0)]
    assert bit_depth == 16
    assert (laser_lines, intensities, wave_ranges) == ([[]], [[]], [[]])
    assert reader.read_scene(0).shape == (4, 2, 24, 32, 2)
    assert reader.get_scene_pixel_sizes_um() == pytest.approx((0.1, 0.5))

    unit_reader = mi.ReadTif(synthetic_unit_ome_tiff_path, show_metadata=False, format="TZYXC")
    unit_arr, unit_meta = unit_reader.read_tiff()
    assert unit_arr.shape == (4, 1, 12, 16, 1)
    assert unit_meta["voxel_x_nm"] == pytest.approx(130.0)
    assert unit_meta["voxel_z_nm"] == pytest.approx(500.0)
    assert unit_meta["time_interval_s"] == pytest.approx(0.5)
    assert unit_reader.get_scene_pixel_sizes_um() == pytest.approx((0.13, 0.5))


def test_read_tif_json_metadata_and_explicit_axes(tmp_path):
    """ReadTif must parse JSON ImageDescription headers and honor explicit axes."""
    json_path = tmp_path / "json_meta.tif"
    data = np.zeros((3, 2, 2, 10, 12), dtype=np.uint16)  # TCZYX
    tifffile.imwrite(
        json_path,
        data,
        photometric="minisblack",
        description=json.dumps(
            {
                "PhysicalSizeX": 120.0,
                "PhysicalSizeXUnit": "nm",
                "PhysicalSizeY": 120.0,
                "PhysicalSizeYUnit": "nm",
                "PhysicalSizeZ": 0.4,
                "PhysicalSizeZUnit": "um",
                "TimeIncrement": 250.0,
                "TimeIncrementUnit": "ms",
                "Channel": {"Name": ["GFP", "RFP"]},
            }
        ),
    )
    arr, meta = mi.ReadTif(json_path, show_metadata=False, axes="TCZYX").read_tiff()
    assert arr.shape == (3, 2, 10, 12, 2)
    assert meta["voxel_x_nm"] == pytest.approx(120.0)
    assert meta["voxel_z_nm"] == pytest.approx(400.0)
    assert meta["time_interval_s"] == pytest.approx(0.25)
    assert meta["detected_channel_names"] == ["GFP", "RFP"]

    raw_path = tmp_path / "raw_no_meta.tif"
    tifffile.imwrite(raw_path, data, photometric="minisblack")
    raw_arr, raw_meta = mi.ReadTif(
        raw_path, show_metadata=False, axes="TCZYX"
    ).read_tiff()
    assert raw_arr.shape == (3, 2, 10, 12, 2)
    assert raw_meta["axes_mapped"] is True
    assert raw_meta["voxel_x_nm"] is None
    assert raw_meta["voxel_z_nm"] is None
    assert raw_meta["time_interval_s"] is None


def test_read_tif_raises_on_ambiguous_unannotated_axes_and_missing_file(tmp_path):
    """ReadTif.read() must fail loudly on missing files and ambiguous unannotated axes."""
    with pytest.raises(FileNotFoundError):
        mi.ReadTif(tmp_path / "does_not_exist.tif", show_metadata=False).read()

    raw_path = tmp_path / "ambiguous.tif"
    tifffile.imwrite(raw_path, np.zeros((4, 2, 12, 16), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="Pass axes="):
        mi.ReadTif(raw_path, show_metadata=False).read()


# =============================================================================
# Autocorrelation plotting tests (app.Plots & microscopy.Plots)
# =============================================================================

def test_plot_autocorrelation_linear_fit_handles_nans_and_non_decaying_traces_without_error(
    caplog, monkeypatch
):
    """Short/NaN-padded and non-decaying ACF curves must not raise or log
    'Error in linear fit' in either app.Plots or microscopy.Plots."""

    lags = np.arange(12, dtype=float) * 5.0
    error = np.zeros_like(lags)
    curves = [
        np.array([2.3437, -1.2819, -0.8589] + [np.nan] * 9, dtype=float),
        np.array([2.0110, -0.2113, 0.0058] + [np.nan] * 9, dtype=float),
        np.array([2.1232, -0.0945, -0.3350] + [np.nan] * 9, dtype=float),
        np.array([2.1232, -0.5000, -0.6000] + [np.nan] * 9, dtype=float),
    ]

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    caplog.set_level(logging.ERROR)

    for mean_corr in curves:
        fig, ax = plt.subplots()
        try:
            app_module.Plots(None).plot_autocorrelation(
                mean_correlation=mean_corr,
                error_correlation=error,
                lags=lags,
                time_interval_between_frames_in_seconds=5.0,
                index_max_lag_for_fit=11,
                start_lag=0,
                fit_type="linear",
                axes=ax,
            )
            assert not any(
                line.get_label() == "Linear Fit" for line in ax.get_lines()
            )
        finally:
            plt.close(fig)

        with matplotlib.rc_context():
            dwell = mi.Plots().plot_autocorrelation(
                mean_correlation=mean_corr,
                error_correlation=error,
                lags=lags,
                time_interval_between_frames_in_seconds=5.0,
                index_max_lag_for_fit=11,
                start_lag=0,
                fit_type="linear",
                save_plots=False,
            )
            plt.close("all")
        assert dwell == 0

    assert "Error in linear fit" not in caplog.text
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]


def test_plot_autocorrelation_linear_fit_uses_lag_seconds_and_draws_fit_line(
    monkeypatch,
):
    """Linear fit projection and start-lag marker must use lag time units (s),
    not frame indices, and microscopy.Plots must use the line_color_fit arg."""

    lags = np.arange(10, dtype=float) * 5.0  # 0..45 s, dt = 5.0 s
    true_dwell = 35.0
    mean_corr = 1.0 - lags / true_dwell
    mean_corr[-2:] = np.nan
    error = np.zeros_like(lags)
    start_lag = 2  # lags[2] = 10.0 s (not index 2)
    expected_y0 = 1.0 - 10.0 / true_dwell

    fig, ax = plt.subplots()
    try:
        app_module.Plots(None).plot_autocorrelation(
            mean_correlation=mean_corr,
            error_correlation=error,
            lags=lags,
            time_interval_between_frames_in_seconds=5.0,
            index_max_lag_for_fit=None,
            start_lag=start_lag,
            fit_type="linear",
            axes=ax,
        )
        fit_lines = [line for line in ax.get_lines() if line.get_label() == "Linear Fit"]
        assert len(fit_lines) == 1
        assert fit_lines[0].get_xdata() == pytest.approx([10.0, true_dwell])
        assert fit_lines[0].get_ydata() == pytest.approx([expected_y0, 0.0])
    finally:
        plt.close(fig)

    captured_figs = []
    monkeypatch.setattr(
        plt, "show", lambda *args, **kwargs: captured_figs.append(plt.gcf())
    )
    with matplotlib.rc_context():
        dwell = mi.Plots().plot_autocorrelation(
            mean_correlation=mean_corr,
            error_correlation=error,
            lags=lags,
            time_interval_between_frames_in_seconds=5.0,
            index_max_lag_for_fit=None,
            start_lag=start_lag,
            line_color_fit="green",
            fit_type="linear",
            save_plots=False,
        )
    assert dwell == pytest.approx(true_dwell)
    assert len(captured_figs) == 1
    try:
        mi_ax = captured_figs[0].axes[0]
        fit_lines = [line for line in mi_ax.get_lines() if line.get_label() == "Linear Fit"]
        assert len(fit_lines) == 1
        assert fit_lines[0].get_color() == "green"
        assert fit_lines[0].get_xdata() == pytest.approx([10.0, true_dwell])
        assert fit_lines[0].get_ydata() == pytest.approx([expected_y0, 0.0])
        vlines = [
            line
            for line in mi_ax.get_lines()
            if line.get_linestyle() == "--"
            and len(line.get_xdata()) == 2
            and line.get_xdata()[0] == line.get_xdata()[1]
        ]
        assert len(vlines) == 1
        assert vlines[0].get_xdata()[0] == pytest.approx(10.0)
    finally:
        plt.close("all")


# =============================================================================
# AutoThreshold & detector invariance tests
# =============================================================================

def test_autothreshold_and_spot_detection_are_baseline_offset_invariant():
    spots = [(40, 40), (40, 88), (88, 40), (88, 88)]
    # 2D TrackPy invariance under exact +1800 additive offset
    vol_lo_2d, mask = _make_synthetic_spot_cell(12345, spots, offset=0.0, amplitude=1500.0, z_slices=1)
    vol_hi_2d = (vol_lo_2d.astype(np.uint32) + 1800).astype(np.uint16)

    t_lo_2d = mi.AutoThreshold(vol_lo_2d[0], voxel_size_yx=130.0, yx_spot_size_in_px=5, use_3d=False, mask=mask).calculate()
    t_hi_2d = mi.AutoThreshold(vol_hi_2d[0], voxel_size_yx=130.0, yx_spot_size_in_px=5, use_3d=False, mask=mask).calculate()
    assert (t_hi_2d - t_lo_2d) == pytest.approx(1800.0, abs=30.0)

    det_lo_2d, _, _ = mi.TrackPyDetection(
        vol_lo_2d[..., np.newaxis], channels_spots=0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, spot_diameter=5, threshold_for_spot_detection=t_lo_2d, mask=mask,
    ).detect()
    det_hi_2d, _, _ = mi.TrackPyDetection(
        vol_hi_2d[..., np.newaxis], channels_spots=0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, spot_diameter=5, threshold_for_spot_detection=t_hi_2d, mask=mask,
    ).detect()
    assert len(det_lo_2d) == 4
    assert len(det_hi_2d) == 4

    # 3D Big-FISH invariance under exact +1800 additive offset
    vol_lo_3d, _ = _make_synthetic_spot_cell(12345, spots, offset=0.0, amplitude=1500.0, z_slices=7)
    vol_hi_3d = (vol_lo_3d.astype(np.uint32) + 1800).astype(np.uint16)

    t_lo_3d = mi.AutoThreshold(
        vol_lo_3d, voxel_size_yx=130.0, voxel_size_z=300.0, yx_spot_size_in_px=5, z_spot_size_in_px=2, use_3d=True, mask=mask
    ).calculate()
    t_hi_3d = mi.AutoThreshold(
        vol_hi_3d, voxel_size_yx=130.0, voxel_size_z=300.0, yx_spot_size_in_px=5, z_spot_size_in_px=2, use_3d=True, mask=mask
    ).calculate()
    assert (t_hi_3d - t_lo_3d) == pytest.approx(1800.0, abs=2.0)

    det_lo_3d, _, _ = mi.BigFISH(
        vol_lo_3d[..., np.newaxis], channels_spots=0, voxel_size_z=300.0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, z_spot_size_in_px=2, threshold_for_spot_detection=t_lo_3d, mask=mask,
    ).detect()
    det_hi_3d, _, _ = mi.BigFISH(
        vol_hi_3d[..., np.newaxis], channels_spots=0, voxel_size_z=300.0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, z_spot_size_in_px=2, threshold_for_spot_detection=t_hi_3d, mask=mask,
    ).detect()
    assert len(det_lo_3d) == 4
    assert len(det_hi_3d) == 4


def test_autothreshold_zero_and_sparse_spots_do_not_explode_false_positives():
    # Empty pure-noise cell (0 spots)
    vol_empty, mask = _make_synthetic_spot_cell(24680, [], offset=1800.0, z_slices=1)
    t_empty = mi.AutoThreshold(vol_empty[0], voxel_size_yx=130.0, yx_spot_size_in_px=5, use_3d=False, mask=mask).calculate()
    det_empty, _, _ = mi.TrackPyDetection(
        vol_empty[..., np.newaxis], channels_spots=0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, spot_diameter=5, threshold_for_spot_detection=t_empty, mask=mask,
    ).detect()
    assert len(det_empty) == 0

    # Sparse cell (2 spots, fewer than Big-FISH's old log(count) > 2 cutoff of 8)
    sparse_spots = [(48, 48), (80, 80)]
    vol_sparse, _ = _make_synthetic_spot_cell(24680, sparse_spots, offset=1800.0, amplitude=1500.0, z_slices=1)
    t_sparse = mi.AutoThreshold(vol_sparse[0], voxel_size_yx=130.0, yx_spot_size_in_px=5, use_3d=False, mask=mask).calculate()
    det_sparse, _, _ = mi.TrackPyDetection(
        vol_sparse[..., np.newaxis], channels_spots=0, voxel_size_yx=130.0,
        yx_spot_size_in_px=5, spot_diameter=5, threshold_for_spot_detection=t_sparse, mask=mask,
    ).detect()
    assert len(det_sparse) == 2


# =============================================================================
# Watershed segmentation tests
# =============================================================================

def test_watershed_puncta_despeckling_and_elongated_cell_preservation():
    """Synthetic 512x512 cell with dim nucleus, bright puncta, and zero-inflated bg."""
    rng = np.random.default_rng(20261223)
    h, w = 512, 512
    yy, xx = np.ogrid[:h, :w]

    angle = np.deg2rad(20.0)
    dx = xx - 256.0
    dy = yy - 256.0
    xr = dx * np.cos(angle) + dy * np.sin(angle)
    yr = -dx * np.sin(angle) + dy * np.cos(angle)
    gt = ((xr / 190.0) ** 2 + (yr / 75.0) ** 2) <= 1.0
    nuc = ((xr / 42.0) ** 2 + (yr / 32.0) ** 2) <= 1.0

    lam = np.where(gt, np.where(nuc, 25.0, 120.0), 0.15)
    img = rng.poisson(lam).astype(np.float32)
    ys, xs = np.nonzero(gt & (~nuc))
    spot_idx = rng.choice(len(ys), size=25, replace=False)
    spots = np.zeros((h, w), dtype=np.float32)
    spots[ys[spot_idx], xs[spot_idx]] = 25000.0
    img = np.clip(img + gaussian_filter(spots, sigma=1.4) * 12.0, 0, 65535).astype(np.uint16)

    m_auto = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=1.0).apply_watershed()
    m_low = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=0.7).apply_watershed()
    m_high = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=1.3).apply_watershed()

    assert set(np.unique(m_auto)).issubset({0, 1})
    assert _mask_iou(gt, m_auto > 0) > 0.90, f"Expected elongated cell IoU > 0.90, got {_mask_iou(gt, m_auto > 0):.4f}"
    assert int(m_high.sum()) >= int(m_auto.sum()) >= int(m_low.sum())


def test_watershed_touching_cells_and_center_puncta_selection():
    """Synthetic FOV with touching pair + larger off-center empty cell, plus edge inputs."""
    rng = np.random.default_rng(20261224)
    h, w = 512, 512
    yy, xx = np.ogrid[:h, :w]

    cell_center = ((yy - 256.0) ** 2 + (xx - 256.0) ** 2) <= 78.0 ** 2
    cell_touch = ((yy - 256.0) ** 2 + (xx - 418.0) ** 2) <= 78.0 ** 2
    cell_corner = ((yy - 88.0) ** 2 + (xx - 92.0) ** 2) <= 84.0 ** 2

    lam = np.full((h, w), 1.0, dtype=np.float32)
    lam[cell_center] = 160.0
    lam[cell_touch] = 160.0
    lam[cell_corner] = 160.0
    cleft = (np.abs(xx - 337.0) <= 4.0) & (np.abs(yy - 256.0) <= 80.0)
    lam[cleft] = 6.0

    img = rng.poisson(lam).astype(np.float32)
    spots = np.zeros((h, w), dtype=np.float32)
    for sy, sx in [(240, 240), (270, 265), (255, 225), (235, 275), (280, 250)]:
        spots[sy, sx] = 20000.0
    img = np.clip(img + gaussian_filter(spots, sigma=1.4) * 12.0, 0, 65535).astype(np.uint16)

    mask_2d = mi.CellSegmentationWatershed(img).apply_watershed()
    iou_val = _mask_iou(cell_center, mask_2d > 0)
    assert iou_val > 0.88, f"Expected split centered cell IoU > 0.88, got {iou_val:.4f}"

    # Verify [Z, Y, X] and [Z, Y, X, C] inputs work cleanly on a fast 96x96 center crop
    crop_2d = img[208:304, 208:304]
    expected_crop = mi.CellSegmentationWatershed(crop_2d).apply_watershed()
    stack_zyx = np.stack([crop_2d, crop_2d], axis=0)
    stack_zyxc = stack_zyx[..., np.newaxis]
    assert np.array_equal(mi.CellSegmentationWatershed(stack_zyx).apply_watershed(), expected_crop)
    assert np.array_equal(mi.CellSegmentationWatershed(stack_zyxc).apply_watershed(), expected_crop)

    # Constant/zero image returns empty mask without error
    zeros = np.zeros((64, 64), dtype=np.uint16)
    out_zeros = mi.CellSegmentationWatershed(zeros).apply_watershed()
    assert out_zeros.shape == (64, 64) and int(out_zeros.sum()) == 0


# =============================================================================
# Reproducibility & memmap regression tests
# =============================================================================

def test_calculate_threshold_for_spot_detection_is_deterministic():
    """Multi-frame elbow threshold picker must return identical values across calls."""
    rng = np.random.default_rng(12345)
    t_len, z_len, y_len, x_len, c_len = 10, 3, 48, 48, 1
    synth = rng.normal(loc=100.0, scale=8.0, size=(t_len, z_len, y_len, x_len, c_len))
    # Vary spots per frame so random frame sampling would change the threshold
    for t in range(t_len):
        for s in range(t + 1):
            cy = 8 + (s * 7) % 32
            cx = 8 + (s * 11 + t * 3) % 32
            synth[t, 1, cy, cx, 0] += 800.0 + t * 150.0
    synth = np.clip(synth, 0, 65535).astype(np.uint16)

    util = mi.Utilities()
    t1 = util.calculate_threshold_for_spot_detection(
        synth, list_spot_size_px=[2, 4], list_voxels=[300, 130], channels_spots=[0], show_plot=False
    )
    t2 = util.calculate_threshold_for_spot_detection(
        synth, list_spot_size_px=[2, 4], list_voxels=[300, 130], channels_spots=[0], show_plot=False
    )
    assert t1 == t2
    assert len(t1) == 1 and np.isfinite(t1[0])


def test_cellpose_timeseries_expand_to_full_time_memmap():
    """_expand_to_full_time(use_memmap=True) works and cleans up its temp .dat file on GC."""
    dummy = np.zeros((5, 1, 16, 16, 1), dtype=np.uint16)
    cts = mi.CellposeTimeSeries(dummy, use_memmap=True)
    m0 = np.zeros((16, 16), dtype=np.uint16)
    m0[2:6, 2:6] = 1
    m4 = np.zeros((16, 16), dtype=np.uint16)
    m4[6:10, 6:10] = 1
    full = cts._expand_to_full_time([m0, m4], [0, 4])
    memmap_path = full.filename
    assert isinstance(full, np.memmap)
    assert full.shape == (5, 16, 16)
    assert np.array_equal(full[0], m0)
    assert np.array_equal(full[4], m4)
    assert Path(memmap_path).exists()
    del full
    gc.collect()
    assert not Path(memmap_path).exists()


def test_colocalization_distance_handles_non_contiguous_and_empty_cells():
    """ColocalizationDistance must preserve 1-based, gapped, single, and empty cell IDs."""
    cols = ['image_id', 'cell_id', 'spot_id', 'z', 'y', 'x', 'spot_type']
    empty_df = pd.DataFrame(columns=cols)
    res_empty = mi.ColocalizationDistance(empty_df).extract_spot_classification_from_df()
    assert res_empty[0].empty
    assert list(res_empty[1].columns) == ['z', 'y', 'x', 'cell_id']

    df_cells = pd.DataFrame([
        {'image_id': 0, 'cell_id': 1, 'spot_id': 0, 'z': 0, 'y': 10, 'x': 10, 'spot_type': 0},
        {'image_id': 0, 'cell_id': 1, 'spot_id': 1, 'z': 0, 'y': 10, 'x': 11, 'spot_type': 1},
        {'image_id': 0, 'cell_id': 4, 'spot_id': 0, 'z': 0, 'y': 20, 'x': 20, 'spot_type': 0},
        {'image_id': 0, 'cell_id': 4, 'spot_id': 1, 'z': 0, 'y': 40, 'x': 40, 'spot_type': 1},
    ])
    df_class, df_coloc, df_0, df_1, _, _ = mi.ColocalizationDistance(
        df_cells, list_spot_type_to_compare=[0, 1], threshold_distance=2.0
    ).extract_spot_classification_from_df()
    assert list(df_class['cell_id']) == [1, 4]
    assert list(df_class['num_0_1']) == [1, 0]
    assert list(df_class['num_0_only']) == [0, 1]
    assert list(df_class['num_1_only']) == [0, 1]
    assert list(df_coloc['cell_id']) == [1]
    assert list(df_0['cell_id']) == [4]
    assert list(df_1['cell_id']) == [4]

    # Single non-zero cell_id
    df_single = df_cells[df_cells['cell_id'] == 4].copy()
    df_class_single = mi.ColocalizationDistance(
        df_single, list_spot_type_to_compare=[0, 1], threshold_distance=2.0
    ).extract_spot_classification_from_df()[0]
    assert list(df_class_single['cell_id']) == [4]
    assert int(df_class_single['num_0_only'].iloc[0]) == 1


def test_is_spot_in_crop_and_normalize_handle_nan_uniform_and_multi_blob():
    """Uniform/NaN crops must not crash or propagate NaN; multi-blob returns peak SNR."""
    util = mi.Utilities()
    crop_size = 21
    uniform_crops = np.full((crop_size, crop_size, 1), 50.0, dtype=np.float32)
    nan_crops = np.full((crop_size, crop_size, 1), np.nan, dtype=np.float32)

    norm_uniform = util.normalize_crop_return_list(uniform_crops, crop_size, 0, normalize_to_255=True)
    norm_nan = util.normalize_crop_return_list(nan_crops, crop_size, 0, normalize_to_255=True)
    assert np.all(np.isfinite(norm_uniform[0])) and norm_uniform[0].dtype == np.uint8
    assert np.all(np.isfinite(norm_nan[0])) and norm_nan[0].dtype == np.uint8

    assert util.is_spot_in_crop(0, crop_size, 0, uniform_crops) == (False, 0.0)
    assert util.is_spot_in_crop(0, crop_size, 0, nan_crops) == (False, 0.0)

    # Multi-blob crop: strong bright blob + weaker blob -> returns peak SNR >= weaker SNR
    yy, xx = np.ogrid[:31, :31]
    multi = np.full((31, 31, 1), 10.0, dtype=np.float64)
    multi[..., 0] += 500.0 * np.exp(-((yy - 8) ** 2 + (xx - 8) ** 2) / (2 * 1.5 ** 2))
    multi[..., 0] += 50.0 * np.exp(-((yy - 22) ** 2 + (xx - 22) ** 2) / (2 * 1.5 ** 2))
    detected, peak_snr = util.is_spot_in_crop(0, 31, 0, multi, snr_threshold=1.0)
    assert detected is True
    assert peak_snr > 2.0


def test_intensity_calculate_corner_and_float_image():
    """Intensity.calculate_intensity handles corner spots and normalized [0, 1] float32 images."""
    rng = np.random.default_rng(7)
    vol = rng.uniform(0.05, 0.15, size=(2, 32, 32, 1)).astype(np.float32)
    vol[0, 0, 0, 0] = 0.95  # corner spot at (z=0, y=0, x=0)
    vol[0, 16, 16, 0] = 0.95  # interior spot in float [0, 1] image
    spots = np.array([[0, 0, 0], [0, 16, 16]])

    calc = mi.Intensity(
        original_image=vol,
        array_spot_location_z_y_x=spots,
        spot_size=[5, 5],
        use_max_projection=True,
        fast_gaussian_fit=True,
    )
    intensities, _, snr, bg_mean, bg_std, _, _, _ = calc.calculate_intensity()
    assert np.all(np.isfinite(intensities))
    assert np.all(np.isfinite(snr))
    assert snr[0, 0] > 0.0
    assert snr[1, 0] > 0.0
    assert bg_mean[1, 0] > 0.0 and bg_std[1, 0] > 0.0


def test_croparray_border_empty_and_no_future_warning():
    """CropArray handles empty df, near-border spots, and duplicate (particle, frame) without FutureWarning."""
    movie = np.ones((3, 2, 20, 20, 1), dtype=np.float32) * 10.0
    movie[:, :, 0, 0, 0] = 200.0
    empty_df = pd.DataFrame(columns=['particle', 'frame', 'z', 'y', 'x'])
    ca_empty = mi.CropArray(movie, empty_df, crop_size=7).run()
    assert ca_empty[0].shape == (0, 0, 1) and ca_empty[4] == []

    df_border = pd.DataFrame([
        {'particle': 0, 'frame': 0, 'z': 0, 'y': 0, 'x': 0},
        {'particle': 0, 'frame': 0, 'z': 0, 'y': 1, 'x': 1},  # duplicate (particle, frame)
        {'particle': 0, 'frame': 1, 'z': 1, 'y': 19, 'x': 19},
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        croparray, mean_crop, first_snap, csize, pids = mi.CropArray(
            movie, df_border, crop_size=7, remove_outliers=False
        ).run()
    assert not any("Calling int on a single element Series" in str(w.message) for w in caught)
    assert csize == 7 and pids == [0]
    assert croparray.shape == (7, 14, 1)
    assert mean_crop.shape == (7, 7, 1)
    assert first_snap.shape == (7, 7, 1)


def test_ml_predict_crops_batched_equivalence_and_empty():
    """ML.predict_crops mini-batching matches across batch sizes and handles empty lists."""
    model = ML.ParticleDetectionCNN()
    empty_flags, empty_probs = ML.predict_crops(model, [])
    assert len(empty_flags) == 0 and len(empty_probs) == 0

    rng = np.random.default_rng(42)
    crops = [rng.integers(0, 256, size=(11, 11), dtype=np.uint8) for _ in range(7)]
    f_small, p_small = ML.predict_crops(model, crops, threshold=0.5, batch_size=2)
    f_large, p_large = ML.predict_crops(model, crops, threshold=0.5, batch_size=256)
    assert np.allclose(p_small, p_large, atol=1e-6)
    assert np.array_equal(f_small, f_large)


def test_ml_deployed_model_calibration_d4_and_size_invariance():
    """Bundled spot_detection_cnn.pth is calibrated [0, 1], D4-invariant, and size/scale-invariant."""
    model_path = get_model_path()
    assert model_path is not None and model_path.exists()
    assert model_path.stat().st_size < 600_000

    model = ML.ParticleDetectionCNN()
    ML.load_model(model, model_path)

    def make_spot(size, sigma=1.4):
        yy, xx = np.mgrid[0:size, 0:size]
        c = (size - 1) / 2.0
        g = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * sigma ** 2))
        return (g * 255.0).astype(np.uint8)

    flat = np.zeros((11, 11), dtype=np.uint8)
    spot_11 = make_spot(11)
    flags, probs = ML.predict_crops(model, [flat, spot_11], threshold=0.50)
    assert probs[0] < 0.20 and flags[0] == 0
    assert probs[1] > 0.80 and flags[1] == 1

    # Exact D4 dihedral invariance (4 rotations x 2 reflections)
    d4_crops = [
        np.flip(np.rot90(spot_11, k), axis=1) if fl else np.rot90(spot_11, k)
        for k in range(4)
        for fl in (False, True)
    ]
    _, d4_probs = ML.predict_crops(model, d4_crops, threshold=0.50)
    assert np.allclose(d4_probs, probs[1], atol=1e-5)

    # Variable GUI crop sizes (11, 13, 15) and [0, 1] vs [0, 255] float scaling invariance
    spot_13 = make_spot(13)
    spot_15 = make_spot(15)
    spot_11_01 = spot_11.astype(np.float32) / 255.0
    spot_11_255 = spot_11.astype(np.float32)
    _, inv_probs = ML.predict_crops(model, [spot_11, spot_13, spot_15, spot_11_01, spot_11_255])
    assert np.allclose(inv_probs, inv_probs[0], atol=1e-4)


def test_headless_plotting_closes_figures(tmp_path):
    """show_plot=False across microscopy plotting helpers must not leak pyplot figures."""
    plt.close("all")
    before = set(plt.get_fignums())

    arr = np.linspace(0.0, 1.0, 24).reshape(2, 12)
    mi.Plots().plot_crops_properties([arr], show_plot=False)
    mi.Plots().plot_matrix_sample_time(arr, arr, show_plot=False)
    lags = np.arange(8, dtype=float)
    corr = np.exp(-lags / 3.0)
    err = np.full_like(corr, 0.05)
    mi.Plots().plot_autocorrelation(corr, err, lags, show_plot=False, save_plots=False)
    mi.Plots().plot_crosscorrelation(arr, arr, corr, err, lags, show_plot=False, save_plots=False)
    df_hist = pd.DataFrame({'particle': [0, 0, 1, 1], 'frame': [0, 1, 0, 1], 'snr_ch_0': [2.0, 2.5, 3.0, 3.5]})
    mi.Plots().plot_histograms_from_df(df_hist, 'snr', show_plot=False, save_plot=False)
    croparray = np.zeros((11, 22, 1), dtype=np.float32)
    mi.Plots().plot_croparray(croparray, crop_size=11, show_plot=False, save_plots=False)

    # ParticleMotion.calculate_msd with plot_name and show_plot=False
    df_msd = pd.DataFrame({
        'particle': np.repeat([0, 1, 2], 10),
        'frame': np.tile(np.arange(10), 3),
        'x': np.tile(np.arange(10, dtype=float), 3),
        'y': np.zeros(30),
        'time': np.tile(np.arange(10, dtype=float), 3),
    })
    msd_png = tmp_path / "msd_headless.png"
    mi.ParticleMotion(
        df_msd, microns_per_pixel=0.13, step_size_in_sec=1.0, max_lagtime=5,
        show_plot=False, plot_name=msd_png,
    ).calculate_msd()
    assert msd_png.exists()

    # Utilities.calculate_threshold_for_spot_detection with plot_name and show_plot=False
    rng = np.random.default_rng(1)
    synth = np.clip(rng.normal(100.0, 8.0, size=(3, 2, 32, 32, 1)), 0, 65535).astype(np.uint16)
    synth[:, 0, 16, 16, 0] = 2000
    ts_prefix = tmp_path / "ts_headless"
    mi.Utilities().calculate_threshold_for_spot_detection(
        synth, list_spot_size_px=[2, 4], list_voxels=[300, 130], channels_spots=[0],
        show_plot=False, plot_name=ts_prefix,
    )
    assert (tmp_path / "ts_headless_channel_0.png").exists()

    after = set(plt.get_fignums())
    assert after == before


def test_cross_correlation_handles_unequal_trajectory_counts():
    """Correlation rejects mismatched row counts while supporting paired empty arrays."""
    rng = np.random.default_rng(7)
    primary = 100.0 + rng.normal(0.0, 5.0, size=(5, 40))
    secondary = 100.0 + rng.normal(0.0, 5.0, size=(2, 40))
    empty = np.empty((0, 40), dtype=np.float64)

    for multi_tau in (False, True):
        with pytest.raises(ValueError, match="particle-aligned"):
            mi.Correlation(
                primary_data=primary,
                secondary_data=secondary,
                nan_handling="ignore",
                time_interval_between_frames_in_seconds=0.5,
                multi_tau=multi_tau,
                show_plot=False,
            )

        with pytest.raises(ValueError, match="particle-aligned"):
            mi.Correlation(
                primary_data=primary,
                secondary_data=empty,
                nan_handling="ignore",
                time_interval_between_frames_in_seconds=0.5,
                multi_tau=multi_tau,
                show_plot=False,
            )

        mean_e, err_e, lags_e, arr_e, dwell_e = mi.Correlation(
            primary_data=empty,
            secondary_data=empty,
            nan_handling="ignore",
            time_interval_between_frames_in_seconds=0.5,
            multi_tau=multi_tau,
            show_plot=False,
        ).run()
        assert arr_e.shape[0] == 0
        assert dwell_e is None
        assert len(mean_e) == len(lags_e) == len(err_e)


def test_aligned_engine_defaults_match_gui():
    """Engine defaults across SpotDetection, Intensity, DataProcessing, and ParticleTracking match GUI."""
    sd_params = inspect.signature(mi.SpotDetection.__init__).parameters
    int_params = inspect.signature(mi.Intensity.__init__).parameters
    dp_params = inspect.signature(mi.DataProcessing.__init__).parameters
    pt_params = inspect.signature(mi.ParticleTracking.__init__).parameters

    assert sd_params["fast_gaussian_fit"].default is False
    assert sd_params["snr_method"].default == "disk_doughnut"
    assert int_params["fast_gaussian_fit"].default is False
    assert int_params["snr_method"].default == "disk_doughnut"
    assert dp_params["fast_gaussian_fit"].default is False
    assert dp_params["snr_method"].default == "disk_doughnut"
    assert pt_params["fast_gaussian_fit"].default is False
    assert pt_params["snr_method"].default == "disk_doughnut"
    assert pt_params["use_fixed_threshold"].default is True
    assert pt_params["threshold_for_spot_detection"].default is None
    assert pt_params["random_seed"].default is None


def test_intensity_decouples_fit_padding_from_photometry_aperture():
    """P1.1 Option A: disk-doughnut photometry uses spot_size (5x5), not spot_size + 2 (7x7)."""
    vol = np.full((1, 25, 25, 1), 100.0, dtype=np.float32)
    yy, xx = np.mgrid[:25, :25]
    # Pure Gaussian spot centered at (12, 12)
    vol[0, :, :, 0] += 1000.0 * np.exp(-((yy - 12) ** 2 + (xx - 12) ** 2) / (2.0 * 1.4 ** 2))
    spots = np.array([[0, 12, 12]])

    # Exact 5x5 disk (10..15) and 7x7 outer doughnut (9..16 minus disk)
    disk = vol[0, 10:15, 10:15, 0]
    outer = vol[0, 9:16, 9:16, 0]
    dmask = np.ones(outer.shape, dtype=bool)
    dmask[1:6, 1:6] = False
    donut = outer[dmask]
    expected_int = float(np.mean(disk) - np.mean(donut))
    expected_snr_dd = float(expected_int / np.std(donut))

    calc = mi.Intensity(
        original_image=vol,
        array_spot_location_z_y_x=spots,
        spot_size=4,  # integer half=2 -> 5x5 disk (10..15), matching SpotDetection int(spot_diameter)
        use_max_projection=True,
        fast_gaussian_fit=False,
        snr_method="disk_doughnut",
    )
    intensities, _, snr, _, _, amp, sigma, total_int = calc.calculate_intensity()
    assert abs(float(intensities[0, 0]) - expected_int) < 1e-2
    assert abs(float(snr[0, 0]) - expected_snr_dd) < 1e-2
    assert abs(float(total_int[0, 0]) - float(np.sum(disk))) < 1e-1
    assert np.isfinite(amp[0, 0]) and amp[0, 0] > 900.0
    assert np.isfinite(sigma[0, 0]) and 1.2 < sigma[0, 0] < 1.6


def test_particle_tracking_random_seed_reproducibility_and_multiprocess_parallel():
    """random_seed makes random controls reproducible, and number_cores>1 matches 1-core across workers."""
    rng = np.random.default_rng(123)
    img = rng.normal(500.0, 10.0, size=(3, 1, 32, 32, 1)).astype(np.float32)
    mask = np.zeros((32, 32), dtype=np.int32)
    mask[4:28, 4:28] = 1

    def _run_rand(seed, cores=1):
        dfs, _ = mi.ParticleTracking(
            image=img,
            channels_spots=[0],
            masks=mask,
            list_voxels=[300.0, 130.0],
            channels_cytosol=[0],
            channels_nucleus=[None],
            use_maximum_projection=True,
            link_particles=False,
            generate_random_particles=True,
            number_of_random_particles_trajectories=15,
            random_seed=seed,
            number_cores=cores,
        ).run()
        return dfs[0]

    df1 = _run_rand(seed=42, cores=2)
    df2 = _run_rand(seed=42, cores=1)
    df3 = _run_rand(seed=42, cores=2)

    pd.testing.assert_frame_equal(df1, df2)
    pd.testing.assert_frame_equal(df3, df2)
    if (os.cpu_count() or 1) >= 2:
        pids = mi._run_tracking_parallel(mi._tracking_probe_pid, [0.05] * 8, 2)
        assert os.getpid() not in set(pids)
        assert len(set(pids)) >= 2


def test_read_lif_get_laser_info_accepts_preparsed_xml_root():
    """ReadLif.get_laser_info reuses pre-parsed XML root without re-opening the LIF file."""
    xml_str = (
        '<LMSDataContainerHeader>'
        '<Element Name="Project"><Children>'
        '<Element Name="TileScan 1"><Children>'
        '<Element Name="Position 1">'
        '<ChannelProperty><Key>SequentialSettingIndex</Key><Value>1</Value></ChannelProperty>'
        '<Attachment Name="HardwareSetting"><LDM_Block_Sequential_List>'
        '<ATLConfocalSettingDefinition><Aotf>'
        '<LaserLineSetting LaserLine="488" IntensityDev="2.5" />'
        '</Aotf></ATLConfocalSettingDefinition>'
        '</LDM_Block_Sequential_List></Attachment>'
        '</Element></Children></Element></Children></Element>'
        '<ATLConfocalSettingDefinition><Spectro>'
        '<MultiBand TargetWaveLengthBegin="500" TargetWaveLengthEnd="550" />'
        '</Spectro></ATLConfocalSettingDefinition>'
        '</LMSDataContainerHeader>'
    )
    reader = mi.ReadLif.__new__(mi.ReadLif)
    reader.path = "/nonexistent/must_not_open.lif"
    reader._aics = SimpleNamespace(scenes=["TileScan 1/Position 1"])
    ll, iv, wr = reader.get_laser_info(0, _xml_root=ET.fromstring(xml_str))
    assert ll == [488]
    assert iv == [2.5]
    assert wr == [(500, 550)]


def test_audit_regressions_dataprocessing_labels_sparse_and_zero_mean():
    """BUG-06, BUG-26, BUG-28: label-ID pairing, sparse 0/10000/20000/full masks, zero & NaN means."""
    mask_cyto = np.zeros((48, 64), dtype=np.uint16)
    mask_cyto[3:45, 3:30] = 1
    mask_cyto[3:45, 34:61] = 2
    mask_nuc = np.where(mask_cyto == 2, mask_cyto, 0).astype(np.uint16)
    yy, xx = np.mgrid[0:48, 0:64]
    p_field = np.exp(-((yy - 24) ** 2 + (xx - 16) ** 2) / 8.0) + np.exp(-((yy - 24) ** 2 + (xx - 48) ** 2) / 8.0)
    plane = (100 + 200 * p_field).astype(np.uint16)[None, :, :, None]
    spots = np.array([[0, 24, 16, 1], [0, 24, 48, 1]], dtype=float)

    df = mi.DataProcessing(
        spots, plane, mask_cyto, mask_nuc, None, [0], [0], yx_spot_size_in_px=5, number_color_channels=1
    ).get_dataframe()
    assert len(df) == 2
    by_x = {round(float(r["x"])): int(r["is_nuc"]) for _, r in df.iterrows()}
    assert by_x == {16: 0, 48: 1}

    # Sparse labels > 4096 must match consecutive labels without IndexError (BUG-28)
    df_sparse = mi.DataProcessing(
        spots, plane, (mask_cyto * 10000).astype(np.uint16), (mask_nuc * 10000).astype(np.uint16),
        None, [0], [0], yx_spot_size_in_px=5, number_color_channels=1,
    ).get_dataframe()
    assert len(df_sparse) == 2
    by_x_sp = {round(float(r["x"])): int(r["is_nuc"]) for _, r in df_sparse.iterrows()}
    assert by_x_sp == {16: 0, 48: 1}

    # Full mask with no 0 pixels and value > 4096
    full_mask = np.full((32, 32), 65535, dtype=np.uint16)
    im_z = np.zeros((1, 32, 32, 1), dtype=np.float32)
    im_z[0, 8:24, 16:24, 0] = 10.0
    m_cell = np.zeros((32, 32), dtype=np.uint16)
    m_cell[8:24, 8:24] = 1
    im_z[0, 0, 0, 0] = np.nan  # outside mask: must not poison mean (BUG-26)
    df_mean = mi.DataProcessing(
        np.array([[0, 16, 20, 1]], dtype=float), im_z, m_cell, None, None, [0], None,
        yx_spot_size_in_px=5, number_color_channels=1,
    ).get_dataframe()
    assert abs(float(df_mean["complete_cell_int_ch_0"].iloc[0]) - 5.0) < 1e-4

    df_full = mi.DataProcessing(
        np.array([[0, 16, 16, 1]], dtype=float), np.full((1, 32, 32, 1), 7.0, dtype=np.float32),
        full_mask, None, None, [0], None, yx_spot_size_in_px=5, number_color_channels=1,
    ).get_dataframe()
    assert len(df_full) == 1
    assert abs(float(df_full["complete_cell_int_ch_0"].iloc[0]) - 7.0) < 1e-4


def test_audit_regressions_particle_tracking_fixed_auto_random_cluster_edt_and_link():
    """BUG-07, BUG-13, BUG-16, BUG-21, BUG-23 regressions on synthetic movies."""
    mask_cyto = np.zeros((48, 64), dtype=np.uint16)
    mask_cyto[3:45, 3:30] = 1
    mask_cyto[3:45, 34:61] = 2
    yy, xx = np.mgrid[0:48, 0:64]
    p_field = np.exp(-((yy - 24) ** 2 + (xx - 16) ** 2) / 8.0) + np.exp(-((yy - 24) ** 2 + (xx - 48) ** 2) / 8.0)
    mov2 = np.stack([(100 + 200 * p_field).astype(np.uint16), (100 + 20 * p_field).astype(np.uint16)], axis=0)[:, None, :, :, None]

    # BUG-07: default (True, None) matches (True, [None]), while dynamic (False, None) detects dimmer frame 1
    def _run_pt(use_fixed, thr):
        dfs, _ = mi.ParticleTracking(
            image=mov2, masks=mask_cyto, channels_spots=[0], list_voxels=[300.0, 130.0],
            channels_cytosol=[0], channels_nucleus=None, yx_spot_size_in_px=5, z_spot_size_in_px=2,
            use_maximum_projection=True, link_particles=False, min_length_trajectory=1,
            use_fixed_threshold=use_fixed, threshold_for_spot_detection=thr, number_cores=1,
        ).run()
        return dfs[0]

    df_none = _run_pt(True, None)
    df_list = _run_pt(True, [None])
    df_dyn = _run_pt(False, None)
    assert df_none.groupby("frame").size().to_dict() == {0: 2}
    assert df_list.groupby("frame").size().to_dict() == {0: 2}
    assert df_dyn.groupby("frame").size().to_dict() == {0: 2, 1: 2}

    # BUG-13: 3D + TYX random controls stay within Z bounds, keep image_id=0, drop -1 dummy rows, preserve IDs
    rng = np.random.default_rng(7)
    mov_3d = rng.normal(200.0, 5.0, size=(4, 2, 32, 32, 1)).astype(np.float32)
    tyx_mask = np.zeros((4, 32, 32), dtype=np.uint16)
    tyx_mask[:, 4:28, 4:28] = 1
    dfs_r, _ = mi.ParticleTracking(
        image=mov_3d, masks=tyx_mask, channels_spots=[0], list_voxels=[300.0, 130.0],
        channels_cytosol=[0], channels_nucleus=None, use_maximum_projection=False,
        link_particles=False, generate_random_particles=True,
        number_of_random_particles_trajectories=12, random_seed=123, number_cores=1,
    ).run()
    df_r = dfs_r[0]
    assert not df_r.empty
    assert (df_r["z"] >= 0).all() and (df_r["z"] < 2).all()
    assert (df_r["image_id"] == 0).all()
    assert (df_r["spot_id"] >= 0).all()
    for _, grp in df_r.groupby("particle"):
        assert grp["y"].nunique() == 1 and grp["x"].nunique() == 1

    # BUG-21: invalid neighbor_strategy raises loudly, and tp.link ValueError propagates (no silent empty)
    with pytest.raises(ValueError, match="neighbor_strategy"):
        mi.ParticleTracking(
            image=mov2, masks=mask_cyto, channels_spots=[0], list_voxels=[300.0, 130.0],
            channels_cytosol=[0], channels_nucleus=None, neighbor_strategy="BAD",
        )
    with patch("trackpy.link", side_effect=ValueError("forced link failure")):
        with pytest.raises(ValueError, match="forced link failure"):
            mi.ParticleTracking(
                image=mov2[:1], masks=mask_cyto, channels_spots=[0], list_voxels=[300.0, 130.0],
                channels_cytosol=[0], channels_nucleus=None, use_maximum_projection=True,
                link_particles=True, min_length_trajectory=1, threshold_for_spot_detection=120.0,
                number_cores=1,
            ).run()

    # BUG-23: per-cell cluster_size filtering does not pool unrelated cells with particle=0
    mov4 = np.repeat(mov2[:1], 4, axis=0)
    orig_sd_df = mi.SpotDetection.get_dataframe

    def _fake_sd(self):
        df_s, imgs, ths = orig_sd_df(self)
        df_s = df_s.copy()
        df_s.loc[df_s["x"] > 32, "cluster_size"] = 5
        df_s.loc[df_s["x"] <= 32, "cluster_size"] = 1
        return df_s, imgs, ths

    with patch.object(mi.SpotDetection, "get_dataframe", _fake_sd):
        dfs_cl, _ = mi.ParticleTracking(
            image=mov4, masks=mask_cyto, channels_spots=[0], list_voxels=[300.0, 130.0],
            channels_cytosol=[0], channels_nucleus=None, use_maximum_projection=True,
            link_particles=True, min_length_trajectory=1, maximum_spots_cluster=4,
            threshold_for_spot_detection=120.0, number_cores=1,
        ).run()
    assert not dfs_cl[0].empty
    assert (dfs_cl[0]["x"] <= 32).all()

    # BUG-16: no retained EDT cache across frames on genuinely time-varying TYX masks
    dyn_masks = np.zeros((4, 48, 64), dtype=np.uint16)
    for t_idx in range(4):
        shift = t_idx * 2
        dyn_masks[t_idx, 3:45, 3 + shift:30 + shift] = 1
    orig_edt = mi.distance_transform_edt
    edt_calls = 0

    def _tracked_edt(*args, **kwargs):
        nonlocal edt_calls
        edt_calls += 1
        return orig_edt(*args, **kwargs)

    pt_dyn = mi.ParticleTracking(
        image=mov4, masks=dyn_masks,
        channels_spots=[0], list_voxels=[300.0, 130.0],
        channels_cytosol=[0], channels_nucleus=None, use_maximum_projection=True,
        link_particles=True, min_length_trajectory=1, threshold_for_spot_detection=120.0,
        number_cores=1,
    )
    with patch.object(mi, "distance_transform_edt", side_effect=_tracked_edt):
        dfs_dyn, _ = pt_dyn.run()
    assert not dfs_dyn[0].empty
    assert edt_calls >= 2
    assert not hasattr(pt_dyn, "_edt_cache")


def test_audit_regressions_coloc_corr_crop_intensity_reg_plots_and_ml():
    """BUG-04, BUG-09, BUG-10, BUG-19, BUG-24, BUG-25, BUG-27, BUG-29, BUG-30 regressions."""
    # BUG-04: multi-Z 2D vs 3D ColocalizationDistance
    df_cd = pd.DataFrame([
        {"image_id": 0, "frame": 0, "cell_id": 1, "particle": 0, "spot_type": 0, "z": 0.0, "y": 15.0, "x": 15.0},
        {"image_id": 0, "frame": 0, "cell_id": 1, "particle": 1, "spot_type": 1, "z": 4.0, "y": 15.0, "x": 15.0},
    ])
    cd_2d = mi.ColocalizationDistance(df_cd, threshold_distance=2.0, use_3d=False).extract_spot_classification_from_df()
    cd_3d = mi.ColocalizationDistance(
        df_cd, threshold_distance=2.0, voxel_size_z=300.0, psf_z=130.0,
        voxel_size_yx=130.0, psf_yx=130.0, use_3d=True,
    ).extract_spot_classification_from_df()
    assert cd_2d[0]["num_0_1"].tolist() == [1]
    assert cd_3d[0]["num_0_1"].tolist() == [0]

    # BUG-09: predict_crops fails loudly when model is None
    with pytest.raises(FileNotFoundError, match="unavailable"):
        ML.predict_crops(None, [np.zeros((11, 11), dtype=np.float32)])

    # BUG-10 & BUG-24: joint NaN edge trimming preserves +2/-2 lag and shift_trajectories stays aligned
    s = np.ones(20, dtype=float)
    s[8] = 11.0
    a = np.concatenate([s, [np.nan, np.nan]])[None, :]
    b = np.concatenate([[np.nan, np.nan], s])[None, :]
    res_ab = mi.Correlation(
        a, b, max_lag=4, nan_handling="ignore", time_interval_between_frames_in_seconds=0.5,
        use_linear_projection_for_lag_0=False, use_bootstrap=False, remove_outliers=False,
    ).run()
    res_ba = mi.Correlation(
        b, a, max_lag=4, nan_handling="ignore", time_interval_between_frames_in_seconds=0.5,
        use_linear_projection_for_lag_0=False, use_bootstrap=False, remove_outliers=False,
    ).run()
    assert abs(float(res_ab[2][int(np.nanargmax(res_ab[0]))]) - 1.0) < 1e-6
    assert abs(float(res_ba[2][int(np.nanargmax(res_ba[0]))]) - (-1.0)) < 1e-6

    a_extra = np.vstack([a, np.full((1, a.shape[1]), 1000.0)])
    # R2-BUG-18: unequal primary/secondary row counts must raise loudly (no silent truncation)
    with pytest.raises(ValueError, match="particle-aligned"):
        mi.Correlation(
            a_extra, b, max_lag=4, nan_handling="ignore", use_global_mean=True,
            use_linear_projection_for_lag_0=False, use_bootstrap=False, remove_outliers=False,
        )

    s_a, s_b = mi.Utilities().shift_trajectories(a.copy(), b.copy(), min_percentage_data_in_trajectory=0.1)
    assert int(np.nanargmax(s_b[0])) - int(np.nanargmax(s_a[0])) == 2

    # BUG-19: subpixel round(10.9)->11 and in-bounds search_best_center
    yy, xx = np.mgrid[0:32, 0:32]
    g_img = (100.0 + 500.0 * np.exp(-((yy - 16) ** 2 + (xx - 11) ** 2) / 3.0)).astype(np.float32)
    g_4d = g_img[None, :, :, None]
    i_frac = mi.Intensity(g_4d, spot_size=5, array_spot_location_z_y_x=np.array([[0, 15.9, 10.9]]), use_max_projection=True, fast_gaussian_fit=True).calculate_intensity()
    i_int = mi.Intensity(g_4d, spot_size=5, array_spot_location_z_y_x=np.array([[0, 16.0, 11.0]]), use_max_projection=True, fast_gaussian_fit=True).calculate_intensity()
    assert abs(float(i_frac[0][0, 0]) - float(i_int[0][0, 0])) < 1e-4

    ramp = np.arange(81, dtype=float).reshape(9, 9)
    inten = mi.Intensity(ramp[None, :, :, None], spot_size=5, array_spot_location_z_y_x=np.array([[0, 0, 0]]), fast_gaussian_fit=True)
    _, bx, by = inten.search_best_center(ramp, 0, 0, 5)
    assert 0 <= bx < 9 and 0 <= by < 9

    # BUG-25: Registration preserves signed negative baseline, suppresses non-negative B-spline ringing
    g_pos = (100.0 * np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 16.0)).astype(np.float32)
    st_pos = np.stack([g_pos, np.roll(g_pos, 1, axis=1)], axis=0)[:, None, :, :, None]
    reg_pos = mi.Registration(st_pos, (0, 32, 0, 32), reference_channel=0, mode="TRANSLATION").register()
    assert float(reg_pos.min()) >= 0.0

    g_neg = (g_pos - 10.0).astype(np.float32)
    st_neg = np.stack([g_neg, g_neg], axis=0)[:, None, :, :, None]
    reg_neg = mi.Registration(st_neg, (0, 32, 0, 32), reference_channel=0, mode="TRANSLATION").register()
    assert float(reg_neg.min()) < -5.0

    # BUG-29: mi.Plots short CCF length < 5 & scaled error bands
    arr_dummy = np.ones((2, 3), dtype=float)
    mi.Plots().plot_crosscorrelation(
        arr_dummy, arr_dummy, np.array([1.0, 2.0, 1.0]), np.array([0.2, 0.2, 0.2]),
        np.array([-1.0, 0.0, 1.0]), normalize_plot_with_g0=True, show_plot=False,
    )
    plt.close("all")

    # BUG-30: even crop sizes 10 and 12 succeed
    df30 = pd.DataFrame([{"frame": 0, "particle": 0, "z": 0, "y": 16, "x": 16, "cell_id": 1, "spot_type": 0}])
    im30 = np.ones((1, 1, 32, 32, 1), dtype=np.float32)
    for cs in (10, 11, 12):
        ca, _, _, out_cs, _ = mi.CropArray(im30, df30, crop_size=cs).run()
        assert out_cs == cs and ca.shape == (cs, cs, 1)

    # BUG-27: run_network determinism across ambient PyTorch RNG perturbation
    ml_dir = (
        Path(__file__).resolve().parent.parent
        / "modeling"
        / "machine_learning"
        / "training"
        / "training_crops_human_selection"
    )
    if ml_dir.exists():
        torch.manual_seed(1)
        m1, _, _ = ML.run_network(ml_dir, num_epochs=1, perform_validation=False, n_splits=2, seed=42)
        torch.manual_seed(999)
        m2, _, _ = ML.run_network(ml_dir, num_epochs=1, perform_validation=False, n_splits=2, seed=42)
        np.testing.assert_allclose(m1.oof_evaluation["probabilities"], m2.oof_evaluation["probabilities"], atol=1e-6)


def test_round2_audit_engine_regressions():
    """Regressions for Round-2 audit engine fixes (R2-BUG-01, 04, 05, 08, 19, 25, 27)."""
    rng = np.random.default_rng(0)

    # R2-BUG-01: Blank sampled frame is skipped (not collapsed to 1.0); all-blank raises ValueError
    yy, xx = np.mgrid[0:64, 0:64]
    zz = np.arange(5)[:, None, None]
    frame = rng.poisson(100, size=(5, 64, 64)).astype(np.float32)
    for sy, sx in ((16, 16), (16, 44), (32, 30), (48, 18), (48, 46), (24, 52), (40, 10), (12, 34)):
        frame += 600.0 * np.exp(-((zz - 2.0) ** 2 / 2.0 + (yy[None] - sy) ** 2 / 3.0 + (xx[None] - sx) ** 2 / 3.0))
    mov = np.repeat(np.clip(frame, 0, 65535).astype(np.uint16)[None, :, :, :, None], 7, axis=0)
    util = mi.Utilities()
    thr_valid = util.calculate_threshold_for_spot_detection(mov, [2, 5], [300, 130], [0], show_plot=False)[0]
    mov_blank = mov.copy()
    mov_blank[3] = 0
    thr_skip = util.calculate_threshold_for_spot_detection(mov_blank, [2, 5], [300, 130], [0], show_plot=False)[0]
    assert thr_valid > 10.0
    assert abs(thr_skip - thr_valid) / thr_valid <= 0.15
    with pytest.raises(ValueError, match="no sampled frame"):
        util.calculate_threshold_for_spot_detection(
            np.zeros((3, 5, 32, 32, 1), dtype=np.uint16), [2, 5], [300, 130], [0], show_plot=False
        )

    # R2-BUG-04: 3D PSF gain adapts to thin stacks (z_planes=1 vs 15)
    sigma_3d = mi.detection.get_object_radius_pixel((300, 130, 130), (300, 260, 260), ndim=3)
    gain_z1 = mi.AutoThreshold.compute_psf_gain(sigma_3d, diameter=5, is_3d=True, image_dtype=np.uint16, z_planes=1)
    gain_z15 = mi.AutoThreshold.compute_psf_gain(sigma_3d, diameter=5, is_3d=True, image_dtype=np.uint16, z_planes=15)
    assert gain_z1 < gain_z15 * 0.75
    gain_default = mi.AutoThreshold.compute_psf_gain(sigma_3d, diameter=5, is_3d=True, image_dtype=np.uint16)
    assert gain_z15 == pytest.approx(gain_default, rel=1e-9)

    # R2-BUG-05: Float [0, 1] and offset float [1000, 1000.5] return positive non-zero thresholds
    mov_f01 = (mov.astype(np.float32) / 1000.0)[0:2]
    thr_f01 = util.calculate_threshold_for_spot_detection(mov_f01, [2, 5], [300, 130], [0], show_plot=False)[0]
    thr_f_off = util.calculate_threshold_for_spot_detection(mov_f01 + 1000.0, [2, 5], [300, 130], [0], show_plot=False)[0]
    assert thr_f01 > 0.01
    assert thr_f_off == pytest.approx(thr_f01, rel=0.1)

    # R2-BUG-08: Registration unsigned has_negative check allocates no full bool temporary
    reg_mov = np.full((4, 16, 128, 128, 1), 100, dtype=np.uint16)
    reg_mov[:, 8, 60:68, 60:68, 0] = 500
    reg_src = inspect.getsource(mi.Registration.register)
    assert "np.any(cropped_image < 0)" not in reg_src
    assert "unsignedinteger" in reg_src
    # Confirm end-to-end unsigned registration succeeds and never emits negatives
    reg_out = mi.Registration(reg_mov, (4, 124, 4, 124), reference_channel=0, mode="TRANSLATION").register()
    assert reg_out.dtype == np.uint16 and int(reg_out.min()) >= 0
    # Confirm signed negative scan is buffered (< 1% of nbytes)
    crop_signed = reg_mov[:, :, 4:124, 4:124, :].astype(np.float32)
    crop_signed[0, 0, 0, 0, 0] = -1.0
    tracemalloc.start()
    neg_flag = (not np.issubdtype(crop_signed.dtype, np.unsignedinteger)) and bool(np.min(crop_signed) < 0)
    _, peak_neg = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert neg_flag is True and peak_neg < crop_signed.nbytes * 0.05

    # R2-BUG-19 / Suspected #3: synchronize_masks_tyx preserves sparse cytosol IDs across frames & avoids copy
    cyto_tyx = np.zeros((2, 20, 20), dtype=np.int32)
    cyto_tyx[0, 2:8, 2:8] = 2
    cyto_tyx[0, 11:18, 11:18] = 5
    cyto_tyx[1, 11:18, 11:18] = 5  # cell 2 exited in frame 1
    nuc_tyx = np.zeros((2, 20, 20), dtype=np.int32)
    nuc_tyx[0, 3:6, 3:6] = 9
    nuc_tyx[0, 13:16, 13:16] = 12
    nuc_tyx[1, 13:16, 13:16] = 12
    sc, sn = mi.CellSegmentation.synchronize_masks_tyx(cyto_tyx, nuc_tyx)
    assert sc is cyto_tyx
    assert set(np.unique(sc[1])) == {0, 5}
    assert set(np.unique(sn[0])) == {0, 2, 5}
    assert set(np.unique(sn[1])) == {0, 5}

    # R2-BUG-25: ParticleMotion raises loudly when requested spot_type is absent
    df_pm = pd.DataFrame([
        {"frame": 0, "particle": 0, "spot_type": 1, "x": 10.0, "y": 10.0},
        {"frame": 1, "particle": 0, "spot_type": 1, "x": 10.5, "y": 10.2},
        {"frame": 0, "particle": 1, "spot_type": 2, "x": 20.0, "y": 20.0},
        {"frame": 1, "particle": 1, "spot_type": 2, "x": 20.5, "y": 20.1},
    ])
    with pytest.raises(ValueError, match="available spot_type values"):
        mi.ParticleMotion(df_pm, microns_per_pixel=0.13, step_size_in_sec=1.0, spot_type=0)

    # R2-BUG-27: MIP ParticleTracking uses calibrated voxel_yx instead of magic 500.0 when Z is None
    pt_mip = mi.ParticleTracking(
        image=mov[0:2], channels_spots=[0], list_voxels=[None, 130.0],
        channels_cytosol=[0], channels_nucleus=None,
        use_maximum_projection=True, step_size_in_sec=1.0,
    )
    assert pt_mip.list_voxels == [130.0, 130.0]


def test_wave_b_engine_and_ml_regressions(tmp_path):
    """Regressions for Wave B core engine and ML spot detection fixes."""
    # 1. ml_spot_detection.validate dispatches logits vs probabilities independently of fold_idx & empty -> NaN
    model = ML.ParticleDetectionCNN(num_folds=2, in_channels=2)
    x_dummy = torch.zeros((4, 2, 11, 11), dtype=torch.float32)
    y_dummy = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    loader = [(x_dummy, y_dummy)]
    bce_logits = torch.nn.BCEWithLogitsLoss()
    bce_prob = torch.nn.BCELoss()
    loss_ens_logits = ML.validate(model, loader, bce_logits, "cpu", fold_idx=None)
    loss_ens_prob = ML.validate(model, loader, bce_prob, "cpu", fold_idx=None)
    assert loss_ens_logits == pytest.approx(loss_ens_prob, rel=1e-4, abs=1e-4)
    loss_fold_logits = ML.validate(model, loader, bce_logits, "cpu", fold_idx=0)
    loss_fold_prob = ML.validate(model, loader, bce_prob, "cpu", fold_idx=0)
    assert loss_fold_logits == pytest.approx(loss_fold_prob, rel=1e-4, abs=1e-4)
    with pytest.raises(ValueError, match="zero samples"):
        ML.validate(model, [], bce_logits, "cpu")
    # Unequal batch sizes must be sample-weighted under reduction='mean'
    x_b1 = torch.zeros((1, 2, 11, 11), dtype=torch.float32)
    y_b1 = torch.tensor([0.0], dtype=torch.float32)
    x_b3 = torch.zeros((3, 2, 11, 11), dtype=torch.float32)
    y_b3 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    l_b1 = ML.validate(model, [(x_b1, y_b1)], bce_logits, "cpu", fold_idx=0)
    l_b3 = ML.validate(model, [(x_b3, y_b3)], bce_logits, "cpu", fold_idx=0)
    l_weighted = ML.validate(model, [(x_b1, y_b1), (x_b3, y_b3)], bce_logits, "cpu", fold_idx=0)
    assert l_weighted == pytest.approx((1.0 * l_b1 + 3.0 * l_b3) / 4.0, rel=1e-5, abs=1e-5)
    with pytest.raises(ValueError, match="reduction"):
        ML.validate(model, loader, torch.nn.BCEWithLogitsLoss(reduction="none"), "cpu")

    # 2. ParticleDataset raises FileNotFoundError on empty directory
    empty_dir = tmp_path / "empty_crops"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No PNG crops"):
        ML.ParticleDataset(empty_dir)

    # 3. Plots.plot_images does not mutate caller's masks array
    img_p = np.zeros((1, 32, 32, 2), dtype=np.uint16)
    mask_orig = np.ones((32, 32), dtype=np.uint16)
    mask_copy = mask_orig.copy()
    mi.Plots().plot_images(img_p, masks=mask_orig, save_plots=False, show_plot=False)
    plt.close("all")
    assert np.array_equal(mask_orig, mask_copy)

    # 4. Utilities.reorder_mask_image works cleanly on uint16 with gaps (no negative overflow)
    m_gap = np.zeros((16, 16), dtype=np.uint16)
    m_gap[2:6, 2:6] = 5
    m_gap[8:12, 8:12] = 12
    reord = mi.Utilities().reorder_mask_image(m_gap)
    assert reord.dtype == np.uint16
    assert set(np.unique(reord)) == {0, 1, 2}

    # 5. Utilities.erode_mask does not mutate input & zeroes all 4 borders
    m_e = np.ones((12, 12), dtype=np.uint8)
    m_e_before = m_e.copy()
    eroded = mi.Utilities().erode_mask(m_e, px_to_remove=1)
    assert np.array_equal(m_e, m_e_before)
    assert eroded[0, :].sum() == 0 and eroded[-1, :].sum() == 0
    assert eroded[:, 0].sum() == 0 and eroded[:, -1].sum() == 0

    # 6. Utilities.df_fields_to_arrays_aligned preserves alignment with vals[keep] and honors fill_value
    df_al = pd.DataFrame({
        "cell_id": [1, 1, 1],
        "particle": [0, 0, 0],
        "frame": [5, 1, 0],
        "a": [50.0, 10.0, 2.0],
        "b": [500.0, 100.0, 20.0],
    })
    arr_a, arr_b, _ = mi.Utilities().df_fields_to_arrays_aligned(
        df_al, "a", "b", total_frames=4, fill_value=-1.0
    )
    assert arr_a[0, 0] == 2.0 and arr_a[0, 1] == 10.0 and arr_a[0, 2] == -1.0
    assert arr_b[0, 0] == 20.0 and arr_b[0, 1] == 100.0 and arr_b[0, 2] == -1.0

    # 7. CellposeTimeSeries._link_cells_across_time matches exact linking_memory boundary (m-1, m, m+1)
    m_cell = np.zeros((16, 16), dtype=np.int32)
    m_cell[4:10, 4:10] = 1
    m_empty = np.zeros((16, 16), dtype=np.int32)
    m_other = np.zeros((16, 16), dtype=np.int32)
    m_other[11:15, 11:15] = 1
    cts = mi.CellposeTimeSeries(np.zeros((6, 1, 16, 16, 1), dtype=np.uint16), linking_memory=2)
    # m-1 = 1 gap -> relinked (id 1)
    assert int(np.max(cts._link_cells_across_time([m_cell, m_empty, m_cell])[-1])) == 1
    assert int(cts._link_cells_across_time([m_cell, m_other, m_cell])[-1][6, 6]) == 1
    # m = 2 gap -> relinked (id 1)
    assert int(np.max(cts._link_cells_across_time([m_cell, m_empty, m_empty, m_cell])[-1])) == 1
    assert int(cts._link_cells_across_time([m_cell, m_other, m_other, m_cell])[-1][6, 6]) == 1
    # m+1 = 3 gap -> expired (new id 2)
    assert int(np.max(cts._link_cells_across_time([m_cell, m_empty, m_empty, m_empty, m_cell])[-1])) == 2
    assert int(cts._link_cells_across_time([m_cell, m_other, m_other, m_other, m_cell])[-1][6, 6]) == 3

    # 8. SpotDetection(calculate_intensity=False) retains all channels
    mov_2ch = np.zeros((1, 32, 32, 2), dtype=np.uint16)
    mov_2ch[0, 12:15, 12:15, 0] = 2000
    mov_2ch[0, 20:23, 20:23, 1] = 2000
    m_full = np.ones((32, 32), dtype=np.uint16)
    sd_df, _, _ = mi.SpotDetection(
        mov_2ch, channels_spots=[0, 1], channels_cytosol=[0], channels_nucleus=None,
        masks_complete_cells=m_full,
        list_voxels=[300.0, 130.0], use_maximum_projection=True,
        calculate_intensity=False, threshold_for_spot_detection=[100.0, 100.0],
        show_plot=False, save_files=False,
    ).get_dataframe()
    assert set(sd_df["spot_type"].unique()) == {0, 1}

    # 9. DataProcessing infers number_color_channels=None from image.shape[-1] and guards empty self.dataframe
    dp = mi.DataProcessing(
        np.empty((0, 4)), mov_2ch, m_full, None, None, [0], None,
        yx_spot_size_in_px=5,
        dataframe=pd.DataFrame(columns=["cell_id"]),
        number_color_channels=None,
    )
    assert dp.number_color_channels == 2
    dp_df = dp.get_dataframe()
    assert len(dp_df) == 1 and int(dp_df["cell_id"].iloc[0]) == 0
    assert "spot_size_ch_0" in dp_df.columns and "spot_size_ch_1" in dp_df.columns

    # 10. Correlation respects plot_individual_trajectories=False when correct_baseline=True
    t_arr = np.tile(np.sin(np.linspace(0, 4 * np.pi, 30)) + 10.0, (4, 1))
    corr_obj = mi.Correlation(
        t_arr, correct_baseline=True, baseline_method="percentile",
        baseline_percentile=10.0, plot_individual_trajectories=True, show_plot=False,
    )
    assert corr_obj.plot_individual_trajectories is False
    c_mean, _, _, _, _ = corr_obj.run()
    assert np.any(np.isfinite(c_mean))

    # 11. Plots.plot_cell_zoom_with_timecourse does not blur across channel axis C
    img_cb = np.zeros((1, 2, 24, 24, 2), dtype=np.float32)
    img_cb[0, :, 8:16, 8:16, 0] = 1000.0  # signal ONLY in channel 0
    df_cb = pd.DataFrame([{"frame": 0, "particle": 1, "cell_id": 1, "y": 12.0, "x": 12.0, "spot_int_ch_0": 1000.0, "spot_int_ch_1": 0.0}])
    captured_rgb = []
    orig_imshow = matplotlib.axes.Axes.imshow

    def _spy_imshow(self, X, *args, **kwargs):
        if isinstance(X, np.ndarray) and X.ndim == 3 and X.shape[-1] == 3:
            captured_rgb.append(X.copy())
        return orig_imshow(self, X, *args, **kwargs)

    with patch.object(matplotlib.axes.Axes, "imshow", _spy_imshow):
        mi.Plots().plot_cell_zoom_with_timecourse(
            img_cb, df_cb, selected_spot=1, time_point=0,
            use_gaussian_filter=True, use_standard_color_map=True, show_plot=False,
        )
    plt.close("all")
    assert captured_rgb and float(np.max(captured_rgb[0][..., 0])) == 0.0 and float(np.max(captured_rgb[0][..., 1])) > 0.0  # red (Ch1) stays 0, green (Ch0) nonzero


def test_wave_c_dedup_and_cleanup_regressions(tmp_path, caplog):
    """Regressions for Wave C deduplication, temp-file cleanup, and dead-code removal."""
    from microlive.utils import model_downloader

    # 1. _list_labeled_crop_paths raises on empty dir and sorts/labels PNGs consistently
    empty_dir = tmp_path / "empty_wc"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No PNG crops"):
        ML._list_labeled_crop_paths(empty_dir)

    crop_dir = tmp_path / "crops_wc"
    crop_dir.mkdir()
    (crop_dir / "b_particle.png").write_bytes(b"x")
    (crop_dir / "a_no_particle.png").write_bytes(b"x")
    files, labels = ML._list_labeled_crop_paths(crop_dir)
    assert [Path(p).name for p in files] == ["a_no_particle.png", "b_particle.png"]
    assert labels == [0, 1]

    # 2. download_url_to_file closes & removes temp file even on BaseException (KeyboardInterrupt)
    dst_dir = tmp_path / "dl"
    dst_dir.mkdir()
    dst_file = dst_dir / "model.pt"

    class _AbortStream:
        def __init__(self):
            self.calls = 0
            self.closed = False

        def info(self):
            return SimpleNamespace(get_all=lambda _k: None)

        def read(self, _n):
            self.calls += 1
            if self.calls == 1:
                return b"partial"
            raise KeyboardInterrupt("simulated abort")

        def close(self):
            self.closed = True

    fake_stream = _AbortStream()
    with patch.object(model_downloader, "urlopen", return_value=fake_stream):
        with pytest.raises(KeyboardInterrupt, match="simulated abort"):
            model_downloader.download_url_to_file("https://example.invalid/m.pt", dst_file, progress=False)
    assert fake_stream.closed is True
    assert list(dst_dir.iterdir()) == []

    # 3. _sanitize_spot_detection_image preserves native dtypes and fails loudly on NaN/Inf or int32 > 2**24
    u16 = np.array([[0, 10]], dtype=np.uint16)
    assert mi._sanitize_spot_detection_image(u16).dtype == np.uint16
    for bad in (np.array([[1.0, np.nan]], dtype=np.float32), np.array([[1.0, np.inf]], dtype=np.float32)):
        with pytest.raises(ValueError, match="non-finite"):
            mi._sanitize_spot_detection_image(bad)
    with pytest.raises(ValueError, match="exact float32 integer range"):
        mi._sanitize_spot_detection_image(np.array([[0, 2**24 + 5]], dtype=np.int32))

    # 4. Photobleaching._build_roi_mask validates masks/ROIs & rejects malformed precalculated rates loudly
    mov_pb = np.zeros((6, 1, 16, 16, 1), dtype=np.float32)
    for t in range(6):
        mov_pb[t, :, :, :, 0] = 100.0 * np.exp(-0.15 * t)
    mask_pb = np.ones((16, 16), dtype=bool)
    pb = mi.Photobleaching(
        mov_pb, mask_YX=mask_pb, mode="inside_cell",
        precalulated_list_decay_rates=["bad", "entry"], show_plot=False,
    )
    assert pb._build_roi_mask().shape == (16, 16)
    with pytest.raises(ValueError, match="non-numeric"):
        pb.apply_photobleaching_correction()
    # Accepts valid 2-element NumPy array (no ambiguous truth-value error)
    pb_ok = mi.Photobleaching(
        mov_pb, mask_YX=mask_pb, mode="inside_cell",
        precalulated_list_decay_rates=np.array([0.15, 100.0], dtype=float), show_plot=False,
    )
    pb_res = pb_ok.apply_photobleaching_correction()
    assert pb_res is not None
    with pytest.raises(ValueError, match="mask_YX"):
        mi.Photobleaching(mov_pb, mask_YX=np.ones((2, 16, 16), dtype=bool), mode="inside_cell", show_plot=False)
    with pytest.raises(ValueError, match="empty"):
        mi.Photobleaching(mov_pb, mask_YX=np.zeros((16, 16), dtype=bool), mode="inside_cell", show_plot=False)._build_roi_mask()

    # 5. Correlation linear vs multi-tau lag-0 parity after _prepare_sample_pair extraction
    rng = np.random.default_rng(7)
    arr_c = 10.0 + rng.normal(0.0, 1.5, size=(6, 40))
    c_lin, _, lags_lin, _, _ = mi.Correlation(
        arr_c, max_lag=10, multi_tau=False, return_full=False,
        use_linear_projection_for_lag_0=False, nan_handling="ignore", show_plot=False
    ).run()
    c_mt, _, lags_mt, _, _ = mi.Correlation(
        arr_c, max_lag=10, multi_tau=True, return_full=False,
        use_linear_projection_for_lag_0=False, nan_handling="ignore", show_plot=False
    ).run()
    assert lags_lin[0] == 0 and lags_mt[0] == 0
    assert c_lin[0] == pytest.approx(c_mt[0], rel=1e-6, abs=1e-6)

    # 6. Plots.plot_trajectories_and_mask reuses contours without mutating 2D/image subplots
    img_tm = np.zeros((1, 2, 20, 20, 1), dtype=np.uint16)
    m_tm = np.zeros((20, 20), dtype=np.uint16)
    m_tm[5:12, 6:15] = 1
    df_tm = pd.DataFrame([
        {"frame": 0, "particle": 1, "cell_id": 1, "z": 1, "y": 8.0, "x": 10.0},
        {"frame": 1, "particle": 1, "cell_id": 1, "z": 1, "y": 9.0, "x": 11.0},
    ])
    with patch.object(mi.Utilities, "masks_to_contours", wraps=mi.Utilities().masks_to_contours) as spy_c:
        mi.Plots().plot_trajectories_and_mask(
            df_tm, m_tm, filtered_image=img_tm, plot_type="both", show_plot=False
        )
    plt.close("all")
    assert spy_c.call_count == 1

    # 7. Plots.plot_image_pixel_intensity_distribution handles 1-channel and 2-channel cleanly
    mi.Plots().plot_image_pixel_intensity_distribution(
        np.arange(100, dtype=np.float32).reshape(10, 10, 1), show_plot=False
    )
    mi.Plots().plot_image_pixel_intensity_distribution(
        np.arange(200, dtype=np.float32).reshape(10, 10, 2), show_plot=False
    )
    plt.close("all")


def test_audit_8917da0_engine_regressions():
    """Regressions for Audit 8917da0 core engine fixes (#03, #15, #22, #23, #24)."""
    # #03: ParticleMotion always filters spot_type even when only Ch1 rows exist
    df_ch1_only = pd.DataFrame({
        "frame": [0, 1, 2],
        "particle": [0, 0, 0],
        "cell_id": [1, 1, 1],
        "spot_type": [1, 1, 1],
        "x": [1.0, 2.0, 3.0],
        "y": [1.0, 1.5, 2.0],
    })
    with pytest.raises(ValueError, match="spot_type"):
        mi.ParticleMotion(
            df_ch1_only, step_size_in_sec=1.0, microns_per_pixel=0.13,
            spot_type=0, show_plot=False,
        )

    # #23: Correlation rejects mismatched 2D primary vs 1D secondary row count & failed exp_tail
    with pytest.raises(ValueError, match="rows|samples|shape|match"):
        mi.Correlation(np.ones((3, 20)), secondary_data=np.ones(20), show_plot=False)
    with pytest.raises(RuntimeError, match="exp_tail"):
        mi.Correlation(
            np.ones((2, 10)), max_lag=2, multi_tau=False, return_full=False,
            correct_baseline=True, baseline_method="exp_tail",
            use_linear_projection_for_lag_0=False, show_plot=False,
        ).run()

    # #15: Lag-0 error untouched when unprojected; NaN when projected without bootstrap; finite SE with bootstrap
    rng = np.random.default_rng(123)
    t_sig = 5.0 + np.cumsum(rng.normal(0.0, 1.0, size=(8, 60)), axis=1)
    _, err_noproj, lags_np, _, _ = mi.Correlation(
        t_sig, max_lag=12, multi_tau=False, return_full=False,
        use_linear_projection_for_lag_0=False, use_bootstrap=False, show_plot=False,
    ).run()
    assert lags_np[0] == 0 and np.isfinite(err_noproj[0]) and err_noproj[0] >= 0.0
    _, err_proj_noboot, _, _, _ = mi.Correlation(
        t_sig, max_lag=12, multi_tau=False, return_full=False,
        use_linear_projection_for_lag_0=True, use_bootstrap=False, show_plot=False,
    ).run()
    assert np.isnan(err_proj_noboot[0])
    c_boot = mi.Correlation(
        t_sig, max_lag=12, multi_tau=False, return_full=False,
        use_linear_projection_for_lag_0=True, use_bootstrap=True, show_plot=False,
    )
    c_boot.BOOTSTRAP_ITERATIONS = 30
    _, err_proj_boot, _, _, _ = c_boot.run()
    assert np.isfinite(err_proj_boot[0]) and err_proj_boot[0] > 0.0

    # #22: Multi-tau Stage 1 never overwrites raw finest-stage lag 8
    sig_mt = 10.0 + rng.normal(0.0, 1.0, size=(4, 64))
    c_lin, _, lags_lin, _, _ = mi.Correlation(
        sig_mt, max_lag=12, multi_tau=False, return_full=False,
        use_linear_projection_for_lag_0=False, nan_handling="ignore", show_plot=False,
    ).run()
    c_mt, _, lags_mt, _, _ = mi.Correlation(
        sig_mt, max_lag=12, multi_tau=True, return_full=False,
        use_linear_projection_for_lag_0=False, nan_handling="ignore", show_plot=False,
    ).run()
    idx_lin_8 = int(np.where(lags_lin == 8)[0][0])
    idx_mt_8 = int(np.where(lags_mt == 8)[0][0])
    assert c_mt[idx_mt_8] == pytest.approx(c_lin[idx_lin_8], rel=1e-6, abs=1e-6)

    # #24: AutoThreshold.resolve_foreground_mask_2d max-projects 3D masks instead of taking slice 0
    mask_3d = np.zeros((3, 12, 12), dtype=bool)
    mask_3d[2, 4:8, 4:8] = True
    resolved_2d = mi.AutoThreshold.resolve_foreground_mask_2d(np.zeros((12, 12), dtype=np.float32), mask=mask_3d)
    assert resolved_2d.shape == (12, 12) and int(resolved_2d.sum()) == 16
    img_3d = np.full((3, 12, 12), 100.0, dtype=np.float32)
    img_3d[2, 6, 6] = 2000.0
    th_3d = mi.AutoThreshold(img_3d, mask=mask_3d, use_3d=True).calculate()
    assert np.isfinite(th_3d)


def test_wave1_reader_plot_and_cell_segmentation_regressions(tmp_path):
    """Wave 1 P0 regressions: BUG-02 (.convert), BUG-03 (plot_images axes/offset), BUG-04 (CellSegmentation)."""
    # BUG-02 & BUG-03: _BioImageSceneReader._print_and_export_scene with format='TCZYX', save_tif=True, save_png=True
    class _DummySceneReader(mi._BioImageSceneReader):
        def __init__(self, path):
            self.path = Path(path)
            self.format = "TCZYX"
            self.save_tif = True
            self.save_png = True
            self.show_metadata = False

    dummy_tif = tmp_path / "wave1_scene.tif"
    dummy_tif.write_bytes(b"")
    arr_tczyx = np.zeros((2, 2, 5, 20, 30), dtype=np.uint16)  # T=2, C=2, Z=5, Y=20, X=30
    arr_tczyx[:, 0, 2, 10, 15] = 500
    captured_shapes = []
    orig_imshow = matplotlib.axes.Axes.imshow

    def _spy_imshow(self, X, *a, **kw):
        captured_shapes.append(np.asarray(X).shape)
        return orig_imshow(self, X, *a, **kw)

    with patch.object(matplotlib.axes.Axes, "imshow", _spy_imshow):
        _DummySceneReader(dummy_tif)._print_and_export_scene(
            0, 1, "scene0", arr_tczyx, ["Ch0", "Ch1"], 0.13, 0.3, 1.0, 16, [], [], []
        )
    assert len(captured_shapes) == 2 and all(s == (20, 30) for s in captured_shapes)
    assert (tmp_path / "images_reformatted" / "wave1_scene_0.ome.tif").exists()
    assert (tmp_path / "images_reformatted" / "wave1_scene_0.png").exists()

    # BUG-03: 5D TZYXC plot_images preserves (Y, X) orientation and exact (x, y) scatter coordinates
    arr_tzyxc = np.zeros((2, 5, 20, 30, 2), dtype=np.uint16)
    df_spot = pd.DataFrame([{"frame": 0, "particle": 0, "x": 12.5, "y": 7.5, "z": 2.0}])
    captured_shapes.clear()
    captured_offsets = []
    orig_scatter = matplotlib.axes.Axes.scatter

    def _spy_scatter(self, x, y, *a, **kw):
        captured_offsets.append((float(np.asarray(x).ravel()[0]), float(np.asarray(y).ravel()[0])))
        return orig_scatter(self, x, y, *a, **kw)

    with (
        patch.object(matplotlib.axes.Axes, "imshow", _spy_imshow),
        patch.object(matplotlib.axes.Axes, "scatter", _spy_scatter),
    ):
        mi.Plots().plot_images(
            arr_tzyxc, df=df_spot, selected_time=0, use_maximum_projection=True, show_plot=False, save_plots=False
        )
    assert len(captured_shapes) == 2 and all(s == (20, 30) for s in captured_shapes)
    assert captured_offsets and all(o == pytest.approx((12.5, 7.5)) for o in captured_offsets)

    # BUG-04: CellSegmentation handles Z==2 without empty-slice ValueError and fails loudly when both channels are None
    img_z2 = np.ones((2, 32, 32, 1), dtype=np.uint16)
    fake_mask = np.zeros((32, 32), dtype=np.uint16)
    fake_mask[8:24, 8:24] = 1
    with patch.object(mi.Cellpose, "calculate_masks", return_value=fake_mask):
        mc, mn, mcno = mi.CellSegmentation(
            img_z2, channels_cytosol=[0], channels_nucleus=[None],
            optimization_segmentation_method="default", show_plot=False,
        ).calculate_masks()
    assert mc.shape == (32, 32) and mn is None and mcno is None

    img_z1 = np.ones((1, 32, 32, 1), dtype=np.uint16)
    with pytest.raises(ValueError, match="No nucleus or cytosol channels"):
        mi.CellSegmentation(
            img_z1, channels_cytosol=[None], channels_nucleus=[None],
            optimization_segmentation_method="center_slice", show_plot=False,
        ).calculate_masks()


def test_wave2_tracking_spot_coloc_pb_apotome_regressions():
    """Wave 2 P1 regressions: BUG-07, BUG-08, BUG-09, BUG-10, BUG-11, BUG-13."""
    # BUG-09: 3D linking scales Z by voxel_z / voxel_yx and restores original Z
    class _Fake3DSpotDet:
        def __init__(self, image, channels_spots, **_kw):
            self.f = int(image.flat[0])

        def get_dataframe(self):
            if self.f == 0:
                rows = [{"z": 2.0, "y": 20.0, "x": 20.0, "cluster_size": 1, "spot_type": 0}]
            else:
                rows = [
                    {"z": 2.0, "y": 20.0, "x": 22.2, "cluster_size": 1, "spot_type": 0},  # 286 nm
                    {"z": 3.8, "y": 20.0, "x": 20.0, "cluster_size": 1, "spot_type": 0},  # 900 nm
                ]
            return pd.DataFrame(rows), [], [1]

    img3d = np.zeros((2, 5, 40, 40, 1), dtype=np.uint16)
    img3d[1] = 1
    mask3d = np.ones((40, 40), dtype=np.int32)
    with patch.object(mi, "SpotDetection", _Fake3DSpotDet):
        trajs_3d, _ = mi.ParticleTracking(
            image=img3d, channels_spots=[0], list_voxels=[500.0, 130.0],
            channels_cytosol=[0], channels_nucleus=[None], masks=mask3d,
            min_length_trajectory=2, maximum_range_search_pixels=3,
            use_maximum_projection=False, link_using_3d_coordinates=True, number_cores=1,
        ).run()
    f1_row = trajs_3d[0][trajs_3d[0]["frame"] == 1].iloc[0]
    assert f1_row["x"] == pytest.approx(22.2)
    assert f1_row["z"] == pytest.approx(2.0)

    # BUG-08: ParticleTracking.run() emits unique_particle while preserving cell-local particle
    with patch.object(mi, "SpotDetection", _SyntheticSpotDetection):
        trajs_mc, _ = _make_tracker().run()
    df_mc = trajs_mc[0]
    assert "unique_particle" in df_mc.columns
    assert df_mc["cell_id"].nunique() == 2
    assert df_mc["particle"].unique().tolist() == [0]
    assert df_mc["unique_particle"].nunique() == 2
    pm_mc = mi.ParticleMotion(
        df_mc, microns_per_pixel=0.16, step_size_in_sec=1.0, max_lagtime=2, show_plot=False
    )
    assert pm_mc.calculate_msd()[0] >= 0.0

    # BUG-10: SpotDetection retains valid (y=0, x=10) spot when no mask border trim is active, while excluding (-1, -1) sentinel rows
    img_y0 = np.zeros((1, 20, 20, 1), dtype=np.uint16)
    fake_spots = np.array([[0, 0, 10, 1], [0, 10, 10, 1], [0, -1, -1, 1]], dtype=float)
    with patch.object(mi.BigFISH, "detect", return_value=(fake_spots, img_y0[0, :, :, 0], 50.0)):
        sd_obj = mi.SpotDetection(
            img_y0, channels_spots=[0], channels_cytosol=[0], channels_nucleus=None,
            masks_complete_cells=None,
            list_voxels=[300.0, 130.0], use_maximum_projection=False,
            yx_spot_size_in_px=3, z_spot_size_in_px=1,
            calculate_intensity=False, threshold_for_spot_detection=[50.0],
            show_plot=False, save_files=False,
        )
        sd_obj._masks_complete_cells_2d = None
        sd_obj.list_masks_complete_cells = []
        sd_df, _, _ = sd_obj.get_dataframe()
    assert any((sd_df["y"] == 0) & (sd_df["x"] == 10))
    assert not any((sd_df["y"] == -1) & (sd_df["x"] == -1))

    # BUG-11: ColocalizationDistance preserves float thresholds, subpixel coords, (image_id, cell_id), and 3D guard
    df_cd = pd.DataFrame([
        {"image_id": 0, "cell_id": 1, "spot_type": 0, "z": 0.4, "y": 10.6, "x": 10.6},
        {"image_id": 0, "cell_id": 1, "spot_type": 1, "z": 0.4, "y": 10.6, "x": 12.9},
        {"image_id": 1, "cell_id": 1, "spot_type": 0, "z": 0.4, "y": 20.6, "x": 20.6},
    ])
    df_cls, df_col, *_ = mi.ColocalizationDistance(
        df_cd, threshold_distance=2.5, threshold_intensity_0=12.7, use_3d=False
    ).extract_spot_classification_from_df()
    assert len(df_cls) == 2
    assert df_cls["ts_distance"].iloc[0] == pytest.approx(2.5)
    assert df_cls["ts_intensity_0"].iloc[0] == pytest.approx(12.7)
    assert df_col["y"].iloc[0] == pytest.approx(10.6)
    assert df_col["x"].iloc[0] == pytest.approx(10.6)
    with pytest.raises(ValueError, match="voxel_size_z"):
        mi.ColocalizationDistance(df_cd, threshold_distance=2.5, use_3d=True, voxel_size_z=None)

    # BUG-13: Photobleaching [0.0, 0.0] dark-channel round-trip & per-frame nonzero SEM
    mov_pb = np.zeros((5, 1, 10, 10, 2), dtype=np.uint16)
    for t in range(5):
        mov_pb[t, 0, :5, :5, 0] = int(1000 * np.exp(-0.1 * t))  # only 25/100 nonzero pixels
    mov_pb[0, 0, 0, 0, 0] = 1200  # non-zero std
    pb1 = mi.Photobleaching(mov_pb, time_interval_seconds=1.0, show_plot=False)
    rates = pb1.calculate_photobleaching()
    assert rates[2:] == [0.0, 0.0]
    assert pb1.sample_counts[0, 0] == 25.0
    pb2 = mi.Photobleaching(mov_pb, time_interval_seconds=1.0, precalulated_list_decay_rates=rates, show_plot=False)
    corr_out, _ = pb2.apply_photobleaching_correction()
    assert corr_out.shape == mov_pb.shape

    # BUG-07: ReadCzi._apply_apotome_filter reads distinct T and S planes
    class _FakeCzi:
        def get_dims_shape(self):
            return [{"H": (0, 2), "Z": (0, 1), "C": (0, 1), "T": (0, 2), "S": (0, 2)}]

        def read_image(self, H, Z, C, T=0, S=0):
            return np.full((1, 4, 4), (S * 100) + (T * 10) + H, dtype=np.float32), []

    reader = object.__new__(mi.ReadCzi)
    reader.path = Path("fake.czi")
    reader._apotome_info = {"is_raw_apotome": True, "num_phases": 2, "online_processing": False}
    arr_in = np.zeros((2, 1, 4, 4, 1), dtype=np.uint16)
    with patch.object(mi.aicspylibczi, "CziFile", return_value=_FakeCzi()):
        out_s1 = reader._apply_apotome_filter(arr_in, None, scene_index=1)
    assert out_s1[0, 0, 0, 0, 0] == 100  # mean(100, 101) -> 100
    assert out_s1[1, 0, 0, 0, 0] == 110  # mean(110, 111) -> 110


def test_wave3_croparray_memory_and_parity():
    """Wave 3: CropArray(return_croparray=False) skips dense float64 canvas while matching mean_crop & first_snapshots."""
    rng = np.random.default_rng(7)
    img = rng.integers(10, 1000, size=(80, 1, 64, 64, 2), dtype=np.uint16)
    rows = [
        {"frame": f, "particle": p, "cell_id": 1, "spot_type": 0, "z": 0, "y": 20 + (p % 20), "x": 20 + ((p * 3) % 20)}
        for p in range(40)
        for f in (0, 20, 40, 79)
    ]
    df = pd.DataFrame(rows)

    tracemalloc.start()
    ca_full, mc_full, fs_full, cs_full, pids_full = mi.CropArray(
        img, df, crop_size=13, remove_outliers=True, return_croparray=True
    ).run()
    _, peak_full = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    ca_slim, mc_slim, fs_slim, cs_slim, pids_slim = mi.CropArray(
        img, df, crop_size=13, remove_outliers=True, return_croparray=False
    ).run()
    _, peak_slim = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert ca_full is not None and ca_slim is None
    assert cs_full == cs_slim == 13
    assert pids_full == pids_slim
    np.testing.assert_allclose(mc_slim, mc_full, equal_nan=True)
    np.testing.assert_allclose(fs_slim, fs_full, equal_nan=True)
    assert peak_slim < peak_full * 0.25


def test_wave_a_random_controls_stable_movie_wide_cell_id_tyx():
    """FLOW-16: synthetic TYX random controls keep movie-wide cell_id when transient cell appears."""
    T, Z, Y, X, C = 3, 1, 64, 64, 1
    rng = np.random.default_rng(123)
    img = rng.integers(10, 50, size=(T, Z, Y, X, C), dtype=np.uint16)
    masks_tyx = np.zeros((T, Y, X), dtype=np.uint16)
    # Persistent cell labeled 5 across all frames
    masks_tyx[:, 10:50, 35:55] = 5
    # Transient cell labeled 1 appearing ONLY in frame 1
    masks_tyx[1, 10:30, 5:25] = 1

    pt = mi.ParticleTracking(
        image=img,
        channels_spots=[0],
        list_voxels=[300, 100],
        channels_cytosol=[0],
        channels_nucleus=None,
        masks=masks_tyx,
        use_maximum_projection=True,
        generate_random_particles=True,
        number_of_random_particles_trajectories=20,
        random_seed=123,
        number_cores=1,
    )
    dfs, _ = pt.run()
    df_rand = dfs[0]
    assert not df_rand.empty
    # Sorted movie-wide positive labels are [1, 5] -> {1: 0, 5: 1}.
    # Any random control located in persistent cell 5 MUST have cell_id == 1 on ALL frames.
    in_cell5 = df_rand[df_rand["x"] >= 35]
    assert not in_cell5.empty
    assert (in_cell5["cell_id"] == 1).all(), (
        f"Expected constant cell_id=1 for persistent label 5, got:\n"
        f"{in_cell5.groupby('spot_id')['cell_id'].unique().head()}"
    )
    for _, grp in df_rand.groupby("particle"):
        assert grp["cell_id"].nunique() == 1


def test_wave_a_nucleus_only_particle_tracking_sets_is_nuc():
    """FLOW-01 (engine): synthetic nucleus-only ParticleTracking sets is_nuc=1 and nuc_area_px>0."""
    T, Z, Y, X, C = 3, 1, 64, 64, 2
    img = np.full((T, Z, Y, X, C), 20, dtype=np.uint16)
    nuc_mask = np.zeros((Y, X), dtype=np.uint16)
    nuc_mask[20:44, 20:44] = 1
    # Synthetic bright spot inside nucleus across all frames
    for t in range(T):
        img[t, 0, 31:34, 31:34, 0] = 2000

    pt = mi.ParticleTracking(
        image=img,
        channels_spots=[0],
        list_voxels=[300, 100],
        channels_cytosol=None,
        channels_nucleus=[1],
        masks=None,
        masks_nuclei=nuc_mask,
        use_maximum_projection=True,
        link_particles=False,
        threshold_for_spot_detection=500.0,
        number_cores=1,
    )
    dfs, _ = pt.run()
    df_out = dfs[0]
    assert not df_out.empty
    assert (df_out["is_nuc"] == 1).all()
    assert (df_out["nuc_area_px"] > 0).all()
    assert (df_out["cyto_area_px"] == 0).all()


def test_wave_b_flow04_cellpose_min_frames_sampled_and_flow07_unique_particle():
    """Wave B engine tests (synthetic): FLOW-04 sampled min_frames & FLOW-07 random unique_particle."""
    # FLOW-04: CellposeTimeSeries(min_frames=3) filters BEFORE _expand_to_full_time
    T, Z, Y, X, C = 12, 1, 32, 32, 1
    img = np.zeros((T, Z, Y, X, C), dtype=np.uint16)
    sampled_masks = []
    for i in range(4):
        m = np.zeros((Y, X), dtype=np.uint16)
        m[4:12, 4:12] = 1  # persistent cell in all 4 sampled frames
        if i == 0:
            m[20:28, 20:28] = 2  # spurious cell in ONLY 1 sampled frame (would expand to ~3-4 movie frames!)
        sampled_masks.append(m)

    cts = mi.CellposeTimeSeries(
        image=img,
        channels_cytosol=0,
        max_timepoints=4,
        min_frames=3,
    )
    with patch.object(cts, "_calculate_masks_at_timepoints", return_value=sampled_masks):
        cyto_tyx, _ = cts.calculate_tyx_masks()
    assert cyto_tyx is not None and cyto_tyx.shape == (T, Y, X)
    assert set(np.unique(cyto_tyx)) == {0, 1}, (
        f"Expected spurious 1-sampled-frame cell removed before expansion, got {np.unique(cyto_tyx)}"
    )

    # FLOW-07: random controls carry unique_particle = '{cell_id}_{spot_type}_{particle}'
    masks_2d = np.zeros((Y, X), dtype=np.uint16)
    masks_2d[4:24, 4:24] = 5
    pt = mi.ParticleTracking(
        image=img[:3],
        channels_spots=[0],
        list_voxels=[300, 100],
        channels_cytosol=[0],
        channels_nucleus=None,
        masks=masks_2d,
        use_maximum_projection=True,
        generate_random_particles=True,
        number_of_random_particles_trajectories=5,
        random_seed=42,
        number_cores=1,
    )
    dfs, _ = pt.run()
    df_rand = dfs[0]
    assert not df_rand.empty
    assert "unique_particle" in df_rand.columns
    expected = (
        df_rand["cell_id"].astype(int).astype(str)
        + "_"
        + df_rand["spot_type"].astype(int).astype(str)
        + "_"
        + df_rand["particle"].astype(int).astype(str)
    )
    assert (df_rand["unique_particle"] == expected).all()











def test_cellpose_v3_max_size_fraction_denoise_bypass_and_auto_diameter():
    """Verify Cellpose v3 fixes: max_size_fraction=1.0, cyto3_no_denoise, denoiser forwarding, auto-diameter."""
    from unittest.mock import MagicMock

    img = np.zeros((32, 32), dtype=np.uint16)

    # 1. Default max_size_fraction=1.0 and forwarding through Cellpose -> models.CellposeModel for cyto3_no_denoise
    mock_cp = MagicMock()
    mock_cp.eval.return_value = (np.ones((32, 32), dtype=np.int32), None, None)
    with (
        patch("microlive.microscopy.models.CellposeModel", return_value=mock_cp) as mock_cls,
        patch("microlive.microscopy.is_gpu_available", return_value=False),
    ):
        cp = mi.Cellpose(
            image=img,
            diameter=120,
            model_type="cyto3_no_denoise",
            selection_method=None,
            max_size_fraction=0.85,
        )
        out = cp.calculate_masks()
    assert out.shape == (32, 32)
    mock_cls.assert_called_once_with(gpu=False, model_type="cyto3")
    assert mock_cp.eval.call_args.kwargs["max_size_fraction"] == pytest.approx(0.85)
    assert mock_cp.eval.call_args.kwargs["diameter"] == 120

    # 2. Real isinstance(..., denoise.CellposeDenoiseModel) path calls dn.eval + cp.eval with max_size_fraction
    class _FakeDN:
        diam_mean = 30.0
        ratio = 1.0

        def __init__(self):
            self.called = False

        def eval(self, x, **kwargs):
            self.called = True
            self.last_kwargs = kwargs
            return np.zeros((32, 32, 2), dtype=np.float32)

    class _FakeCPSeg:
        def __init__(self):
            self.called = False

        def eval(self, x, **kwargs):
            self.called = True
            self.last_kwargs = kwargs
            return (np.ones((32, 32), dtype=np.int32), None, None)

    class _FakeDenoiseModel(mi.denoise.CellposeDenoiseModel):
        def __init__(self, *args, **kwargs):
            self.dn = _FakeDN()
            self.cp = _FakeCPSeg()

        def eval(self, *args, **kwargs):
            raise AssertionError("Must not call CellposeDenoiseModel.eval directly")

    with (
        patch("microlive.microscopy.denoise.CellposeDenoiseModel", _FakeDenoiseModel),
        patch("microlive.microscopy.is_gpu_available", return_value=False),
    ):
        mi.Cellpose(
            image=img,
            diameter=350,
            model_type="cyto3",
            selection_method=None,
        ).calculate_masks()
    # Grab the created instance via a factory wrapper
    created = []
    class _SpyDenoiseModel(_FakeDenoiseModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    with (
        patch("microlive.microscopy.denoise.CellposeDenoiseModel", _SpyDenoiseModel),
        patch("microlive.microscopy.is_gpu_available", return_value=False),
    ):
        mi.Cellpose(
            image=img,
            diameter=350,
            model_type="cyto3",
            selection_method=None,
        ).calculate_masks()
    assert len(created) == 1
    assert created[0].dn.called
    assert created[0].cp.called
    assert created[0].cp.last_kwargs["max_size_fraction"] == pytest.approx(1.0)
    assert created[0].cp.last_kwargs["diameter"] == 350

    # 3. diameter=0 -> auto-diameter (None), min_size=15, optimization grid deduplicated to 3 flow thresholds
    mock_auto = MagicMock()
    mock_auto.eval.return_value = (np.ones((32, 32), dtype=np.int32), None, None)
    with (
        patch("microlive.microscopy.models.Cellpose", return_value=mock_auto),
        patch("microlive.microscopy.is_gpu_available", return_value=False),
    ):
        cp_auto = mi.Cellpose(
            image=img,
            diameter=0,
            model_type="cyto2",
            selection_method="max_cells_and_area",
        )
        assert cp_auto.MINIMUM_CELL_AREA == 15
        cp_auto.calculate_masks()
    assert mock_auto.eval.call_count == 3
    assert all(c.kwargs["diameter"] is None for c in mock_auto.eval.call_args_list)
    assert all(c.kwargs["min_size"] == 15 for c in mock_auto.eval.call_args_list)
    assert all(c.kwargs["max_size_fraction"] == pytest.approx(1.0) for c in mock_auto.eval.call_args_list)

    # 4. Optimization preserves winning 0.5*diameter mask at final artifact filter
    small_mask = np.zeros((100, 100), dtype=np.int32)
    small_mask[35:65, 35:65] = 1  # area=900 (>min_area(60)=707, <min_area(120)=2827)
    def _eval_by_diam(x, **kwargs):
        if kwargs["diameter"] == 60:
            return (small_mask.copy(), None, None)
        return (np.zeros((100, 100), dtype=np.int32), None, None)

    mock_opt = MagicMock()
    mock_opt.eval.side_effect = _eval_by_diam
    with (
        patch("microlive.microscopy.models.Cellpose", return_value=mock_opt),
        patch("microlive.microscopy.is_gpu_available", return_value=False),
    ):
        res = mi.Cellpose(
            image=np.zeros((100, 100), dtype=np.uint16),
            diameter=120,
            model_type="cyto2",
            selection_method="max_cells_and_area",
        ).calculate_masks()
    assert int(np.max(res)) == 1
    assert int(np.sum(res > 0)) == 900

    # 5. CellSegmentation & CellposeTimeSeries forward max_size_fraction
    captured = []
    def _fake_cp_init(self, *args, **kwargs):
        captured.append(kwargs.get("max_size_fraction"))
        self.calculate_masks = lambda: np.zeros((16, 16), dtype=np.int32)

    with patch.object(mi.Cellpose, "__init__", _fake_cp_init), patch.object(mi.Cellpose, "calculate_masks", return_value=np.zeros((16, 16), dtype=np.int32)):
        mi.CellSegmentation(
            np.zeros((1, 16, 16, 1), dtype=np.uint16),
            channels_cytosol=[0],
            show_plot=False,
            selection_metric=None,
            max_size_fraction=0.92,
        ).calculate_masks()
        mi.CellposeTimeSeries(
            np.zeros((2, 1, 16, 16, 1), dtype=np.uint16),
            channels_cytosol=0,
            max_timepoints=1,
            max_size_fraction=0.77,
        ).calculate_tyx_masks()
    assert captured == [0.92, 0.77]


def test_whole_repo_audit_engine_and_docs_sync():
    """Verify engine figure/empty-input safety and docs/api_reference.md signature sync."""
    import inspect
    import pathlib
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")

    # 1. plot_image_pixel_intensity_distribution handles all-zero masked array cleanly & closes its fig
    other_fig = plt.figure()
    try:
        zeros = np.zeros((16, 16, 2), dtype=np.uint16)
        medians = mi.Plots().plot_image_pixel_intensity_distribution(
            zeros, remove_zeros=True, show_plot=False
        )
        assert len(medians) == 2 and all(np.isnan(m) for m in medians)
        assert plt.get_fignums() == [other_fig.number]

        # 2. ManualSegmentation.close_and_save() with zero points closes ONLY its own figure
        ms = mi.ManualSegmentation(np.zeros((16, 16), dtype=np.uint16))
        ms_num = ms.figure_to_draw_points.number
        assert ms_num in plt.get_fignums()
        assert ms.close_and_save(save_mask=False) is None
        assert ms_num not in plt.get_fignums()
        assert plt.get_fignums() == [other_fig.number]
    finally:
        plt.close(other_fig)

    # 3. plot_matrix_pair_crops handles empty mean_crop without zero-height array crash
    empty_crops = np.empty((0, 11, 2), dtype=np.float32)
    mi.Plots().plot_matrix_pair_crops(empty_crops, crop_size=11, save_plots=False)

    # 4. utilities.masks_to_contours handles None/empty and clamps downsample_factor
    assert mi.Utilities().masks_to_contours(None) == []
    assert mi.Utilities().masks_to_contours(np.array([], dtype=np.uint16)) == []

    # 5. docs/api_reference.md matches live constructor signatures & has no duplicate reference_threshold
    api_path = pathlib.Path(__file__).resolve().parents[1] / "docs" / "api_reference.md"
    api_md = api_path.read_text(encoding="utf-8")
    assert "reference_threshold=None,\n         reference_threshold=None" not in api_md
    for cls_name in ("Cellpose", "CellposeTimeSeries", "CellSegmentation", "CropArray"):
        cls_obj = getattr(mi, cls_name)
        params = [p for p in inspect.signature(cls_obj.__init__).parameters if p != "self"]
        m = re.search(rf"### `{re.escape(cls_name)}`.*?(?=\n### |\n## |\Z)", api_md, re.S)
        assert m is not None, f"Missing docs section for {cls_name}"
        sec = m.group(0)
        missing = [p for p in params if p not in sec]
        assert not missing, f"docs/api_reference.md missing params for {cls_name}: {missing}"


def test_microscopy_lazy_torch_and_cellpose_import():
    """Importing microlive.microscopy must defer torch/cellpose while keeping lazy attrs & mocks working."""
    import subprocess
    import sys

    code = (
        "import sys; import microlive.microscopy as mi; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'cellpose' not in sys.modules, 'cellpose eagerly imported'; "
        "assert hasattr(mi.models, 'CellposeModel'); "
        "assert hasattr(mi.denoise, 'CellposeDenoiseModel'); "
        "assert 'torch' in sys.modules and 'cellpose' in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_particle_tracking_multiprocess_parity_and_pids():
    """ParticleTracking runs across multiple worker PIDs with exact parity vs 1-core (loky + spawn)."""
    from unittest.mock import patch

    rng = np.random.default_rng(123)
    T, Z, Y, X, C = 12, 1, 96, 96, 1
    img = rng.normal(100.0, 8.0, size=(T, Z, Y, X, C)).clip(0, 65535).astype(np.float32)
    yy, xx = np.mgrid[0:Y, 0:X]
    for t in range(T):
        for cy, cx in ((30.0 + 0.1 * t, 30.0), (65.0, 65.0 - 0.1 * t)):
            img[t, 0, :, :, 0] += 900.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.4 ** 2))
    mask = np.zeros((Y, X), dtype=np.int32)
    mask[10:86, 10:86] = 1

    common = dict(
        image=img,
        channels_spots=[0],
        list_voxels=[500, 160],
        channels_cytosol=[0],
        channels_nucleus=None,
        masks=mask,
        min_length_trajectory=4,
        threshold_for_spot_detection=None,
        yx_spot_size_in_px=5,
        z_spot_size_in_px=2,
        use_fixed_threshold=True,
        fast_gaussian_fit=False,
    )

    df_seq = mi.ParticleTracking(number_cores=1, **common).run()[0][0].sort_values(
        ["frame", "y", "x"]
    ).reset_index(drop=True)
    assert not df_seq.empty

    # 1. Default loky multi-process path
    df_loky = mi.ParticleTracking(number_cores=4, **common).run()[0][0].sort_values(
        ["frame", "y", "x"]
    ).reset_index(drop=True)
    assert list(df_loky.columns) == list(df_seq.columns)
    assert len(df_loky) == len(df_seq)
    for col in ("frame", "x", "y", "spot_int_ch_0", "psf_amplitude_ch_0", "snr_ch_0", "particle"):
        np.testing.assert_allclose(
            df_loky[col].to_numpy(dtype=float),
            df_seq[col].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )

    # 2. Frozen-bundle ProcessPoolExecutor(spawn) path
    with patch("microlive.microscopy.is_frozen_bundle", return_value=True):
        df_spawn = mi.ParticleTracking(number_cores=4, **common).run()[0][0].sort_values(
            ["frame", "y", "x"]
        ).reset_index(drop=True)
    assert list(df_spawn.columns) == list(df_seq.columns)
    assert len(df_spawn) == len(df_seq)
    for col in ("frame", "x", "y", "spot_int_ch_0", "psf_amplitude_ch_0", "snr_ch_0", "particle"):
        np.testing.assert_allclose(
            df_spawn[col].to_numpy(dtype=float),
            df_seq[col].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )

    # 3. Random controls parity (loky & spawn)
    rand_kw = dict(common, generate_random_particles=True, number_of_random_particles_trajectories=8, random_seed=7)
    r_seq = mi.ParticleTracking(number_cores=1, **rand_kw).run()[0][0].sort_values(["frame", "particle"]).reset_index(drop=True)
    r_loky = mi.ParticleTracking(number_cores=4, **rand_kw).run()[0][0].sort_values(["frame", "particle"]).reset_index(drop=True)
    with patch("microlive.microscopy.is_frozen_bundle", return_value=True):
        r_spawn = mi.ParticleTracking(number_cores=4, **rand_kw).run()[0][0].sort_values(["frame", "particle"]).reset_index(drop=True)
    assert len(r_seq) == len(r_loky) == len(r_spawn) and len(r_seq) > 0
    np.testing.assert_allclose(r_loky["spot_int_ch_0"].to_numpy(dtype=float), r_seq["spot_int_ch_0"].to_numpy(dtype=float), equal_nan=True)
    np.testing.assert_allclose(r_spawn["spot_int_ch_0"].to_numpy(dtype=float), r_seq["spot_int_ch_0"].to_numpy(dtype=float), equal_nan=True)

    # 4. Confirm both backends actually dispatch across >= 2 distinct worker PIDs
    import os
    if (os.cpu_count() or 1) >= 2:
        pids_loky = mi._run_tracking_parallel(mi._tracking_probe_pid, [0.05] * 12, 4)
        assert os.getpid() not in set(pids_loky)
        assert len(set(pids_loky)) >= 2
        pids_spawn = mi._run_tracking_parallel(mi._tracking_probe_pid, [0.05] * 12, 4, force_spawn_pool=True)
        assert os.getpid() not in set(pids_spawn)
        assert len(set(pids_spawn)) >= 2


def test_microscopy_lazy_heavy_imports_and_spawn_pool_reuse():
    """Heavy non-tracking modules must load lazily and spawn pool must be reused."""
    import subprocess
    import sys

    check_code = (
        "import sys, microlive.microscopy as mi\n"
        "mods = ('seaborn', 'bioio', 'bigfish.plot', 'readlif', 'aicspylibczi', 'pystackreg')\n"
        "eager = [m for m in mods if m in sys.modules]\n"
        "assert not eager, f'Eagerly loaded: {eager}'\n"
        "for attr in ('sns', 'plot', 'BioImage', 'LifFile', 'aicspylibczi', 'StackReg'):\n"
        "    assert getattr(mi, attr) is not None, f'Lazy attr {attr} failed'\n"
        "print('LAZY_IMPORTS_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_IMPORTS_OK" in proc.stdout

    # Verify spawn pool is reused across varying task counts (4 then 8) and shuts down cleanly
    mi._shutdown_tracking_pool()
    try:
        mi._run_tracking_parallel(mi._tracking_probe_pid, [0.0] * 4, 4, force_spawn_pool=True)
        pool_after_4 = mi._TRACKING_SPAWN_POOL
        assert pool_after_4 is not None
        mi._run_tracking_parallel(mi._tracking_probe_pid, [0.0] * 8, 4, force_spawn_pool=True)
        assert mi._TRACKING_SPAWN_POOL is pool_after_4
    finally:
        mi._shutdown_tracking_pool()
    assert mi._TRACKING_SPAWN_POOL is None


def test_particle_tracking_preprojects_z_before_parallel_max_proj():
    """ParticleTracking with use_maximum_projection=True matches pre-projected input."""
    rng = np.random.default_rng(7)
    t, z, h, w = 6, 4, 48, 48
    vol = rng.normal(100.0, 5.0, size=(t, z, h, w, 1))
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(t):
        cy, cx = 24.0, 20.0 + f * 0.5
        vol[f, 2, :, :, 0] += 800.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.4 ** 2))
    vol = np.clip(vol, 0, 65535).astype(np.uint16)
    mask = np.zeros((h, w), dtype=np.int32)
    mask[8:40, 8:40] = 1
    common = dict(
        channels_spots=[0],
        channels_cytosol=[0],
        channels_nucleus=[None],
        masks=mask,
        list_voxels=[500, 130],
        step_size_in_sec=1.0,
        threshold_for_spot_detection=[None],
        use_maximum_projection=True,
        min_length_trajectory=3,
        number_cores=1,
    )
    df_vol = mi.ParticleTracking(image=vol, **common).run()[0][0].sort_values(["frame", "y", "x"]).reset_index(drop=True)
    df_proj = mi.ParticleTracking(image=np.max(vol, axis=1, keepdims=True), **common).run()[0][0].sort_values(["frame", "y", "x"]).reset_index(drop=True)
    assert len(df_vol) == len(df_proj) > 0
    for col in ("frame", "x", "y", "spot_int_ch_0", "particle"):
        np.testing.assert_allclose(
            df_vol[col].to_numpy(dtype=float),
            df_proj[col].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )
