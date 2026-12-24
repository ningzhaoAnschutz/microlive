"""Non-Qt unit and regression tests for the core MicroLive analysis engine."""

import json
import logging
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from microlive import microscopy as mi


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
    from microlive.gui import app as app_module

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
    from microlive.gui import app as app_module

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

    def _iou(a, b):
        union = int(np.logical_or(a, b).sum())
        return float(np.logical_and(a, b).sum()) / union if union else 0.0

    m_auto = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=1.0).apply_watershed()
    m_low = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=0.7).apply_watershed()
    m_high = mi.CellSegmentationWatershed(img, threshold_method="log_otsu", threshold_factor=1.3).apply_watershed()

    assert set(np.unique(m_auto)).issubset({0, 1})
    assert _iou(gt, m_auto > 0) > 0.90, f"Expected elongated cell IoU > 0.90, got {_iou(gt, m_auto > 0):.4f}"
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

    def _iou(a, b):
        union = int(np.logical_or(a, b).sum())
        return float(np.logical_and(a, b).sum()) / union if union else 0.0

    mask_2d = mi.CellSegmentationWatershed(img).apply_watershed()
    iou_val = _iou(cell_center, mask_2d > 0)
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
    import gc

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
    assert os.path.exists(memmap_path)
    del full
    gc.collect()
    assert not os.path.exists(memmap_path)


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
    import warnings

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
    from microlive import ml_spot_detection as ML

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
    from microlive import ml_spot_detection as ML
    from microlive.utils.resources import get_model_path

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
    """Correlation.run must handle unequal primary/secondary sample counts without IndexError."""
    rng = np.random.default_rng(7)
    primary = 100.0 + rng.normal(0.0, 5.0, size=(5, 40))
    secondary = 100.0 + rng.normal(0.0, 5.0, size=(2, 40))
    empty = np.empty((0, 40), dtype=np.float64)

    for multi_tau in (False, True):
        mean_c, err_c, lags, arr, _ = mi.Correlation(
            primary_data=primary,
            secondary_data=secondary,
            nan_handling="ignore",
            time_interval_between_frames_in_seconds=0.5,
            multi_tau=multi_tau,
            show_plot=False,
        ).run()
        assert arr.shape[0] <= 2
        assert len(mean_c) == len(lags) == len(err_c)

        mean_e, err_e, lags_e, arr_e, dwell_e = mi.Correlation(
            primary_data=primary,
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
    import inspect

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


def test_particle_tracking_random_seed_reproducibility_and_threaded_parallel():
    """random_seed makes random controls reproducible, and number_cores>1 uses threads (no child processes)."""
    import psutil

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

    proc = psutil.Process()
    before_children = {c.pid for c in proc.children(recursive=True)}
    df1 = _run_rand(seed=42, cores=2)
    after_children = {c.pid for c in proc.children(recursive=True)}
    df2 = _run_rand(seed=42, cores=1)

    assert len(after_children - before_children) == 0
    pd.testing.assert_frame_equal(df1, df2)


def test_read_lif_get_laser_info_accepts_preparsed_xml_root():
    """ReadLif.get_laser_info reuses pre-parsed XML root without re-opening the LIF file."""
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace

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
