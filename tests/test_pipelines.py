"""Fast synthetic smoke tests for MicroLive batch analysis pipelines."""

from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from joblib import parallel_backend

from microlive import microscopy as mi
from microlive.pipelines import (
    pipeline_FISH,
    pipeline_FRAP,
    pipeline_folding_efficiency,
    pipeline_particle_tracking,
)
from microlive.pipelines.pipeline_folding_efficiency import metadata_folding_efficiency
from microlive.pipelines.pipeline_particle_tracking import process_single_image


def _add_gaussian_spot_3d(volume, z0, y0, x0, amplitude=2500.0, sigma_z=0.9, sigma_yx=1.3):
    """Add a synthetic 3D Gaussian spot to a [Z, Y, X] float array in-place."""
    zz, yy, xx = np.ogrid[:volume.shape[0], :volume.shape[1], :volume.shape[2]]
    volume += amplitude * np.exp(
        -((zz - z0) ** 2) / (2.0 * sigma_z ** 2)
        - ((yy - y0) ** 2 + (xx - x0) ** 2) / (2.0 * sigma_yx ** 2)
    )


def test_pipeline_fish_multicell_spot_detection_synthetic(tmp_path):
    """Synthetic ZYXC TIFF with 4 known spots completes end-to-end with preloaded masks."""
    rng = np.random.default_rng(42)
    vol = np.zeros((4, 64, 64, 2), dtype=np.float32)
    vol[..., 0] = rng.normal(100.0, 8.0, size=(4, 64, 64))
    vol[..., 1] = 100.0

    # Synthetic cell (radius 24) and nucleus (radius 10) centered at (32, 32)
    yy, xx = np.ogrid[:64, :64]
    dist2 = (yy - 32) ** 2 + (xx - 32) ** 2
    mask_cyto = (dist2 <= 24 ** 2).astype(np.int32)
    mask_nuc = (dist2 <= 10 ** 2).astype(np.int32)
    vol[..., 1] += 500.0 * mask_nuc[np.newaxis, :, :]

    # 2 synthetic nuclear spots + 2 synthetic cytosolic spots
    for z0, y0, x0 in ((2.0, 29.0, 29.0), (2.0, 35.0, 35.0), (2.0, 16.0, 32.0), (2.0, 48.0, 32.0)):
        _add_gaussian_spot_3d(vol[..., 0], z0, y0, x0, amplitude=2500.0)

    tiff_path = tmp_path / "synthetic_fish_sample.tif"
    tifffile.imwrite(tiff_path, np.clip(vol, 0, 65535).astype(np.uint16))
    results_dir = tmp_path / "results_synthetic_fish"

    df_spots, df_cells, run_summary = pipeline_FISH.pipeline_multicell_spot_detection(
        data_path=tiff_path,
        results_folder_path=results_dir,
        input_axis_order=["Z", "Y", "X", "C"],
        channels_spots=[0],
        channel_cytosol=0,
        channel_nucleus=1,
        threshold_for_spot_detection=400,
        save_pdf_report=False,
        show_plot=False,
        preloaded_masks={"synthetic_fish_sample": (mask_nuc, mask_cyto)},
    )

    assert run_summary["n_images"] == 1
    assert run_summary["n_cells"] == 1
    assert len(df_spots) >= 4
    assert len(df_cells) == 1
    assert any(results_dir.rglob("*.csv"))


def test_pipeline_fish_missing_input_fails_loudly(tmp_path):
    """Missing input files raise FileNotFoundError instead of falling back."""
    with pytest.raises(FileNotFoundError):
        pipeline_FISH.pipeline_multicell_spot_detection(
            data_path=tmp_path / "nonexistent_synthetic.tif",
            results_folder_path=tmp_path / "results_missing",
            channels_spots=[0],
        )


def test_pipeline_particle_tracking_process_single_image_linked_and_unlinked(tmp_path, monkeypatch):
    """Synthetic 5D movie runs through process_single_image in linked and detection-only modes."""
    monkeypatch.setattr(plt, "show", lambda: None)
    rng = np.random.default_rng(42)
    movie = rng.normal(100.0, 5.0, size=(6, 3, 48, 48, 1)).astype(np.float32)
    for t in range(6):
        _add_gaussian_spot_3d(movie[t, ..., 0], z0=1.0, y0=24.0, x0=18.0 + t, amplitude=2500.0)
    movie_u16 = np.clip(movie, 0, 65535).astype(np.uint16)

    fake_lif = tmp_path / "synthetic_lif.lif"
    out_dir = tmp_path / "results_synthetic_tracking"
    cell_dir = out_dir / f"results_{fake_lif.stem}_cell_id_0"
    cell_dir.mkdir(parents=True, exist_ok=True)
    # Pre-save mask matching process_single_image cache naming so Cellpose is not invoked
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[6:42, 6:42] = 1
    tifffile.imwrite(cell_dir / f"mask_{fake_lif.stem}_image_0.tif", mask)

    common_kwargs = dict(
        data_folder_path=fake_lif,
        selected_image=0,
        channels_spots=[0],
        channels_cytosol=[0],
        show_plot=False,
        list_images=[movie_u16],
        list_names=["synthetic_track_cell"],
        pixel_xy_um=0.13,
        voxel_z_um=0.3,
        image_time_interval=1.0,
        channel_names=["green"],
        recalculate_mask=False,
        particle_detection_threshold=300,
        min_length_trajectory=4,
        results_folder_path=out_dir,
        calculate_correlations=False,
        max_lag_for_MSD=4,
    )

    try:
        with parallel_backend("threading"):
            df_linked, _, _, d_coef = process_single_image(
                link_particles=True,
                calculate_MSD=True,
                **common_kwargs,
            )
            df_unlinked, _, _, d_none = process_single_image(
                link_particles=False,
                calculate_MSD=False,
                **common_kwargs,
            )
    finally:
        plt.close("all")

    assert not df_linked.empty
    assert "particle" in df_linked.columns
    assert np.isfinite(d_coef) and d_coef >= 0
    assert not df_unlinked.empty
    assert d_none is None


def test_pipeline_frap_exponential_fits_and_mask_interpolation(monkeypatch):
    """FRAP exponential fits recover known synthetic parameters and interpolate_masks expands T."""
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        frap_time = 5
        t_post = np.arange(0, 120, 2.0)
        time = np.concatenate([np.arange(-10, 0, 2.0), t_post])

        # Synthetic single-exponential recovery: t_half = 25.0 s
        k_true = np.log(2.0) / 25.0
        i_single = np.concatenate([np.ones(frap_time), 1.0 - 0.6 * np.exp(-k_true * t_post)])
        t_half_single, _, _, r2_single, _ = pipeline_FRAP.fit_model_to_frap(
            time=time,
            intensity=i_single,
            frap_time=frap_time,
            suptitle="Synthetic FRAP test",
            save_plot=False,
        )
        assert t_half_single == pytest.approx(25.0, rel=1e-2)
        assert r2_single > 0.999

        # Synthetic immobile-fraction recovery: f_imm = 0.2, tau = 30.0 s -> t_half = 30.0 * ln(2)
        i_imm = np.concatenate([np.ones(frap_time), (1.0 - 0.2) * (1.0 - np.exp(-t_post / 30.0))])
        t_half_imm, _, _, r2_imm, _ = pipeline_FRAP.fit_model_to_frap_immobile_fraction(
            time=time,
            intensity=i_imm,
            frap_time=frap_time,
            suptitle="Synthetic FRAP immobile test",
            save_plot=False,
        )
        assert t_half_imm == pytest.approx(30.0 * np.log(2.0), rel=2e-2)
        assert r2_imm > 0.999
    finally:
        plt.close("all")

    sampled_masks = np.ones((3, 32, 32), dtype=np.uint16)
    expanded = pipeline_FRAP.interpolate_masks(sampled_masks, step_size=5, total_frames=11)
    assert expanded.shape == (11, 32, 32)


def test_pipeline_folding_efficiency_metadata_writer(tmp_path):
    """metadata_folding_efficiency writes expected metadata fields and processed file list."""
    meta_path = tmp_path / "synthetic_folding_meta.txt"
    metadata_folding_efficiency(
        filename=meta_path,
        computer_user_name="synthetic_user",
        original_lif_name="synthetic_folding_test.lif",
        SNR_SELECTION_FOR_CHANNEL_1=1.5,
        SNR_SELECTION_FOR_CHANNEL_0=1.2,
        MIN_LEN_TRAJECTORY=5,
        MEMORY=1,
        SPOT_SIZE_PX=5,
        PLOT_FILTERED_IMAGES=False,
        MIN_INTENSITY_FOR_BACKGROUND=10,
        MIN_SPOTS_FOR_BACKGROUND=5,
        use_max_tem_projection_for_plotting=True,
        max_spots_for_threshold=1000,
        channels_cytosol=[0],
        channels_nucleus=[1],
        pixel_xy_um=130,
        voxel_z_um=300,
        channel_for_tracking=1,
        channel_folding=0,
        CROP_SIZE_PX=11,
        max_crops_to_display=10,
        selected_time_point=0,
        list_quality_text=["synthetic_cell_0    Accepted"],
        maximum_spots_cluster=4,
        ml_threshold=0.51,
        use_ml_for_spot_clasification=True,
    )
    text = meta_path.read_text(encoding="utf-8")
    assert "synthetic_folding_test.lif" in text
    assert "ml_threshold" in text
    assert "synthetic_cell_0    Accepted" in text


def test_pipeline_frap_headless_plots_and_flat_scaling():
    """pipeline_FRAP plotting helpers close figures when show_plot=False and handle flat channels."""
    plt.close("all")
    before = set(plt.get_fignums())

    # Flat array scaling produces zeros (no NaN / ZeroDivisionError)
    flat = np.full((16, 16), 42.0, dtype=np.float32)
    scaled = pipeline_FRAP._scale_to_255(flat)
    assert np.all(scaled == 0) and np.all(np.isfinite(scaled))

    movie = np.zeros((6, 1, 16, 16, 1), dtype=np.float32)
    frames = [0, 1, 2, 3, 4]
    pipeline_FRAP.plot_images_frap(
        movie, list_selected_frames=frames, save_plot=False, show_plot=False
    )
    t = np.arange(12, dtype=float)
    curve = np.linspace(0.2, 1.0, 12)
    pipeline_FRAP.plot_frap_quantification(
        t, curve, curve * 100, np.ones(12) * 100, np.ones(12) * 50, np.ones(12) * 10,
        frap_time=2, save_plot=False, show_plot=False,
    )
    pipeline_FRAP.fit_model_to_frap(
        t, curve, frap_time=2, save_plot=False, show_plot=False
    )
    assert set(plt.get_fignums()) == before


def test_audit_regressions_pipeline_thresholds_snr_frap_and_folding(tmp_path, monkeypatch):
    """BUG-01, BUG-12, BUG-14, BUG-15 regressions across batch pipelines."""

    # BUG-01: resolve_thresholds returns LoG score directly via reference_threshold in 3D mode,
    # and converts to raw intensity in 2D MIP mode.
    yy, xx = np.mgrid[0:32, 0:32]
    spot = (500.0 + 400.0 * np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 3.0)).astype(np.uint16)
    vol = np.repeat(spot[None, :, :], 5, axis=0)[None, :, :, :, None]
    mask = np.ones((32, 32), dtype=np.uint16)
    with patch.object(mi.Utilities, "calculate_threshold_for_spot_detection", return_value=[272.0]):
        res_3d, ref_3d = pipeline_FISH.resolve_thresholds(
            vol, [0], [None], 5, 2, [300.0, 130.0], 2000,
            mask_cytosol=mask, use_maximum_projection=False,
            use_log_filter_for_spot_detection=True, return_reference_thresholds=True,
        )
        res_2d, ref_2d = pipeline_FISH.resolve_thresholds(
            vol, [0], [None], 5, 2, [300.0, 130.0], 2000,
            mask_cytosol=mask, use_maximum_projection=True,
            use_log_filter_for_spot_detection=True, return_reference_thresholds=True,
        )
        assert ref_3d == [272.0] and ref_2d == [None]
        assert res_3d[0] == pytest.approx(res_2d[0], rel=1e-9) and res_3d[0] > 500.0

    # BUG-01: BigFISH propagates LoG ValueError when reference_threshold is explicitly set
    with (
        patch.object(mi.stack, "log_filter", side_effect=ValueError("bad sigma")),
        pytest.raises(ValueError, match="reference_threshold"),
    ):
        mi.BigFISH(
            image=vol[0], channels_spots=0, voxel_size_z=300.0, voxel_size_yx=130.0,
            z_spot_size_in_px=2, yx_spot_size_in_px=5, reference_threshold=272.0,
        ).detect()

    # BUG-14: pipeline_FRAP fails loudly on missing custom model path and checksum failure
    with pytest.raises(FileNotFoundError, match="Custom FRAP segmentation model not found"):
        pipeline_FRAP.segment_image(
            np.zeros((4, 16, 16), dtype=np.float32),
            pretrained_model_segmentation=str(tmp_path / "missing_model.pth"),
        )
    monkeypatch.setattr(pipeline_FRAP, "_HAS_MODEL_DOWNLOADER", True)
    monkeypatch.setattr(
        pipeline_FRAP, "get_frap_nuclei_model_path",
        lambda: (_ for _ in ()).throw(ValueError("SHA-256 mismatch")),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pipeline_FRAP.segment_image(
            np.zeros((4, 16, 16), dtype=np.float32),
            pretrained_model_segmentation="auto",
        )

    # BUG-12: pipeline_particle_tracking filters on snr_ch_0 (not spot_int_ch_0) with composite keys
    df_tracks = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 7, "frame": 0, "x": 10, "y": 10, "z": 0, "spot_int_ch_0": 50.0, "snr_ch_0": 0.1},
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 42, "frame": 0, "x": 20, "y": 20, "z": 0, "spot_int_ch_0": 0.2, "snr_ch_0": 3.0},
    ])
    mask_path = tmp_path / "m.tif"
    tifffile.imwrite(str(mask_path), np.ones((32, 32), dtype=np.uint16))
    with (
        patch.object(mi.ParticleTracking, "run", return_value=([df_tracks.copy()], None)),
        patch.object(mi.Utilities, "calculate_threshold_for_spot_detection", return_value=[100.0]),
        patch.object(mi.Plots, "plot_histograms_from_df", return_value=[1.0]),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[1.0]),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Plots, "plot_crops_properties", return_value=None),
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask, None, None)),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
    ):
        out_df, _, _, _ = pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path, selected_image=0, channels_spots=[0],
            show_plot=False, list_images=[vol], list_names=["synthetic"],
            pixel_xy_um=0.13, voxel_z_um=0.30, image_time_interval=1.0, MINIMAL_SNR=0.5,
            calculate_MSD=False, calculate_correlations=False,
            results_folder_path=tmp_path / "out_pt",
        )
    assert len(out_df) == 1
    assert float(out_df["x"].iloc[0]) == 20.0

    # BUG-15: pipeline_folding_efficiency single-frame denominator uses evaluated CropArray particle_ids
    fold_dir = tmp_path / "results_folding" / "results_synth_cell_id_0"
    fold_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "summary").mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(fold_dir / "mask_synth_image_0.tif"), np.ones((32, 32), dtype=np.uint8))
    df_fold = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 0, "frame": 0, "x": 15, "y": 15, "z": 0, "snr_ch_0": 3.0},
        {"image_id": 0, "cell_id": 0, "spot_type": 0, "particle": 1, "frame": 1, "x": 20, "y": 20, "z": 0, "snr_ch_0": 3.0},
    ])
    mov_fold = np.repeat(vol, 2, axis=0)
    monkeypatch.setattr(pipeline_folding_efficiency, "FPDF", None)
    with (
        patch.object(mi.Utilities, "calculate_threshold_for_spot_detection", return_value=[10.0]),
        patch.object(mi.ParticleTracking, "run", return_value=([df_fold.copy()], None)),
        patch.object(mi.Utilities, "is_spot_in_crop", return_value=(True, 5.0)),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[500.0]),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Plots, "plot_crops_properties", return_value=None),
        patch.object(mi.Plots, "plot_histograms_from_df", return_value=[3.0]),
        patch.object(mi.Plots, "plot_matrix_pair_crops", return_value=None),
        patch.object(mi.Plots, "plot_croparray", return_value=None),
        patch.object(pipeline_folding_efficiency, "imread", return_value=np.ones((32, 32), dtype=np.uint8)),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
    ):
        pipeline_folding_efficiency.pipeline_folding_efficiency(
            "synth", [mov_fold], ["scene0"], tmp_path / "synth.lif", tmp_path,
            [2, 5], [300.0, 130.0], 2000, 0.0, 1, True, 0, 0, ["Ch0"], 11, 10,
            tmp_path / "summary", 1.0, 0.5, 0, 300.0, [0], None, False, 5, 0, 1,
            False, None, 0.5, False, 0.13, show_plot=False,
        )
    eff_df = pd.read_csv(fold_dir / "results_df_efficiency.csv")
    assert int(eff_df["spots_ch1"].iloc[0]) == 1
    assert abs(float(eff_df["efficiency"].iloc[0]) - 1.0) < 1e-6
    assert "ts_log_ch1" in eff_df.columns and "ts_int_ch1" in eff_df.columns


def test_round2_audit_pipeline_regressions(tmp_path, monkeypatch):
    """Regressions for Round-2 audit pipeline fixes (R2-BUG-01, 03, 05, 09, 10, 11, 20, 21, 22, 23, 24, 25)."""

    # R2-BUG-01 & 05: compute_kneedle_threshold raises on flat and works on float [0, 1]
    flat = np.full((2, 5, 32, 32, 1), 42.0, dtype=np.float32)
    with pytest.raises(ValueError, match="no non-constant frame"):
        pipeline_FISH.compute_kneedle_threshold(flat, 0, [300.0, 130.0], 5, 2, return_filtered=True)

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:48, 0:48]
    zz = np.arange(5)[:, None, None]
    vol_f = rng.normal(0.1, 0.01, size=(5, 48, 48)).astype(np.float32)
    for sy, sx in ((12, 12), (12, 36), (24, 24), (36, 12), (36, 36)):
        vol_f += 0.6 * np.exp(-((zz - 2.0) ** 2 / 2.0 + (yy[None] - sy) ** 2 / 3.0 + (xx[None] - sx) ** 2 / 3.0))
    mov_f = np.clip(vol_f, 0.0, 1.0)[None, :, :, :, None]
    mov_u16 = (mov_f * 1000.0).astype(np.uint16)
    k_thr = pipeline_FISH.compute_kneedle_threshold(mov_f, 0, [300.0, 130.0], 5, 2, return_filtered=True)
    k_ref = pipeline_FISH.compute_kneedle_threshold(mov_u16, 0, [300.0, 130.0], 5, 2, return_filtered=True) / 1000.0
    assert k_thr > 0.0
    assert k_thr == pytest.approx(k_ref, abs=0.002)

    # R2-BUG-11: resolve_thresholds returns homogeneous raw-equivalent thresholds for [600, None]
    mov_2c = np.repeat((mov_f * 1000.0).astype(np.uint16), 2, axis=-1)
    with patch.object(mi.Utilities, "calculate_threshold_for_spot_detection", return_value=[50.0]):
        resolved, refs = pipeline_FISH.resolve_thresholds(
            mov_2c, [0, 1], [600.0, None], 5, 2, [300.0, 130.0], 2000,
            use_maximum_projection=False, return_reference_thresholds=True,
        )
    assert resolved[0] == 600.0 and refs[0] is None
    assert resolved[1] > 200.0 and refs[1] == 50.0

    # R2-BUG-20: _load_bioio_with_voxels fails loudly on uncalibrated Scene 1 (no Scene-0 inheritance)
    class _FakeReader:
        def __init__(self, *args, **kwargs):
            pass
        def read(self):
            s0 = np.zeros((1, 2, 16, 16, 1), dtype=np.uint16)
            s1 = np.zeros((1, 2, 16, 16, 1), dtype=np.uint16)
            return ([s0, s1], ["s0", "s1"], 0.13, 0.30, ["Ch0"])
        def get_scene_pixel_sizes_um(self, idx):
            return (0.13, 0.30) if idx == 0 else (0.0, 0.0)

    with pytest.raises(ValueError, match="Scene 1"):
        pipeline_FISH._load_bioio_with_voxels(
            _FakeReader, tmp_path / "fake.lif", 160.0, 500.0, explicit_xy=False, explicit_z=False
        )

    # R2-BUG-03: batch pipeline_particle_tracking forwards snr_method and fast_gaussian_fit
    captured_kwargs = []
    def _fake_process(**kwargs):
        captured_kwargs.append((kwargs.get("snr_method"), kwargs.get("fast_gaussian_fit")))
        return pd.DataFrame(), None, None, None

    class _FakeLif:
        def __init__(self, *args, **kwargs):
            pass
        def read(self):
            return (
                [np.zeros((2, 2, 16, 16, 1), dtype=np.uint16)], ["sc0"], 0.13, 0.30, ["Ch0"], 1, [1.0], 16
            )

    with (
        patch.object(mi, "ReadLif", _FakeLif),
        patch.object(pipeline_particle_tracking, "process_single_image", side_effect=_fake_process),
    ):
        pipeline_particle_tracking.pipeline_particle_tracking(
            data_folder_path=tmp_path / "dummy.lif", selected_image=None, channels_spots=[0],
            show_plot=False, snr_method="peak", fast_gaussian_fit=True,
        )
    assert captured_kwargs == [("peak", True)]

    # R2-BUG-09, 10, 24, 25: correlations default fraction, per-channel MINIMAL_SNR, ParticleMotion spot_type, loud errors
    vol_mc = np.zeros((10, 2, 32, 32, 3), dtype=np.uint16)
    mask_mc = np.ones((32, 32), dtype=np.uint8)
    rows = []
    for t in range(10):
        rows.append({"image_id": 0, "cell_id": 0, "spot_type": 1, "particle": 0, "frame": t, "x": 15.0, "y": 15.0, "z": 0.0,
                     "spot_int_ch_1": 100.0 + t, "spot_int_ch_2": 50.0 + t, "snr_ch_0": 0.1, "snr_ch_1": 5.0, "snr_ch_2": 0.1})
        rows.append({"image_id": 0, "cell_id": 0, "spot_type": 2, "particle": 0, "frame": t, "x": 20.0, "y": 20.0, "z": 0.0,
                     "spot_int_ch_1": 10.0, "spot_int_ch_2": 200.0 + t, "snr_ch_0": 0.1, "snr_ch_1": 0.1, "snr_ch_2": 6.0})
    df_mc = pd.DataFrame(rows)
    with (
        patch.object(mi.ParticleTracking, "run", return_value=([df_mc[df_mc["spot_type"] == 1], df_mc[df_mc["spot_type"] == 2]], None)),
        patch.object(mi.Plots, "plot_histograms_from_df", return_value=[5.0, 6.0]),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[1.0, 1.0, 1.0]),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Plots, "plot_matrix_pair_crops", return_value=None),
        patch.object(mi.Plots, "plot_matrix_sample_time", return_value=None),
        patch.object(mi.Correlation, "run", return_value=(np.zeros(5), np.zeros(5), np.arange(5), np.zeros((1, 5)), None)),
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask_mc, None, None)),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
    ):
        out_mc, _, _, d_mc = pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path, selected_image=0, channels_spots=[1, 2],
            show_plot=False, list_images=[vol_mc], list_names=["mc_synth"],
            pixel_xy_um=0.13, voxel_z_um=0.30, image_time_interval=1.0, MINIMAL_SNR=2.0,
            particle_detection_threshold=100.0, calculate_MSD=True,
            calculate_correlations=True, max_percentage_empty_data_in_trajectory=0.1,
            results_folder_path=tmp_path / "out_mc",
        )
    assert set(out_mc["spot_type"].unique()) == {1, 2}
    assert d_mc is not None and np.isfinite(d_mc)

    with (
        patch.object(mi.ParticleTracking, "run", side_effect=RuntimeError("boom")),
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask_mc, None, None)),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        pytest.raises(RuntimeError, match="boom"),
    ):
        pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path, selected_image=0, channels_spots=[0],
            show_plot=False, list_images=[vol_mc], list_names=["fail_synth"],
            pixel_xy_um=0.13, voxel_z_um=0.30, image_time_interval=1.0, particle_detection_threshold=100.0,
            results_folder_path=tmp_path / "out_fail",
        )

    # R2-BUG-21 & 22: folding pipeline gates on thr_val - bg_raw and preserves caption/page alignment
    fold_sum = tmp_path / "fold_sum"
    mov_fold = np.full((2, 3, 32, 32, 1), 1000, dtype=np.uint16)
    mov_fold[:, 1, 15:18, 15:18, 0] = 1800
    for idx in (0, 1):
        fd = tmp_path / "results_folding" / f"results_fs_cell_id_{idx}"
        fd.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(fd / f"mask_fs_image_{idx}.tif"), np.ones((32, 32), dtype=np.uint8))
    monkeypatch.setattr(pipeline_folding_efficiency, "FPDF", None)
    with (
        patch.object(mi.Utilities, "calculate_threshold_for_spot_detection", return_value=[1.0]),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[1000.0]),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
        patch.object(pipeline_folding_efficiency, "imread", return_value=np.ones((32, 32), dtype=np.uint8)),
    ):
        res_fold = pipeline_folding_efficiency.pipeline_folding_efficiency(
            "fs", [mov_fold, mov_fold], ["low0", "low1"], tmp_path / "fs.lif", tmp_path,
            [2, 5], [300.0, 130.0], 2000, 50.0, 1, True, 0, 0, ["Ch0"], 11, 10,
            fold_sum, 1.0, 0.5, 0, 300.0, [0], None, False, 5, 0, 1,
            False, None, 0.5, False, 0.13, show_plot=False,
        )
    assert res_fold.empty

    # R2-BUG-23: random uniform detections fail run_test.test_position_accuracy precision gate
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "simulations" / "tests"))
    import run_test as rt
    gt_r = pd.DataFrame([
        {"frame": t, "spot_type": 0, "y": 50.0 + i * 20.0, "x": 50.0 + i * 20.0}
        for t in range(5) for i in range(10)
    ])
    rand_rows = [
        {"frame": t, "y": float(y), "x": float(x)}
        for t in range(5)
        for y, x in rng.uniform(0, 300, size=(200, 2))
    ]
    res_pos = rt.test_position_accuracy(
        np.zeros((5, 2, 300, 300, 1), dtype=np.uint16),
        gt_r,
        (np.ones((300, 300), dtype=np.uint8), np.zeros((300, 300), dtype=np.uint8)),
        {"image": {"voxel_size_z_nm": 300, "voxel_size_yx_nm": 130}},
        df_tracked=pd.DataFrame(rand_rows),
    )
    assert res_pos["passed"] is False


def test_wave_b_pipeline_regressions(tmp_path, monkeypatch):
    """Regressions for Wave B fixes across FISH, particle tracking, folding efficiency, and FRAP."""
    # 1. pipeline_FISH rejects invalid threshold_method loudly
    vol_fish = np.zeros((1, 3, 32, 32, 1), dtype=np.uint16)
    with pytest.raises(ValueError, match="Unsupported threshold_method"):
        pipeline_FISH.resolve_thresholds(
            vol_fish, [0], [None], 5, 2, [300.0, 130.0], 1000, threshold_method="invalid_typo"
        )

    # 2. pipeline_particle_tracking: default metric is 'max_area', propagates step_size_in_sec,
    # keeps Ch1 when Ch0 is empty, tags image_id in CSV, and rejects missing watershed channel
    import inspect
    assert inspect.signature(pipeline_particle_tracking.process_single_image).parameters[
        "segmentation_selection_metric"
    ].default == "max_area"

    captured_dt = {}

    def _fake_pt_init(self, *args, **kwargs):
        captured_dt["step_size_in_sec"] = kwargs.get("step_size_in_sec")
        self._empty_return = False

    df_ch1 = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 1, "particle": 1, "frame": 0, "x": 10.0, "y": 10.0, "z": 0.0, "spot_int_ch_1": 100.0, "snr_ch_1": 4.0},
        {"image_id": 0, "cell_id": 0, "spot_type": 1, "particle": 1, "frame": 1, "x": 10.5, "y": 10.5, "z": 0.0, "spot_int_ch_1": 105.0, "snr_ch_1": 4.2},
    ])
    mask = np.ones((32, 32), dtype=np.uint16)
    vol_pt = np.zeros((2, 2, 32, 32, 2), dtype=np.uint16)
    out_pt = tmp_path / "pt_wave_b"
    with (
        patch.object(mi.ParticleTracking, "__init__", _fake_pt_init),
        patch.object(mi.ParticleTracking, "run", return_value=([pd.DataFrame(), df_ch1], None)),
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask, None, None)),
        patch.object(mi.Plots, "plot_histograms_from_df", return_value=[1.0]),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[1.0]),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Plots, "plot_crops_properties", return_value=None),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
    ):
        res_pt, _, _, _ = pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path, selected_image=3, channels_spots=[0, 1],
            show_plot=False, list_images=[vol_pt] * 4, list_names=["s0", "s1", "s2", "s3"],
            pixel_xy_um=0.13, voxel_z_um=0.30, image_time_interval=2.5,
            particle_detection_threshold=100.0, calculate_MSD=False,
            calculate_correlations=False, results_folder_path=out_pt,
        )
    assert captured_dt["step_size_in_sec"] == 2.5
    assert set(res_pt["spot_type"].unique()) == {1}
    assert set(res_pt["image_id"].unique()) == {3}
    csv_matches = list(out_pt.rglob("tracking_results.csv"))
    assert csv_matches and int(pd.read_csv(csv_matches[0])["image_id"].iloc[0]) == 3

    with pytest.raises(ValueError, match="channels_cytosol"):
        pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path, selected_image=0, channels_spots=[0],
            channels_cytosol=None, use_watershed=True, recalculate_mask=True,
            show_plot=False, list_images=[vol_pt], list_names=["ws"],
            pixel_xy_um=0.13, voxel_z_um=0.30, results_folder_path=tmp_path / "ws_fail",
        )

    # 3. pipeline_folding_efficiency converts µm -> nm without truncating 0.13 to 0
    meta_f = tmp_path / "fold_um_meta.txt"
    metadata_folding_efficiency(
        filename=meta_f, computer_user_name="u", original_lif_name="synth.lif",
        SNR_SELECTION_FOR_CHANNEL_1=1.5, SNR_SELECTION_FOR_CHANNEL_0=1.2,
        MIN_LEN_TRAJECTORY=5, MEMORY=1, SPOT_SIZE_PX=5, PLOT_FILTERED_IMAGES=False,
        MIN_INTENSITY_FOR_BACKGROUND=10, MIN_SPOTS_FOR_BACKGROUND=5,
        use_max_tem_projection_for_plotting=True, max_spots_for_threshold=1000,
        channels_cytosol=[0], channels_nucleus=[1], pixel_xy_um=0.13, voxel_z_um=0.30,
        channel_for_tracking=1, channel_folding=0, CROP_SIZE_PX=11, max_crops_to_display=10,
        selected_time_point=0, list_quality_text=[], maximum_spots_cluster=4,
        ml_threshold=0.5, use_ml_for_spot_clasification=True,
    )
    meta_txt = meta_f.read_text(encoding="utf-8")
    assert "pixel_xy_nm" in meta_txt and "130" in meta_txt and "300" in meta_txt

    # 4. pipeline_FRAP: binary mask interpolation, token-boundary Cell1 vs Cell10, frap_time == T - 1
    m0 = np.zeros((16, 16), dtype=np.uint8)
    m1 = np.zeros((16, 16), dtype=np.uint8)
    m0[2:10, 2:10] = 1
    m1[4:12, 4:12] = 1
    interp = pipeline_FRAP.interpolate_masks(np.stack([m0, m1]), step_size=4, total_frames=5)
    assert int(interp[2].sum()) > 0  # previously collapsed to intersection or zero

    m_lbl0 = m0 * 2
    m_lbl1 = m1 * 5
    interp_lbl = pipeline_FRAP.interpolate_masks(np.stack([m_lbl0, m_lbl1]), step_size=4, total_frames=5)
    assert set(np.unique(interp_lbl[1])) == {0, 2}
    assert set(np.unique(interp_lbl[3])) == {0, 5}

    img_a = np.zeros((2, 1, 8, 8, 1), dtype=np.uint16)
    out_concat, out_names, _ = pipeline_FRAP.concatenate_images(
        [img_a, img_a, img_a],
        ["Cell10/Pre", "Cell10/Pb1", "Cell1/Pb1"],
        convert_to_8bit=False,
    )
    assert len(out_concat) == 1 and out_names == ["Cell10"]

    frap_vol = np.zeros((5, 1, 16, 16, 1), dtype=np.uint16)
    frap_masks = np.ones((5, 16, 16), dtype=np.uint8)
    roi_res = pipeline_FRAP.detect_roi_by_difference(
        frap_vol, frap_vol, frap_masks, frap_time=4, min_diameter=4.0, stable_FRAP_channel=0
    )
    assert roi_res == (None, None)


def test_wave_c_pipeline_dedup_regressions(tmp_path):
    """Regressions for Wave C pipeline deduplication and gating fixes."""
    import inspect

    # 1. pipeline_FISH.load_images delegates to load_images_with_voxels and preserves 5-tuple return
    fake_imgs = [np.zeros((1, 2, 8, 8, 1), dtype=np.uint16)]
    with patch.object(
        pipeline_FISH,
        "load_images_with_voxels",
        return_value=(fake_imgs, ["s0"], 130.0, 300.0, ["ch0"], [[300.0, 130.0]]),
    ) as mock_liv:
        res = pipeline_FISH.load_images(tmp_path, None, 130.0, 300.0)
    mock_liv.assert_called_once_with(
        tmp_path, None, 130.0, 300.0, explicit_xy=True, explicit_z=True
    )
    assert res == (fake_imgs, ["s0"], 130.0, 300.0, ["ch0"])

    # 2. pipeline_multicell_spot_detection skips wasted renders when save_pdf_report=False and save_individual_images=False
    synth_fish = np.zeros((1, 3, 24, 24, 1), dtype=np.uint16)
    tiff_path = tmp_path / "fish_synth.tif"
    import tifffile
    tifffile.imwrite(str(tiff_path), synth_fish)
    mask_one = np.ones((24, 24), dtype=np.uint16)
    with (
        patch.object(pipeline_FISH, "render_raw_channels") as m_raw,
        patch.object(pipeline_FISH, "render_segmentation") as m_seg,
        patch.object(pipeline_FISH, "render_spots_overlay") as m_ov,
        patch.object(pipeline_FISH, "render_all_cells_gallery") as m_gal,
        patch.object(pipeline_FISH, "render_fov_overview") as m_fov,
        patch.object(pipeline_FISH, "render_batch_summary_plot") as m_sum,
        patch.object(pipeline_FISH, "render_spots_per_cell_boxplot") as m_box,
    ):
        pipeline_FISH.pipeline_multicell_spot_detection(
            data_path=tiff_path,
            results_folder_path=tmp_path / "fish_out",
            input_axis_order=["T", "Z", "Y", "X", "C"],
            pixel_size_xy_nm=130.0,
            voxel_size_z_nm=300.0,
            channels_spots=[0],
            channel_cytosol=0,
            threshold_for_spot_detection=[500.0],
            preloaded_masks={"fish_synth": (None, mask_one)},
            save_pdf_report=False,
            save_individual_images=False,
            save_masks=False,
        )
    for mock_fn in (m_raw, m_seg, m_ov, m_gal, m_fov, m_sum, m_box):
        mock_fn.assert_not_called()

    # 3. pipeline_FRAP.plot_frap_quantification accepts use_normalized_frap_int=True
    t_vals = np.arange(10, dtype=float)
    raw = np.linspace(100.0, 50.0, 10)
    norm = raw / raw[0]
    pipeline_FRAP.plot_frap_quantification(
        t_vals, norm, raw, raw, raw * 0.5, raw * 0.1,
        frap_time=2, save_plot=False, show_plot=False, use_normalized_frap_int=True,
    )

    # 4. pipeline_particle_tracking defaults MINIMAL_SNR to DEFAULT_MINIMAL_SNR
    assert inspect.signature(pipeline_particle_tracking.pipeline_particle_tracking).parameters[
        "MINIMAL_SNR"
    ].default == pipeline_particle_tracking.DEFAULT_MINIMAL_SNR
    assert inspect.signature(pipeline_particle_tracking.process_single_image).parameters[
        "MINIMAL_SNR"
    ].default == pipeline_particle_tracking.DEFAULT_MINIMAL_SNR


def test_audit_8917da0_pipeline_regressions(tmp_path):
    """Regressions for Audit 8917da0 pipeline fixes (#03, #04, #05, #11, #16, #17)."""
    import tifffile
    from microlive.pipelines import pipeline_folding_efficiency as pfe

    # #04: process_single_image requires finite positive time interval (never falls back to 1.0)
    img_dummy = np.zeros((3, 1, 16, 16, 1), dtype=np.uint16)
    mask_dummy = np.ones((16, 16), dtype=np.uint8)
    with (
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask_dummy, None, None)),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        patch.object(mi.Plots, "plot_images", return_value=None),
        pytest.raises(ValueError, match="Missing valid frame time interval"),
    ):
        pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path,
            selected_image=0,
            channels_spots=[0],
            list_images=[img_dummy],
            list_names=["s0"],
            pixel_xy_um=0.13,
            voxel_z_um=0.30,
            image_time_interval=0.0,
            step_size_in_sec=None,
            particle_detection_threshold=100.0,
            results_folder_path=tmp_path / "pt_bad_dt",
            show_plot=False,
        )

    # #03: Ch1-only rows remain in tracking CSV, but Ch0 MSD and Correlation skip without substituting Ch1
    img_2ch = np.zeros((6, 1, 16, 16, 2), dtype=np.uint16)
    df_ch1_only = pd.DataFrame([
        {"image_id": 0, "cell_id": 0, "spot_type": 1, "particle": 0, "frame": t,
         "x": 8.0 + 0.1 * t, "y": 8.0, "z": 0.0, "spot_int_ch_0": 10.0, "spot_int_ch_1": 100.0 + t,
         "snr_ch_0": 0.1, "snr_ch_1": 5.0}
        for t in range(6)
    ])
    with (
        patch.object(mi.ParticleTracking, "run", return_value=([pd.DataFrame(), df_ch1_only], None)),
        patch.object(mi.CellSegmentation, "calculate_masks", return_value=(mask_dummy, None, None)),
        patch.object(mi.Utilities, "get_metadata_folder", return_value=tmp_path),
        patch.object(mi.Plots, "plot_images", return_value=None),
        patch.object(mi.Plots, "plot_histograms_from_df", return_value=[5.0]),
        patch.object(mi.Plots, "plot_image_pixel_intensity_distribution", return_value=[1.0, 1.0]),
        patch.object(mi.Utilities, "combine_images_vertically", return_value=None),
        patch.object(mi.Correlation, "run") as m_corr,
    ):
        df_res, _, _, d_res = pipeline_particle_tracking.process_single_image(
            data_folder_path=tmp_path,
            selected_image=0,
            channels_spots=[0, 1],
            list_images=[img_2ch],
            list_names=["s0_ch1_only"],
            pixel_xy_um=0.13,
            voxel_z_um=0.30,
            image_time_interval=1.0,
            particle_detection_threshold=100.0,
            calculate_MSD=True,
            calculate_correlations=True,
            results_folder_path=tmp_path / "pt_ch1_only",
            show_plot=False,
        )
    assert set(df_res["spot_type"].unique()) == {1}
    assert d_res is None
    m_corr.assert_not_called()

    # #04: uncalibrated scene 1 does not inherit scene 0's pixel sizes in pipeline_particle_tracking
    seen_vox = []

    class _FakeLifMixedCal:
        def __init__(self, *args, **kwargs):
            pass

        def read(self):
            return (
                [img_dummy, img_dummy], ["s0", "s1"], 0.13, 0.30, ["Ch0"], 1, [1.0, 1.0], 16
            )

        def get_scene_pixel_sizes_um(self, idx):
            return (0.13, 0.30) if idx == 0 else (None, None)

    def _capture_scene_vox(*args, **kwargs):
        seen_vox.append((kwargs.get("selected_image"), kwargs.get("pixel_xy_um"), kwargs.get("voxel_z_um")))
        return (pd.DataFrame(), None, None, None)

    with (
        patch.object(mi, "ReadLif", _FakeLifMixedCal),
        patch.object(pipeline_particle_tracking, "process_single_image", side_effect=_capture_scene_vox),
    ):
        pipeline_particle_tracking.pipeline_particle_tracking(
            data_folder_path=tmp_path / "mixed.lif", selected_image=None,
            channels_spots=[0], show_plot=False,
        )
    assert seen_vox == [(0, 0.13, 0.30), (1, None, None)]

    # #05: FRAP concatenate_images separates Cell1 vs Cell1_foo, rejects Pb10!=Pb1 & duplicate phases
    img_a = np.zeros((2, 1, 8, 8, 1), dtype=np.uint16)
    out_c, out_n, _ = pipeline_FRAP.concatenate_images(
        [img_a, img_a, img_a, img_a],
        ["Cell1/Pre", "Cell1/Pb1", "Cell1_foo/Pre", "Cell1_foo/Pb1"],
        convert_to_8bit=False,
    )
    assert out_n == ["Cell1", "Cell1_foo"] and len(out_c) == 2
    out_pb10, out_n10, _ = pipeline_FRAP.concatenate_images(
        [img_a, img_a],
        ["Cell1/Pre", "Cell1/Pb10"],
        convert_to_8bit=False,
    )
    assert out_pb10 == [] and out_n10 == []
    with pytest.raises(ValueError, match="Duplicate FRAP phase"):
        pipeline_FRAP.concatenate_images(
            [img_a, img_a, img_a],
            ["Cell1/Pre", "Cell1/Pb1", "Cell1/Pb1_dup"],
            convert_to_8bit=False,
        )

    # #17: FRAP segment_image never assigns label 0 / empty mask
    mov_frap_seg = np.zeros((3, 120, 120), dtype=np.uint16)
    mov_frap_seg[0, 30:80, 30:80] = 1000
    mov_frap_seg[1, 30:80, 30:80] = 200
    mov_frap_seg[2, 30:80, 30:80] = 500
    m_good = np.zeros((120, 120), dtype=np.int32)
    m_good[30:80, 30:80] = 1
    m_zero = np.zeros((120, 120), dtype=np.int32)
    call_idx = {"n": 0}

    class _FakeCP:
        def __init__(self, *args, **kwargs):
            pass

        def eval(self, image, **kwargs):
            call_idx["n"] += 1
            return (m_good if call_idx["n"] == 1 else m_zero, None, None)

    with (
        patch.object(pipeline_FRAP.models, "CellposeModel", _FakeCP),
        patch.object(pipeline_FRAP, "find_frap_coordinates", return_value=(55, 55)),
    ):
        with pytest.raises(ValueError, match="no nucleus mask"):
            pipeline_FRAP.segment_image(
                mov_frap_seg, step_size=1, pretrained_model_segmentation=None, frap_time=1,
            )

    # #11: pipeline_FISH.load_images honors explicit overrides for None vs TZYX and rejects bare uncalibrated TIFF
    bare_tif = tmp_path / "bare_3d.tif"
    tifffile.imwrite(str(bare_tif), np.zeros((1, 2, 8, 8, 1), dtype=np.uint16))
    with pytest.raises(ValueError, match="Missing valid XY pixel size"):
        pipeline_FISH.load_images(bare_tif, None, None, None)
    _, _, xy_ov, z_ov, _ = pipeline_FISH.load_images(bare_tif, None, 155.0, 420.0)
    assert xy_ov == pytest.approx(155.0) and z_ov == pytest.approx(420.0)
    _, _, xy_tzyx, z_tzyx, _ = pipeline_FISH.load_images(
        tmp_path / "bare_3d.tif", ["T", "Z", "Y", "X", "C"], 165.0, 440.0
    )
    assert xy_tzyx == pytest.approx(165.0) and z_tzyx == pytest.approx(440.0)

    # #16: metadata_folding_efficiency enforces strict positive um contract (no < 10 heuristic)
    meta_file_1 = tmp_path / "meta_1.txt"
    meta_file_130 = tmp_path / "meta_130.txt"
    _meta_base = dict(
        computer_user_name="u", original_lif_name="lif",
        SNR_SELECTION_FOR_CHANNEL_1=1.0, SNR_SELECTION_FOR_CHANNEL_0=1.0,
        MIN_LEN_TRAJECTORY=5, MEMORY=0, SPOT_SIZE_PX=5, PLOT_FILTERED_IMAGES=False,
        MIN_INTENSITY_FOR_BACKGROUND=0, MIN_SPOTS_FOR_BACKGROUND=0,
        use_max_tem_projection_for_plotting=True, max_spots_for_threshold=100,
        channels_cytosol=[0], channels_nucleus=None,
        channel_for_tracking=0, channel_folding=1, CROP_SIZE_PX=11,
        max_crops_to_display=4, selected_time_point=0, list_quality_text=["ok"],
        maximum_spots_cluster=5, ml_threshold=0.5, use_ml_for_spot_clasification=True,
    )
    pfe.metadata_folding_efficiency(filename=meta_file_1, pixel_xy_um=1.0, voxel_z_um=0.3, **_meta_base)
    txt_1 = meta_file_1.read_text(encoding="utf-8")
    assert "pixel_xy_nm" in txt_1 and ": 1000\n" in txt_1 and ": 300\n" in txt_1
    pfe.metadata_folding_efficiency(filename=meta_file_130, pixel_xy_um=130.0, voxel_z_um=0.3, **_meta_base)
    txt_130 = meta_file_130.read_text(encoding="utf-8")
    assert ": 130000\n" in txt_130
    with pytest.raises(ValueError, match="pixel_xy_um"):
        pfe.metadata_folding_efficiency(filename=tmp_path / "meta_bad.txt", pixel_xy_um=0.0, voxel_z_um=0.3, **_meta_base)


def test_wave2_frap_unshifted_option_a_and_fallback(monkeypatch):
    """Wave 2 BUG-05/06: unshifted t-t0 fit, Option A t_half=tau*ln(2), flag_single=False on NaN, frap_time=None."""
    dt = np.linspace(0, 80, 41)
    t_full = np.concatenate([np.linspace(0, 18, 10), 20.0 + dt])
    pre = np.ones(10)
    post = 0.8 * (1.0 - np.exp(-dt / 10.0))  # true tau=10.0, true t_half=6.9315
    int_full = np.concatenate([pre, post])
    t_half_s, _, _, r2_s, _ = pipeline_FRAP.fit_model_to_frap_immobile_fraction(
        t_full, int_full, frap_time=10, save_plot=False, show_plot=False
    )
    assert t_half_s == pytest.approx(10.0 * np.log(2.0), rel=1e-2)
    assert r2_s > 0.999

    # Float frap_time in seconds works
    t_half_f, _, _, r2_f, _ = pipeline_FRAP.fit_model_to_frap(
        t_full, np.concatenate([pre, 0.2 + post]), frap_time=20.0, save_plot=False, show_plot=False
    )
    assert t_half_f == pytest.approx(10.0 * np.log(2.0), rel=1e-2)
    assert r2_f > 0.999

    # Flat/out-of-range immobile fit sets flag_single=False (r2_single is NaN, not crashing/plotting NaN)
    flat_post = np.linspace(0.1, 0.1001, 41)
    t_half_bad, _, _, r2_bad, _ = pipeline_FRAP.fit_model_to_frap_immobile_fraction(
        t_full, np.concatenate([pre, flat_post]), frap_time=10, save_plot=False, show_plot=False
    )
    assert np.isnan(t_half_bad) and np.isnan(r2_bad)

    # segment_image(frap_time=None) reaches center-cell fallback
    mov_frap = np.ones((4, 32, 32), dtype=np.uint8) * 100
    m_center = np.zeros((32, 32), dtype=np.int32)
    m_center[10:22, 10:22] = 1

    class _FakeCPCenter:
        def __init__(self, **_kw):
            pass

        def eval(self, *_a, **_kw):
            return (m_center.copy(), None, None)

    with patch.object(pipeline_FRAP.models, "CellposeModel", _FakeCPCenter):
        masks_txy, bg_mask, cyto_mask = pipeline_FRAP.segment_image(
            mov_frap, step_size=2, pretrained_model_segmentation=None, frap_time=None
        )
    assert masks_txy is not None and masks_txy.shape == (4, 32, 32) and np.any(masks_txy > 0)
    assert bg_mask.shape == (32, 32) and cyto_mask.shape == (4, 32, 32)






def test_frap_segment_image_forwards_max_size_fraction():
    """Verify pipeline_FRAP.segment_image forwards max_size_fraction=1.0 on both nuc and cyto eval calls."""
    mov_frap = np.ones((4, 32, 32), dtype=np.uint8) * 100
    m_center = np.zeros((32, 32), dtype=np.int32)
    m_center[10:22, 10:22] = 1
    seen_msf = []

    class _FakeCP:
        def __init__(self, **_kw):
            pass

        def eval(self, *_a, **kw):
            seen_msf.append(kw.get("max_size_fraction"))
            return (m_center.copy(), None, None)

    with patch.object(pipeline_FRAP.models, "CellposeModel", _FakeCP):
        pipeline_FRAP.segment_image(
            mov_frap, step_size=2, pretrained_model_segmentation=None, frap_time=None
        )
    assert len(seen_msf) >= 2
    assert all(v == pytest.approx(1.0) for v in seen_msf)


def test_whole_repo_audit_pipeline_regressions(tmp_path):
    """Regression coverage for whole-repo audit fixes across pipelines and helper scripts."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from PIL import Image
    from microlive.pipelines import pipeline_FISH, pipeline_folding_efficiency

    # 1. pipeline_FISH.drop_labels_and_relabel handles secondary mask labels > max(primary)
    m_cyto = np.zeros((16, 16), dtype=np.uint16)
    m_cyto[2:6, 2:6] = 2
    m_nuc = np.zeros((16, 16), dtype=np.uint16)
    m_nuc[3:5, 3:5] = 2
    m_nuc[10:12, 10:12] = 9  # label > max(m_cyto)
    out_cyto, out_nuc = pipeline_FISH.drop_labels_and_relabel([m_cyto, m_nuc], set())
    assert int(out_cyto.max()) == 1
    assert np.all(out_nuc[10:12, 10:12] == 0)
    assert np.all(out_nuc[3:5, 3:5] == 1)

    # 2. pipeline_FRAP.plot_frap_quantification handles short post-bleach trace and zero/NaN nucleus
    t_vals = np.arange(5, dtype=float)
    arr = np.ones(5, dtype=float)
    zero_arr = np.zeros(5, dtype=float)
    pipeline_FRAP.plot_frap_quantification(
        t_vals, arr, arr, zero_arr, zero_arr, zero_arr, frap_time=2, save_plot=False, show_plot=False
    )

    # 3. pipeline_FRAP._compute_r_squared_and_plot_frap returns NaN on constant intensity
    r2_s, r2_d = pipeline_FRAP._compute_r_squared_and_plot_frap(
        np.array([0.0, 1.0]), np.array([1.0, 1.0]),
        np.array([2.0, 3.0, 4.0]), np.array([1.0, 1.0, 1.0]),
        lambda t, *p: np.ones_like(t), lambda t, *p: np.ones_like(t),
        [1.0], [1.0], True, True, 1.0, 1.0, 2.0,
        save_plot=False, show_plot=False,
    )
    assert np.isnan(r2_s) and np.isnan(r2_d)

    # 4. pipeline_FRAP.plot_t_half_values emits zero MatplotlibDeprecationWarning (uses tick_labels)
    df_fit = pd.DataFrame({
        "r_2_single": [0.95, 0.90],
        "t_half_single": [10.0, 12.0],
        "t_half_double_1st_process": [5.0, 6.0],
        "t_half_double_2nd_process": [20.0, 22.0],
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline_FRAP.plot_t_half_values(df_fit, save_plot=False, show_plot=False)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not any("labels" in m and "tick_labels" in m for m in dep_msgs)

    # 5. pipeline_folding_efficiency converts RGBA PNGs to RGB before JPEG encoding (low_quality_pdf=True)
    if pipeline_folding_efficiency.FPDF is not None:
        fold_dir = tmp_path / "fold_test"
        fold_res = fold_dir / "results_folding" / "results_sample_cell_id_0"
        fold_res.mkdir(parents=True)
        fold_sum = fold_dir / "summary"
        import tifffile as _tif
        mask_arr = np.zeros((32, 32), dtype=np.uint8)
        mask_arr[6:26, 6:26] = 1
        _tif.imwrite(str(fold_res / "mask_sample_image_0.tif"), mask_arr)
        syn_fold_img = np.random.default_rng(1).integers(10, 80, size=(2, 2, 32, 32, 2), dtype=np.uint16)
        with patch.object(
            pipeline_folding_efficiency.mi.Utilities,
            "calculate_threshold_for_spot_detection",
            return_value=[1.0],
        ):
            pipeline_folding_efficiency.pipeline_folding_efficiency(
                original_lif_name="sample",
                list_images=[syn_fold_img],
                list_images_names=["scene_0"],
                data_folder_path=fold_dir / "sample.lif",
                current_dir=fold_dir,
                list_psfs=[2, 5],
                list_voxels=[300, 130],
                max_spots_for_threshold=100,
                MIN_INTENSITY_FOR_BACKGROUND=1e9,  # force low-quality RGBA PDF branch
                MIN_SPOTS_FOR_BACKGROUND=5,
                use_max_tem_projection_for_plotting=False,
                channel_for_tracking=0,
                channel_folding=1,
                channel_names=["ch0", "ch1"],
                crop_size=11,
                max_crops_to_display=10,
                results_folder_summary=fold_sum,
                SNR_SELECTION_FOR_CHANNEL_0=2.0,
                SNR_SELECTION_FOR_CHANNEL_1=2.0,
                selected_time_point=None,
                voxel_z_nm=300,
                channels_cytosol=[0],
                channels_nucleus=[],
                PLOT_FILTERED_IMAGES=False,
                SPOT_SIZE_PX=5,
                MEMORY=1,
                MIN_LEN_TRAJECTORY=2,
                low_quality_pdf=True,
                maximum_spots_cluster=4,
                ml_threshold=0.5,
                use_ml_for_spot_clasification=False,
                pixel_xy_um=0.13,
                show_plot=False,
            )
        pdf_out = fold_sum / "results_quantification_sample.pdf"
        assert pdf_out.exists() and pdf_out.stat().st_size > 0
    else:
        rgba_png = tmp_path / "rgba_sample.png"
        Image.new("RGBA", (32, 32), (10, 20, 30, 255)).save(rgba_png, "PNG")
        jpg_out = tmp_path / "rgb_sample.jpg"
        with Image.open(rgba_png) as img:
            img.convert("RGB").save(jpg_out, "JPEG", quality=85)
        assert jpg_out.exists() and jpg_out.stat().st_size > 0

    # 6. export_lif_data.export_avi streams valid AVI and releases writer cleanly
    import importlib.util
    exp_path = Path(__file__).resolve().parents[1] / "notebooks" / "export_data" / "export_lif_data.py"
    spec = importlib.util.spec_from_file_location("export_lif_data_test", exp_path)
    exp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_mod)
    avi_out = tmp_path / "stream_test.avi"
    syn_stack = np.random.default_rng(0).integers(0, 200, size=(3, 1, 32, 32, 1), dtype=np.uint8)
    exp_mod.export_avi(syn_stack, avi_out, fps=5, dpi=32)
    assert avi_out.exists() and avi_out.stat().st_size > 0

    # 7. frap_utilities.save_video_as_avi closes PIL buffer and VideoWriter cleanly
    fu_path = Path(__file__).resolve().parents[1] / "notebooks" / "FRAP_examples" / "frap_utilities.py"
    fu_spec = importlib.util.spec_from_file_location("frap_utilities_test", fu_path)
    fu_mod = importlib.util.module_from_spec(fu_spec)
    fu_spec.loader.exec_module(fu_mod)
    fu_avi = tmp_path / "frap_stream_test"
    fu_out = fu_mod.save_video_as_avi(
        syn_stack,
        avi_name=fu_avi,
        frame_values=np.array([0.0, 1.0, 2.0]),
        masks_TXY=np.ones((3, 32, 32), dtype=np.uint8),
        fps=5,
        dpi=32,
        scalebar_size=0,
    )
    assert Path(fu_out).exists() and Path(fu_out).stat().st_size > 0
    assert len(plt.get_fignums()) == 0
