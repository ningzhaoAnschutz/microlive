"""Fast synthetic smoke tests for MicroLive batch analysis pipelines."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile
from joblib import parallel_backend

from microlive.pipelines import pipeline_FISH, pipeline_FRAP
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

        # Synthetic immobile-fraction recovery: f_imm = 0.2, tau = 30.0 s, I_0 = 0.0
        i_imm = np.concatenate([np.ones(frap_time), (1.0 - 0.2) * (1.0 - np.exp(-t_post / 30.0))])
        tau_single, _, _, r2_imm, _ = pipeline_FRAP.fit_model_to_frap_immobile_fraction(
            time=time,
            intensity=i_imm,
            frap_time=frap_time,
            suptitle="Synthetic FRAP immobile test",
            save_plot=False,
        )
        assert tau_single == pytest.approx(30.0, rel=2e-2)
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


def test_pipeline_frap_headless_plots_and_flat_scaling(tmp_path):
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
