"""Regression tests for MSD physical-unit and movie-timing conversions."""

import numpy as np
import pandas as pd
import pytest

from microlive.microscopy import ParticleMotion


def _motion_for_fit(*, is_3d=False, microns_per_pixel=0.13):
    """Construct a fit-only ParticleMotion without importing Trackpy data."""
    motion = object.__new__(ParticleMotion)
    motion.is_3d = is_3d
    motion.microns_per_pixel = microns_per_pixel
    motion.step_size_in_sec = 0.5
    return motion


def _brownian_tracks(
    *,
    dimensions=2,
    particles=400,
    frames=80,
    diffusion_um2_s=0.02,
    xy_um_per_px=0.13,
    z_um_per_px=0.5,
    dt_s=0.5,
    seed=7,
):
    rng = np.random.default_rng(seed)
    step_std_um = np.sqrt(2.0 * diffusion_um2_s * dt_s)
    increments = rng.normal(0.0, step_std_um, size=(particles, frames - 1, dimensions))
    positions_um = np.concatenate(
        [np.zeros((particles, 1, dimensions)), np.cumsum(increments, axis=1)],
        axis=1,
    )
    frame_idx = np.tile(np.arange(frames), particles)
    data = {
        "particle": np.repeat(np.arange(particles), frames),
        "frame": frame_idx,
        "time": frame_idx * dt_s,
        "x": positions_um[:, :, 0].ravel() / xy_um_per_px,
        "y": positions_um[:, :, 1].ravel() / xy_um_per_px,
    }
    if dimensions == 3:
        data["z"] = positions_um[:, :, 2].ravel() / z_um_per_px
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def tracks_2d():
    return _brownian_tracks()


@pytest.fixture(scope="module")
def tracks_3d():
    return _brownian_tracks(dimensions=3)


@pytest.fixture(scope="module")
def tracks_2d_small():
    return _brownian_tracks(particles=2, frames=4, dt_s=0.5)


def test_2d_msd_uses_um_squared_and_seconds(tracks_2d):
    motion = ParticleMotion(
        tracks_2d,
        microns_per_pixel=0.13,
        step_size_in_sec=0.5,
        max_lagtime=None,
        max_fit_points=5,
        show_plot=False,
    )

    D_um2_s, D_px2_s, em_um2, em_px2, fit_times, *_ = motion.calculate_msd()

    assert fit_times[0] == pytest.approx(0.5)
    assert em_um2.index[0] == pytest.approx(0.5)
    assert D_um2_s == pytest.approx(0.02, rel=0.08)
    assert D_px2_s == pytest.approx(D_um2_s / 0.13**2)
    np.testing.assert_allclose(em_px2.to_numpy(), em_um2.to_numpy() / 0.13**2)


def test_diffusion_scales_inversely_with_frame_interval_and_with_pixel_area(tracks_2d):
    tracks_no_time = tracks_2d.drop(columns="time")
    baseline = ParticleMotion(
        tracks_no_time,
        microns_per_pixel=0.13,
        step_size_in_sec=0.5,
        max_lagtime=None,
        max_fit_points=5,
        show_plot=False,
    ).calculate_msd()
    ten_times_slower_clock = ParticleMotion(
        tracks_no_time,
        microns_per_pixel=0.13,
        step_size_in_sec=5.0,
        max_lagtime=None,
        max_fit_points=5,
        show_plot=False,
    ).calculate_msd()
    twice_the_pixel_size = ParticleMotion(
        tracks_no_time,
        microns_per_pixel=0.26,
        step_size_in_sec=0.5,
        max_lagtime=None,
        max_fit_points=5,
        show_plot=False,
    ).calculate_msd()

    assert baseline[0] == pytest.approx(10.0 * ten_times_slower_clock[0])
    assert twice_the_pixel_size[0] == pytest.approx(4.0 * baseline[0])
    assert twice_the_pixel_size[1] == pytest.approx(baseline[1])


def test_3d_msd_accounts_for_anisotropic_z_sampling(tracks_3d):
    motion = ParticleMotion(
        tracks_3d,
        microns_per_pixel=0.13,
        microns_per_pixel_z=0.5,
        step_size_in_sec=0.5,
        max_lagtime=None,
        max_fit_points=5,
        show_plot=False,
        is_3d=True,
    )

    D_um2_s, *_ = motion.calculate_msd()

    assert D_um2_s == pytest.approx(0.02, rel=0.08)


@pytest.mark.parametrize(
    ("xy_um_per_px", "dt_s"),
    [(0.0, 1.0), (-0.13, 1.0), (0.13, 0.0), (0.13, np.nan)],
)
def test_invalid_physical_calibration_is_rejected(tracks_2d_small, xy_um_per_px, dt_s):
    with pytest.raises(ValueError, match="greater than zero"):
        ParticleMotion(
            tracks_2d_small,
            microns_per_pixel=xy_um_per_px,
            step_size_in_sec=dt_s,
            show_plot=False,
        )


def test_tracking_time_column_must_match_movie_frame_interval(tracks_2d_small):
    with pytest.raises(ValueError, match="does not match"):
        ParticleMotion(
            tracks_2d_small,
            microns_per_pixel=0.13,
            step_size_in_sec=5.0,
            show_plot=False,
        )


def test_anomalous_fit_recovers_known_subdiffusive_curve_and_units():
    motion = _motion_for_fit(microns_per_pixel=0.2)
    times = np.linspace(0.25, 8.0, 12)
    alpha_true = 0.65
    k_true = 0.012
    offset_true = 0.003
    msd = 4.0 * k_true * times**alpha_true + offset_true

    normal_fit, anomalous_fit = motion.fit_msd_models(times, msd)

    assert anomalous_fit.success
    assert anomalous_fit.parameter_values["alpha"] == pytest.approx(alpha_true, rel=1e-5)
    assert anomalous_fit.parameter_values["K_alpha"] == pytest.approx(k_true, rel=1e-5)
    assert anomalous_fit.offset_um2 == pytest.approx(offset_true, rel=1e-5)
    assert motion.K_alpha_px2_s_alpha == pytest.approx(k_true / 0.2**2, rel=1e-5)
    assert normal_fit.n_fit_points == anomalous_fit.n_fit_points == len(times)


def test_anomalous_time_rescaling_identity_uses_noiseless_msd():
    motion = _motion_for_fit()
    times = np.linspace(0.2, 5.0, 10)
    alpha_true = 0.72
    k_true = 0.018
    offset_true = 0.001
    msd = 4.0 * k_true * times**alpha_true + offset_true
    scale = 10.0

    _, baseline = motion.fit_msd_models(times, msd)
    _, rescaled = motion.fit_msd_models(times * scale, msd)

    assert rescaled.parameter_values["alpha"] == pytest.approx(
        baseline.parameter_values["alpha"], abs=1e-7
    )
    assert rescaled.parameter_values["K_alpha"] == pytest.approx(
        baseline.parameter_values["K_alpha"] / scale ** alpha_true,
        rel=1e-6,
    )


def test_anomalous_fit_uses_six_in_3d_and_reports_alpha_one_as_normal():
    motion = _motion_for_fit(is_3d=True)
    times = np.linspace(0.5, 8.0, 10)
    diffusion = 0.02
    msd = 6.0 * diffusion * times

    normal_fit, anomalous_fit = motion.fit_msd_models(times, msd)

    assert normal_fit.dimension_factor == 6.0
    assert anomalous_fit.dimension_factor == 6.0
    assert normal_fit.parameter_values["D"] == pytest.approx(diffusion, rel=1e-6)
    assert anomalous_fit.parameter_values["alpha"] == pytest.approx(1.0, abs=1e-6)
    assert anomalous_fit.parameter_values["K_alpha"] == pytest.approx(diffusion, rel=1e-6)


def test_anomalous_fit_is_unavailable_with_fewer_than_four_lags():
    motion = _motion_for_fit()
    normal_fit, anomalous_fit = motion.fit_msd_models(
        [0.5, 1.0, 1.5],
        [0.01, 0.02, 0.03],
    )

    assert normal_fit.success
    assert not anomalous_fit.success
    assert "four" in anomalous_fit.status_message.lower()
