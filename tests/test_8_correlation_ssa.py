"""
test_8_correlation_ssa.py
=========================
Validate the MicroLive Correlation class against Stochastic Simulation Algorithm
(SSA) TASEP simulations with known analytical predictions.

Simulated SSA trajectories are persisted with a configuration fingerprint in
``tests/test_8_ssa_results/simulated_ssa_trajectories.npz`` (gitignored) so
repeated pytest runs always re-test the live ``Correlation`` implementation
without re-running the expensive stochastic simulation when parameters are
unchanged. Set ``MICROLIVE_REGENERATE_SSA=1`` or pass ``--regenerate`` to force
fresh SSA generation.

Theoretical relationships (steady-state autocorrelation of tagged signal):
    - Decorrelation time  tau_d = gene_length / k_e
    - G(0) = 1 / (k_i * tau_d) = k_e / (k_i * gene_length)

where k_e = elongation rate (codons/sec), k_i = initiation rate (1/sec).

Usage:
    /opt/anaconda3/envs/microlive/bin/python -m pytest -m slow -v -s
    # or run directly (also writes JSON/PNG/SVG reports):
    /opt/anaconda3/envs/microlive/bin/python tests/test_8_correlation_ssa.py
    /opt/anaconda3/envs/microlive/bin/python tests/test_8_correlation_ssa.py --regenerate
"""

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from joblib import parallel_backend
from tasep_models import create_probe_vector, simulate_TASEP_SSA

from microlive.microscopy import Correlation

pytestmark = pytest.mark.slow

# ---------------------------------------------------------------------------
# Simulation parameters — matched to Modeling_TASEP.ipynb
# ---------------------------------------------------------------------------

GENE_LENGTH = 1968      # pNZ208 (24x UTag-KDM5B-MS2)
TAG_POSITIONS = [       # 24 UTag positions extracted from the plasmid sequence
    8, 24, 40, 56, 72, 88, 110, 126, 142, 158, 174, 190,
    212, 228, 244, 260, 276, 292, 314, 330, 346, 362, 378, 394,
]
T_MAX = 3600            # 1 hour of simulation time (seconds)
STEP_SIZE_SEC = 5       # sampling interval (seconds)
BURNIN_TIME = 2500      # burn-in before recording (seconds)
MAX_LAG_FRAMES = 300    # 1500 s, covers all theoretical tau_d <= 984 s
MAD_THRESHOLD_FACTOR = 4.0

DECORRELATION_TIME_RTOL = 0.35
G0_RTOL = 0.40

OUTPUT_DIR = Path(__file__).resolve().parent / "test_8_ssa_results"
SIMULATED_FIXTURE_PATH = OUTPUT_DIR / "simulated_ssa_trajectories.npz"


# ---------------------------------------------------------------------------
# Shared simulation & correlation helpers
# ---------------------------------------------------------------------------

def _ssa_config_signature():
    """Return a deterministic JSON fingerprint of all SSA simulation parameters."""
    return json.dumps(
        {
            "is_simulated": True,
            "gene_length": GENE_LENGTH,
            "tag_positions": list(TAG_POSITIONS),
            "t_max": T_MAX,
            "step_size_sec": STEP_SIZE_SEC,
            "burnin_time": BURNIN_TIME,
            "ke_sweep": {
                "ki": TestDecorrelationTimeVsElongationRate.KI,
                "ke_values": list(TestDecorrelationTimeVsElongationRate.KE_VALUES),
                "n_reps": TestDecorrelationTimeVsElongationRate.N_REPS,
            },
            "ki_sweep": {
                "ke": TestG0AndCurveShapeVsInitiationRate.KE,
                "ki_values": list(TestG0AndCurveShapeVsInitiationRate.KI_VALUES),
                "n_reps": TestG0AndCurveShapeVsInitiationRate.N_REPS,
            },
        },
        sort_keys=True,
    )


def _run_ssa(ki, ke_val, n_reps=120):
    """Run SSA simulation and return the synthetic intensity signal array."""
    ke = np.full(GENE_LENGTH, ke_val)
    first_probe = create_probe_vector(TAG_POSITIONS, GENE_LENGTH)
    result = simulate_TASEP_SSA(
        ki,
        ke,
        GENE_LENGTH,
        T_MAX,
        time_interval_in_seconds=STEP_SIZE_SEC,
        number_repetitions=n_reps,
        first_probe_position_vector=first_probe,
        burnin_time=BURNIN_TIME,
        constant_elongation_rate=ke_val,
        fast_output=True,
    )
    return result[2]


def _load_or_simulate_ssa_arrays(force_regenerate=False):
    """Load persisted simulated SSA arrays matching current parameters, or regenerate."""
    expected_sig = _ssa_config_signature()
    ke_vals = TestDecorrelationTimeVsElongationRate.KE_VALUES
    ki_vals = TestG0AndCurveShapeVsInitiationRate.KI_VALUES
    regen = force_regenerate or os.environ.get("MICROLIVE_REGENERATE_SSA") == "1"

    expected_keys = [f"ke_{ke_val}" for ke_val in ke_vals] + [
        f"ki_{ki_val}" for ki_val in ki_vals
    ]

    if not regen and SIMULATED_FIXTURE_PATH.exists():
        with np.load(SIMULATED_FIXTURE_PATH, allow_pickle=False) as archive:
            if (
                "config_json" in archive.files
                and str(archive["config_json"]) == expected_sig
                and all(k in archive.files for k in expected_keys)
            ):
                ke_arrays = {ke_val: archive[f"ke_{ke_val}"] for ke_val in ke_vals}
                ki_arrays = {ki_val: archive[f"ki_{ki_val}"] for ki_val in ki_vals}
                return ke_arrays, ki_arrays

    ke_arrays = {
        ke_val: _run_ssa(
            TestDecorrelationTimeVsElongationRate.KI,
            ke_val,
            n_reps=TestDecorrelationTimeVsElongationRate.N_REPS,
        )
        for ke_val in ke_vals
    }
    ki_arrays = {
        ki_val: _run_ssa(
            ki_val,
            TestG0AndCurveShapeVsInitiationRate.KE,
            n_reps=TestG0AndCurveShapeVsInitiationRate.N_REPS,
        )
        for ki_val in ki_vals
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    arrays_dict = {f"ke_{ke_val}": arr for ke_val, arr in ke_arrays.items()}
    arrays_dict.update({f"ki_{ki_val}": arr for ki_val, arr in ki_arrays.items()})
    np.savez_compressed(
        SIMULATED_FIXTURE_PATH,
        config_json=np.array(expected_sig),
        **arrays_dict,
    )
    return ke_arrays, ki_arrays


def _run_correlation(ssa_array, use_global_mean=False):
    """Run the real MicroLive Correlation class on synthetic SSA output."""
    with parallel_backend("threading"):
        mean_corr, std_corr, lags, _, _ = Correlation(
            primary_data=ssa_array,
            max_lag=MAX_LAG_FRAMES,
            nan_handling="forward_fill",
            shift_data=True,
            return_full=False,
            time_interval_between_frames_in_seconds=STEP_SIZE_SEC,
            use_bootstrap=False,
            show_plot=False,
            start_lag=0,
            fit_type="linear",
            de_correlation_threshold=0.01,
            correct_baseline=True,
            use_linear_projection_for_lag_0=True,
            save_plots=False,
            use_global_mean=use_global_mean,
            remove_outliers=True,
            MAD_THRESHOLD_FACTOR=MAD_THRESHOLD_FACTOR,
            plot_individual_trajectories=False,
        ).run()
    return mean_corr, std_corr, lags


def _measure_decorrelation_time(mean_corr, lags, threshold_fraction=0.05):
    """Return lag where correlation first drops below threshold_fraction * G(0)."""
    g0 = mean_corr[0]
    if not np.isfinite(g0) or g0 <= 0:
        return np.nan
    below = np.where(mean_corr < threshold_fraction * g0)[0]
    return float(lags[below[0]]) if len(below) > 0 else float(lags[-1])


def _run_ke_sweep(ki=0.031, ke_values=(2.0, 5.0, 10.0), n_reps=120, ssa_arrays=None):
    """Run live Correlation across elongation rates k_e at fixed k_i."""
    results = {}
    t0 = time.time()
    for ke_val in ke_values:
        ssa_array = (
            ssa_arrays[ke_val]
            if ssa_arrays is not None
            else _run_ssa(ki, ke_val, n_reps=n_reps)
        )
        mean_corr, std_corr, lags = _run_correlation(ssa_array, use_global_mean=False)
        theoretical_decor = GENE_LENGTH / ke_val
        theoretical_g0 = 1.0 / (ki * theoretical_decor)
        results[ke_val] = {
            "ke": ke_val,
            "ki": ki,
            "mean_correlation": mean_corr,
            "std_correlation": std_corr,
            "lags": lags,
            "g0_measured": float(mean_corr[0]),
            "g0_theoretical": theoretical_g0,
            "decorrelation_time_measured": _measure_decorrelation_time(mean_corr, lags),
            "decorrelation_time_theoretical": theoretical_decor,
        }
    return results, time.time() - t0


def _run_ki_sweep(ke=3.1, ki_values=(0.015, 0.031, 0.10), n_reps=120, ssa_arrays=None):
    """Run live Correlation across initiation rates k_i at fixed k_e."""
    results = {}
    t0 = time.time()
    theoretical_decor = GENE_LENGTH / ke
    for ki_val in ki_values:
        ssa_array = (
            ssa_arrays[ki_val]
            if ssa_arrays is not None
            else _run_ssa(ki_val, ke, n_reps=n_reps)
        )
        mean_corr, std_corr, lags = _run_correlation(ssa_array, use_global_mean=True)
        theoretical_g0 = 1.0 / (ki_val * theoretical_decor)
        results[ki_val] = {
            "ki": ki_val,
            "ke": ke,
            "mean_correlation": mean_corr,
            "std_correlation": std_corr,
            "lags": lags,
            "g0_measured": float(mean_corr[0]),
            "g0_theoretical": theoretical_g0,
            "decorrelation_time_measured": _measure_decorrelation_time(mean_corr, lags),
            "decorrelation_time_theoretical": theoretical_decor,
        }
    return results, time.time() - t0


# ---------------------------------------------------------------------------
# Pytest fixtures & suites (no report writes during pytest)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ssa_trajectories():
    """Load or generate simulated SSA trajectories once per pytest module."""
    return _load_or_simulate_ssa_arrays()


class TestDecorrelationTimeVsElongationRate:
    """Fix k_i, sweep k_e. Theory: tau_d = gene_length / k_e."""

    KI = 0.031
    KE_VALUES = (2.0, 5.0, 10.0)
    N_REPS = 120

    @pytest.fixture(scope="class")
    def sweep_results(self, ssa_trajectories):
        ke_arrays, _ = ssa_trajectories
        results, _ = _run_ke_sweep(
            ki=self.KI,
            ke_values=self.KE_VALUES,
            n_reps=self.N_REPS,
            ssa_arrays=ke_arrays,
        )
        return results

    def test_decorrelation_time_decreases_with_faster_elongation(self, sweep_results):
        measured = [sweep_results[ke]["decorrelation_time_measured"] for ke in self.KE_VALUES]
        for i in range(len(measured) - 1):
            assert measured[i] > measured[i + 1] * 0.7, (
                f"tau_d did not decrease: ke={self.KE_VALUES[i]} -> {measured[i]:.1f}s, "
                f"ke={self.KE_VALUES[i + 1]} -> {measured[i + 1]:.1f}s"
            )

    def test_decorrelation_time_within_tolerance(self, sweep_results):
        for ke_val in self.KE_VALUES:
            r = sweep_results[ke_val]
            measured = r["decorrelation_time_measured"]
            theoretical = r["decorrelation_time_theoretical"]
            rel_error = abs(measured - theoretical) / theoretical
            assert rel_error < DECORRELATION_TIME_RTOL, (
                f"ke={ke_val}: tau_d measured={measured:.1f}s, theoretical={theoretical:.1f}s, "
                f"rel_error={rel_error:.2%} > {DECORRELATION_TIME_RTOL:.0%}"
            )


class TestG0AndCurveShapeVsInitiationRate:
    """Fix k_e, sweep k_i (including reference ki=0.031, ke=3.1 curve)."""

    KE = 3.1
    KI_VALUES = (0.015, 0.031, 0.10)
    REF_KI = 0.031
    N_REPS = 120

    @pytest.fixture(scope="class")
    def sweep_results(self, ssa_trajectories):
        _, ki_arrays = ssa_trajectories
        results, _ = _run_ki_sweep(
            ke=self.KE,
            ki_values=self.KI_VALUES,
            n_reps=self.N_REPS,
            ssa_arrays=ki_arrays,
        )
        return results

    def test_g0_decreases_with_higher_initiation_rate(self, sweep_results):
        measured = [sweep_results[ki]["g0_measured"] for ki in self.KI_VALUES]
        for i in range(len(measured) - 1):
            assert measured[i] > measured[i + 1] * 0.7, (
                f"G(0) did not decrease: ki={self.KI_VALUES[i]} -> {measured[i]:.4f}, "
                f"ki={self.KI_VALUES[i + 1]} -> {measured[i + 1]:.4f}"
            )

    def test_g0_within_tolerance(self, sweep_results):
        for ki_val in self.KI_VALUES:
            r = sweep_results[ki_val]
            measured = r["g0_measured"]
            theoretical = r["g0_theoretical"]
            rel_error = abs(measured - theoretical) / theoretical
            assert rel_error < G0_RTOL, (
                f"ki={ki_val}: G(0) measured={measured:.4f}, theoretical={theoretical:.4f}, "
                f"rel_error={rel_error:.2%} > {G0_RTOL:.0%}"
            )

    def test_g0_ratio_tracks_ki_ratio(self, sweep_results):
        g0_first = sweep_results[self.KI_VALUES[0]]["g0_measured"]
        g0_last = sweep_results[self.KI_VALUES[-1]]["g0_measured"]
        ki_ratio = self.KI_VALUES[-1] / self.KI_VALUES[0]
        g0_ratio = g0_first / g0_last
        assert g0_ratio > ki_ratio * 0.5, (
            f"G(0) ratio ({g0_ratio:.2f}) should track ki ratio ({ki_ratio:.2f})"
        )

    def test_reference_decorrelation_time_accuracy(self, sweep_results):
        r = sweep_results[self.REF_KI]
        measured = r["decorrelation_time_measured"]
        theoretical = r["decorrelation_time_theoretical"]
        rel_error = abs(measured - theoretical) / theoretical
        assert rel_error < DECORRELATION_TIME_RTOL, (
            f"Reference tau_d measured={measured:.1f}s, theoretical={theoretical:.1f}s, "
            f"rel_error={rel_error:.2%} > {DECORRELATION_TIME_RTOL:.0%}"
        )

    def test_correlation_is_positive_and_decaying(self, sweep_results):
        mean_corr = sweep_results[self.REF_KI]["mean_correlation"]
        g0 = mean_corr[0]
        assert g0 > 0, f"G(0) should be positive, got {g0}"
        tail_mean = np.nanmean(mean_corr[3 * len(mean_corr) // 4:])
        assert tail_mean < g0 * 0.3, (
            f"Tail mean ({tail_mean:.4f}) should be much smaller than G(0)={g0:.4f}"
        )

    def test_correlation_shape_is_monotonically_decreasing_on_average(self, sweep_results):
        r = sweep_results[self.REF_KI]
        mean_corr = r["mean_correlation"]
        lags = r["lags"]
        decay_corr = mean_corr[lags <= 2.0 * r["decorrelation_time_theoretical"]]
        if len(decay_corr) >= 4:
            mid = len(decay_corr) // 2
            first_half = np.nanmean(decay_corr[:mid])
            second_half = np.nanmean(decay_corr[mid:])
            assert first_half > second_half, (
                f"First-half mean ({first_half:.4f}) should exceed second-half mean ({second_half:.4f})"
            )


# ---------------------------------------------------------------------------
# Standalone CLI report & plotting (only writes JSON/PNG/SVG via __main__)
# ---------------------------------------------------------------------------

def _save_results(filename, data):
    OUTPUT_DIR.mkdir(exist_ok=True)
    filepath = OUTPUT_DIR / filename

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return obj

    with open(filepath, "w") as f:
        json.dump({k: convert(v) for k, v in data.items()}, f, indent=2)
    print(f"  -> Saved: {filepath}")


def _plot_decorrelation_vs_ke(results, ke_values, output_path):
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, ke_val in enumerate(ke_values):
        r = results[ke_val]
        mc = r["mean_correlation"]
        norm = (mc - np.nanmin(mc)) / (np.nanmax(mc) - np.nanmin(mc))
        ax.plot(r["lags"], norm, label=f"$k_e$={ke_val}", linewidth=2)
        ax.fill_between(r["lags"], norm - r["std_correlation"], norm + r["std_correlation"], alpha=0.2)
        color = ax.get_lines()[i].get_color()
        theo = r["decorrelation_time_theoretical"]
        ax.axvline(x=theo, color=color, linestyle="--", lw=1)
        ax.plot(theo, 0, markersize=10, marker="o", color=color)
    ax.set_title("Simulated SSA Decorrelation vs $k_e$", fontsize=11)
    ax.set_xlabel(r"$\tau (s)$", fontsize=14)
    ax.set_ylabel(r"$G(\tau)/G(0)$", fontsize=14)
    ax.set_xlim([-10, 1500])
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_g0_vs_ki(results, ki_values, output_path):
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, ki_val in enumerate(ki_values):
        r = results[ki_val]
        mc = r["mean_correlation"]
        ax.plot(r["lags"], mc, label=f"$k_i$={np.round(ki_val, 3)}", linewidth=2)
        ax.fill_between(r["lags"], mc - r["std_correlation"], mc + r["std_correlation"], alpha=0.2)
        color = ax.get_lines()[i].get_color()
        theo_g0 = r["g0_theoretical"]
        ax.axhline(y=theo_g0, color=color, linestyle="--", lw=1)
        ax.plot(0, theo_g0, markersize=10, marker="o", color=color)
    ax.set_title("Simulated SSA $G(0)$ vs $k_i$", fontsize=11)
    ax.set_xlabel(r"$\tau (s)$", fontsize=14)
    ax.set_ylabel(r"$G(\tau)$", fontsize=14)
    ax.set_xlim([-20, 1500])
    ax.legend(loc="upper right", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _run_all_and_report(force_regenerate=False):
    OUTPUT_DIR.mkdir(exist_ok=True)
    ke_vals = TestDecorrelationTimeVsElongationRate.KE_VALUES
    ki_vals = TestG0AndCurveShapeVsInitiationRate.KI_VALUES
    ke_arrays, ki_arrays = _load_or_simulate_ssa_arrays(force_regenerate=force_regenerate)

    ke_results, ke_elapsed = _run_ke_sweep(
        ki=TestDecorrelationTimeVsElongationRate.KI,
        ke_values=ke_vals,
        n_reps=TestDecorrelationTimeVsElongationRate.N_REPS,
        ssa_arrays=ke_arrays,
    )
    _save_results(
        "report_decorrelation_vs_ke.json",
        {
            "is_simulated": True,
            "gene_length": GENE_LENGTH,
            "ki": TestDecorrelationTimeVsElongationRate.KI,
            "ke_values": list(ke_vals),
            "elapsed_seconds": ke_elapsed,
            "theoretical_decorrelation_times": [
                ke_results[ke]["decorrelation_time_theoretical"] for ke in ke_vals
            ],
        },
    )
    _plot_decorrelation_vs_ke(ke_results, ke_vals, OUTPUT_DIR / "SSA_correlation_ke.png")

    ki_results, ki_elapsed = _run_ki_sweep(
        ke=TestG0AndCurveShapeVsInitiationRate.KE,
        ki_values=ki_vals,
        n_reps=TestG0AndCurveShapeVsInitiationRate.N_REPS,
        ssa_arrays=ki_arrays,
    )
    _save_results(
        "report_g0_vs_ki.json",
        {
            "is_simulated": True,
            "gene_length": GENE_LENGTH,
            "ke": TestG0AndCurveShapeVsInitiationRate.KE,
            "ki_values": list(ki_vals),
            "elapsed_seconds": ki_elapsed,
            "theoretical_G0": [ki_results[ki]["g0_theoretical"] for ki in ki_vals],
        },
    )
    _plot_g0_vs_ki(ki_results, ki_vals, OUTPUT_DIR / "SSA_correlation_ki.png")
    print(f"All simulated SSA reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SSA correlation validation reports.")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Force fresh SSA trajectory simulation even if cached npz matches config.",
    )
    args = parser.parse_args()
    _run_all_and_report(force_regenerate=args.regenerate)
