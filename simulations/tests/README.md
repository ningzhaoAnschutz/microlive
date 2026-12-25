# MicroLive Simulation Validation Tests

Automated test suites that validate MicroLive's analysis accuracy against
simulated microscopy data with known ground truth parameters.

## Test Suites

### `run_test.py` — Programmatic API Validation (9 tests)

Runs MicroLive's Python API directly on simulated images and compares
results against ground truth. Requires loading the full TIFF image stack.

```bash
# Single-cell (default)
python run_test.py

# Multi-cell
python run_test.py --sim-dir ../results_multicell --config ../config_multicell.yaml
```

| Test | Pass Criteria |
|:---|:---|
| Ground Truth Quality | <10% particles in background |
| Colocalization | ≤25% error on Ch1/Ch2 rates |
| Photobleaching | ≤0.10 retained intensity error |
| Spot Detection | Raw 3D candidate recall ≥80%, ≤2.5 px mean XY error, ≥2% precision (multi-frame F1 reported) |
| Position Accuracy | ≥min_matches (≥10 or ≥1% GT), ≥50% precision, ≤5.0 px mean error |
| Compartment Assignment | ≥10 matched tracked spots (1-to-1 frame-wise), ≥75% conditional accuracy (GT recall & precision reported) |
| MSD Recovery | ≤50% error on D (µm²/s); reports both `D_px2_s` and true linear fit `R²` |
| Colocalization Recovery | ≤25% error (ML-based) |
| GUI Syntax | app.py compiles without errors |

**Output:** `report.md`

---

### `run_test_gui.py` — GUI Export Validation (7 tests)

Validates that the MicroLive GUI correctly recovers simulation parameters
from its exported files (tracking CSV, metadata, colocalization CSV).
Does **not** load the TIFF image — only reads the GUI export directory.

```bash
# Single-cell (default)
python run_test_gui.py

# Multi-cell
python run_test_gui.py \
    --gui-dir ../results_multicell_gui \
    --gt-dir ../results_multicell \
    --config ../config_multicell.yaml
```

| Test | Pass Criteria |
|:---|:---|
| Segmentation | Exact cell count match |
| Spot Count per Cell | ≤60% error per cell |
| Compartment Assignment | ≥70% accuracy |
| Photobleaching | ≤0.10 retained intensity error per channel |
| MSD | ≤80% error on D |
| Colocalization | ≤25% absolute error |
| is_colocalized Tracking | ≥75% per-particle accuracy |

**Output:** `gui_report.md`

> **Note:** The `is_colocalized Tracking` test requires colocalization
> to be run in the GUI *before* exporting tracking data.

---

## File Structure

```text
tests/
├── run_test.py         # Programmatic API test suite
├── run_test_gui.py     # GUI export test suite
├── helpers.py          # Shared utilities (config, cell matching, reporting)
├── __init__.py         # Package docstring
├── report.md           # Generated: API validation report
├── gui_report.md       # Generated: GUI validation report
└── README.md           # This file
```

## Shared Helpers (`helpers.py`)

Common utilities imported by both test scripts:

| Function | Purpose |
|:---|:---|
| `load_config()` | Load YAML simulation config |
| `parse_metadata()` | Parse MicroLive metadata text file |
| `compute_cell_centroids()` | Compute centroids from segmentation mask |
| `match_cells_by_centroid()` | Match GUI cells to GT by nearest centroid |
| `load_cell_matches()` | Load masks and run cell matching |
| `align_matches_to_tracking_ids()` | Handle 0-indexed vs 1-indexed cell IDs |
| `extract_tracking_dataframe()` | Normalize ParticleTracking outputs |
| `count_unique_particles()` | Count unique particles in a DataFrame |
| `ensure_unique_particle_column()` | Add `unique_particle` column if missing |
| `print_summary()` | Print formatted pass/fail summary |

## Default Data Directories

| Argument | `run_test.py` | `run_test_gui.py` |
|:---|:---|:---|
| Simulation / GUI dir | `../results_single_cell` | `../results_single_cell_gui` |
| Ground truth dir | (same as sim dir) | `../results_single_cell` |
| Config | `../config_simple.yaml` | `../config_simple.yaml` |
