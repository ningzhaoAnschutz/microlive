"""
Shared utilities for MicroLive simulation validation tests.

Provides common functions used by both the programmatic API test suite
(run_test.py) and the GUI export validation suite (run_test_gui.py).

Functions:
    Config & Data Loading:
        load_config         - Load simulation YAML configuration
        parse_metadata      - Parse MicroLive metadata text file

    Cell Matching:
        compute_cell_centroids          - Compute centroids for mask labels
        match_cells_by_centroid         - Match cells by nearest centroid
        load_cell_matches               - Load masks and match GUI-to-GT cells
        align_matches_to_tracking_ids   - Handle 0-indexed vs 1-indexed cell IDs

    DataFrame Utilities:
        extract_tracking_dataframe      - Normalize ParticleTracking outputs
        count_unique_particles          - Count unique particle identities
        ensure_unique_particle_column   - Add unique_particle column if missing

    Reporting:
        print_summary       - Print final pass/fail validation summary
"""

import re
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# CONFIG & DATA LOADING
# =============================================================================

def load_config(config_path: Path) -> Dict:
    """Load simulation configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration parameters.
    """
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def parse_metadata(metadata_path: Path) -> Dict[str, Any]:
    """Parse a MicroLive metadata text file and extract key values.

    Extracts photobleaching decay rates, MSD diffusion coefficient,
    voxel sizes, time interval, and segmentation cell count from
    the structured metadata format.

    Args:
        metadata_path: Path to the Metadata_*.txt file.

    Returns:
        Dictionary with extracted values. Keys include:
            - k_ch0, k_ch1, k_ch2: Photobleaching decay rates
            - D_um2_s: Diffusion coefficient in µm²/s
            - voxel_yx_nm: YX voxel size in nm
            - time_interval: Time interval in seconds
            - n_cells: Number of segmented cells
    """
    if not metadata_path.exists():
        return {}

    metadata = {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Extract photobleaching decay rates
    for ch in range(3):
        match = re.search(
            rf'Channel {ch} Decay Rate \(k\)\.+ ([\d.e+-]+)', content
        )
        if match:
            metadata[f'k_ch{ch}'] = float(match.group(1))

    # Extract MSD diffusion coefficient
    match = re.search(
        r'Diffusion Coefficient \(µm²/s\)\.+ ([\d.e+-]+)', content
    )
    if match:
        metadata['D_um2_s'] = float(match.group(1))

    # Extract voxel sizes
    match = re.search(r'Voxel Size YX \(nm\)\.+ ([\d.]+)', content)
    if match:
        metadata['voxel_yx_nm'] = float(match.group(1))

    match = re.search(r'Time Interval \(s\)\.+ ([\d.]+)', content)
    if match:
        metadata['time_interval'] = float(match.group(1))

    # Extract number of cells from segmentation
    match = re.search(
        r'Cytosol Segmented\.+ Yes \((\d+) cells\)', content
    )
    if match:
        metadata['n_cells'] = int(match.group(1))

    return metadata


# =============================================================================
# CELL MATCHING
# =============================================================================

def compute_cell_centroids(mask: np.ndarray) -> Dict[int, Tuple[float, float]]:
    """Compute centroids for each cell label in a segmentation mask.

    Args:
        mask: 2D (YX) or 3D (ZYX) integer-labeled mask where
              pixel value = cell_id (0 = background).

    Returns:
        Dictionary mapping cell_id -> (y_centroid, x_centroid).
    """
    # Max-project to 2D if 3D
    if mask.ndim == 3:
        mask_2d = np.max(mask, axis=0)
    else:
        mask_2d = mask

    centroids = {}
    for label in np.unique(mask_2d):
        if label == 0:
            continue
        coords = np.where(mask_2d == label)
        if len(coords[0]) > 0:
            centroids[label] = (np.mean(coords[0]), np.mean(coords[1]))

    return centroids


def match_cells_by_centroid(
    gui_centroids: Dict[int, Tuple[float, float]],
    gt_centroids: Dict[int, Tuple[float, float]],
    max_distance: float = 50.0
) -> Dict[int, int]:
    """Match GUI cells to ground truth cells by nearest centroid distance.

    Uses a greedy nearest-neighbor approach: for each GUI cell, find the
    closest unmatched GT cell within ``max_distance`` pixels.

    Args:
        gui_centroids: Dict of GUI cell_id -> (y, x) centroid.
        gt_centroids: Dict of GT cell_id -> (y, x) centroid.
        max_distance: Maximum centroid distance (pixels) for a valid match.

    Returns:
        Dictionary mapping GUI cell_id -> GT cell_id.
    """
    matches = {}
    used_gt: Set[int] = set()

    for gui_id, gui_centroid in gui_centroids.items():
        best_match = None
        best_dist = float('inf')

        for gt_id, gt_centroid in gt_centroids.items():
            if gt_id in used_gt:
                continue
            dist = np.sqrt(
                (gui_centroid[0] - gt_centroid[0]) ** 2
                + (gui_centroid[1] - gt_centroid[1]) ** 2
            )
            if dist < best_dist and dist <= max_distance:
                best_dist = dist
                best_match = gt_id

        if best_match is not None:
            matches[gui_id] = best_match
            used_gt.add(best_match)

    return matches


def load_cell_matches(
    gui_dir: Path, gt_dir: Path
) -> Tuple[Dict[int, int], bool, Dict, Dict]:
    """Load masks and match GUI cell labels to ground-truth cell labels.

    Looks for ``cellpose_cytosol_*.tif`` in *gui_dir* and
    ``mask_cytosol.tif`` in *gt_dir*.

    Args:
        gui_dir: Path to GUI export directory.
        gt_dir: Path to simulation ground truth directory.

    Returns:
        Tuple of (cell_matches, success, gui_centroids, gt_centroids).
        If masks are not found, returns ({}, False, {}, {}).
    """
    import tifffile

    gui_mask_file = list(gui_dir.glob("cellpose_cytosol_*.tif"))
    gt_mask_file = gt_dir / "mask_cytosol.tif"

    if not gui_mask_file or not gt_mask_file.exists():
        return {}, False, {}, {}

    gui_mask = tifffile.imread(gui_mask_file[0])
    gt_mask = tifffile.imread(gt_mask_file)

    gui_centroids = compute_cell_centroids(gui_mask)
    gt_centroids = compute_cell_centroids(gt_mask)
    cell_matches = match_cells_by_centroid(gui_centroids, gt_centroids)

    return cell_matches, len(cell_matches) > 0, gui_centroids, gt_centroids


def align_matches_to_tracking_ids(
    cell_matches: Dict[int, int],
    gui_tracking_ids
) -> Tuple[Dict[int, int], bool]:
    """Convert mask-label matches to exported tracking cell_id matches.

    MicroLive GUI exports tracking data with 0-indexed cell IDs, while
    mask labels are 1-indexed. This function detects and handles the
    +1 offset alignment.

    Args:
        cell_matches: Dict of GUI_mask_label -> GT_mask_label from
                      :func:`match_cells_by_centroid`.
        gui_tracking_ids: Iterable of cell_id values from the GUI
                          tracking CSV.

    Returns:
        Tuple of (aligned_matches, was_offset_applied).
        ``aligned_matches`` maps GUI tracking cell_id -> GT cell_id.
    """
    tracking_ids = sorted(gui_tracking_ids)
    mask_ids = sorted(cell_matches)

    if not cell_matches or not tracking_ids:
        return cell_matches, False

    # Case 1: tracking IDs already match mask IDs
    if set(tracking_ids).issubset(set(mask_ids)):
        return {
            cell_id: cell_matches[cell_id] for cell_id in tracking_ids
        }, False

    # Case 2: tracking IDs are offset by -1 (0-indexed vs 1-indexed)
    offset_ids = [cell_id + 1 for cell_id in tracking_ids]
    if set(offset_ids).issubset(set(mask_ids)):
        return {
            tracking_id: cell_matches[mask_id]
            for tracking_id, mask_id in zip(tracking_ids, offset_ids)
        }, True

    # Case 3: fallback — pair by sorted order if same count
    if len(tracking_ids) == len(mask_ids):
        return {
            tracking_id: cell_matches[mask_id]
            for tracking_id, mask_id in zip(tracking_ids, mask_ids)
        }, True

    return cell_matches, False


# =============================================================================
# DATAFRAME UTILITIES
# =============================================================================

def extract_tracking_dataframe(tracking_result) -> pd.DataFrame:
    """Normalize ParticleTracking outputs to a single DataFrame.

    MicroLive's ``ParticleTracking.run()`` can return a DataFrame, a
    tuple of (DataFrame, ...), or a list of DataFrames. This function
    handles all variants and returns a single DataFrame.

    Args:
        tracking_result: Raw output from ``ParticleTracking.run()``.

    Returns:
        A pandas DataFrame, or an empty DataFrame if input is unusable.
    """
    if isinstance(tracking_result, tuple):
        tracking_result = tracking_result[0]

    if isinstance(tracking_result, list):
        if len(tracking_result) > 0 and hasattr(tracking_result[0], 'columns'):
            tracking_result = tracking_result[0]
        else:
            return pd.DataFrame()

    if isinstance(tracking_result, pd.DataFrame):
        return tracking_result

    return pd.DataFrame()


def count_unique_particles(df: Optional[pd.DataFrame]) -> int:
    """Count unique particle identities in a tracking DataFrame.

    Checks for ``unique_particle``, then ``cell_id + particle``, then
    ``particle`` columns, in that priority order.

    Args:
        df: Tracking DataFrame (or None).

    Returns:
        Number of unique particles, or 0 if input is empty/None.
    """
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return 0

    if 'unique_particle' in df.columns:
        return df['unique_particle'].nunique()
    if 'cell_id' in df.columns and 'particle' in df.columns:
        return (
            df['cell_id'].astype(str) + '_' + df['particle'].astype(str)
        ).nunique()
    if 'particle' in df.columns:
        return df['particle'].nunique()
    return 0


def ensure_unique_particle_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DataFrame has a ``unique_particle`` column.

    If the column already exists, the DataFrame is returned unchanged.
    Otherwise, one is constructed from ``cell_id + particle`` or
    ``particle`` alone.

    Args:
        df: Tracking DataFrame.

    Returns:
        DataFrame with a ``unique_particle`` column added (copy if modified).
    """
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return pd.DataFrame() if df is None else df

    if 'unique_particle' in df.columns:
        return df

    df = df.copy()
    if 'cell_id' in df.columns and 'particle' in df.columns:
        df['unique_particle'] = (
            df['cell_id'].astype(str) + '_' + df['particle'].astype(str)
        )
    elif 'particle' in df.columns:
        df['unique_particle'] = df['particle'].astype(str)
    else:
        df['unique_particle'] = np.arange(len(df)).astype(str)
    return df


# =============================================================================
# REPORTING
# =============================================================================

def print_summary(results: Dict) -> bool:
    """Print a formatted pass/fail validation summary to stdout.

    Args:
        results: Dictionary mapping test_name -> result dict.
                 Each result dict must have a 'passed' bool key and
                 may have a 'skipped' bool key.

    Returns:
        True if all tests passed (no failures), False otherwise.
    """
    total = len(results)
    skipped = sum(1 for r in results.values() if r.get('skipped', False))
    passed = sum(
        1 for r in results.values()
        if r.get('passed', False) and not r.get('skipped', False)
    )
    failed = sum(
        1 for r in results.values() if not r.get('passed', False)
    )

    print(f"\n  ✅ Passed: {passed}")
    print(f"  ❌ Failed: {failed}")
    print(f"  ⚠️ Skipped: {skipped}")
    print(f"  📊 Total:  {total}")

    for name, result in results.items():
        if result.get('skipped', False):
            status = "⚠️"
        else:
            status = "✅" if result.get('passed', False) else "❌"
        print(f"    {status} {name}")

    overall_pass = failed == 0
    print(f"\n  Overall: {'✅ PASS' if overall_pass else '❌ FAIL'}")

    return overall_pass
