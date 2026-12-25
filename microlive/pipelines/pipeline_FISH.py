"""Multi-cell spot detection pipeline for fixed-cell microscopy analysis.

This module provides an automated batch pipeline for processing fixed-cell
microscopy datasets. It segments cells (cytosol + nucleus), detects diffraction-
limited spots in one or more channels, quantifies spots per compartment per
cell, and emits both machine-readable tables and visual outputs for manual
verification.

The pipeline supports:
    - Single TIFF files, Leica LIF files, Zeiss CZI files, or folders
      containing any mix of the three
    - Cellpose-based segmentation (cytosol and/or nucleus)
    - Multi-channel BigFISH 3D spot detection
    - Per-cell quantification (spots/clusters in nucleus vs cytosol)
    - Per-image visual outputs + per-cell cropped views
    - Batch summary CSVs, PDF report, and a reproducible metadata sidecar

Example:
    >>> from pathlib import Path
    >>> from microlive.pipelines.pipeline_FISH import (
    ...     pipeline_multicell_spot_detection,
    ... )
    >>> df_spots, df_cells, summary = pipeline_multicell_spot_detection(
    ...     data_path=Path("~/data/Vo_2023/ROI003.tif"),
    ...     input_axis_order=['Z', 'Y', 'X', 'C'],
    ...     pixel_size_xy_nm=160,
    ...     voxel_size_z_nm=500,
    ...     channels_spots=[1, 3],
    ...     channel_cytosol=2,
    ...     channel_nucleus=0,
    ...     diameter_cytosol=120,
    ...     diameter_nucleus=60,
    ... )

Authors:
    Luis U. Aguilera, Ning Zhao

License:
    GPL v3
"""
import hashlib

from microlive.imports import *
from scipy.ndimage import center_of_mass
from skimage.segmentation import find_boundaries

# =============================================================================
# Constants
# =============================================================================

DEFAULT_PIXEL_SIZE_XY_NM = 160
DEFAULT_VOXEL_SIZE_Z_NM = 500
DEFAULT_TIME_INTERVAL_SEC = 1.0
DEFAULT_YX_SPOT_SIZE_PX = 5
DEFAULT_Z_SPOT_SIZE_PX = 3
DEFAULT_CLUSTER_RADIUS_NM = 500
DEFAULT_MAX_SPOTS_FOR_THRESHOLD = 100000

# Cached plot colormaps for visualization; cycles if N channels > len()
DEFAULT_CHANNEL_COLORMAPS = ['Blues', 'Greens', 'Oranges', 'Reds', 'Purples', 'Greys']

TIFF_SUFFIXES = {'.tif', '.tiff'}
LIF_SUFFIXES = {'.lif'}
CZI_SUFFIXES = {'.czi'}


# =============================================================================
# Input loading
# =============================================================================

def load_images(data_path, input_axis_order, pixel_size_xy_nm, voxel_size_z_nm):
    """Load one or more images from a TIFF, LIF, CZI file, or folder.

    Args:
        data_path: Path to a .tif/.tiff, .lif, or .czi file, or a directory
            that contains any mix of these formats.
        input_axis_order: Axis order for TIFF inputs (e.g. ['Z', 'Y', 'X', 'C']).
            Ignored for LIF and CZI. Required for TIFF unless file is already TZYXC.
        pixel_size_xy_nm: XY pixel size in nm (user-provided, authoritative for TIFF).
        voxel_size_z_nm: Z voxel size in nm.

    Returns:
        tuple: (images, names, pixel_xy_nm, voxel_z_nm, channel_names)
            - images: list of np.ndarray, each [T, Z, Y, X, C]
            - names: list of str, one per image
            - pixel_xy_nm: float (from LIF/CZI metadata if available, else user-supplied)
            - voxel_z_nm: float
            - channel_names: list[str] or None
    """
    data_path = Path(data_path).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    # --- LIF file ---
    if data_path.is_file() and data_path.suffix.lower() in LIF_SUFFIXES:
        return load_bioio(mi.ReadLif, data_path, pixel_size_xy_nm, voxel_size_z_nm)

    # --- CZI file ---
    if data_path.is_file() and data_path.suffix.lower() in CZI_SUFFIXES:
        return load_bioio(mi.ReadCzi, data_path, pixel_size_xy_nm, voxel_size_z_nm)

    # --- Single TIFF ---
    if data_path.is_file() and data_path.suffix.lower() in TIFF_SUFFIXES:
        img = load_single_tiff(data_path, input_axis_order)
        return [img], [data_path.stem], pixel_size_xy_nm, voxel_size_z_nm, None

    # --- Folder: mix of TIFF / LIF / CZI accepted ---
    if data_path.is_dir():
        all_suffixes = TIFF_SUFFIXES | LIF_SUFFIXES | CZI_SUFFIXES
        file_paths = sorted([p for p in data_path.iterdir()
                             if p.is_file() and not p.name.startswith('.')
                             and p.suffix.lower() in all_suffixes])
        if not file_paths:
            raise FileNotFoundError(
                f"No TIFF/LIF/CZI files found in directory: {data_path}"
            )
        images, names = [], []
        pixel_xy_nm, voxel_z_nm = pixel_size_xy_nm, voxel_size_z_nm
        channel_names = None
        for p in file_paths:
            suf = p.suffix.lower()
            # Include the file extension in the fallback name so that
            # ``sample.tif`` and ``sample.lif`` in the same folder land in
            # distinct output sub-folders instead of overwriting each other.
            base = f"{p.stem}_{p.suffix.lstrip('.').lower()}"
            if suf in TIFF_SUFFIXES:
                images.append(load_single_tiff(p, input_axis_order))
                names.append(base)
            else:
                reader_cls = mi.ReadLif if suf in LIF_SUFFIXES else mi.ReadCzi
                sub_images, sub_names, sub_xy, sub_z, sub_chn = load_bioio(
                    reader_cls, p, pixel_size_xy_nm, voxel_size_z_nm
                )
                images.extend(sub_images)
                # Multi-scene files: prefix with stem + '__<scene>'; single
                # scene: use the extension-qualified base.
                names.extend([f"{p.stem}__{n}" if len(sub_names) > 1 else base
                              for n in sub_names])
                # First multi-scene file wins for pixel size + channel names
                if channel_names is None and sub_chn is not None:
                    channel_names = sub_chn
                    pixel_xy_nm, voxel_z_nm = sub_xy, sub_z
        return images, names, pixel_xy_nm, voxel_z_nm, channel_names

    raise ValueError(
        f"Unsupported data_path: {data_path}. Expected a .tif/.tiff, .lif, "
        "or .czi file, or a directory containing any of these."
    )


_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_name(name, max_len=80):
    """Replace filesystem-unsafe characters, strip Windows-illegal trailing
    dots/spaces, guard Win32 reserved device names, and bound length.
    """
    s = re.sub(r'[/\\:*?"<>|\x00-\x1f]', '_', str(name)).strip(' .')
    if not s:
        return 'unnamed'
    if s.split('.')[0].upper() in _WIN_RESERVED_NAMES:
        s = f"_{s}"
    if max_len and len(s) > max_len:
        digest = hashlib.sha1(s.encode('utf-8')).hexdigest()[:6]
        s = f"{s[:max_len - 7].rstrip(' .')}_{digest}"
    return s


def _load_bioio_with_voxels(
    reader_cls, path, pixel_size_xy_nm, voxel_size_z_nm,
    *, explicit_xy=False, explicit_z=False, require_z=True,
):
    """Load LIF/CZI scenes plus per-scene [voxel_z_nm, pixel_xy_nm] calibration.

    Never inherits Scene 0 calibration onto uncalibrated later scenes and never
    swallows reader calibration exceptions.
    """
    reader = reader_cls(path, show_metadata=False, save_tif=False,
                        save_png=False, format='TZYXC')
    result = reader.read()
    list_images, list_names = result[0], result[1]
    list_names = [sanitize_name(n) for n in list_names]
    pixel_xy_um, voxel_z_um = result[2], result[3]
    channel_names = result[4]
    default_xy_nm = float(pixel_xy_um) * 1000.0 if (pixel_xy_um and np.isfinite(float(pixel_xy_um)) and float(pixel_xy_um) > 0) else pixel_size_xy_nm
    default_z_nm = float(voxel_z_um) * 1000.0 if (voxel_z_um and np.isfinite(float(voxel_z_um)) and float(voxel_z_um) > 0) else voxel_size_z_nm
    voxels_per_scene = []
    for idx in range(len(list_images)):
        if hasattr(reader, 'get_scene_pixel_sizes_um'):
            sc_xy_um, sc_z_um = reader.get_scene_pixel_sizes_um(idx)
        else:
            sc_xy_um = pixel_xy_um if idx == 0 else None
            sc_z_um = voxel_z_um if idx == 0 else None
        if explicit_xy:
            sc_xy_nm = float(pixel_size_xy_nm)
        elif sc_xy_um is not None and np.isfinite(float(sc_xy_um)) and float(sc_xy_um) > 0:
            sc_xy_nm = float(sc_xy_um) * 1000.0
        else:
            raise ValueError(
                f"Scene {idx} ({list_names[idx]!r}) in {Path(path).name} has missing/invalid "
                "XY pixel size; pass explicit pixel_size_xy_nm."
            )
        scene_z_dim = int(np.asarray(list_images[idx]).shape[1]) if np.asarray(list_images[idx]).ndim >= 2 else 1
        if explicit_z:
            sc_z_nm = float(voxel_size_z_nm)
        elif sc_z_um is not None and np.isfinite(float(sc_z_um)) and float(sc_z_um) > 0:
            sc_z_nm = float(sc_z_um) * 1000.0
        elif require_z and scene_z_dim > 1:
            raise ValueError(
                f"Scene {idx} ({list_names[idx]!r}) in {Path(path).name} has Z={scene_z_dim} planes "
                "but missing/invalid Z voxel size; pass explicit voxel_size_z_nm or use_maximum_projection=True."
            )
        else:
            sc_z_nm = float(voxel_size_z_nm)
        voxels_per_scene.append([float(sc_z_nm), float(sc_xy_nm)])
    if voxels_per_scene:
        default_z_nm, default_xy_nm = voxels_per_scene[0]
    return list_images, list_names, default_xy_nm, default_z_nm, channel_names, voxels_per_scene


def load_images_with_voxels(
    data_path, input_axis_order, pixel_size_xy_nm, voxel_size_z_nm,
    *, explicit_xy=False, explicit_z=False, require_z=True,
):
    """Load images and return per-image [voxel_z_nm, pixel_xy_nm] calibrations."""
    data_path = Path(data_path).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    if data_path.is_file() and data_path.suffix.lower() in LIF_SUFFIXES:
        return _load_bioio_with_voxels(
            mi.ReadLif, data_path, pixel_size_xy_nm, voxel_size_z_nm,
            explicit_xy=explicit_xy, explicit_z=explicit_z, require_z=require_z,
        )

    if data_path.is_file() and data_path.suffix.lower() in CZI_SUFFIXES:
        return _load_bioio_with_voxels(
            mi.ReadCzi, data_path, pixel_size_xy_nm, voxel_size_z_nm,
            explicit_xy=explicit_xy, explicit_z=explicit_z, require_z=require_z,
        )

    if data_path.is_file() and data_path.suffix.lower() in TIFF_SUFFIXES:
        img, sc_vox = _load_single_tiff_with_voxels(
            data_path, input_axis_order, pixel_size_xy_nm, voxel_size_z_nm
        )
        return [img], [data_path.stem], sc_vox[1], sc_vox[0], None, [sc_vox]

    if data_path.is_dir():
        all_suffixes = TIFF_SUFFIXES | LIF_SUFFIXES | CZI_SUFFIXES
        file_paths = sorted([p for p in data_path.iterdir()
                             if p.is_file() and not p.name.startswith('.')
                             and p.suffix.lower() in all_suffixes])
        if not file_paths:
            raise FileNotFoundError(
                f"No TIFF/LIF/CZI files found in directory: {data_path}"
            )
        images, names, voxels_list = [], [], []
        pixel_xy_nm, voxel_z_nm = pixel_size_xy_nm, voxel_size_z_nm
        channel_names = None
        for p in file_paths:
            suf = p.suffix.lower()
            base = f"{p.stem}_{p.suffix.lstrip('.').lower()}"
            if suf in TIFF_SUFFIXES:
                img, sc_vox = _load_single_tiff_with_voxels(
                    p, input_axis_order, pixel_size_xy_nm, voxel_size_z_nm
                )
                images.append(img)
                names.append(base)
                voxels_list.append(sc_vox)
            else:
                reader_cls = mi.ReadLif if suf in LIF_SUFFIXES else mi.ReadCzi
                sub_images, sub_names, sub_xy, sub_z, sub_chn, sub_vox = _load_bioio_with_voxels(
                    reader_cls, p, pixel_size_xy_nm, voxel_size_z_nm,
                    explicit_xy=explicit_xy, explicit_z=explicit_z, require_z=require_z,
                )
                images.extend(sub_images)
                names.extend([f"{p.stem}__{n}" if len(sub_names) > 1 else base
                              for n in sub_names])
                voxels_list.extend(sub_vox)
                if channel_names is None and sub_chn is not None:
                    channel_names = sub_chn
                    pixel_xy_nm, voxel_z_nm = sub_xy, sub_z
        return images, names, pixel_xy_nm, voxel_z_nm, channel_names, voxels_list

    raise ValueError(
        f"Unsupported data_path: {data_path}. Expected a .tif/.tiff, .lif, "
        "or .czi file, or a directory containing any of these."
    )


def _load_single_tiff_with_voxels(tiff_path, input_axis_order, pixel_size_xy_nm, voxel_size_z_nm):
    """Read a TIFF and extract embedded OME voxel sizes when available."""
    xy_nm = float(pixel_size_xy_nm)
    z_nm = float(voxel_size_z_nm)
    if input_axis_order is None:
        try:
            arr, meta = mi.ReadTif(
                tiff_path, show_metadata=False, format='TZYXC'
            ).read_tiff(allow_unmapped_axes=False)
            meta_xy = meta.get('voxel_x_nm')
            meta_z = meta.get('voxel_z_nm')
            if meta_xy is not None and np.isfinite(float(meta_xy)) and float(meta_xy) > 0:
                xy_nm = float(meta_xy)
            if meta_z is not None and np.isfinite(float(meta_z)) and float(meta_z) > 0:
                z_nm = float(meta_z)
            return arr, [z_nm, xy_nm]
        except ValueError:
            pass
    arr = load_single_tiff(tiff_path, input_axis_order)
    return arr, [z_nm, xy_nm]


def load_bioio(reader_cls, path, pixel_size_xy_nm, voxel_size_z_nm):
    """Shared loader for LIF/CZI readers - both return the same 11-tuple."""
    imgs, names, px_xy, vx_z, ch_names, _ = _load_bioio_with_voxels(
        reader_cls, path, pixel_size_xy_nm, voxel_size_z_nm
    )
    return imgs, names, px_xy, vx_z, ch_names


def load_single_tiff(tiff_path, input_axis_order):
    """Read a single TIFF and reshape to [T, Z, Y, X, C]."""
    if input_axis_order is None:
        try:
            arr, _ = mi.ReadTif(
                tiff_path, show_metadata=False, format='TZYXC'
            ).read_tiff(allow_unmapped_axes=False)
            return arr
        except ValueError:
            pass
    raw = tifffile.imread(str(tiff_path))
    if input_axis_order is None:
        # Best-effort fallback for bare unannotated ZYXC/TZYXC layouts with a warning
        if raw.ndim == 4:
            warnings.warn(
                f"input_axis_order not provided for {tiff_path.name}; "
                "assuming ['Z', 'Y', 'X', 'C']."
            )
            input_axis_order = ['Z', 'Y', 'X', 'C']
        elif raw.ndim == 5:
            warnings.warn(
                f"input_axis_order not provided for {tiff_path.name}; "
                "assuming ['T', 'Z', 'Y', 'X', 'C']."
            )
            input_axis_order = ['T', 'Z', 'Y', 'X', 'C']
        else:
            raise ValueError(
                f"Cannot infer axis order for {tiff_path.name} with shape "
                f"{raw.shape}; please provide input_axis_order."
            )
    converter = mi.ConvertFormat(
        image=raw,
        original_order=list(input_axis_order),
        desired_order=['T', 'Z', 'Y', 'X', 'C'],
    )
    return converter.convert()


# =============================================================================
# Segmentation
# =============================================================================

def segment_cells(image_ZYXC, channel_cytosol, channel_nucleus,
                   diameter_cytosol, diameter_nucleus,
                   model_cyto_segmentation, model_nuc_segmentation,
                   pretrained_model_cyto, pretrained_model_nuc,
                   remove_cells_touching_border, min_cell_area_px):
    """Run cytosol and/or nucleus segmentation on a single image.

    Returns:
        tuple: (mask_cytosol, mask_nucleus, mask_cytosol_no_nuclei)
            Each is a labeled [Y, X] uint mask, 0 = background.
            If a compartment wasn't requested, its mask is returned as None
            (but mask_cytosol is always populated - either from the cytosol
            channel or, if only nucleus was segmented, by copying the nuclei).
    """
    if channel_cytosol is None and channel_nucleus is None:
        raise ValueError(
            "At least one of channel_cytosol or channel_nucleus must be set."
        )

    mask_cytosol = None
    mask_nucleus = None

    if channel_cytosol is not None:
        seg_cyto = mi.CellSegmentation(
            image_ZYXC,
            channels_cytosol=channel_cytosol,
            channels_nucleus=None,
            diameter_cytosol=diameter_cytosol,
            model_cyto_segmentation=model_cyto_segmentation,
            pretrained_model_cyto_segmentation=pretrained_model_cyto,
            selection_metric=None,
            running_in_pipeline=True,
            show_plot=False,
        )
        mask_cytosol, _, _ = seg_cyto.calculate_masks()

    if channel_nucleus is not None:
        seg_nuc = mi.CellSegmentation(
            image_ZYXC,
            channels_cytosol=None,
            channels_nucleus=channel_nucleus,
            diameter_nucleus=diameter_nucleus,
            model_nuc_segmentation=model_nuc_segmentation,
            pretrained_model_nuc_segmentation=pretrained_model_nuc,
            selection_metric=None,
            running_in_pipeline=True,
            show_plot=False,
        )
        _, mask_nucleus, _ = seg_nuc.calculate_masks()

    # Synchronize labels so cell IDs align across cytosol and nucleus masks
    if mask_cytosol is not None and mask_nucleus is not None \
            and np.max(mask_cytosol) > 0 and np.max(mask_nucleus) > 0:
        mask_cytosol, mask_nucleus = mi.CellSegmentation.synchronize_masks(
            mask_cytosol, mask_nucleus
        )

    # Fallback: if cytosol wasn't segmented, use nucleus as the cell boundary
    if mask_cytosol is None and mask_nucleus is not None:
        mask_cytosol = mask_nucleus.copy()

    # Decide which cell labels to drop based on the cytosol mask, then apply
    # the drop + a single shared relabel to BOTH masks so the labels stay
    # aligned (the defining invariant for downstream per-cell quantification).
    labels_to_drop = set()
    if mask_cytosol is not None and np.max(mask_cytosol) > 0:
        if remove_cells_touching_border:
            labels_to_drop.update(border_labels(mask_cytosol))
        if min_cell_area_px > 0:
            labels_to_drop.update(small_labels(mask_cytosol, min_cell_area_px))

    if labels_to_drop:
        mask_cytosol, mask_nucleus = drop_labels_and_relabel(
            [mask_cytosol, mask_nucleus], labels_to_drop
        )

    # Derive cytosol-minus-nucleus
    mask_cytosol_no_nuclei = None
    if mask_cytosol is not None:
        mask_cytosol_no_nuclei = mask_cytosol.copy()
        if mask_nucleus is not None:
            mask_cytosol_no_nuclei[mask_nucleus > 0] = 0

    return mask_cytosol, mask_nucleus, mask_cytosol_no_nuclei


def border_labels(mask):
    """Return the set of labels that touch any image border pixel."""
    labels = set()
    labels.update(np.unique(mask[0, :]))
    labels.update(np.unique(mask[-1, :]))
    labels.update(np.unique(mask[:, 0]))
    labels.update(np.unique(mask[:, -1]))
    labels.discard(0)
    return {int(v) for v in labels}


def small_labels(mask, min_area_px):
    """Return the set of labels whose pixel area is below min_area_px."""
    labels = set()
    unique, counts = np.unique(mask, return_counts=True)
    for lbl, count in zip(unique, counts):
        if lbl == 0:
            continue
        if count < min_area_px:
            labels.add(int(lbl))
    return labels


def drop_labels_and_relabel(masks, labels_to_drop):
    """Drop a set of labels from every mask and apply a shared sequential relabel.

    Using the same mapping for every mask is what keeps ``mask_cytosol == k``
    and ``mask_nucleus == k`` referring to the *same* cell after filtering.
    The new label ordering is derived from the first non-None mask.

    Args:
        masks: iterable of labeled masks (may contain None entries).
        labels_to_drop: iterable of labels to zero out in every mask.

    Returns:
        list: filtered + relabeled masks, in the same order as the input
        (None entries are preserved as None).
    """
    drop_arr = np.asarray(sorted(labels_to_drop), dtype=np.int64)

    cleaned = []
    for m in masks:
        if m is None:
            cleaned.append(None)
            continue
        c = m.copy()
        if drop_arr.size:
            c[np.isin(c, drop_arr)] = 0
        cleaned.append(c)

    primary = next((m for m in cleaned if m is not None), None)
    if primary is None:
        return cleaned

    old_labels = sorted(int(v) for v in np.unique(primary) if v != 0)
    mapping = {old: new for new, old in enumerate(old_labels, start=1)}

    # O(N) palette lookup: build a mapping array so relabeling is a single
    # advanced-index operation instead of one boolean-mask per label.
    max_label = int(np.max(primary))
    palette = np.zeros(max_label + 1, dtype=primary.dtype)
    for old, new in mapping.items():
        palette[old] = new

    result = []
    for m in cleaned:
        if m is None:
            result.append(None)
        else:
            result.append(palette[m])
    return result


# =============================================================================
# Detection + quantification
# =============================================================================

def normalize_thresholds(threshold_for_spot_detection, n_spot_channels):
    """Broadcast a scalar/list threshold spec to a list of length n_spot_channels.

    Accepted forms:
        - ``None``: auto-detect every channel.
        - scalar (int/float): use that value for every channel.
        - list[Optional[float]]: per-channel; ``None`` entries auto-detect,
          numeric entries are fixed.

    Returns a list of length ``n_spot_channels`` whose entries are floats
    (fixed threshold) or ``None`` (flag for auto-detection later).
    """
    if threshold_for_spot_detection is None:
        return [None] * n_spot_channels
    if isinstance(threshold_for_spot_detection, (int, float, np.integer, np.floating)):
        return [float(threshold_for_spot_detection)] * n_spot_channels
    thresholds = list(threshold_for_spot_detection)
    if len(thresholds) != n_spot_channels:
        raise ValueError(
            f"threshold_for_spot_detection has {len(thresholds)} entries but "
            f"channels_spots has {n_spot_channels}."
        )
    # Keep None as-is; coerce numeric entries to float
    return [None if t is None else float(t) for t in thresholds]


@contextlib.contextmanager
def suppress_plt_show():
    """Temporarily neutralize ``plt.show()`` so threshold plots don't block.

    ``mi.Utilities().calculate_threshold_for_spot_detection`` calls
    ``plt.show()`` unconditionally when ``show_plot=True`` - convenient in a
    notebook, but blocking in a batch script. This context manager replaces
    ``plt.show`` with a no-op for the duration of the call; figures are still
    rendered in memory and saved via ``plot_name``.
    """
    original = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        yield
    finally:
        plt.show = original


def _map_filtered_threshold_to_raw(
    image_raw, filtered_threshold, spot_radius_px, yx_spot_size_in_px=5, mask=None
):
    """Convert a 3D LoG-filtered-space threshold to equivalent raw intensity.

    Inverts ``AutoThreshold``'s linear PSF-gain mapping
    (``thr_log = gain_3d * max(0, thr_raw - bg_raw)``) so a LoG-space score
    (e.g. from ``detection.get_elbow_values``) can be passed as a raw threshold
    to 2D ``TrackPyDetection`` or plotted against raw pixel histograms.
    """
    img_arr = np.asarray(image_raw)
    img_2d = np.max(img_arr, axis=0) if img_arr.ndim >= 3 else img_arr
    z_planes = int(img_arr.shape[0]) if img_arr.ndim >= 3 else 1
    bg_raw = mi.AutoThreshold.estimate_background_raw(img_2d, mask=mask)
    gain_3d = mi.AutoThreshold.compute_psf_gain(
        spot_radius_px,
        diameter=yx_spot_size_in_px,
        is_3d=True,
        image_dtype=img_arr.dtype,
        z_planes=z_planes,
    )
    return float(bg_raw + max(0.0, float(filtered_threshold)) / gain_3d)


def compute_kneedle_threshold(
    image_TZYXC, channel, list_voxels, yx_spot_size_in_px, z_spot_size_in_px,
    save_path=None, return_filtered=False, mask=None,
):
    """Compute a spot detection threshold using the Kneedle algorithm.

    Log-compresses the spot-count curve with ``np.log1p`` before running
    Kneedle. On linear Y, the noise floor produces a near-vertical drop that
    pulls the geometric "knee" premature (too permissive); the log transform
    flattens that spike so the knee lands at the true signal/noise transition.

    Args:
        image_TZYXC: [T, Z, Y, X, C] image array.
        channel: channel index to threshold.
        list_voxels: [voxel_z_nm, voxel_yx_nm].
        yx_spot_size_in_px, z_spot_size_in_px: spot-size hints.
        save_path: if set, saves a diagnostic PNG.
        return_filtered: if True, return the threshold in 3D LoG-filtered space;
            if False (default), convert to raw intensity via PSF-gain inversion.
        mask: optional 2D foreground mask used when converting to raw intensity.

    Returns:
        float: threshold in LoG-filtered space (``return_filtered=True``) or
        raw-intensity space (``return_filtered=False``).
    """
    voxel_z, voxel_yx = list_voxels[0], list_voxels[1]
    voxel_size = (voxel_z, voxel_yx, voxel_yx)
    spot_radius_px = detection.get_object_radius_pixel(
        voxel_size_nm=voxel_size,
        object_radius_nm=(voxel_z * (z_spot_size_in_px // 2),
                          voxel_yx * (yx_spot_size_in_px // 2),
                          voxel_yx * (yx_spot_size_in_px // 2)),
        ndim=3,
    )
    spot_radius_nm = detection.get_object_radius_nm(
        voxel_size_nm=voxel_size,
        object_radius_px=spot_radius_px, ndim=3,
    )

    n_total = image_TZYXC.shape[0]
    sample_indices = np.linspace(0, max(0, n_total - 1), num=min(7, max(1, n_total)), dtype=int)
    image_single = None
    min_v = max_v = 0.0
    for t_idx in sample_indices:
        cand = np.asarray(image_TZYXC[t_idx, :, :, :, channel])
        if cand.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
            cand = cand.astype(np.float32)
        if np.issubdtype(cand.dtype, np.floating) and not np.all(np.isfinite(cand)):
            fv = cand[np.isfinite(cand)]
            fill = float(np.median(fv)) if fv.size > 0 else 0.0
            cand = np.where(np.isfinite(cand), cand, fill)
        if cand.size == 0:
            continue
        c_min = float(np.min(cand))
        c_max = float(np.max(cand))
        if np.isfinite(c_min) and np.isfinite(c_max) and c_max > c_min:
            image_single = cand
            min_v, max_v = c_min, c_max
            break
    if image_single is None:
        raise ValueError(
            f"compute_kneedle_threshold: channel {channel} has no non-constant frame; "
            "supply an explicit threshold."
        )
    scale_factor = 1.0
    work_image = image_single
    if np.issubdtype(image_single.dtype, np.floating):
        span = max_v - min_v
        if span < 1000.0:
            scale_factor = 1000.0 / span
            work_image = ((image_single - min_v) * scale_factor).astype(np.float32, copy=False)
    thresholds, count_spots, _ = detection.get_elbow_values(
        work_image, voxel_size=voxel_size, spot_radius=spot_radius_nm,
    )
    if scale_factor != 1.0:
        thresholds = np.asarray(thresholds, dtype=np.float64) / scale_factor
    if len(thresholds) < 2 or len(count_spots) < 2 or float(thresholds[-1]) <= float(thresholds[0]):
        raise ValueError(
            f"compute_kneedle_threshold: channel {channel} produced a degenerate elbow curve; "
            "supply an explicit threshold."
        )

    # log1p-compress counts so the near-vertical noise-floor drop doesn't
    # skew the kneedle diagonal. Smooth, then normalize both axes to [0,1].
    y = gaussian_filter1d(np.log1p(count_spots.astype(float)), sigma=5)
    x = thresholds.astype(float)

    x_n = (x - x[0]) / (x[-1] - x[0] + 1e-12)
    y_n = (y - y[-1]) / (y[0] - y[-1] + 1e-12)

    # Perpendicular distance from each point to the line y = 1 - x
    distances = np.abs(x_n + y_n - 1.0) / np.sqrt(2)

    # Search only the first 75% to avoid tail artifacts
    search_end = len(x) * 3 // 4
    idx_knee = int(np.argmax(distances[:search_end]))
    filtered_threshold = float(thresholds[idx_knee])

    raw_threshold = _map_filtered_threshold_to_raw(
        image_single,
        filtered_threshold,
        spot_radius_px,
        yx_spot_size_in_px=yx_spot_size_in_px,
        mask=mask,
    )

    if save_path is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        try:
            axes[0].plot(thresholds, count_spots, color='gray', linewidth=2)
            axes[0].plot(thresholds[idx_knee], count_spots[idx_knee],
                         'o', color='green', markersize=10,
                         label=f'knee (LoG={filtered_threshold:.1f}, raw={raw_threshold:.1f})')
            axes[0].set_yscale('log')
            axes[0].set_title(f'Number Spots (log) - Channel {channel}')
            axes[0].legend()
            axes[1].plot(thresholds[:search_end], distances[:search_end],
                         color='dodgerblue', linewidth=2)
            axes[1].axvline(thresholds[idx_knee], color='green', ls='--', lw=1.5)
            axes[1].set_title(f'Kneedle distance - Channel {channel}')
            axes[1].set_ylabel('Distance from diagonal')
            plt.tight_layout()
            plt.savefig(str(save_path), dpi=100, bbox_inches='tight')
        finally:
            plt.close(fig)

    return filtered_threshold if return_filtered else raw_threshold


def resolve_thresholds(
    image_TZYXC, channels_spots, threshold_spec,
    yx_spot_size_in_px, z_spot_size_in_px, list_voxels,
    max_spots_for_threshold, save_plot_prefix=None,
    threshold_sensitivity=1.0,
    threshold_method='elbow',
    mask_cytosol=None,
    use_maximum_projection=False,
    use_log_filter_for_spot_detection=True,
    return_reference_thresholds=False,
):
    """Turn a normalized threshold spec into concrete thresholds and optional LoG references.

    For auto channels (``None`` entries), 3D LoG-space scores from ``elbow`` or
    ``kneedle`` are scaled by ``threshold_sensitivity`` in LoG space. In 3D LoG
    mode those exact scores are passed via ``reference_threshold`` (preventing
    raw-vs-LoG unit collapse). In 2D MIP or non-LoG mode they are converted to
    equivalent raw intensity above the foreground median via PSF-gain inversion.

    Returns:
        list[float] (default), or ``(resolved_thresholds, reference_thresholds)``
        when ``return_reference_thresholds=True``.
    """
    if all(t is not None for t in threshold_spec):
        resolved = [float(t) for t in threshold_spec]
        ref_thr = [None] * len(resolved)
        return (resolved, ref_thr) if return_reference_thresholds else resolved

    use_direct_log_ref = (not use_maximum_projection) and bool(use_log_filter_for_spot_detection)
    voxel_z, voxel_yx = list_voxels[0], list_voxels[1]
    spot_radius_px = detection.get_object_radius_pixel(
        voxel_size_nm=(voxel_z, voxel_yx, voxel_yx),
        object_radius_nm=(
            voxel_z * (z_spot_size_in_px // 2),
            voxel_yx * (yx_spot_size_in_px // 2),
            voxel_yx * (yx_spot_size_in_px // 2),
        ),
        ndim=3,
    )

    if threshold_method not in ('kneedle', 'elbow'):
        raise ValueError(
            f"Unsupported threshold_method={threshold_method!r}; expected 'elbow' or 'kneedle'."
        )

    if threshold_method == 'kneedle':
        resolved = []
        ref_thr = []
        for ch, t in zip(channels_spots, threshold_spec):
            if t is not None:
                resolved.append(float(t))
                ref_thr.append(None)
                continue
            save_path = (f"{save_plot_prefix}_channel_{ch}.png"
                         if save_plot_prefix else None)
            thr_log = compute_kneedle_threshold(
                image_TZYXC, ch, list_voxels,
                yx_spot_size_in_px, z_spot_size_in_px,
                save_path=save_path,
                return_filtered=True,
                mask=mask_cytosol,
            )
            thr_log_scaled = float(thr_log) * float(threshold_sensitivity)
            raw_equiv = _map_filtered_threshold_to_raw(
                image_TZYXC[0, :, :, :, ch],
                thr_log_scaled,
                spot_radius_px,
                yx_spot_size_in_px=yx_spot_size_in_px,
                mask=mask_cytosol,
            )
            resolved.append(raw_equiv)
            ref_thr.append(thr_log_scaled if use_direct_log_ref else None)
        return (resolved, ref_thr) if return_reference_thresholds else resolved

    # Default: elbow method via microscopy engine (returns 3D LoG units)
    channels_needing_auto = [ch for ch, t in zip(channels_spots, threshold_spec)
                             if t is None]
    save_plots = save_plot_prefix is not None

    with suppress_plt_show():
        auto_thresholds = mi.Utilities().calculate_threshold_for_spot_detection(
            image_TZYXC,
            list_spot_size_px=[z_spot_size_in_px, yx_spot_size_in_px],
            list_voxels=list_voxels,
            channels_spots=channels_needing_auto,
            max_spots_for_threshold=max_spots_for_threshold,
            show_plot=False,
            plot_name=str(save_plot_prefix) if save_plots else None,
        )

    auto_iter = iter(auto_thresholds)
    resolved = []
    ref_thr = []
    for ch, t in zip(channels_spots, threshold_spec):
        if t is None:
            thr_log_scaled = float(next(auto_iter)) * float(threshold_sensitivity)
            raw_equiv = _map_filtered_threshold_to_raw(
                image_TZYXC[0, :, :, :, ch],
                thr_log_scaled,
                spot_radius_px,
                yx_spot_size_in_px=yx_spot_size_in_px,
                mask=mask_cytosol,
            )
            resolved.append(raw_equiv)
            ref_thr.append(thr_log_scaled if use_direct_log_ref else None)
        else:
            resolved.append(float(t))
            ref_thr.append(None)
    return (resolved, ref_thr) if return_reference_thresholds else resolved


def detect_and_quantify(
    image_TZYXC, mask_cytosol, mask_nucleus, mask_cytosol_no_nuclei,
    channels_spots, channel_cytosol, channel_nucleus,
    list_voxels, yx_spot_size_in_px, z_spot_size_in_px,
    cluster_radius_nm, maximum_spots_cluster,
    threshold_for_spot_detection, use_maximum_projection,
    use_log_filter_for_spot_detection,
    image_counter=0,
    decompose_dense_regions=False, decompose_alpha=0.3,
    decompose_beta=2, decompose_gamma=5,
    min_spots_per_cluster=2,
    reference_threshold=None,
    fast_gaussian_fit=False,
    snr_method='disk_doughnut',
):
    """Detect spots and build a per-cell summary DataFrame.

    Returns:
        tuple: (df_spots, df_cells, thresholds_used)
            df_spots has one row per spot (from mi.SpotDetection).
            df_cells has one row per cell with spot/cluster counts split by
            compartment and channel.
    """
    # SpotDetection expects a single ZYXC volume
    image_ZYXC = image_TZYXC[0]

    spot_detector = mi.SpotDetection(
        image=image_ZYXC,
        channels_spots=list(channels_spots),
        channels_cytosol=channel_cytosol,
        channels_nucleus=channel_nucleus,
        masks_complete_cells=mask_cytosol,
        masks_nuclei=mask_nucleus,
        masks_cytosol_no_nuclei=mask_cytosol_no_nuclei,
        list_voxels=list_voxels,
        yx_spot_size_in_px=yx_spot_size_in_px,
        z_spot_size_in_px=z_spot_size_in_px,
        cluster_radius_nm=cluster_radius_nm,
        threshold_for_spot_detection=threshold_for_spot_detection,
        reference_threshold=reference_threshold,
        show_plot=False,
        save_files=False,
        use_maximum_projection=use_maximum_projection,
        use_log_filter_for_spot_detection=use_log_filter_for_spot_detection,
        image_counter=image_counter,
        fast_gaussian_fit=fast_gaussian_fit,
        snr_method=snr_method,
        decompose_dense_regions=decompose_dense_regions,
        decompose_alpha=decompose_alpha,
        decompose_beta=decompose_beta,
        decompose_gamma=decompose_gamma,
        min_spots_per_cluster=min_spots_per_cluster,
    )
    df_spots, _, thresholds_used = spot_detector.get_dataframe()
    if df_spots is None:
        df_spots = pd.DataFrame()

    # Purge dummy rows injected by the engine for cells with zero spots.
    # These carry spot_id = -1 and coordinates at (-1, -1).
    if not df_spots.empty and 'spot_id' in df_spots.columns:
        df_spots = df_spots[df_spots['spot_id'] >= 0].reset_index(drop=True)

    # Optional cluster-size cap. Singletons carry ``cluster_size=1`` (not 0),
    # so filtering on cluster_size alone would drop them too; gate on
    # ``is_cluster`` instead so the cap applies only to real clusters.
    if maximum_spots_cluster is not None and not df_spots.empty \
            and 'cluster_size' in df_spots.columns \
            and 'is_cluster' in df_spots.columns:
        is_cluster = df_spots['is_cluster'] == 1
        df_spots = df_spots[
            ~is_cluster | (df_spots['cluster_size'] <= maximum_spots_cluster)
        ].reset_index(drop=True)

    df_cells = build_cell_summary(df_spots, mask_cytosol, mask_nucleus,
                                   channels_spots)
    return df_spots, df_cells, thresholds_used


def build_cell_summary(df_spots, mask_cytosol, mask_nucleus, channels_spots):
    """Count spots and clusters per cell, split by compartment and channel."""
    if mask_cytosol is None or np.max(mask_cytosol) == 0:
        return pd.DataFrame()

    cyto_counts = np.bincount(mask_cytosol.ravel())
    cell_ids = np.flatnonzero(cyto_counts[1:]) + 1
    if len(cell_ids) == 0:
        return pd.DataFrame()

    nuc_counts = np.bincount(mask_nucleus.ravel()) if mask_nucleus is not None else None
    n_cells = len(cell_ids)
    cell_id_zero = (cell_ids - 1).astype(int)

    cell_areas = cyto_counts[cell_ids].astype(int)
    if nuc_counts is not None:
        nuc_areas = np.array(
            [int(nuc_counts[lbl]) if lbl < len(nuc_counts) else 0 for lbl in cell_ids],
            dtype=int,
        )
    else:
        nuc_areas = np.zeros(n_cells, dtype=int)
    # Clamp: synchronize_masks aligns labels but not geometry, so a nucleus
    # can have pixels outside its cytosol label (protrusion/border).
    cyto_areas = np.maximum(0, cell_areas - nuc_areas)

    data = {
        'cell_id': cell_id_zero,
        'cell_area_px': cell_areas,
        'nuc_area_px': nuc_areas,
        'cyto_area_px': cyto_areas,
    }

    has_spots = not df_spots.empty
    has_nuc_col = has_spots and 'is_nuc' in df_spots.columns
    has_cluster_col = has_spots and 'is_cluster' in df_spots.columns
    has_size_col = has_spots and 'cluster_size' in df_spots.columns
    has_type_col = has_spots and 'spot_type' in df_spots.columns

    total_spots_all_ch = np.zeros(n_cells, dtype=int)
    total_clusters_all_ch = np.zeros(n_cells, dtype=int)
    total_mrna_all_ch = np.zeros(n_cells, dtype=int)
    idx = pd.Index(cell_id_zero)

    def _agg_counts(sub_df, value_col=None):
        if sub_df.empty:
            return np.zeros(n_cells, dtype=int)
        if value_col is None:
            s = sub_df.groupby('cell_id', sort=False).size()
        else:
            s = sub_df.groupby('cell_id', sort=False)[value_col].sum()
        return s.reindex(idx, fill_value=0).to_numpy(dtype=int)

    for ch in channels_spots:
        if not has_spots:
            ch_sub = df_spots
        elif has_type_col:
            ch_sub = df_spots[df_spots['spot_type'] == ch]
        else:
            ch_sub = df_spots

        if has_cluster_col and not ch_sub.empty:
            singles = ch_sub[ch_sub['is_cluster'] == 0]
            clusters = ch_sub[ch_sub['is_cluster'] == 1]
        else:
            singles = ch_sub
            clusters = ch_sub.iloc[0:0]

        if has_nuc_col and not ch_sub.empty:
            n_s_nuc = _agg_counts(singles[singles['is_nuc'] == 1])
            n_s_cyto = _agg_counts(singles[singles['is_nuc'] == 0])
            c_nuc = clusters[clusters['is_nuc'] == 1]
            c_cyto = clusters[clusters['is_nuc'] == 0]
            n_c_nuc = _agg_counts(c_nuc)
            n_c_cyto = _agg_counts(c_cyto)
            rna_in_cl_nuc = _agg_counts(c_nuc, 'cluster_size') if has_size_col else np.zeros(n_cells, dtype=int)
            rna_in_cl_cyto = _agg_counts(c_cyto, 'cluster_size') if has_size_col else np.zeros(n_cells, dtype=int)
        else:
            n_s_nuc = np.zeros(n_cells, dtype=int)
            n_s_cyto = _agg_counts(singles)
            n_c_nuc = np.zeros(n_cells, dtype=int)
            n_c_cyto = _agg_counts(clusters)
            rna_in_cl_nuc = np.zeros(n_cells, dtype=int)
            rna_in_cl_cyto = _agg_counts(clusters, 'cluster_size') if has_size_col else np.zeros(n_cells, dtype=int)

        # Total mRNA = single-molecule spots + sum of cluster_size over
        # clusters (the engine reports how many mRNA live inside each
        # cluster). Without this, a cluster of 50 would be counted as 0.
        mrna_nuc = n_s_nuc + rna_in_cl_nuc
        mrna_cyto = n_s_cyto + rna_in_cl_cyto

        data[f'spots_in_nuc_ch_{ch}'] = n_s_nuc
        data[f'spots_in_cyto_ch_{ch}'] = n_s_cyto
        data[f'clusters_in_nuc_ch_{ch}'] = n_c_nuc
        data[f'clusters_in_cyto_ch_{ch}'] = n_c_cyto
        data[f'total_spots_ch_{ch}'] = n_s_nuc + n_s_cyto
        data[f'total_clusters_ch_{ch}'] = n_c_nuc + n_c_cyto
        data[f'mrna_in_nuc_ch_{ch}'] = mrna_nuc
        data[f'mrna_in_cyto_ch_{ch}'] = mrna_cyto
        data[f'total_mrna_ch_{ch}'] = mrna_nuc + mrna_cyto
        total_spots_all_ch += n_s_nuc + n_s_cyto
        total_clusters_all_ch += n_c_nuc + n_c_cyto
        total_mrna_all_ch += mrna_nuc + mrna_cyto

    data['total_spots'] = total_spots_all_ch
    data['total_clusters'] = total_clusters_all_ch
    data['total_mrna'] = total_mrna_all_ch
    return pd.DataFrame(data)


# =============================================================================
# Visualization
# =============================================================================

def render_raw_channels(image_TZYXC, channel_names, save_path, z_index=None):
    """Save a figure with each channel + a merged RGB."""
    if z_index is None:
        z_index = image_TZYXC.shape[1] // 2
    img_slice = image_TZYXC[0, z_index, :, :, :]
    n_ch = img_slice.shape[-1]
    names = channel_names or [f'Channel {i}' for i in range(n_ch)]
    cmaps = [DEFAULT_CHANNEL_COLORMAPS[i % len(DEFAULT_CHANNEL_COLORMAPS)]
             for i in range(n_ch)]
    vmaxes = [np.percentile(img_slice[:, :, i], 99.5) for i in range(n_ch)]

    fig, axes = plt.subplots(1, n_ch + 1, figsize=(4 * (n_ch + 1), 4))
    try:
        if n_ch + 1 == 1:
            axes = np.array([axes])
        for i in range(n_ch):
            name = names[i] if names and i < len(names) else f'Channel {i}'
            axes[i].imshow(img_slice[:, :, i], cmap=cmaps[i],
                           vmin=0, vmax=vmaxes[i] if vmaxes[i] > 0 else 1)
            axes[i].set_title(str(name), fontsize=10, fontweight='bold')
            axes[i].axis('off')

        # Standard fluorescence-merge convention: ch0 → Blue (DAPI-like short
        # wavelength), ch1 → Green, last channel → Red (long wavelength, typically
        # the smFISH / Cy5 channel in multichannel setups).
        merged = np.zeros((*img_slice.shape[:2], 3), dtype=np.float32)
        if n_ch >= 1:
            merged[:, :, 2] = img_slice[:, :, 0] / max(vmaxes[0], 1)
        if n_ch >= 2:
            merged[:, :, 1] = img_slice[:, :, 1] / max(vmaxes[1], 1)
        if n_ch >= 3:
            r_idx = n_ch - 1
            merged[:, :, 0] = img_slice[:, :, r_idx] / max(vmaxes[r_idx], 1)
        merged = np.clip(merged, 0, 1)
        axes[-1].imshow(merged)
        axes[-1].set_title('Merged', fontsize=10, fontweight='bold')
        axes[-1].axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    finally:
        plt.close(fig)


def render_segmentation(image_TZYXC, mask_cytosol, mask_nucleus,
                         mask_cytosol_no_nuclei, channel_cytosol,
                         channel_nucleus, save_path):
    """Save a 3-panel figure: cytosol, nucleus, cytosol-no-nucleus overlays."""
    z_mid = image_TZYXC.shape[1] // 2
    if channel_cytosol is not None:
        cyto_bg = np.max(image_TZYXC[0, :, :, :, channel_cytosol], axis=0)
    elif channel_nucleus is not None:
        cyto_bg = np.max(image_TZYXC[0, :, :, :, channel_nucleus], axis=0)
    else:
        cyto_bg = np.max(image_TZYXC[0, :, :, :, 0], axis=0)
    if channel_nucleus is not None:
        nuc_bg = image_TZYXC[0, z_mid, :, :, channel_nucleus]
    else:
        nuc_bg = cyto_bg

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    try:
        n_cyto = int(np.max(mask_cytosol)) if mask_cytosol is not None else 0
        n_nuc = int(np.max(mask_nucleus)) if mask_nucleus is not None else 0
        n_cno = int(np.max(mask_cytosol_no_nuclei)) if mask_cytosol_no_nuclei is not None else 0

        axes[0].imshow(cyto_bg, cmap='gray')
        if mask_cytosol is not None and n_cyto > 0:
            axes[0].imshow(np.ma.masked_where(mask_cytosol == 0, mask_cytosol),
                           cmap='tab10', alpha=0.4)
        axes[0].set_title(f'Cytosol ({n_cyto} cells)')
        axes[0].axis('off')

        axes[1].imshow(nuc_bg, cmap='gray')
        if mask_nucleus is not None and n_nuc > 0:
            axes[1].imshow(np.ma.masked_where(mask_nucleus == 0, mask_nucleus),
                           cmap='tab10', alpha=0.4)
        axes[1].set_title(f'Nucleus ({n_nuc} nuclei)')
        axes[1].axis('off')

        axes[2].imshow(cyto_bg, cmap='gray')
        if mask_cytosol_no_nuclei is not None and n_cno > 0:
            axes[2].imshow(np.ma.masked_where(mask_cytosol_no_nuclei == 0,
                                              mask_cytosol_no_nuclei),
                           cmap='tab10', alpha=0.4)
        axes[2].set_title(f'Cytosol (no nuclei) ({n_cno} regions)')
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    finally:
        plt.close(fig)


def render_spots_overlay(image_TZYXC, df_spots, mask_cytosol, mask_nucleus,
                          channels_spots, save_path,
                          visualization_z_slice=None, marker_size=15):
    """Save per-channel spot overlays with mask contours and cell labels."""
    use_mip = visualization_z_slice is None
    n_ch = len(channels_spots)
    fig, axes = plt.subplots(1, n_ch, figsize=(8 * n_ch, 8), squeeze=False)
    try:
        axes = axes[0]
        cyto_labels = np.unique(mask_cytosol) if mask_cytosol is not None else np.array([], dtype=int)
        cyto_labels = cyto_labels[cyto_labels != 0]
        use_vector_contours = len(cyto_labels) > 25
        cyto_rgba = None
        nuc_rgba = None
        cyto_centers = None
        if mask_cytosol is not None and len(cyto_labels) > 0:
            if use_vector_contours:
                cb = find_boundaries(mask_cytosol, mode='inner', background=0)
                cyto_rgba = np.zeros((*mask_cytosol.shape, 4), dtype=np.float32)
                cyto_rgba[cb] = (0.0, 1.0, 0.0, 0.7)
                if mask_nucleus is not None and np.any(mask_nucleus > 0):
                    nb = find_boundaries(mask_nucleus, mode='inner', background=0)
                    nuc_rgba = np.zeros((*mask_nucleus.shape, 4), dtype=np.float32)
                    nuc_rgba[nb] = (0.0, 0.0, 1.0, 0.7)
                cyto_centers = center_of_mass(mask_cytosol > 0, labels=mask_cytosol, index=cyto_labels)
            else:
                cyto_props = regionprops(mask_cytosol)
                cyto_centers = [p.centroid for p in cyto_props]
                cyto_labels = np.array([p.label for p in cyto_props], dtype=int)

        for i, ch in enumerate(channels_spots):
            ax = axes[i]
            if use_mip:
                bg = np.max(image_TZYXC[0, :, :, :, ch], axis=0)
                title = f'Ch {ch} - Max projection'
                spots_to_plot = df_spots
            else:
                # Clamp so batches containing mixed Z depths don't IndexError
                max_z = image_TZYXC.shape[1] - 1
                z = min(max(int(visualization_z_slice), 0), max_z)
                bg = image_TZYXC[0, z, :, :, ch]
                title = f'Ch {ch} - Z = {z}'
                spots_to_plot = df_spots[df_spots['z'] == z] if not df_spots.empty else df_spots
            if not df_spots.empty and 'spot_type' in df_spots.columns:
                spots_to_plot = spots_to_plot[spots_to_plot['spot_type'] == ch]

            vmax = np.percentile(bg, 99.5)
            ax.imshow(bg, cmap='gray', vmin=0, vmax=vmax if vmax > 0 else 1)

            if not spots_to_plot.empty:
                singles = spots_to_plot[spots_to_plot.get('is_cluster', 0) == 0] \
                    if 'is_cluster' in spots_to_plot.columns else spots_to_plot
                clusters = spots_to_plot[spots_to_plot.get('is_cluster', 0) == 1] \
                    if 'is_cluster' in spots_to_plot.columns else spots_to_plot.iloc[0:0]
                if not singles.empty:
                    ax.scatter(singles['x'], singles['y'], s=marker_size,
                               facecolors='none', edgecolors='red',
                               marker='s', linewidth=1, label='Spots')
                if not clusters.empty:
                    ax.scatter(clusters['x'], clusters['y'], s=marker_size * 1.8,
                               facecolors='none', edgecolors='cyan',
                               marker='s', linewidth=1.5, label='Clusters')

            if mask_cytosol is not None and len(cyto_labels) > 0:
                if use_vector_contours:
                    ax.imshow(cyto_rgba)
                    if nuc_rgba is not None:
                        ax.imshow(nuc_rgba)
                else:
                    for lbl in cyto_labels:
                        ax.contour(mask_cytosol == lbl, levels=[0.5],
                                   colors='lime', linewidths=1, alpha=0.7)
                        if mask_nucleus is not None and np.any(mask_nucleus == lbl):
                            ax.contour(mask_nucleus == lbl, levels=[0.5],
                                       colors='blue', linewidths=1, alpha=0.7)
                for lbl, (y, x) in zip(cyto_labels, cyto_centers):
                    if not (np.isfinite(y) and np.isfinite(x)):
                        continue
                    ax.text(x, y, str(int(lbl - 1)), color='lime',
                            fontsize=11, fontweight='bold', ha='center', va='center',
                            bbox=dict(facecolor='black', alpha=0.5,
                                      edgecolor='none', pad=1))

            handles, labels = ax.get_legend_handles_labels()
            handles.extend([Line2D([0], [0], color='lime', lw=2),
                            Line2D([0], [0], color='blue', lw=2)])
            labels.extend(['Cytosol mask', 'Nucleus mask'])
            ax.legend(handles, labels, loc='upper right', fontsize=8)
            ax.set_title(title, fontsize=12)
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    finally:
        plt.close(fig)


def render_per_cell_crops(image_TZYXC, df_spots, mask_cytosol, mask_nucleus,
                           channels_spots, save_dir, crop_padding_px=10,
                           crop_mode='max_proj', pixel_size_um=None):
    """Save one PNG per cell showing cropped channels, spots, contours, and RGB.

    Each cell image contains one grayscale panel per spot channel plus an
    RGB-composite panel. Spots are drawn as circles (red = singletons,
    cyan = clusters) with a count legend. Mask contours are shown in
    magenta (cytosol) and blue (nucleus). An optional scale bar is added
    if ``pixel_size_um`` is provided.

    Args:
        image_TZYXC: [T, Z, Y, X, C] image array.
        df_spots: spots DataFrame for this image.
        mask_cytosol: labeled [Y, X] cytosol mask.
        mask_nucleus: labeled [Y, X] nucleus mask.
        channels_spots: list of channel indices.
        save_dir: directory to save per-cell PNGs.
        crop_padding_px: padding around each cell's bbox. Defaults to 10.
        crop_mode: 'max_proj' or 'z_slice'. Defaults to 'max_proj'.
        pixel_size_um: pixel size in micrometers for scale bar. None = no bar.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if mask_cytosol is None or np.max(mask_cytosol) == 0:
        return []

    saved = []
    for prop in regionprops(mask_cytosol):
        cell_id = int(prop.label - 1)
        min_y, min_x, max_y, max_x = prop.bbox
        min_y = max(0, min_y - crop_padding_px)
        min_x = max(0, min_x - crop_padding_px)
        max_y = min(image_TZYXC.shape[2], max_y + crop_padding_px)
        max_x = min(image_TZYXC.shape[3], max_x + crop_padding_px)

        if crop_mode == 'z_slice':
            z = image_TZYXC.shape[1] // 2
            crop_by_ch = [image_TZYXC[0, z, min_y:max_y, min_x:max_x, c]
                          for c in channels_spots]
        else:
            crop_by_ch = [np.max(image_TZYXC[0, :, min_y:max_y, min_x:max_x, c],
                                 axis=0) for c in channels_spots]

        cell_spots = df_spots[df_spots['cell_id'] == cell_id] \
            if not df_spots.empty else df_spots
        if crop_mode == 'z_slice' and not cell_spots.empty \
                and 'z' in cell_spots.columns:
            cell_spots = cell_spots[cell_spots['z'] == z]

        # Number of panels: per-channel + RGB composite
        n_ch = len(channels_spots)
        n_panels = n_ch + 1
        fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4),
                                 squeeze=False)
        try:
            axes = axes[0]

            # Grayscale per-channel panels with spots + contours + legend
            for i, (ch, crop) in enumerate(zip(channels_spots, crop_by_ch)):
                vmax = np.percentile(crop, 99.5) if crop.size else 1
                axes[i].imshow(crop, cmap='gray', vmin=0,
                               vmax=vmax if vmax > 0 else 1)

                if not cell_spots.empty:
                    ch_spots = cell_spots[cell_spots['spot_type'] == ch] \
                        if 'spot_type' in cell_spots.columns else cell_spots
                    if not ch_spots.empty:
                        xs = ch_spots['x'].values - min_x
                        ys = ch_spots['y'].values - min_y
                        is_cluster = (ch_spots['is_cluster'].values
                                      if 'is_cluster' in ch_spots.columns
                                      else np.zeros(len(ch_spots), dtype=int))
                        singles_x = xs[is_cluster == 0]
                        singles_y = ys[is_cluster == 0]
                        clusters_x = xs[is_cluster == 1]
                        clusters_y = ys[is_cluster == 1]
                        n_singles = int(len(singles_x))
                        n_clusters = int(len(clusters_x))
                        if n_singles > 0:
                            axes[i].scatter(
                                singles_x, singles_y, s=30,
                                facecolors='none', edgecolors='red',
                                marker='o', linewidth=1,
                                label=f'Spots: {n_singles}')
                        if n_clusters > 0:
                            axes[i].scatter(
                                clusters_x, clusters_y, s=60,
                                facecolors='none', edgecolors='cyan',
                                marker='o', linewidth=1.5,
                                label=f'Clusters: {n_clusters}')
                        if n_singles > 0 or n_clusters > 0:
                            axes[i].legend(
                                loc='upper right', fontsize=7,
                                facecolor='white', framealpha=0.8)

                if mask_cytosol is not None:
                    m_cyto = (mask_cytosol[min_y:max_y, min_x:max_x] == prop.label)
                    axes[i].contour(m_cyto, levels=[0.5], colors='magenta',
                                    linewidths=1)
                if mask_nucleus is not None:
                    m_nuc = (mask_nucleus[min_y:max_y, min_x:max_x] == prop.label)
                    axes[i].contour(m_nuc, levels=[0.5], colors='blue',
                                    linewidths=1)

                if pixel_size_um is not None and ScaleBar is not None:
                    sb = ScaleBar(pixel_size_um, units='um',
                                  length_fraction=0.25, location='lower right',
                                  box_color='k', color='w')
                    axes[i].add_artist(sb)

                axes[i].set_title(f'Cell {cell_id} - Ch {ch}', fontsize=10)
                axes[i].axis('off')

            # RGB composite panel
            rgb_shape = crop_by_ch[0].shape
            rgb = np.zeros((*rgb_shape, 3), dtype=np.float64)
            color_map = [(0, 1, 0), (0, 0, 1), (1, 0, 0)]  # Green, Blue, Red
            for ch_idx, crop in enumerate(crop_by_ch):
                vmax = np.percentile(crop, 99.5) if crop.size else 1
                vmax = max(vmax, 1)
                normalized = crop.astype(np.float64) / vmax
                color = color_map[ch_idx % len(color_map)]
                for c_dim in range(3):
                    rgb[:, :, c_dim] += normalized * color[c_dim]
            rgb = np.clip(rgb, 0, 1)
            axes[-1].imshow(rgb)
            axes[-1].set_title(f'Cell {cell_id} - RGB', fontsize=10)
            axes[-1].axis('off')

            plt.tight_layout()
            out = save_dir / f'cell_{cell_id:03d}.png'
            plt.savefig(out, dpi=200, bbox_inches='tight')
            saved.append(out)
        finally:
            plt.close(fig)

    return saved


def render_all_cells_gallery(
    image_TZYXC, df_spots, mask_cytosol, mask_nucleus,
    channels_spots, save_path, crop_padding_px=10,
    crop_mode='max_proj', num_columns=10, pixel_size_um=None,
    cells_per_page=None,
):
    """Save paginated gallery PNGs with original / detection side-by-side.

    Layout: 3 cell-pairs per row.  Each pair occupies two subplot columns
    (original on the left, detection on the right), giving 6 subplot columns
    per row.  Pages are capped at ``cells_per_page`` cells (default 12 =
    4 rows x 3 pairs) so that each page fits comfortably on A4.

    Output files are named ``gallery_page_1.png``, ``gallery_page_2.png``,
    etc. in the directory of *save_path*.

    Args:
        image_TZYXC: [T, Z, Y, X, C] image array.
        df_spots: spots DataFrame for this image.
        mask_cytosol: labeled [Y, X] cytosol mask.
        mask_nucleus: labeled [Y, X] nucleus mask.
        channels_spots: list of channel indices (first is used for display).
        save_path: output file path (directory is used for multi-page output).
        crop_padding_px: padding around each cell's bbox.
        crop_mode: 'max_proj' or 'z_slice'.
        num_columns: *ignored* (kept for backward compatibility).
        pixel_size_um: pixel size in micrometers for scale bar.
        cells_per_page: max cells per page. Defaults to 12 (4 rows x 3).
    """
    PAIRS_PER_ROW = 3          # 3 cell-pairs per row
    SUBPLOT_COLS = PAIRS_PER_ROW * 2  # 6 subplot columns (orig + det)
    ROWS_PER_PAGE = 8          # 8 cell-rows per page
    PANEL_SIZE = 1.75          # inches per subplot panel

    if mask_cytosol is None or np.max(mask_cytosol) == 0:
        return

    props = regionprops(mask_cytosol)
    n_cells = len(props)
    if n_cells == 0:
        return

    if cells_per_page is None:
        cells_per_page = ROWS_PER_PAGE * PAIRS_PER_ROW  # 12

    display_ch = channels_spots[0]
    save_dir = Path(save_path).parent

    n_pages = int(np.ceil(n_cells / cells_per_page))
    for page_idx in range(n_pages):
        start = page_idx * cells_per_page
        end = min(start + cells_per_page, n_cells)
        page_props = props[start:end]
        n_page_cells = len(page_props)

        n_rows = int(np.ceil(n_page_cells / PAIRS_PER_ROW))
        fig_w = SUBPLOT_COLS * PANEL_SIZE
        fig_h = max(PANEL_SIZE, n_rows * PANEL_SIZE)
        fig, axes = plt.subplots(
            n_rows, SUBPLOT_COLS, figsize=(fig_w, fig_h),
            squeeze=False,
        )
        try:
            # Clear all axes
            for ax_row in axes:
                for ax in ax_row:
                    ax.axis('off')

            for cell_idx, prop in enumerate(page_props):
                cell_id = int(prop.label - 1)
                row = cell_idx // PAIRS_PER_ROW
                pair_col = cell_idx % PAIRS_PER_ROW
                col_orig = pair_col * 2       # left  panel
                col_det  = pair_col * 2 + 1   # right panel

                min_y, min_x, max_y, max_x = prop.bbox
                min_y = max(0, min_y - crop_padding_px)
                min_x = max(0, min_x - crop_padding_px)
                max_y = min(image_TZYXC.shape[2], max_y + crop_padding_px)
                max_x = min(image_TZYXC.shape[3], max_x + crop_padding_px)

                if crop_mode == 'z_slice':
                    z = image_TZYXC.shape[1] // 2
                    crop = image_TZYXC[0, z, min_y:max_y, min_x:max_x, display_ch]
                else:
                    crop = np.max(image_TZYXC[0, :, min_y:max_y, min_x:max_x,
                                              display_ch], axis=0)

                vmax = np.percentile(crop, 99.5) if crop.size else 1
                vmax = max(vmax, 1)

                # --- Left: original image ---
                ax_img = axes[row, col_orig]
                ax_img.imshow(crop, cmap='gray', vmin=0, vmax=vmax)
                ax_img.set_title(f'Cell {cell_id}', fontsize=5, fontweight='bold')
                if pixel_size_um is not None and ScaleBar is not None:
                    sb = ScaleBar(pixel_size_um, units='um',
                                  length_fraction=0.25, location='lower right',
                                  box_color='k', color='w',
                                  font_properties={'size': 3})
                    ax_img.add_artist(sb)

                # --- Right: detection overlay ---
                ax_det = axes[row, col_det]
                ax_det.imshow(crop, cmap='gray', vmin=0, vmax=vmax)
                ax_det.set_title(f'Cell {cell_id} \u2014 det', fontsize=5)

                # Spots for this cell
                cell_spots = df_spots[df_spots['cell_id'] == cell_id] \
                    if not df_spots.empty else df_spots
                if crop_mode == 'z_slice' and not cell_spots.empty \
                        and 'z' in cell_spots.columns:
                    cell_spots = cell_spots[cell_spots['z'] == z]
                if not cell_spots.empty and 'spot_type' in cell_spots.columns:
                    cell_spots = cell_spots[cell_spots['spot_type'] == display_ch]

                if not cell_spots.empty:
                    xs = cell_spots['x'].values - min_x
                    ys = cell_spots['y'].values - min_y
                    is_cluster = (cell_spots['is_cluster'].values
                                  if 'is_cluster' in cell_spots.columns
                                  else np.zeros(len(cell_spots), dtype=int))
                    singles_mask = is_cluster == 0
                    clusters_mask = is_cluster == 1
                    n_singles = int(singles_mask.sum())
                    n_clusters = int(clusters_mask.sum())

                    if n_singles > 0:
                        ax_det.scatter(xs[singles_mask], ys[singles_mask], s=10,
                                       facecolors='none', edgecolors='red',
                                       marker='o', linewidth=0.4,
                                       label=f'S:{n_singles}')
                    if n_clusters > 0:
                        ax_det.scatter(xs[clusters_mask], ys[clusters_mask], s=20,
                                       facecolors='none', edgecolors='cyan',
                                       marker='o', linewidth=0.6,
                                       label=f'C:{n_clusters}')
                    if n_singles > 0 or n_clusters > 0:
                        ax_det.legend(loc='upper right', fontsize=3,
                                      facecolor='white', framealpha=0.8)

                # Mask contours on detection panel
                if mask_cytosol is not None:
                    m_cyto = (mask_cytosol[min_y:max_y, min_x:max_x] == prop.label)
                    ax_det.contour(m_cyto, levels=[0.5], colors='magenta',
                                   linewidths=0.4)
                if mask_nucleus is not None:
                    m_nuc = (mask_nucleus[min_y:max_y, min_x:max_x] == prop.label)
                    ax_det.contour(m_nuc, levels=[0.5], colors='blue',
                                   linewidths=0.4)

            plt.tight_layout()
            page_path = save_dir / f'gallery_page_{page_idx + 1}.png'
            plt.savefig(str(page_path), dpi=100, bbox_inches='tight')
        finally:
            plt.close(fig)


def render_fov_overview(
    image_TZYXC, mask_cytosol, mask_nucleus,
    channel_nucleus, channels_spots,
    save_path, pixel_size_um=None,
    max_percentile=99.5,
):
    """Save a full field-of-view RGB composite with cell ID labels.

    Maps channels to RGB colors and overlays cell ID labels at each
    nucleus centroid. Cytosol contours are drawn in magenta, nucleus
    contours in blue. Provides spatial context for which cells were
    segmented and where they are in the field.

    Args:
        image_TZYXC: [T, Z, Y, X, C] image array.
        mask_cytosol: labeled [Y, X] cytosol mask.
        mask_nucleus: labeled [Y, X] nucleus mask.
        channel_nucleus: nucleus channel index (mapped to blue).
        channels_spots: spot channel indices (mapped to green, red).
        save_path: output file path.
        pixel_size_um: pixel size in micrometers for scale bar.
        max_percentile: upper percentile for intensity normalization.
    """
    Y, X = image_TZYXC.shape[2], image_TZYXC.shape[3]
    rgb = np.zeros((Y, X, 3), dtype=np.float64)

    # Build max-projection per channel and assign to RGB
    spot_colors = [(0, 1, 0), (1, 0, 0)]  # Green, Red for spot channels
    for i, ch in enumerate(channels_spots):
        mip = np.max(image_TZYXC[0, :, :, :, ch], axis=0).astype(np.float64)
        vmax = np.percentile(mip, max_percentile)
        vmax = max(vmax, 1)
        normalized = np.clip(mip / vmax, 0, 1)
        color = spot_colors[i % len(spot_colors)]
        for c_dim in range(3):
            rgb[:, :, c_dim] += normalized * color[c_dim]

    if channel_nucleus is not None:
        mip_nuc = np.max(image_TZYXC[0, :, :, :, channel_nucleus],
                         axis=0).astype(np.float64)
        vmax_nuc = np.percentile(mip_nuc, max_percentile)
        vmax_nuc = max(vmax_nuc, 1)
        normalized_nuc = np.clip(mip_nuc / vmax_nuc, 0, 1)
        rgb[:, :, 2] += normalized_nuc  # Blue channel

    rgb = np.clip(rgb, 0, 1)

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    try:
        ax.imshow(rgb)

        # Draw mask contours and cell ID labels
        if mask_cytosol is not None:
            cyto_labels = np.unique(mask_cytosol)
            cyto_labels = cyto_labels[cyto_labels != 0]
            if len(cyto_labels) > 25:
                cb = find_boundaries(mask_cytosol, mode='inner', background=0)
                cyto_rgba = np.zeros((*mask_cytosol.shape, 4), dtype=np.float32)
                cyto_rgba[cb] = (1.0, 0.0, 1.0, 0.7)
                ax.imshow(cyto_rgba)
            else:
                for lbl in cyto_labels:
                    ax.contour(mask_cytosol == lbl, levels=[0.5],
                               colors='magenta', linewidths=0.6, alpha=0.7)
        if mask_nucleus is not None:
            nuc_labels = np.unique(mask_nucleus)
            nuc_labels = nuc_labels[nuc_labels != 0]
            if len(nuc_labels) > 25:
                nb = find_boundaries(mask_nucleus, mode='inner', background=0)
                nuc_rgba = np.zeros((*mask_nucleus.shape, 4), dtype=np.float32)
                nuc_rgba[nb] = (0.0, 0.0, 1.0, 0.7)
                ax.imshow(nuc_rgba)
                centers = center_of_mass(mask_nucleus > 0, labels=mask_nucleus, index=nuc_labels)
                for lbl, (y, x) in zip(nuc_labels, centers):
                    if not (np.isfinite(y) and np.isfinite(x)):
                        continue
                    cell_id = int(lbl - 1)
                    ax.text(x, y - 15, str(cell_id), color='white', fontsize=9,
                            fontweight='bold', ha='center', va='center',
                            bbox=dict(facecolor='black', alpha=0.5,
                                      edgecolor='none', pad=1))
            else:
                for prop in regionprops(mask_nucleus):
                    lbl = prop.label
                    ax.contour(mask_nucleus == lbl, levels=[0.5],
                               colors='blue', linewidths=0.6, alpha=0.7)
                    # Cell ID label at nucleus centroid
                    y, x = prop.centroid
                    cell_id = int(lbl - 1)
                    ax.text(x, y - 15, str(cell_id), color='white', fontsize=9,
                            fontweight='bold', ha='center', va='center',
                            bbox=dict(facecolor='black', alpha=0.5,
                                      edgecolor='none', pad=1))

        if pixel_size_um is not None and ScaleBar is not None:
            sb = ScaleBar(pixel_size_um, units='um',
                          length_fraction=0.15, location='lower right',
                          box_color='k', color='w',
                          font_properties={'size': 12})
            ax.add_artist(sb)

        ax.set_title('Field of View - All Channels', fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(str(save_path), dpi=200, bbox_inches='tight')
    finally:
        plt.close(fig)


def _render_per_image_channel_boxplot(
    df_all_cells,
    channels_spots,
    save_path,
    value_extractor,
    value_col,
    title_suffix,
    ylabel,
):
    """Render publication-styled box/whisker + swarm plots per image and channel."""
    if df_all_cells.empty:
        return

    sns.set_style('ticks')
    image_names = sorted(df_all_cells['image_name'].unique())
    n_images = len(image_names)
    fig_w = max(4.0, min(3.0 * n_images, 14.0))
    fig, axes = plt.subplots(1, len(channels_spots),
                             figsize=(fig_w * len(channels_spots), 6),
                             facecolor='white', squeeze=False)
    try:
        axes = axes[0]

        for i, ch in enumerate(channels_spots):
            df_plot = value_extractor(df_all_cells, ch)
            if df_plot is None:
                continue

            ax = axes[i]
            ax.set_facecolor('white')

            sns.boxplot(
                x='Image', y=value_col, data=df_plot,
                order=image_names, ax=ax,
                showfliers=False, width=0.35, whis=[5, 95],
                boxprops={'facecolor': 'white', 'edgecolor': 'black'},
                medianprops={'color': 'red', 'linewidth': 2},
                whiskerprops={'color': 'black', 'linewidth': 1.5},
                capprops={'color': 'black', 'linewidth': 1.5},
                linewidth=1.5,
            )
            sns.swarmplot(
                x='Image', y=value_col, data=df_plot,
                order=image_names, ax=ax,
                color='black', size=4,
            )

            ax.set_title(f'Channel {ch} - {title_suffix}',
                         fontsize=14, fontname='Arial', color='black')
            ax.set_xlabel('Image', fontsize=14, fontname='Arial', color='black')
            ax.set_ylabel(ylabel, fontsize=14, fontname='Arial', color='black')
            ax.tick_params(axis='x', rotation=45, labelsize=12, colors='black',
                           width=2, length=6)
            ax.tick_params(axis='y', labelsize=12, colors='black', width=2, length=6)
            for lbl in ax.get_xticklabels():
                lbl.set_fontname('Arial')
                lbl.set_ha('right')
            for lbl in ax.get_yticklabels():
                lbl.set_fontname('Arial')
            for spine in ax.spines.values():
                spine.set_linewidth(2.0)
                spine.set_color('black')

            # Print mean +/- SEM per image to stdout
            print(f'\n  Channel {ch} {title_suffix}:')
            for name in image_names:
                vals = df_plot.loc[df_plot['Image'] == name, value_col].dropna().values
                if len(vals) == 0:
                    continue
                mean = vals.mean()
                sem = vals.std(ddof=1) / (len(vals) ** 0.5) if len(vals) > 1 else 0.0
                print(f'    {name}: {mean:.1f} +/- {sem:.2f}  (n={len(vals)})')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    finally:
        plt.close(fig)


def render_spots_per_cell_boxplot(df_all_cells, channels_spots, save_path):
    """Box/whisker + swarm plot of spots per cell, one box per image, per channel.

    White-face boxplot with red median line, black whiskers/caps, and a
    swarm overlay of individual cell counts. Prints mean +/- SEM per image
    to stdout for quick inspection. Styled after publication-quality figures
    (Arial font, thick spines, whis=[5, 95]).
    """
    def _extract(df, ch):
        col = f'total_spots_ch_{ch}'
        if col not in df.columns:
            return None
        return df[['image_name', col]].rename(
            columns={col: 'spots', 'image_name': 'Image'}
        )

    _render_per_image_channel_boxplot(
        df_all_cells, channels_spots, save_path,
        value_extractor=_extract, value_col='spots',
        title_suffix='spots per cell', ylabel='Spots per cell',
    )


def render_batch_summary_plot(df_all_cells, channels_spots, save_path):
    """Box/whisker + swarm plot of total mRNA per cell across images.

    Uses mrna_in_nuc + mrna_in_cyto as the y-axis value (total mRNA per cell,
    including cluster-size contributions). Delegates to the same publication-
    quality styling as render_spots_per_cell_boxplot.
    """
    def _extract(df, ch):
        col_nuc = f'mrna_in_nuc_ch_{ch}'
        col_cyto = f'mrna_in_cyto_ch_{ch}'
        if col_nuc not in df.columns:
            return None
        df_plot = df[['image_name']].copy()
        df_plot['mRNA'] = df[col_nuc] + df[col_cyto]
        return df_plot.rename(columns={'image_name': 'Image'})

    _render_per_image_channel_boxplot(
        df_all_cells, channels_spots, save_path,
        value_extractor=_extract, value_col='mRNA',
        title_suffix='mRNA per cell', ylabel='mRNA per cell',
    )


# =============================================================================
# Metadata
# =============================================================================

def write_metadata(txt_path, json_path, params, processed, rejected,
                    thresholds_per_image, detector_thresholds_per_image=None):
    """Write human-readable txt metadata and strict RFC 8259 JSON metadata."""
    def _sanitize_json(val):
        if isinstance(val, Path):
            return str(val)
        if isinstance(val, dict):
            return {str(k): _sanitize_json(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_sanitize_json(v) for v in val]
        if isinstance(val, np.ndarray):
            return _sanitize_json(val.tolist())
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, (np.floating, float)):
            fv = float(val)
            return fv if math.isfinite(fv) else None
        return val

    meta = _sanitize_json({
        'computer_user_name': computer_user_name,
        'timestamp': str(pd.Timestamp.now().round('s')),
        'processed_images': [str(n) for n in processed],
        'rejected_images': [{'name': str(r['name']), 'error': str(r['error'])}
                            for r in rejected],
        'thresholds_used_per_image': thresholds_per_image,
        'thresholds_raw_equiv_per_image': thresholds_per_image,
        'thresholds_detector_log_per_image': detector_thresholds_per_image or {},
        'parameters': dict(params),
    })
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, allow_nan=False)

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("MicroLive multi-cell spot detection - metadata\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(f"User      : {meta['computer_user_name']}\n")
        f.write(f"Timestamp : {meta['timestamp']}\n\n")
        f.write("Parameters\n----------\n")
        max_key = max((len(k) for k in meta['parameters']), default=0)
        for k, v in meta['parameters'].items():
            f.write(f"{k.ljust(max_key)} : {v}\n")
        f.write(f"\nProcessed images ({len(processed)})\n{'-' * 18}\n")
        for i, name in enumerate(processed, 1):
            thr = meta['thresholds_raw_equiv_per_image'].get(str(name), 'n/a')
            thr_log = meta['thresholds_detector_log_per_image'].get(str(name), 'n/a')
            f.write(f"{i:>3}. {name}   (raw_equiv: {thr}, detector_log: {thr_log})\n")
        if rejected:
            f.write(f"\nRejected images ({len(rejected)})\n{'-' * 17}\n")
            for r in rejected:
                f.write(f"  - {r['name']} : {r['error']}\n")


# =============================================================================
# PDF report
# =============================================================================

def build_pdf_report(pdf_path, per_image_png_paths, per_image_labels,
                      summary_png_path,
                      per_image_extra_pages=None,
                      per_image_cell_dirs=None,
                      overview_pages=None):
    """Concatenate per-image overlays, galleries, and per-cell crops into a PDF.

    For each image, the spot overlay, raw-channels, and threshold-selection
    plots are composed onto a **single A4 page** (three panels stacked
    vertically).  Gallery pages are added as separate full pages afterwards.

    Args:
        pdf_path: output PDF file path.
        per_image_png_paths: list of paths to per-image spot overlay PNGs.
        per_image_labels: list of labels (image names) for each image.
        summary_png_path: batch summary PNG (first page).
        per_image_extra_pages: optional list of lists.  Each inner list
            contains (label, path) tuples.  Labels containing
            ``'Raw channels'`` or ``'Threshold'`` are composed onto the
            overview page; everything else gets its own page.
        per_image_cell_dirs: optional list of paths (unused, kept for compat).
        overview_pages: optional list of (label, path) tuples for batch-level
            summary pages added at the start of the PDF.
    """
    if FPDF is None:
        warnings.warn(
            "fpdf not installed; skipping PDF report. Install with: pip install fpdf2"
        )
        return

    # A4 portrait constants (mm)
    MARGIN_X = 10
    USABLE_W = 190            # 210 - 2*10
    FULL_PAGE_H = 260         # max image height for a full-page image

    def _fit_image(png_path, max_w, max_h):
        """Return (w_mm, h_mm) that fits *png_path* within the box."""
        with Image.open(png_path) as img:
            aspect = img.size[1] / img.size[0]
        w = max_w
        h = int(aspect * w)
        if h > max_h:
            h = max_h
            w = int(h / aspect)
        return w, h

    def _add_full_page(pdf, title, png_path):
        """Add a single image on its own A4 portrait page."""
        if not Path(png_path).exists():
            return
        pdf.add_page()
        safe = str(title).encode('latin-1', errors='replace').decode('latin-1')
        pdf.set_font('Arial', 'B', 10)
        pdf.cell(0, 8, safe, 0, 1, 'L')
        w, h = _fit_image(png_path, USABLE_W, FULL_PAGE_H)
        pdf.image(str(png_path), x=MARGIN_X, y=20, w=w, h=h)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=False)
    pdf.set_font('Arial', size=10)

    # Batch-level overview pages
    if overview_pages is not None:
        for ov_label, ov_path in overview_pages:
            _add_full_page(pdf, f'Summary -- {ov_label}', ov_path)
    elif summary_png_path is not None:
        _add_full_page(pdf, 'Summary -- Spot Counts', summary_png_path)

    # Per-image sections
    n_images = len(per_image_png_paths)
    for idx in range(n_images):
        label = per_image_labels[idx]
        overlay_path = Path(per_image_png_paths[idx])

        # Separate extra pages into "compose" items and "standalone" items
        raw_ch_path = None
        threshold_path = None
        gallery_pages = []

        if per_image_extra_pages is not None and idx < len(per_image_extra_pages):
            for extra_label, extra_path in per_image_extra_pages[idx]:
                ep = Path(extra_path)
                if not ep.exists():
                    continue
                lbl_lower = str(extra_label).lower()
                if 'raw channel' in lbl_lower:
                    raw_ch_path = ep
                elif 'threshold' in lbl_lower:
                    # Take the first threshold plot for the overview page
                    if threshold_path is None:
                        threshold_path = ep
                else:
                    gallery_pages.append((extra_label, ep))

        # --- Composite page: overlay + raw channels + threshold ---
        pdf.add_page()
        safe_label = str(label).encode('latin-1', errors='replace').decode('latin-1')
        pdf.set_font('Arial', 'B', 11)
        pdf.set_xy(MARGIN_X, 5)
        pdf.cell(0, 7, safe_label, 0, 1, 'L')

        # Panel heights: divide the remaining space (~280mm) among panels
        # Top panel: spot overlay (~110mm), Mid: raw channels (~85mm),
        # Bottom: threshold (~85mm)
        PANEL_TOP_H = 105
        PANEL_MID_H = 82
        PANEL_BOT_H = 82
        Y_TOP = 14
        Y_MID = Y_TOP + PANEL_TOP_H + 3
        Y_BOT = Y_MID + PANEL_MID_H + 3

        # 1. Spot overlay (top)
        if overlay_path.exists():
            pdf.set_font('Arial', '', 8)
            pdf.set_xy(MARGIN_X, Y_TOP)
            pdf.cell(0, 5, 'Spot overlay', 0, 1, 'L')
            w, h = _fit_image(overlay_path, USABLE_W, PANEL_TOP_H - 6)
            pdf.image(str(overlay_path), x=MARGIN_X, y=Y_TOP + 5, w=w, h=h)

        # 2. Raw channels (middle)
        if raw_ch_path is not None:
            pdf.set_font('Arial', '', 8)
            pdf.set_xy(MARGIN_X, Y_MID)
            pdf.cell(0, 5, 'Raw channels', 0, 1, 'L')
            w, h = _fit_image(raw_ch_path, USABLE_W, PANEL_MID_H - 6)
            pdf.image(str(raw_ch_path), x=MARGIN_X, y=Y_MID + 5, w=w, h=h)

        # 3. Threshold selection (bottom)
        if threshold_path is not None:
            pdf.set_font('Arial', '', 8)
            pdf.set_xy(MARGIN_X, Y_BOT)
            pdf.cell(0, 5, 'Threshold selection', 0, 1, 'L')
            w, h = _fit_image(threshold_path, USABLE_W, PANEL_BOT_H - 6)
            pdf.image(str(threshold_path), x=MARGIN_X, y=Y_BOT + 5, w=w, h=h)

        # --- Gallery pages (each gets its own page) ---
        for gal_label, gal_path in gallery_pages:
            _add_full_page(pdf, f'{label} -- {gal_label}', gal_path)

    pdf.output(str(pdf_path))


# =============================================================================
# Public entry point
# =============================================================================

def pipeline_multicell_spot_detection(
    data_path,
    channels_spots,
    results_folder_path=None,
    input_axis_order=None,
    pixel_size_xy_nm=None,
    voxel_size_z_nm=None,
    time_interval_sec=DEFAULT_TIME_INTERVAL_SEC,
    channel_cytosol=None,
    channel_nucleus=None,
    channel_names=None,
    diameter_cytosol=120,
    diameter_nucleus=60,
    model_cyto_segmentation='cyto3',
    model_nuc_segmentation='nuclei',
    pretrained_model_cyto=None,
    pretrained_model_nuc=None,
    remove_cells_touching_border=True,
    min_cell_area_px=500,
    yx_spot_size_in_px=DEFAULT_YX_SPOT_SIZE_PX,
    z_spot_size_in_px=DEFAULT_Z_SPOT_SIZE_PX,
    cluster_radius_nm=DEFAULT_CLUSTER_RADIUS_NM,
    maximum_spots_cluster=None,
    threshold_for_spot_detection=None,
    use_maximum_projection=False,
    use_log_filter_for_spot_detection=True,
    max_spots_for_threshold=DEFAULT_MAX_SPOTS_FOR_THRESHOLD,
    threshold_sensitivity=1.0,
    threshold_method='elbow',
    decompose_dense_regions=False,
    decompose_alpha=0.3,
    decompose_beta=2,
    decompose_gamma=5,
    min_spots_per_cluster=2,
    save_masks=True,
    save_per_cell_crops=False,
    crop_padding_px=10,
    crop_mode='max_proj',
    visualization_z_slice=None,
    save_pdf_report=True,
    save_individual_images=False,
    list_images_to_process=None,
    continue_on_error=True,
    show_plot=False,
    preloaded_masks=None,
    fast_gaussian_fit=False,
    snr_method='disk_doughnut',
):
    """Run multi-cell spot detection and quantification on one or more images.

    Args:
        data_path: Path to a .tif/.tiff, .lif, .czi, or a directory containing
            any mix of these formats.
        channels_spots: List[int] of channel indices to detect spots in.
        results_folder_path: Output folder. Defaults to sibling folder of input
            named ``results_multicell_<input_stem>``.
        input_axis_order: Axis order for TIFF inputs (e.g. ['Z','Y','X','C']).
            Ignored for LIF and CZI (axis order is read from file metadata).
        pixel_size_xy_nm: XY pixel size in nm. Overrides LIF/CZI metadata when
            set explicitly. For plain TIFFs without OME metadata, defaults to 160 nm
            when omitted; LIF/CZI scenes require valid embedded calibration unless
            explicitly overridden.
        voxel_size_z_nm: Z voxel size in nm. Overrides LIF/CZI metadata when set
            explicitly; defaults to 500 nm for plain TIFFs without OME metadata.
        time_interval_sec: Time between frames (saved in metadata). Defaults to 1.0.
        channel_cytosol: Channel index for cytosol segmentation, or None.
        channel_nucleus: Channel index for nucleus segmentation, or None.
        channel_names: Optional list[str] of channel labels for plots.
        diameter_cytosol: Expected cytosol diameter in pixels. Defaults to 120.
        diameter_nucleus: Expected nucleus diameter in pixels. Defaults to 60.
        model_cyto_segmentation: Cellpose model name. Defaults to 'cyto3'.
        model_nuc_segmentation: Cellpose nucleus model. Defaults to 'nuclei'.
        pretrained_model_cyto: Path to custom Cellpose model. Defaults to None.
        pretrained_model_nuc: Path to custom nucleus model. Defaults to None.
        remove_cells_touching_border: Drop cells touching image edge. Defaults to True.
        min_cell_area_px: Drop cells smaller than this area. Defaults to 500.
        yx_spot_size_in_px: Expected XY spot diameter (pixels). Defaults to 5.
        z_spot_size_in_px: Expected Z spot diameter (pixels). Defaults to 3.
        cluster_radius_nm: DBSCAN cluster radius in nm. Defaults to 500.
        maximum_spots_cluster: If set, drop clusters with more spots than this.
            Defaults to None (keep all).
        threshold_for_spot_detection: Detection threshold. Accepts:
            - None: auto-detect per channel
            - scalar (int/float): broadcast to all spot channels
            - list: one entry per channel in ``channels_spots`` (None entries auto-detect)
        use_maximum_projection: Use 2D Z-max-projection for detection. Defaults to False.
        use_log_filter_for_spot_detection: Apply LoG filter. Defaults to True.
        max_spots_for_threshold: Cap used during auto-threshold. Defaults to 100000.
        threshold_sensitivity: Multiplier applied to auto-detected thresholds.
            Values < 1.0 lower the threshold (more spots); > 1.0 raises it
            (fewer spots). Only affects auto-detected channels; user-supplied
            numeric thresholds are never scaled. Defaults to 1.0.
        threshold_method: Algorithm for auto-threshold computation. Options:
            - ``'elbow'`` (default): derivative-valley method. Conservative;
              works well for live-cell data with sparse spots.
            - ``'kneedle'``: Kneedle algorithm. More sensitive; finds the
              true knee of the spots-vs-threshold curve. Recommended for
              FISH data with dense spot populations.
        save_masks: Save segmentation masks as TIFFs. Defaults to True.
        save_per_cell_crops: Save per-cell crop PNGs to disk. Per-cell crops
            are always rendered for the PDF report regardless of this setting.
            Defaults to False.
        crop_padding_px: Padding (pixels) around each cell's bbox. Defaults to 10.
        crop_mode: 'max_proj' or 'z_slice'. Defaults to 'max_proj'.
        visualization_z_slice: Z-slice for spot overlays. None = max projection.
        save_pdf_report: Concatenate per-image overlays into a PDF. Defaults to True.
        save_individual_images: Save intermediate visualization PNGs to disk
            (raw_channels, segmentation, spots_overlay, gallery, fov_overview).
            When False (default), these are rendered to a temporary directory
            for PDF embedding only, then cleaned up. Set True to restore the
            legacy behavior of writing all PNGs to per-image subfolders.
        list_images_to_process: Names or indices to process. None = all.
        continue_on_error: Skip failing images and keep going. Defaults to True.
        show_plot: Display plots interactively (notebook use). Defaults to False.

    Returns:
        tuple:
            - df_all_spots (pd.DataFrame): long-format spot table across all images.
            - df_all_cells (pd.DataFrame): per-cell summary across all images.
            - run_summary (dict): contains 'results_folder', 'processed',
              'rejected', 'n_images', 'n_cells', 'n_spots', 'elapsed_sec'.
    """
    t0 = time.time()

    # --- Normalize inputs ---
    data_path = Path(data_path).expanduser()
    channels_spots = list(channels_spots)
    if len(channels_spots) == 0:
        raise ValueError("channels_spots must be a non-empty list of channel indices.")

    thresholds = normalize_thresholds(threshold_for_spot_detection,
                                       len(channels_spots))

    if results_folder_path is None:
        stem = data_path.stem if data_path.is_file() else data_path.name
        results_folder_path = data_path.parent / f"results_multicell_{stem}"
    results_folder_path = Path(results_folder_path).expanduser()
    results_folder_path.mkdir(parents=True, exist_ok=True)

    # Temporary directory for intermediate PNGs used by the PDF builder.
    # Cleaned up at the end of the function.
    tmp_dir = Path(tempfile.mkdtemp(prefix='fish_pipeline_'))
    try:

        # --- Load images (with per-scene voxel sizes when available) ---
        explicit_xy = pixel_size_xy_nm is not None
        explicit_z = voxel_size_z_nm is not None
        eff_xy_nm = float(pixel_size_xy_nm) if explicit_xy else float(DEFAULT_PIXEL_SIZE_XY_NM)
        eff_z_nm = float(voxel_size_z_nm) if explicit_z else float(DEFAULT_VOXEL_SIZE_Z_NM)
        (
            list_images,
            list_names,
            pixel_xy_nm,
            voxel_z_nm,
            lif_channel_names,
            list_voxels_per_image,
        ) = load_images_with_voxels(
            data_path, input_axis_order, eff_xy_nm, eff_z_nm,
            explicit_xy=explicit_xy, explicit_z=explicit_z,
            require_z=(not use_maximum_projection),
        )
        if channel_names is None:
            channel_names = lif_channel_names

        if explicit_xy:
            pixel_xy_nm = eff_xy_nm
        if explicit_z:
            voxel_z_nm = eff_z_nm
        list_voxels_per_image = [
            [
                float(eff_z_nm if explicit_z else sc_v[0]),
                float(eff_xy_nm if explicit_xy else sc_v[1]),
            ]
            for sc_v in list_voxels_per_image
        ]

        # --- Filter image list if requested ---
        if list_images_to_process is not None:
            keep = []
            for i, name in enumerate(list_names):
                if i in list_images_to_process or name in list_images_to_process:
                    keep.append(i)
            list_images = [list_images[i] for i in keep]
            list_names = [list_names[i] for i in keep]
            list_voxels_per_image = [list_voxels_per_image[i] for i in keep]

        # --- Validate channel indices ---
        if list_images:
            n_channels = list_images[0].shape[-1]
            for ch in channels_spots:
                if not 0 <= ch < n_channels:
                    raise ValueError(
                        f"channels_spots contains {ch}, but image has {n_channels} channels."
                    )
            for label, ch in [('channel_cytosol', channel_cytosol),
                              ('channel_nucleus', channel_nucleus)]:
                if ch is not None and not 0 <= ch < n_channels:
                    raise ValueError(
                        f"{label}={ch} is out of range for image with {n_channels} channels."
                    )

        # --- Iterate ---
        all_spots_df = []
        all_cells_df = []
        overlay_paths = []
        overlay_labels = []
        extra_pages_per_image = []
        cell_dirs_per_image = []
        processed = []
        rejected = []
        thresholds_per_image = {}
        detector_thresholds_per_image = {}

        for idx, (image_TZYXC, name, scene_voxels) in enumerate(zip(list_images, list_names, list_voxels_per_image)):
            _, scene_pixel_xy_nm = float(scene_voxels[0]), float(scene_voxels[1])
            safe_dir_name = sanitize_name(name)
            image_dir = results_folder_path / 'images' / safe_dir_name
            image_dir.mkdir(parents=True, exist_ok=True)
            tmp_image_dir = tmp_dir / safe_dir_name
            tmp_image_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{idx + 1}/{len(list_images)}] Processing {name} "
                  f"(shape={image_TZYXC.shape})")

            try:
                # --- Segment (or use preloaded masks) ---
                if (preloaded_masks is not None
                        and name in preloaded_masks):
                    mask_nuc, mask_cyto = preloaded_masks[name]
                    # Build mask_cyto as the primary mask (pipeline convention)
                    if mask_cyto is None:
                        mask_cyto = mask_nuc
                        mask_cno = None
                    elif mask_nuc is not None:
                        mask_cno = np.where((mask_cyto > 0) & (mask_nuc == 0), mask_cyto, 0).astype(mask_cyto.dtype)
                    else:
                        mask_cno = None
                    n_cells = int(np.max(mask_cyto)) if mask_cyto is not None else 0
                    print(f"    segmentation: loaded cached masks "
                          f"({n_cells} cells)")
                else:
                    mask_cyto, mask_nuc, mask_cno = segment_cells(
                        image_TZYXC[0], channel_cytosol, channel_nucleus,
                        diameter_cytosol, diameter_nucleus,
                        model_cyto_segmentation, model_nuc_segmentation,
                        pretrained_model_cyto, pretrained_model_nuc,
                        remove_cells_touching_border, min_cell_area_px,
                    )
                    n_cells = int(np.max(mask_cyto)) if mask_cyto is not None else 0
                    print(f"    segmentation: {n_cells} cells")

                # --- Visualize inputs and segmentation (to temp dir) ---
                render_raw_channels(image_TZYXC, channel_names,
                                     tmp_image_dir / 'raw_channels.png')
                render_segmentation(image_TZYXC, mask_cyto, mask_nuc, mask_cno,
                                     channel_cytosol, channel_nucleus,
                                     tmp_image_dir / 'segmentation.png')

                if save_masks and mask_cyto is not None:
                    tifffile.imwrite(str(image_dir / 'mask_cytosol.tif'),
                                     mask_cyto.astype(np.uint16))
                if save_masks and mask_nuc is not None:
                    tifffile.imwrite(str(image_dir / 'mask_nucleus.tif'),
                                     mask_nuc.astype(np.uint16))

                if n_cells == 0:
                    rejected.append({'name': name,
                                     'error': 'Segmentation produced 0 cells.'})
                    continue

                # --- Resolve thresholds for this image ---
                # Any ``None`` entries in ``thresholds`` are computed per image via
                # the elbow picker; numeric entries are used as-is. Resolving
                # here (not inside ``detect_and_quantify``) keeps the concrete
                # value available for logging and metadata.
                resolved_thresholds, reference_thresholds = resolve_thresholds(
                    image_TZYXC, channels_spots, thresholds,
                    yx_spot_size_in_px, z_spot_size_in_px, scene_voxels,
                    max_spots_for_threshold,
                    save_plot_prefix=(tmp_image_dir / 'threshold_elbow')
                    if any(t is None for t in thresholds) else None,
                    threshold_sensitivity=threshold_sensitivity,
                    threshold_method=threshold_method,
                    mask_cytosol=mask_cyto,
                    use_maximum_projection=use_maximum_projection,
                    use_log_filter_for_spot_detection=use_log_filter_for_spot_detection,
                    return_reference_thresholds=True,
                )
                thresholds_per_image[str(name)] = [float(t) for t in resolved_thresholds]
                print(f"    thresholds (raw-equiv): "
                      f"{dict(zip(channels_spots, resolved_thresholds))}")

                # --- Detect + quantify ---
                df_spots, df_cells, _thr_echo = detect_and_quantify(
                    image_TZYXC, mask_cyto, mask_nuc, mask_cno,
                    channels_spots, channel_cytosol, channel_nucleus,
                    scene_voxels, yx_spot_size_in_px, z_spot_size_in_px,
                    cluster_radius_nm, maximum_spots_cluster,
                    resolved_thresholds, use_maximum_projection,
                    use_log_filter_for_spot_detection,
                    image_counter=idx,
                    decompose_dense_regions=decompose_dense_regions,
                    decompose_alpha=decompose_alpha,
                    decompose_beta=decompose_beta,
                    decompose_gamma=decompose_gamma,
                    min_spots_per_cluster=min_spots_per_cluster,
                    reference_threshold=reference_thresholds,
                    fast_gaussian_fit=fast_gaussian_fit,
                    snr_method=snr_method,
                )
                detector_thresholds_per_image[str(name)] = [
                    float(t) if t is not None else None for t in (_thr_echo or [])
                ]
                print(f"    detected {len(df_spots)} spots "
                      f"across {len(df_cells)} cells")

                if not df_spots.empty:
                    df_spots.insert(0, 'image_name', name)
                    df_spots.to_csv(image_dir / 'spots.csv', index=False)
                    all_spots_df.append(df_spots)
                if not df_cells.empty:
                    df_cells.insert(0, 'image_name', name)
                    df_cells.to_csv(image_dir / 'cells.csv', index=False)
                    all_cells_df.append(df_cells)

                # --- Render overlays (to temp dir) ---
                overlay_path = tmp_image_dir / 'spots_overlay.png'
                render_spots_overlay(image_TZYXC, df_spots, mask_cyto, mask_nuc,
                                      channels_spots, overlay_path,
                                      visualization_z_slice=visualization_z_slice)
                overlay_paths.append(overlay_path)
                overlay_labels.append(name)

                # --- Per-cell crops and galleries (to temp dir) ---
                image_extra_pages = []
                image_cell_dir = None
                pixel_size_um = scene_pixel_xy_nm / 1000.0

                # Render per-cell crops only when explicitly requested
                if save_per_cell_crops:
                    disk_cell_dir = image_dir / 'per_cell'
                    render_per_cell_crops(
                        image_TZYXC, df_spots, mask_cyto, mask_nuc,
                        channels_spots, disk_cell_dir,
                        crop_padding_px=crop_padding_px, crop_mode=crop_mode,
                        pixel_size_um=pixel_size_um,
                    )
                    image_cell_dir = disk_cell_dir

                gallery_path = tmp_image_dir / 'all_cells_gallery.png'
                render_all_cells_gallery(
                    image_TZYXC, df_spots, mask_cyto, mask_nuc,
                    channels_spots, gallery_path,
                    crop_padding_px=crop_padding_px, crop_mode=crop_mode,
                    pixel_size_um=pixel_size_um,
                )

                fov_path = tmp_image_dir / 'fov_overview.png'
                render_fov_overview(
                    image_TZYXC, mask_cyto, mask_nuc,
                    channel_nucleus, channels_spots,
                    fov_path, pixel_size_um=pixel_size_um,
                )

                # Build PDF extra pages: raw channels first, then gallery pages
                # (segmentation and FOV overview are excluded from PDF)
                image_extra_pages.append(('Raw channels', tmp_image_dir / 'raw_channels.png'))
                # Gallery pages: each page contains up to 4 cell-rows
                gallery_pages = sorted(
                    tmp_image_dir.glob('gallery_page_*.png'),
                    key=lambda p: int(m.group(1)) if (m := re.search(r'(\d+)$', p.stem)) else 0,
                )
                for gp in gallery_pages:
                    page_num = gp.stem.replace('gallery_page_', '')
                    image_extra_pages.append(
                        (f'All cells gallery (page {page_num})', gp))
                threshold_pngs = sorted(tmp_image_dir.glob('threshold_*.png'))
                for thr_png in threshold_pngs:
                    image_extra_pages.append(('Threshold selection', thr_png))

                # Optionally copy all intermediate PNGs to permanent disk location
                if save_individual_images:
                    shutil.copytree(tmp_image_dir, image_dir,
                                    dirs_exist_ok=True)

                extra_pages_per_image.append(image_extra_pages)
                cell_dirs_per_image.append(image_cell_dir)

                processed.append(name)

            except Exception as exc:
                tb = traceback.format_exc()
                print(f"    ERROR: {exc}")
                rejected.append({'name': name, 'error': f"{exc}\n{tb}"})
                if not continue_on_error:
                    raise

        # --- Aggregate + summary plot ---
        valid_spots = [df for df in all_spots_df if not df.empty]
        valid_cells = [df for df in all_cells_df if not df.empty]
        df_all_spots = (pd.concat(valid_spots, ignore_index=True)
                        if valid_spots else pd.DataFrame())
        df_all_cells = (pd.concat(valid_cells, ignore_index=True)
                        if valid_cells else pd.DataFrame())

        if not df_all_spots.empty:
            df_all_spots.to_csv(results_folder_path / 'summary_spots.csv', index=False)
        if not df_all_cells.empty:
            df_all_cells.to_csv(results_folder_path / 'summary_cells.csv', index=False)

        summary_png = tmp_dir / 'summary_spot_counts.png'
        render_batch_summary_plot(df_all_cells, channels_spots, summary_png)

        boxplot_png = tmp_dir / 'summary_spots_per_cell_boxplot.png'
        render_spots_per_cell_boxplot(df_all_cells, channels_spots, boxplot_png)

        if save_individual_images:
            for png in [summary_png, boxplot_png]:
                if png.exists():
                    shutil.copy2(png, results_folder_path / png.name)

        # --- Metadata ---
        params = dict(
            data_path=str(data_path),
            results_folder_path=str(results_folder_path),
            input_axis_order=input_axis_order,
            pixel_size_xy_nm=pixel_xy_nm,
            voxel_size_z_nm=voxel_z_nm,
            time_interval_sec=time_interval_sec,
            channels_spots=channels_spots,
            channel_cytosol=channel_cytosol,
            channel_nucleus=channel_nucleus,
            channel_names=list(channel_names) if channel_names is not None else None,
            diameter_cytosol=diameter_cytosol,
            diameter_nucleus=diameter_nucleus,
            model_cyto_segmentation=model_cyto_segmentation,
            model_nuc_segmentation=model_nuc_segmentation,
            pretrained_model_cyto=str(pretrained_model_cyto) if pretrained_model_cyto else None,
            pretrained_model_nuc=str(pretrained_model_nuc) if pretrained_model_nuc else None,
            remove_cells_touching_border=remove_cells_touching_border,
            min_cell_area_px=min_cell_area_px,
            yx_spot_size_in_px=yx_spot_size_in_px,
            z_spot_size_in_px=z_spot_size_in_px,
            cluster_radius_nm=cluster_radius_nm,
            maximum_spots_cluster=maximum_spots_cluster,
            threshold_for_spot_detection=threshold_for_spot_detection,
            use_maximum_projection=use_maximum_projection,
            use_log_filter_for_spot_detection=use_log_filter_for_spot_detection,
            max_spots_for_threshold=max_spots_for_threshold,
            threshold_sensitivity=threshold_sensitivity,
            threshold_method=threshold_method,
            fast_gaussian_fit=fast_gaussian_fit,
            snr_method=snr_method,
            decompose_dense_regions=decompose_dense_regions,
            decompose_alpha=decompose_alpha,
            decompose_beta=decompose_beta,
            decompose_gamma=decompose_gamma,
            min_spots_per_cluster=min_spots_per_cluster,
            save_masks=save_masks,
            save_per_cell_crops=save_per_cell_crops,
            save_individual_images=save_individual_images,
            crop_padding_px=crop_padding_px,
            crop_mode=crop_mode,
            visualization_z_slice=visualization_z_slice,
        )
        write_metadata(
            results_folder_path / 'metadata.txt',
            results_folder_path / 'metadata.json',
            params, processed, rejected, thresholds_per_image,
            detector_thresholds_per_image=detector_thresholds_per_image,
        )

        # --- PDF report ---
        if save_pdf_report and overlay_paths:
            overview_pages = [
                (lbl, p)
                for lbl, p in [('Spot Counts', summary_png), ('Spots per Cell', boxplot_png)]
                if p.exists()
            ]
            build_pdf_report(
                results_folder_path / 'summary_report.pdf',
                overlay_paths, overlay_labels, summary_png,
                per_image_extra_pages=extra_pages_per_image,
                per_image_cell_dirs=cell_dirs_per_image,
                overview_pages=overview_pages,
            )

        # Real spots have ``spot_id >= 0``; the engine injects rows with
        # ``spot_id = -1`` as placeholders for cells that contain no spots so the
        # cell stays in the table. Count only real spots.
        if not df_all_spots.empty and 'spot_id' in df_all_spots.columns:
            n_spots = int((df_all_spots['spot_id'] >= 0).sum())
        else:
            n_spots = 0

        elapsed = time.time() - t0
        run_summary = {
            'results_folder': str(results_folder_path),
            'processed': processed,
            'rejected': rejected,
            'n_images': len(processed),
            'n_cells': int(len(df_all_cells)),
            'n_spots': n_spots,
            'elapsed_sec': round(elapsed, 2),
            'pixel_xy_nm': float(pixel_xy_nm),
        }

        print(f"\nDone in {elapsed:.1f}s. "
              f"{len(processed)} images processed, {len(rejected)} skipped. "
              f"Results: {results_folder_path}")
    finally:
        # Clean up temporary rendering directory
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return df_all_spots, df_all_cells, run_summary
