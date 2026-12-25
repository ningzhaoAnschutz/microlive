"""Particle tracking pipeline for live-cell microscopy analysis.

This module provides a complete pipeline for automated particle detection,
tracking, and quantification in live-cell microscopy images. It integrates
segmentation, spot detection, trajectory linking, MSD analysis, and
correlation analysis.

The pipeline supports:
    - Leica LIF file format with automatic metadata extraction
    - Multi-channel spot detection and tracking
    - Cell segmentation via Cellpose or watershed
    - Photobleaching correction
    - Mean Squared Displacement (MSD) analysis
    - Auto- and cross-correlation analysis

Example:
    >>> import microlive.microscopy as mi
    >>> from microlive.pipelines import pipeline_particle_tracking
    >>> 
    >>> results = pipeline_particle_tracking(
    ...     data_folder_path=pathlib.Path("experiment.lif"),
    ...     selected_image=0,
    ...     channels_spots=[0],
    ...     channels_cytosol=[1],
    ... )

Authors:
    Luis U. Aguilera, Ning Zhao

License:
    GPL v3
"""
from microlive.imports import *

# =============================================================================
# Constants
# =============================================================================

# Default percentile values for image visualization
DEFAULT_MIN_PERCENTILE = 0.5
DEFAULT_MAX_PERCENTILE = 99.9
DEFAULT_MIN_PERCENTILE_TRACKING = 0.05
DEFAULT_MAX_PERCENTILE_TRACKING = 99.95

# Default quality thresholds
DEFAULT_MINIMAL_SNR = 0.5
DEFAULT_MAX_CROP_PERCENTILE = 99


def pipeline_particle_tracking(
    data_folder_path,
    selected_image,
    channels_spots,
    max_spots_for_threshold=100000,
    show_plot=True,
    channels_cytosol=None,
    channels_nucleus=None,
    memory=1,
    min_length_trajectory=5,
    yx_spot_size_in_px=5,
    z_spot_size_in_px=2,
    maximum_spots_cluster=4,
    cluster_radius_nm=500,
    MINIMAL_SNR=0.5,
    diameter_cytosol=300,
    diameter_nucleus=200,
    segmentation_selection_metric='max_area',
    recalculate_mask=False,
    optimization_segmentation_method='diameter_segmentation',
    pretrained_model_cyto_segmentation=None,
    use_watershed=False,
    list_images_to_process=None,
    max_percentage_empty_data_in_trajectory=0.1,
    particle_detection_threshold=None,
    save_croparray=False,
    apply_photobleaching_correction=False,
    photobleaching_mode='inside_cell',
    use_maximum_projection=False,
    max_lag_for_MSD=30,
    step_size_in_sec=1,
    separate_clusters_and_spots=False,
    maximum_range_search_pixels=10,
    results_folder_path=None,
    calculate_MSD=True,
    calculate_correlations=True,
    link_particles=True,
    fast_gaussian_fit=False,
    snr_method='disk_doughnut',
):
    """Execute the complete particle tracking pipeline on LIF microscopy data.

    This function orchestrates the full analysis workflow: loading images,
    segmentation, spot detection, tracking, and downstream analysis (MSD,
    correlations). It can process a single image or batch process multiple
    images from a LIF file.

    Args:
        data_folder_path: Path to the LIF file or data folder.
        selected_image: Index of the image to process, or None for batch mode.
        channels_spots: List of channel indices for spot detection.
        max_spots_for_threshold: Maximum spots to consider for threshold
            calculation. Defaults to 100000.
        show_plot: Whether to display plots during processing. Defaults to True.
        channels_cytosol: List of channel indices for cytosol segmentation.
            Defaults to None.
        channels_nucleus: List of channel indices for nucleus segmentation.
            Defaults to None.
        memory: Number of frames to remember for trajectory linking.
            Defaults to 1.
        min_length_trajectory: Minimum trajectory length in frames.
            Defaults to 5.
        yx_spot_size_in_px: Expected spot size in XY (pixels). Defaults to 5.
        z_spot_size_in_px: Expected spot size in Z (pixels). Defaults to 2.
        maximum_spots_cluster: Maximum spots per cluster. Defaults to 4.
        cluster_radius_nm: Cluster radius in nanometers. Defaults to 500.
        MINIMAL_SNR: Minimum signal-to-noise ratio for trajectories.
            Defaults to 0.5.
        diameter_cytosol: Expected cytosol diameter for Cellpose (pixels).
            Defaults to 300.
        diameter_nucleus: Expected nucleus diameter for Cellpose (pixels).
            Defaults to 200.
        segmentation_selection_metric: Metric for mask selection
            ('max_area', 'center', etc.). Defaults to 'max_area'.
        recalculate_mask: Force mask recalculation even if cached.
            Defaults to False.
        optimization_segmentation_method: Segmentation optimization method.
            Defaults to 'diameter_segmentation'.
        pretrained_model_cyto_segmentation: Path to pretrained Cellpose model.
            Defaults to None.
        use_watershed: Use watershed instead of Cellpose. Defaults to False.
        list_images_to_process: List of image names to process in batch mode.
            Defaults to None (all images).
        max_percentage_empty_data_in_trajectory: Maximum fraction of NaN values
            allowed in trajectories. Defaults to 0.1.
        particle_detection_threshold: Manual threshold for spot detection.
            Defaults to None (auto-calculate).
        save_croparray: Save crop array visualization. Defaults to False.
        apply_photobleaching_correction: Apply photobleaching correction.
            Defaults to False.
        photobleaching_mode: Mode for photobleaching correction
            ('inside_cell', 'whole_image'). Defaults to 'inside_cell'.
        use_maximum_projection: Use Z maximum projection. Defaults to False.
        max_lag_for_MSD: Maximum lag time for MSD calculation.
            Defaults to 30.
        step_size_in_sec: Time step between frames in seconds.
            Defaults to 1.
        separate_clusters_and_spots: Separate clustered spots during detection.
            Defaults to False.
        maximum_range_search_pixels: Maximum search range for linking (pixels).
            Defaults to 10.
        results_folder_path: Custom path for results. Defaults to None.
        calculate_MSD: Whether to calculate MSD. Defaults to True.
        calculate_correlations: Whether to calculate correlations.
            Defaults to True.
        link_particles: Whether to link detected spots into trajectories.
            If False, performs detection-only. Defaults to True.

    Returns:
        tuple: A tuple containing:
            - final_df (pd.DataFrame): Combined tracking results for all images.
            - list_df (list): List of DataFrames, one per processed image.
            - list_masks (list): List of segmentation masks.
            - list_images_tested (list): List of processed images.
            - list_diffusion_coefficient (list): List of diffusion coefficients.

    Raises:
        FileNotFoundError: If the data_folder_path does not exist.
        ValueError: If channels_spots is empty or invalid.

    Example:
        >>> # Process a single image
        >>> df, dfs, masks, images, D = pipeline_particle_tracking(
        ...     data_folder_path=pathlib.Path("data.lif"),
        ...     selected_image=0,
        ...     channels_spots=[0],
        ...     channels_cytosol=[1],
        ...     min_length_trajectory=10,
        ...     calculate_MSD=True
        ... )
        >>> print(f"Found {len(df)} spots, D = {D[0]:.4f} um²/s")
    """
    # Normalize path inputs (accept str or Path, expand '~')
    data_folder_path = pathlib.Path(data_folder_path).expanduser()
    if results_folder_path is not None:
        results_folder_path = pathlib.Path(results_folder_path).expanduser()

    # Read images and metadata from LIF file
    reader = mi.ReadLif(
        data_folder_path,
        show_metadata=False,
        save_tif=False,
        save_png=False,
        format='TZYXC'
    )
    (
        list_images,
        list_names,
        pixel_xy_um,
        voxel_z_um,
        channel_names,
        number_color_channels,
        list_time_intervals,
        bit_depth,
        *_,
    ) = reader.read()

    def _scene_voxels_um(scene_idx):
        if hasattr(reader, 'get_scene_pixel_sizes_um'):
            sc_xy, sc_z = reader.get_scene_pixel_sizes_um(scene_idx)
            eff_xy = sc_xy if (sc_xy is not None and sc_xy > 0) else pixel_xy_um
            eff_z = sc_z if (sc_z is not None and sc_z > 0) else voxel_z_um
            return eff_xy, eff_z
        return pixel_xy_um, voxel_z_um

    # Keep a complete copy for reference
    list_images_complete = list_images.copy()

    # Filter images if a subset is specified (keep list_images_complete unprojected
    # so auto-thresholding runs on the true Z-stack and indices never shift).
    if list_images_to_process is not None:
        selected_indices = [
            i for i in range(len(list_names))
            if list_names[i] in list_images_to_process
        ]
    else:
        selected_indices = range(len(list_names))

    # Batch processing: process all images if selected_image is None
    if selected_image is None:
        list_df = []
        list_masks = []
        list_images_tested = []
        list_diffusion_coefficient = []

        for idx in range(len(list_images_complete)):
            if idx not in selected_indices:
                continue
            scene_pixel_xy_um, scene_voxel_z_um = _scene_voxels_um(idx)

            df, masks, image, diffusion_coefficient = process_single_image(
                data_folder_path=data_folder_path,
                selected_image=idx,
                channels_spots=channels_spots,
                max_spots_for_threshold=max_spots_for_threshold,
                show_plot=show_plot,
                channels_cytosol=channels_cytosol,
                channels_nucleus=channels_nucleus,
                min_length_trajectory=min_length_trajectory,
                yx_spot_size_in_px=yx_spot_size_in_px,
                z_spot_size_in_px=z_spot_size_in_px,
                maximum_spots_cluster=maximum_spots_cluster,
                cluster_radius_nm=cluster_radius_nm,
                MINIMAL_SNR=MINIMAL_SNR,
                diameter_cytosol=diameter_cytosol,
                diameter_nucleus=diameter_nucleus,
                segmentation_selection_metric=segmentation_selection_metric,
                list_images=list_images_complete,
                list_names=list_names,
                pixel_xy_um=scene_pixel_xy_um,
                voxel_z_um=scene_voxel_z_um,
                channel_names=channel_names,
                image_time_interval=list_time_intervals[idx],
                recalculate_mask=recalculate_mask,
                optimization_segmentation_method=optimization_segmentation_method,
                pretrained_model_cyto_segmentation=pretrained_model_cyto_segmentation,
                use_watershed=use_watershed,
                apply_photobleaching_correction=apply_photobleaching_correction,
                photobleaching_mode=photobleaching_mode,
                use_maximum_projection=use_maximum_projection,
                max_lag_for_MSD=max_lag_for_MSD,
                step_size_in_sec=step_size_in_sec,
                separate_clusters_and_spots=separate_clusters_and_spots,
                maximum_range_search_pixels=maximum_range_search_pixels,
                max_percentage_empty_data_in_trajectory=max_percentage_empty_data_in_trajectory,
                memory=memory,
                particle_detection_threshold=particle_detection_threshold,
                results_folder_path=results_folder_path,
                calculate_MSD=calculate_MSD,
                calculate_correlations=calculate_correlations,
                save_croparray=save_croparray,
                link_particles=link_particles,
                fast_gaussian_fit=fast_gaussian_fit,
                snr_method=snr_method,
            )

            # Skip empty results
            if df.empty:
                continue

            # Update image_id to reflect the original index
            df['image_id'] = idx
            list_df.append(df)
            list_masks.append(masks)
            list_images_tested.append(image)
            list_diffusion_coefficient.append(diffusion_coefficient)

        # Combine all DataFrames
        if len(list_df) > 1:
            final_df = pd.concat(list_df, ignore_index=True)
        elif len(list_df) == 1:
            final_df = list_df[0]
        else:
            final_df = pd.DataFrame()

        return final_df, list_df, list_masks, list_images_tested, list_diffusion_coefficient

    else:
        # Single image processing
        scene_pixel_xy_um, scene_voxel_z_um = _scene_voxels_um(selected_image)
        df, masks, image, diffusion_coefficient = process_single_image(
            data_folder_path=data_folder_path,
            selected_image=selected_image,
            channels_spots=channels_spots,
            max_spots_for_threshold=max_spots_for_threshold,
            show_plot=show_plot,
            channels_cytosol=channels_cytosol,
            channels_nucleus=channels_nucleus,
            min_length_trajectory=min_length_trajectory,
            yx_spot_size_in_px=yx_spot_size_in_px,
            z_spot_size_in_px=z_spot_size_in_px,
            maximum_spots_cluster=maximum_spots_cluster,
            cluster_radius_nm=cluster_radius_nm,
            MINIMAL_SNR=MINIMAL_SNR,
            diameter_cytosol=diameter_cytosol,
            diameter_nucleus=diameter_nucleus,
            segmentation_selection_metric=segmentation_selection_metric,
            list_images=list_images_complete,
            list_names=list_names,
            pixel_xy_um=scene_pixel_xy_um,
            voxel_z_um=scene_voxel_z_um,
            channel_names=channel_names,
            image_time_interval=list_time_intervals[selected_image],
            recalculate_mask=recalculate_mask,
            optimization_segmentation_method=optimization_segmentation_method,
            pretrained_model_cyto_segmentation=pretrained_model_cyto_segmentation,
            use_watershed=use_watershed,
            apply_photobleaching_correction=apply_photobleaching_correction,
            photobleaching_mode=photobleaching_mode,
            use_maximum_projection=use_maximum_projection,
            max_lag_for_MSD=max_lag_for_MSD,
            step_size_in_sec=step_size_in_sec,
            separate_clusters_and_spots=separate_clusters_and_spots,
            maximum_range_search_pixels=maximum_range_search_pixels,
            max_percentage_empty_data_in_trajectory=max_percentage_empty_data_in_trajectory,
            memory=memory,
            particle_detection_threshold=particle_detection_threshold,
            results_folder_path=results_folder_path,
            calculate_MSD=calculate_MSD,
            calculate_correlations=calculate_correlations,
            save_croparray=save_croparray,
            link_particles=link_particles,
            fast_gaussian_fit=fast_gaussian_fit,
            snr_method=snr_method,
        )

        return df, [df], [masks], [image], [diffusion_coefficient]


@mi.Utilities().metadata_decorator(
    metadata_folder_func=mi.Utilities().get_metadata_folder,
    exclude_args=['list_images']
)
def process_single_image(
    data_folder_path,
    selected_image,
    channels_spots,
    max_spots_for_threshold=100000,
    show_plot=True,
    channels_cytosol=None,
    channels_nucleus=None,
    memory=1,
    min_length_trajectory=5,
    yx_spot_size_in_px=5,
    z_spot_size_in_px=2,
    maximum_spots_cluster=4,
    cluster_radius_nm=500,
    MINIMAL_SNR=0.5,
    diameter_cytosol=300,
    diameter_nucleus=200,
    segmentation_selection_metric='max_area',
    list_images=None,
    list_names=None,
    pixel_xy_um=None,
    voxel_z_um=None,
    channel_names=None,
    optimization_segmentation_method='diameter_segmentation',
    recalculate_mask=False,
    use_watershed=False,
    pretrained_model_cyto_segmentation=None,
    particle_detection_threshold=None,
    save_croparray=False,
    image_time_interval=None,
    apply_photobleaching_correction=False,
    photobleaching_mode='inside_cell',
    max_percentage_empty_data_in_trajectory=0.1,
    use_maximum_projection=False,
    max_lag_for_MSD=30,
    step_size_in_sec=1,
    separate_clusters_and_spots=False,
    maximum_range_search_pixels=10,
    results_folder_path=None,
    calculate_MSD=True,
    calculate_correlations=True,
    link_particles=True,
    fast_gaussian_fit=False,
    snr_method='disk_doughnut',
):
    """Process a single image through the complete particle tracking workflow.

    This function handles the core analysis for one image: segmentation,
    spot detection, trajectory linking, quality filtering, and optional
    MSD and correlation analysis.

    Args:
        data_folder_path: Path to the data folder or LIF file.
        selected_image: Index of the image to process.
        channels_spots: List of channel indices for spot detection.
        max_spots_for_threshold: Maximum spots for threshold calculation.
        show_plot: Whether to display plots.
        channels_cytosol: List of channels for cytosol segmentation.
        channels_nucleus: List of channels for nucleus segmentation.
        memory: Frames to remember for trajectory linking.
        min_length_trajectory: Minimum trajectory length.
        yx_spot_size_in_px: Expected spot size in XY (pixels).
        z_spot_size_in_px: Expected spot size in Z (pixels).
        maximum_spots_cluster: Maximum spots per cluster.
        cluster_radius_nm: Cluster radius in nanometers.
        MINIMAL_SNR: Minimum SNR threshold for quality filtering.
        diameter_cytosol: Expected cytosol diameter (pixels).
        diameter_nucleus: Expected nucleus diameter (pixels).
        segmentation_selection_metric: Metric for mask selection.
        list_images: Pre-loaded list of images.
        list_names: List of image names.
        pixel_xy_um: Pixel size in XY (micrometers).
        voxel_z_um: Voxel size in Z (micrometers).
        channel_names: List of channel names.
        optimization_segmentation_method: Segmentation optimization method.
        recalculate_mask: Force mask recalculation.
        use_watershed: Use watershed segmentation.
        pretrained_model_cyto_segmentation: Path to pretrained model.
        particle_detection_threshold: Manual detection threshold.
        save_croparray: Save crop array visualization.
        image_time_interval: Time interval between frames (seconds).
        apply_photobleaching_correction: Apply photobleaching correction.
        photobleaching_mode: Photobleaching correction mode.
        max_percentage_empty_data_in_trajectory: Maximum NaN fraction allowed.
        use_maximum_projection: Use Z maximum projection.
        max_lag_for_MSD: Maximum lag for MSD calculation.
        step_size_in_sec: Time step for MSD (seconds).
        separate_clusters_and_spots: Separate clusters during detection.
        maximum_range_search_pixels: Maximum search range for linking.
        results_folder_path: Custom results folder path.
        calculate_MSD: Whether to calculate MSD.
        calculate_correlations: Whether to calculate correlations.
        link_particles: Whether to link detected spots into trajectories.
            If False, performs detection-only. Defaults to True.

    Returns:
        tuple: A tuple containing:
            - df_tracking (pd.DataFrame): Tracking results with spot positions,
                intensities, and trajectory IDs.
            - masks (np.ndarray): Cell segmentation mask.
            - original_tested_image (np.ndarray): Original image data.
            - diffusion_coefficient (float or None): Calculated D value.

    Raises:
        ValueError: If list_images or list_names is None.
    """
    # Normalize path inputs (accept str or Path, expand '~')
    data_folder_path = pathlib.Path(data_folder_path).expanduser()
    if results_folder_path is not None:
        results_folder_path = pathlib.Path(results_folder_path).expanduser()

    # Ensure lists are properly formatted
    channels_spots = [channels_spots] if not isinstance(channels_spots, list) else channels_spots
    channels_cytosol = [channels_cytosol] if not isinstance(channels_cytosol, list) else channels_cytosol
    channels_nucleus = [channels_nucleus] if not isinstance(channels_nucleus, list) else channels_nucleus

    # Validate and convert pixel and voxel sizes to nm (fail loudly on missing calibration)
    if pixel_xy_um is None or not np.isfinite(float(pixel_xy_um)) or float(pixel_xy_um) <= 0:
        raise ValueError(
            f"pixel_xy_um must be a finite positive number (got {pixel_xy_um!r})."
        )
    pixel_xy_um = float(pixel_xy_um)
    if voxel_z_um is None or not np.isfinite(float(voxel_z_um)) or float(voxel_z_um) <= 0:
        if not use_maximum_projection:
            raise ValueError(
                f"voxel_z_um must be a finite positive number for 3D tracking (got {voxel_z_um!r})."
            )
        voxel_z_um = pixel_xy_um
    else:
        voxel_z_um = float(voxel_z_um)
    pixel_xy_nm = int(round(pixel_xy_um * 1000))
    voxel_z_nm = int(round(voxel_z_um * 1000))
    list_voxels = [voxel_z_nm, pixel_xy_nm]
    list_spot_size_px = [z_spot_size_in_px, yx_spot_size_in_px]

    # Log progress
    print('--------------------------------------------------')
    print(f'Processing image: {list_names[selected_image]}')

    tested_image = list_images[selected_image]  # TZYXC format
    original_tested_image = tested_image.copy()

    # Create results folder
    results_name = f'results_{data_folder_path.stem}_cell_id_{selected_image}'
    current_dir = pathlib.Path().absolute()

    if results_folder_path is not None:
        if not isinstance(results_folder_path, pathlib.Path):
            results_folder_path = pathlib.Path(results_folder_path)
        results_folder = results_folder_path.joinpath(results_name)
    else:
        results_folder = current_dir.joinpath('results_live_cell', results_name)

    results_folder.mkdir(parents=True, exist_ok=True)
    mi.Utilities().clear_folder_except_substring(results_folder, 'mask')

    # Plot the original image
    plot_name_original = results_folder.joinpath('original_image.png')
    suptitle = (
        f'Image: {data_folder_path.stem[:16]} - '
        f'{list_names[selected_image]} - Cell_ID: {selected_image}'
    )

    mi.Plots().plot_images(
        image=tested_image[0],
        figsize=(12, 5),
        show_plot=show_plot,
        use_maximum_projection=True,
        use_gaussian_filter=True,
        cmap='binary',
        min_max_percentile=[DEFAULT_MIN_PERCENTILE, DEFAULT_MAX_PERCENTILE],
        show_gird=False,
        save_plots=True,
        plot_name=plot_name_original,
        suptitle=suptitle
    )

    # Read or create masks
    mask_file_name = f'mask_{data_folder_path.stem}_image_{selected_image}.tif'
    mask_file_path = results_folder.joinpath(mask_file_name)
    path_mask_exist = mask_file_path.exists()

    if path_mask_exist and not recalculate_mask:
        masks = imread(str(mask_file_path)).astype(bool)
    else:
        # Use Cellpose or watershed to create masks
        if use_watershed:
            if not channels_cytosol or channels_cytosol[0] is None:
                raise ValueError(
                    "channels_cytosol must specify a valid integer channel index when use_watershed=True."
                )
            masks_complete_cells = mi.CellSegmentationWatershed(
                np.max(tested_image[:, :, :, :, channels_cytosol[0]], axis=(0, 1)),
                footprint_size=2
            ).apply_watershed()
        else:
            masks_complete_cells, _, _ = mi.CellSegmentation(
                tested_image[0],
                channels_cytosol=channels_cytosol,
                channels_nucleus=channels_nucleus,
                diameter_cytosol=diameter_cytosol,
                diameter_nucleus=diameter_nucleus,
                optimization_segmentation_method=optimization_segmentation_method,
                remove_fragmented_cells=False,
                show_plot=show_plot,
                image_name=None,
                NUMBER_OF_CORES=1,
                selection_metric=segmentation_selection_metric,
                pretrained_model_cyto_segmentation=pretrained_model_cyto_segmentation
            ).calculate_masks()

        # Select the mask at the center of the image
        center_y = masks_complete_cells.shape[0] // 2
        center_x = masks_complete_cells.shape[1] // 2
        selected_mask_id = masks_complete_cells[center_y, center_x]

        if selected_mask_id > 0:
            masks = masks_complete_cells == selected_mask_id
        else:
            # Fall back to the largest mask
            mask_labels = np.unique(masks_complete_cells)
            mask_sizes = [
                (label, np.sum(masks_complete_cells == label))
                for label in mask_labels if label != 0
            ]
            if mask_sizes:
                selected_mask_id = max(mask_sizes, key=lambda x: x[1])[0]
                masks = masks_complete_cells == selected_mask_id
            else:
                masks = np.zeros_like(masks_complete_cells, dtype=bool)

        # Save the mask
        masks = masks.astype(np.uint8)
        tifffile.imwrite(str(mask_file_path), masks, dtype='uint8')

    # Apply photobleaching correction if requested
    if apply_photobleaching_correction:
        file_path_photobleaching = results_folder.joinpath('photobleaching.png')
        corrected_image, _ = mi.Photobleaching(
            image_TZYXC=tested_image,
            mask_YX=masks,
            show_plot=False,
            mode=photobleaching_mode,
            plot_name=file_path_photobleaching
        ).apply_photobleaching_correction()
    else:
        corrected_image = tested_image

    # Calculate the threshold for spot detection
    plot_name_threshold = results_folder.joinpath('threshold_spot_detection.png')

    if particle_detection_threshold is None:
        auto_log_thresholds = mi.Utilities().calculate_threshold_for_spot_detection(
            corrected_image,
            list_spot_size_px,
            list_voxels,
            channels_spots,
            max_spots_for_threshold=max_spots_for_threshold,
            show_plot=show_plot,
            plot_name=plot_name_threshold
        )
        if not use_maximum_projection:
            starting_threshold = [None] * len(channels_spots)
            ref_thresholds = [float(t) for t in auto_log_thresholds]
        else:
            voxel_z, voxel_yx = list_voxels[0], list_voxels[1]
            spot_radius_px = mi.detection.get_object_radius_pixel(
                voxel_size_nm=(voxel_z, voxel_yx, voxel_yx),
                object_radius_nm=(
                    voxel_z * (z_spot_size_in_px // 2),
                    voxel_yx * (yx_spot_size_in_px // 2),
                    voxel_yx * (yx_spot_size_in_px // 2),
                ),
                ndim=3,
            )
            starting_threshold = []
            for ch, thr_log in zip(channels_spots, auto_log_thresholds):
                ch_img = corrected_image[0, :, :, :, ch]
                img_2d = np.max(ch_img, axis=0)
                bg_raw = mi.AutoThreshold.estimate_background_raw(img_2d, mask=masks)
                gain_3d = mi.AutoThreshold.compute_psf_gain(
                    spot_radius_px, diameter=yx_spot_size_in_px, is_3d=True, image_dtype=ch_img.dtype,
                    z_planes=int(ch_img.shape[0]),
                )
                starting_threshold.append(float(bg_raw + max(0.0, float(thr_log)) / gain_3d))
            ref_thresholds = None
    else:
        starting_threshold = [particle_detection_threshold] * len(channels_spots)
        ref_thresholds = None

    # Resolve and validate frame time interval before ParticleTracking so timestamps match MSD
    if (
        image_time_interval is not None
        and np.isfinite(float(image_time_interval))
        and float(image_time_interval) > 0
    ):
        effective_time_interval = float(image_time_interval)
    else:
        effective_time_interval = step_size_in_sec
        print(
            f'Warning: image_time_interval missing or non-positive ({image_time_interval!r}). '
            f'Using step_size_in_sec: {step_size_in_sec} seconds.'
        )
    if (
        effective_time_interval is None
        or not np.isfinite(float(effective_time_interval))
        or float(effective_time_interval) <= 0
    ):
        raise ValueError(
            f"Effective frame time interval must be finite and > 0 (got {effective_time_interval!r})."
        )
    effective_time_interval = float(effective_time_interval)

    # Run particle tracking (propagate errors loudly per AGENTS.md §1)
    list_dataframes_trajectories, _ = mi.ParticleTracking(
        image=corrected_image,
        channels_spots=channels_spots,
        masks=masks,
        list_voxels=list_voxels,
        memory=memory,
        channels_cytosol=channels_cytosol,
        channels_nucleus=channels_nucleus,
        min_length_trajectory=min_length_trajectory,
        threshold_for_spot_detection=starting_threshold,
        reference_threshold=ref_thresholds,
        yx_spot_size_in_px=yx_spot_size_in_px,
        z_spot_size_in_px=z_spot_size_in_px,
        maximum_spots_cluster=maximum_spots_cluster,
        cluster_radius_nm=cluster_radius_nm,
        separate_clusters_and_spots=separate_clusters_and_spots,
        maximum_range_search_pixels=maximum_range_search_pixels,
        use_maximum_projection=use_maximum_projection,
        fast_gaussian_fit=fast_gaussian_fit,
        snr_method=snr_method,
        link_particles=link_particles,
        step_size_in_sec=effective_time_interval,
    ).run()

    non_empty_trajectories = [
        df_ch for df_ch in list_dataframes_trajectories
        if df_ch is not None and not df_ch.empty
    ]
    if not non_empty_trajectories:
        return pd.DataFrame(), masks, original_tested_image, None

    df_tracking = (
        pd.concat(non_empty_trajectories, ignore_index=True)
        if len(non_empty_trajectories) > 1
        else non_empty_trajectories[0].reset_index(drop=True)
    )

    # Plot histograms for SNR
    selected_field = 'snr'
    plot_name_snr = results_folder.joinpath(f'spots_{selected_field}.png')
    mean_snr = mi.Plots().plot_histograms_from_df(
        df_tracking,
        selected_field=selected_field,
        figsize=(8, 2),
        plot_name=plot_name_snr,
        bin_count=60,
        save_plot=True,
        list_colors=None,
        remove_outliers=True,
        show_plot=show_plot,
    )

    # Plot histograms for spot intensity
    selected_field = 'spot_int'
    plot_name_int = results_folder.joinpath(f'spots_{selected_field}.png')
    mean_int = mi.Plots().plot_histograms_from_df(
        df_tracking,
        selected_field=selected_field,
        figsize=(8, 2),
        plot_name=plot_name_int,
        bin_count=60,
        save_plot=True,
        list_colors=None,
        remove_outliers=True,
        show_plot=show_plot,
    )

    # Remove tracks with low mean SNR in each row's own spot_type channel using composite track keys
    if MINIMAL_SNR is not None and not df_tracking.empty:
        snr_row = pd.Series(np.nan, index=df_tracking.index, dtype=float)
        if 'spot_type' in df_tracking.columns:
            for st in df_tracking['spot_type'].dropna().unique():
                col = f'snr_ch_{int(st)}'
                if col not in df_tracking.columns:
                    raise KeyError(f"MINIMAL_SNR filtering requires column {col!r} in tracking DataFrame.")
                sel = df_tracking['spot_type'] == st
                snr_row.loc[sel] = df_tracking.loc[sel, col].astype(float)
        else:
            col = f'snr_ch_{channels_spots[0]}'
            if col not in df_tracking.columns:
                raise KeyError(f"MINIMAL_SNR filtering requires column {col!r} in tracking DataFrame.")
            snr_row = df_tracking[col].astype(float)
        track_keys = mi.Utilities()._build_unique_particle_series(df_tracking)
        mean_snr_per_row = snr_row.groupby(track_keys, sort=False).transform('mean')
        df_tracking = df_tracking[mean_snr_per_row >= MINIMAL_SNR].reset_index(drop=True)
        if df_tracking.empty:
            return pd.DataFrame(), masks, original_tested_image, None
        group_cols = [c for c in ('cell_id', 'spot_type') if c in df_tracking.columns]
        if group_cols:
            df_tracking['particle'] = df_tracking.groupby(group_cols, sort=False)['particle'].transform(
                lambda s: pd.factorize(s)[0]
            )
        else:
            df_tracking['particle'] = pd.factorize(df_tracking['particle'])[0]

    # Plot image intensity histogram
    mean_image_yxc = np.mean(corrected_image, axis=(0, 1))
    masked_mean_yxc = np.where((masks > 0)[:, :, np.newaxis], mean_image_yxc, 0)
    for i in range(len(channels_spots)):
        plot_name_histogram = results_folder.joinpath(
            f'pixel_histogram_in_cell_{channels_spots[i]}.png'
        )
        mi.Plots().plot_image_pixel_intensity_distribution(
            image=masked_mean_yxc,
            figsize=(8, 2),
            bins=100,
            remove_outliers=True,
            remove_zeros=True,
            save_plots=True,
            show_plot=show_plot,
            plot_name=plot_name_histogram,
            single_color=None,
            list_colors=None,
            tracking_channel=channels_spots[i],
            threshold_tracking=starting_threshold[i]
        )

    # Plot original image and tracks
    suptitle = (
        f'Image: {data_folder_path.stem[:16]} - '
        f'{list_names[selected_image]} - Cell_ID: {selected_image}'
    )
    plot_name_original_image_and_tracks = results_folder.joinpath('original_image_tracking.png')
    mi.Plots().plot_images(
        image=corrected_image[0],
        df=df_tracking,
        masks=masks,
        show_trajectories=True,
        suptitle=suptitle,
        figsize=(12, 3),
        show_plot=show_plot,
        selected_time=0,
        use_maximum_projection=True,
        use_gaussian_filter=True,
        cmap='binary',
        min_max_percentile=[DEFAULT_MIN_PERCENTILE_TRACKING, DEFAULT_MAX_PERCENTILE_TRACKING],
        show_gird=False,
        save_plots=True,
        plot_name=plot_name_original_image_and_tracks
    )

    # Combine the original image and the image with tracks
    plot_name_complete_image = results_folder.joinpath('complete_image_tracking.png')
    mi.Utilities().combine_images_vertically(
        [plot_name_original, plot_name_original_image_and_tracks],
        plot_name_complete_image,
        delete_originals=True
    )

    # Tag with image index before persisting so CSV matches batch and single-image returns
    df_tracking['image_id'] = selected_image
    # Save the DataFrame
    df_tracking.to_csv(results_folder.joinpath('tracking_results.csv'), index=False)

    # Prepare crop arrays for visualization
    normalize_each_particle = True
    crop_size = yx_spot_size_in_px + 5
    if crop_size % 2 == 0:
        crop_size += 1
    selected_time_point = None

    filtered_image = mi.Utilities().gaussian_laplace_filter_image(
        corrected_image, list_spot_size_px, list_voxels
    )
    croparray_filtered, mean_crop_filtered, first_appearance, crop_size, _ = mi.CropArray(
        image=filtered_image,
        df_crops=df_tracking,
        crop_size=crop_size,
        remove_outliers=False,
        max_percentile=DEFAULT_MAX_PERCENTILE_TRACKING,
        selected_time_point=selected_time_point,
        normalize_each_particle=normalize_each_particle
    ).run()

    # Save crop array if requested
    if save_croparray:
        path_crop_array = results_folder.joinpath('crop_array.png')
        mi.Plots().plot_croparray(
            croparray_filtered,
            crop_size,
            save_plots=True,
            plot_name=path_crop_array,
            suptitle=None,
            show_particle_labels=True,
            cmap='binary_r',
            max_percentile=DEFAULT_MAX_CROP_PERCENTILE,
            show_plot=show_plot,
        )

    # Plot pair of crops
    plot_name_crops_filter = results_folder.joinpath('crops.png')
    mi.Plots().plot_matrix_pair_crops(
        mean_crop_filtered,
        crop_size,
        save_plots=True,
        plot_name=plot_name_crops_filter
    )

    # Calculate the Mean Squared Displacement
    plot_name_MSD = results_folder.joinpath('MSD_plot.png')
    image_time_interval = effective_time_interval

    # MSD and correlations require linked trajectories
    if not link_particles:
        if calculate_MSD or calculate_correlations:
            print(
                'Warning: MSD and correlation calculations require linked trajectories. '
                'Skipping because link_particles=False.'
            )
        diffusion_coefficient = None
    elif calculate_MSD:
        # calculate_msd() returns: D_um2_s, D_px2_s, em_um2, em_px2, fit_times, fit_line_msd, trackpy_df
        diffusion_coefficient, _, _, _, _, _, _ = mi.ParticleMotion(
            df_tracking,
            microns_per_pixel=pixel_xy_um,
            step_size_in_sec=image_time_interval,
            max_lagtime=max_lag_for_MSD,
            show_plot=show_plot,
            remove_drift=False,
            plot_name=plot_name_MSD,
            spot_type=channels_spots[0],
        ).calculate_msd()
    else:
        diffusion_coefficient = None

    # Calculate correlations (requires linked trajectories)
    if calculate_correlations and link_particles:
        ch_a = channels_spots[0]
        ch_b = channels_spots[1] if len(channels_spots) >= 2 else None
        min_pct_valid = float(1.0 - max_percentage_empty_data_in_trajectory)
        df_corr = (
            df_tracking[df_tracking['spot_type'] == ch_a]
            if 'spot_type' in df_tracking.columns
            else df_tracking
        )
        if df_corr.empty:
            df_corr = df_tracking

        if ch_b is not None and f'spot_int_ch_{ch_b}' in df_corr.columns:
            array_ch0, array_ch1, _ = mi.Utilities().df_fields_to_arrays_aligned(
                dataframe=df_corr,
                selected_field_a=f'spot_int_ch_{ch_a}',
                selected_field_b=f'spot_int_ch_{ch_b}',
                require_both_non_nan=True,
            )
            intensity_array_ch0_short, intensity_array_ch1_short = mi.Utilities().shift_trajectories(
                array_ch0,
                array_ch1,
                min_percentage_data_in_trajectory=min_pct_valid
            )
        else:
            array_ch0 = mi.Utilities().df_trajectories_to_array(
                dataframe=df_corr,
                selected_field=f'spot_int_ch_{ch_a}',
                fill_value='nans'
            )
            array_ch1 = None
            intensity_array_ch0_short = mi.Utilities().shift_trajectories(
                array_ch0,
                min_percentage_data_in_trajectory=min_pct_valid
            )
            intensity_array_ch1_short = None

        plot_name_intensity_matrix = results_folder.joinpath('intensity_matrix.png')
        mi.Plots().plot_matrix_sample_time(
            intensity_array_ch0_short,
            intensity_array_ch1_short,
            plot_name=plot_name_intensity_matrix,
            show_plot=show_plot,
        )

        plot_name_AC_ch0 = results_folder.joinpath('AC_plot_ch0.png')
        (
            mean_correlation_ch0,
            std_correlation_ch0,
            lags_ch0,
            correlations_array_ch0,
            dwell_time_ch0
        ) = mi.Correlation(
            primary_data=intensity_array_ch0_short,
            max_lag=None,
            nan_handling='ignore',
            shift_data=True,
            return_full=False,
            time_interval_between_frames_in_seconds=image_time_interval,
            show_plot=show_plot,
            start_lag=1,
            fit_type='exponential',
            use_linear_projection_for_lag_0=True,
            save_plots=True,
            plot_name=plot_name_AC_ch0
        ).run()

        if array_ch1 is not None:
            plot_name_AC_ch1 = results_folder.joinpath('AC_plot_ch1.png')
            (
                mean_correlation_ch1,
                std_correlation_ch1,
                lags_ch1,
                correlations_array_ch1,
                dwell_time_ch1
            ) = mi.Correlation(
                primary_data=intensity_array_ch1_short,
                max_lag=None,
                nan_handling='ignore',
                shift_data=True,
                return_full=False,
                time_interval_between_frames_in_seconds=image_time_interval,
                show_plot=show_plot,
                start_lag=1,
                fit_type='exponential',
                use_linear_projection_for_lag_0=True,
                save_plots=True,
                plot_name=plot_name_AC_ch1
            ).run()

            # Plot cross-correlation
            plot_name_cross_correlation = results_folder.joinpath('cross_correlation.png')
            (
                mean_cross_correlation,
                std_cross_correlation,
                lags_cross_correlation,
                cross_correlations_array,
                max_lag
            ) = mi.Correlation(
                primary_data=intensity_array_ch0_short,
                secondary_data=intensity_array_ch1_short,
                max_lag=None,
                nan_handling='ignore',
                shift_data=False,
                return_full=True,
                time_interval_between_frames_in_seconds=image_time_interval,
                show_plot=show_plot,
                save_plots=True,
                plot_name=plot_name_cross_correlation
            ).run()

    # Log completion
    print(f'Image {list_names[selected_image]} has been processed.')

    return df_tracking, masks, original_tested_image, diffusion_coefficient
