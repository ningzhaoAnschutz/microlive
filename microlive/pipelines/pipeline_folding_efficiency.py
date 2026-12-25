"""Pipeline module for MicroLive.

This module is part of the microlive package.
"""
from microlive.imports import *

def metadata_folding_efficiency(filename,computer_user_name,original_lif_name, SNR_SELECTION_FOR_CHANNEL_1, SNR_SELECTION_FOR_CHANNEL_0, MIN_LEN_TRAJECTORY, MEMORY, 
                  SPOT_SIZE_PX, PLOT_FILTERED_IMAGES, MIN_INTENSITY_FOR_BACKGROUND, MIN_SPOTS_FOR_BACKGROUND,use_max_tem_projection_for_plotting,
                    max_spots_for_threshold, channels_cytosol, channels_nucleus, pixel_xy_um, voxel_z_um, channel_for_tracking, channel_folding,
                    CROP_SIZE_PX, max_crops_to_display, selected_time_point, list_quality_text,maximum_spots_cluster,ml_threshold,use_ml_for_spot_clasification,
                    list_psfs=None):
    
    def _to_nm(val):
        fval = float(val)
        return int(round(fval * 1000)) if 0 < fval < 10 else int(round(fval))

    pixel_xy_nm = _to_nm(pixel_xy_um)
    voxel_z_nm = _to_nm(voxel_z_um)
    metadata = {
        "computer_user_name": computer_user_name,
        "Date and Time": pd.Timestamp.now().round('min'),
        "original_lif_name": original_lif_name,
        "SNR_SELECTION_FOR_CHANNEL_1": SNR_SELECTION_FOR_CHANNEL_1,
        "SNR_SELECTION_FOR_CHANNEL_0": SNR_SELECTION_FOR_CHANNEL_0,
        "MIN_LEN_TRAJECTORY": MIN_LEN_TRAJECTORY,
        "MEMORY": MEMORY,
        "SPOT_SIZE_PX": SPOT_SIZE_PX,
        "PLOT_FILTERED_IMAGES": PLOT_FILTERED_IMAGES,
        "MIN_INTENSITY_FOR_BACKGROUND": MIN_INTENSITY_FOR_BACKGROUND,
        "MIN_SPOTS_FOR_BACKGROUND": MIN_SPOTS_FOR_BACKGROUND,
        "use_max_tem_projection_for_plotting": use_max_tem_projection_for_plotting,
        "max_spots_for_threshold": max_spots_for_threshold,
        "channels_cytosol": channels_cytosol,
        "channels_nucleus": channels_nucleus,
        "pixel_xy_nm": pixel_xy_nm,
        "voxel_z_nm": voxel_z_nm,
        "list_voxels": [voxel_z_nm, pixel_xy_nm],
        "list_psfs": list(list_psfs) if list_psfs is not None else [voxel_z_nm, int(SPOT_SIZE_PX)],
        "channel_for_tracking": channel_for_tracking,
        "channel_folding": channel_folding,
        "CROP_SIZE_PX": CROP_SIZE_PX,
        "max_crops_to_display": max_crops_to_display,
        "selected_time_point": selected_time_point,
        "maximum_spots_cluster": maximum_spots_cluster,
        "ml_threshold": ml_threshold,
        "use_ml_for_spot_clasification": use_ml_for_spot_clasification
    }

    with open(filename, 'w', encoding='utf-8') as file:
        max_key_length = max(len(key) for key in metadata.keys())
        for key, value in metadata.items():
            file.write(f"{key.ljust(max_key_length)} : {value}\n")

        file.write("\nProcessed Files:\n")
        for index, name in enumerate(list_quality_text, start=1):
            file.write(f"{index}. {name}\n")
    return None


def pipeline_folding_efficiency(original_lif_name, list_images,list_images_names, data_folder_path, current_dir, list_psfs, list_voxels, 
                    max_spots_for_threshold, MIN_INTENSITY_FOR_BACKGROUND,MIN_SPOTS_FOR_BACKGROUND, use_max_tem_projection_for_plotting,
                      channel_for_tracking,channel_folding, channel_names,crop_size,max_crops_to_display,results_folder_summary,SNR_SELECTION_FOR_CHANNEL_0,
                      SNR_SELECTION_FOR_CHANNEL_1,selected_time_point,voxel_z_nm,channels_cytosol,channels_nucleus, PLOT_FILTERED_IMAGES,SPOT_SIZE_PX,
                      MEMORY,MIN_LEN_TRAJECTORY,low_quality_pdf,maximum_spots_cluster,ml_threshold,use_ml_for_spot_clasification,pixel_xy_um,
                      show_plot=True, snr_method='peak', fast_gaussian_fit=False):
    data_folder_path = Path(data_folder_path).expanduser()
    current_dir = Path(current_dir).expanduser()
    results_folder_summary = Path(results_folder_summary).expanduser()
    results_folder_summary.mkdir(parents=True, exist_ok=True)
    safe_lif_name = re.sub(r'[/\\:*?"<>|\x00-\x1f]', '_', str(original_lif_name)).strip(' .') or 'unnamed'
    list_images_quality = []
    list_results_df =[]
    date_lif = data_folder_path.stem[:8]
    construct_lif = data_folder_path.stem[9:]
    list_image_paths_for_pdf = []
    path_summary_df = results_folder_summary.joinpath('results_quantification_' + safe_lif_name + '.csv')
    path_summary_pdf = results_folder_summary.joinpath('results_quantification_' + safe_lif_name + '.pdf')
    path_summary_metadata = results_folder_summary.joinpath('metadata_' + safe_lif_name + '.txt')
    path_summary_wisker_plot = results_folder_summary.joinpath('results_efficiency_' + safe_lif_name + '.png')
    path_summary_croparray = results_folder_summary.joinpath('croparray_' + safe_lif_name + '.pdf')
    pdf_page_entries = []
    list_quality_text = []
    list_crop_array_paths = []
    list_tracking_success = []
    eff_psfs = [list_psfs[0], SPOT_SIZE_PX]
    for selected_image, image_TZYXC in enumerate( list_images):
        print('Processing image:', selected_image)
        results_name = f'results_{data_folder_path.stem}_cell_id_{selected_image}'
        results_folder = current_dir.joinpath('results_folding', results_name)
        results_folder.mkdir(parents=True, exist_ok=True)
        mi.Utilities().clear_folder_except_substring(results_folder, 'mask')
        # Clean up existing files
        results_df = results_folder.joinpath('results_df.csv')
        path_efficiency_df = results_folder.joinpath('results_df_efficiency.csv')
        path_quantification_image = results_folder.joinpath('results_image.png')
        path_tracking_df = results_folder.joinpath('results_df_tracking.csv')
        path_crop_array = results_folder.joinpath('crop_array.png')
        list_crop_array_paths.append(path_crop_array)
        for path in [path_efficiency_df, path_quantification_image, path_tracking_df, results_df, path_summary_df, path_summary_pdf, path_summary_metadata, path_summary_wisker_plot,path_summary_croparray]:
            if path.exists():
                path.unlink()
        # Read the masks and calculate the threshold
        mask_file_name = f'mask_{data_folder_path.stem}_image_{selected_image}.tif'
        masks = imread(str(results_folder.joinpath(mask_file_name))).astype(bool)
        threshold_tracking = mi.Utilities().calculate_threshold_for_spot_detection(image_TZYXC, eff_psfs, list_voxels, [channel_for_tracking], max_spots_for_threshold, show_plot=show_plot)
        thr_log = float(threshold_tracking[0]) if isinstance(threshold_tracking, (list, tuple, np.ndarray)) else float(threshold_tracking)
        # Convert 3D LoG threshold to equivalent raw intensity for histogram display and raw quality gating
        voxel_z, voxel_yx = list_voxels[0], list_voxels[1]
        spot_radius_px = mi.detection.get_object_radius_pixel(
            voxel_size_nm=(voxel_z, voxel_yx, voxel_yx),
            object_radius_nm=(
                voxel_z * (eff_psfs[0] // 2),
                voxel_yx * (SPOT_SIZE_PX // 2),
                voxel_yx * (SPOT_SIZE_PX // 2),
            ),
            ndim=3,
        )
        ch_frame0 = image_TZYXC[0, :, :, :, channel_for_tracking]
        bg_raw = mi.AutoThreshold.estimate_background_raw(np.max(ch_frame0, axis=0), mask=masks)
        gain_3d = mi.AutoThreshold.compute_psf_gain(
            spot_radius_px, diameter=SPOT_SIZE_PX, is_3d=True, image_dtype=ch_frame0.dtype,
            z_planes=int(ch_frame0.shape[0]),
        )
        thr_val = float(bg_raw + max(0.0, thr_log) / gain_3d)
        thr_signal_delta = float(max(0.0, thr_val - bg_raw))
        is_low_quality = thr_signal_delta < MIN_INTENSITY_FOR_BACKGROUND
        print(f'Threshold for tracking: LoG={thr_log:.2f} (raw~{thr_val:.1f}, above_bg~{thr_signal_delta:.1f})')
        # Plot histograms and check image quality
        plot_name_histogram = results_folder.joinpath('pixel_histogram_in_cell.png')
        mean_image_zyxc = np.mean(image_TZYXC, axis=0)
        masked_mean_zyxc = np.where((masks > 0)[np.newaxis, :, :, np.newaxis], mean_image_zyxc, 0)
        list_median_intensity = mi.Plots().plot_image_pixel_intensity_distribution(image=masked_mean_zyxc, figsize=(14, 3), bins=100, remove_outliers=True, remove_zeros=True, save_plots=True, show_plot=show_plot, plot_name=plot_name_histogram, single_color=None, list_colors=None, tracking_channel=channel_for_tracking, threshold_tracking=thr_val)
        # Image quality assessment
        text_image_quality = ' - [LOW QUALITY IMAGE]' if is_low_quality else ''
        image_to_plot, suptitle_suffix = (np.max(image_TZYXC, axis=0), '- Maximum time projection') if use_max_tem_projection_for_plotting else (image_TZYXC[0], '')
        suptitle = f'Image: {data_folder_path.stem[:16]}- {list_images_names[selected_image]} - Cell_ID: {selected_image} {text_image_quality} {suptitle_suffix}'
        plot_name_original_image = results_folder.joinpath('original_image.png')
        mi.Plots().plot_images(image_to_plot, df=None, masks=masks, figsize=(14, 3), suptitle=suptitle, show_plot=show_plot, selected_time=0, use_maximum_projection=True, use_gaussian_filter=True, cmap='binary', min_max_percentile=[0.01, 99.2], show_gird=False, save_plots=True, plot_name=plot_name_original_image)
        if is_low_quality:
            path_image_quality = results_folder.joinpath('results_image_quality.png')
            mi.Utilities().combine_images_vertically([plot_name_original_image, plot_name_histogram], path_image_quality, delete_originals=True)
            caption = list_images_names[selected_image] + '    Rejected : Low quality'
            list_image_paths_for_pdf.append(path_image_quality)
            list_quality_text.append(caption)
            pdf_page_entries.append((caption, path_image_quality))
            list_tracking_success.append(False)
        else:            
            # particle tracking (pass 3D LoG threshold via reference_threshold)
            try:
                list_dataframes_trajectories, _ = mi.ParticleTracking(
                    image=image_TZYXC,
                    channels_spots=[channel_for_tracking],
                    masks=masks,
                    memory=MEMORY,
                    list_voxels=list_voxels,
                    z_spot_size_in_px=list_psfs[0],
                    yx_spot_size_in_px=SPOT_SIZE_PX,
                    channels_cytosol=channels_cytosol,
                    channels_nucleus=channels_nucleus,
                    min_length_trajectory=MIN_LEN_TRAJECTORY,
                    threshold_for_spot_detection=[None],
                    reference_threshold=[thr_log],
                    maximum_spots_cluster=maximum_spots_cluster,
                    snr_method=snr_method,
                    fast_gaussian_fit=fast_gaussian_fit,
                ).run()
                df_tracking = list_dataframes_trajectories[0]
            except Exception as exc:
                warnings.warn(f"ParticleTracking failed for {list_images_names[selected_image]}: {exc}")
                list_quality_text.append(list_images_names[selected_image] + f'    Failed : {exc}')
                list_tracking_success.append(False)
                continue
            if df_tracking.empty:
                list_quality_text.append(list_images_names[selected_image] + '    Rejected : No spots detected')
                list_tracking_success.append(False)
            else:
                # remove low quality tracks below SNR threshold using composite track keys
                field_for_quality = f'snr_ch_{channel_for_tracking}'
                track_keys = mi.Utilities()._build_unique_particle_series(df_tracking)
                mean_snr_per_row = df_tracking.groupby(track_keys, sort=False)[field_for_quality].transform('mean')
                df_tracking = df_tracking[mean_snr_per_row >= SNR_SELECTION_FOR_CHANNEL_1].reset_index(drop=True)
                if not df_tracking.empty:
                    group_cols = [c for c in ('cell_id', 'spot_type') if c in df_tracking.columns]
                    if group_cols:
                        df_tracking['particle'] = df_tracking.groupby(group_cols, sort=False)['particle'].transform(
                            lambda s: pd.factorize(s)[0]
                        )
                    else:
                        df_tracking['particle'] = pd.factorize(df_tracking['particle'])[0]
                if df_tracking.empty:
                    list_quality_text.append(list_images_names[selected_image] + '    Rejected : No spots detected')
                    list_tracking_success.append(False)
                    continue
                else:
                    list_images_quality.append(selected_image)
                plot_name_original_image_spots = results_folder.joinpath('original_image_spots.png')
                if use_max_tem_projection_for_plotting:
                    image_to_plot = np.max(image_TZYXC,axis=0)
                    max_time_projection_title = '- Maximum time projection'
                    selected_time = None
                else:
                    image_to_plot = image_TZYXC[0]
                    max_time_projection_title = ''
                    selected_time = 0
                suptitle = 'Image: ' + data_folder_path.stem[:16]+'- '+list_images_names[selected_image] +' - Cell_ID: '+ str(selected_image) + max_time_projection_title
                mi.Plots().plot_images(image=image_to_plot, df=df_tracking, masks=masks,figsize=(14, 3), show_trajectories=True, suptitle=suptitle,show_plot=show_plot,selected_time=selected_time, use_maximum_projection=True, use_gaussian_filter=True,cmap='binary',min_max_percentile=[0.01,99.2],show_gird=False,save_plots=True,plot_name=plot_name_original_image_spots)
                # crops
                selected_field = 'snr'  # options are: psf_sigma, snr, 'spot_int'
                plot_name_selected_field = results_folder.joinpath('spots_'+selected_field+'.png')
                array_selected_field_fold = mi.Utilities().df_trajectories_to_array(dataframe=df_tracking, selected_field=f'{selected_field}_ch_{channel_folding}', fill_value='nans')
                array_selected_field_track = mi.Utilities().df_trajectories_to_array(dataframe=df_tracking, selected_field=f'{selected_field}_ch_{channel_for_tracking}', fill_value='nans')
                prop_arrays = [array_selected_field_fold] if channel_folding == channel_for_tracking else [array_selected_field_fold, array_selected_field_track]
                mi.Plots().plot_crops_properties(list_particles_arrays=prop_arrays,figsize=(15, 3),save_plots=True,plot_name=plot_name_selected_field,selection_threshold=SNR_SELECTION_FOR_CHANNEL_0, label=selected_field,list_colors=None, show_plot=show_plot)
                # plot snr histogram
                plot_name_snr = results_folder.joinpath('histogram_snr.png')
                mean_snr = mi.Plots().plot_histograms_from_df(df_tracking, selected_field=selected_field,figsize=(8,2), plot_name=plot_name_snr, bin_count=60, save_plot=True, list_colors=None,remove_outliers=True, show_plot=show_plot)
                # plot crops
                normalize_each_particle = True 
                if PLOT_FILTERED_IMAGES:
                    filtered_image = mi.Utilities().gaussian_laplace_filter_image(image_TZYXC, eff_psfs, list_voxels)
                    croparray_filtered, mean_crop_filtered, first_appearance, crop_size, particle_ids = mi.CropArray(image=filtered_image, df_crops=df_tracking, crop_size=crop_size, remove_outliers=False, max_percentile=99.9,selected_time_point=selected_time_point,normalize_each_particle=normalize_each_particle).run()
                else:
                    croparray_filtered, mean_crop_filtered, first_appearance, crop_size, particle_ids = mi.CropArray(image=image_TZYXC, df_crops=df_tracking, crop_size=crop_size, remove_outliers=False, max_percentile=99.9,selected_time_point=selected_time_point,normalize_each_particle=normalize_each_particle).run()
                # Guard empty crop arrays (e.g., no particles present at selected_time_point)
                if len(particle_ids) == 0 or mean_crop_filtered.size == 0:
                    scene_caption = (
                        list_images_names[selected_image]
                        + f'    Rejected : 0 spots at time point {selected_time_point}'
                    )
                    list_quality_text.append(scene_caption)
                    list_tracking_success.append(False)
                    continue
                # detect spots in folding channel
                if use_ml_for_spot_clasification:
                    list_crops_nomalized = mi.Utilities().normalize_crop_return_list(array_crops_YXC=mean_crop_filtered,crop_size=crop_size,selected_color_channel=channel_folding,normalize_to_255=True)
                    flag_vector, _pred_values = ML.predict_crops(model_ML, list_crops_nomalized, threshold=ml_threshold)
                else:
                    number_crops = mean_crop_filtered.shape[0]//crop_size
                    flag_vector = np.zeros(number_crops, dtype=bool)
                    for crop_id in range(number_crops):
                        flag_vector[crop_id], _ = mi.Utilities().is_spot_in_crop(
                            crop_id,
                            crop_size=crop_size,
                            selected_color_channel=channel_folding,
                            array_crops_YXC=mean_crop_filtered,
                            snr_threshold=SNR_SELECTION_FOR_CHANNEL_0,
                            show_plot=False,
                        )
                plot_name_crops_filter = results_folder.joinpath('crops.png')
                mi.Plots().plot_matrix_pair_crops(
                    mean_crop_filtered,
                    crop_size,
                    save_plots=True,
                    plot_name=plot_name_crops_filter,
                    max_crops_to_display=max_crops_to_display,
                    flag_vector=flag_vector,
                    selected_channels=(channel_folding, channel_for_tracking),
                )
                # Calculating folding efficiency using the evaluated CropArray particle population
                number_of_detected_particles_ch1 = len(particle_ids)
                if len(flag_vector) != number_of_detected_particles_ch1:
                    raise ValueError(
                        f"Folding flag count ({len(flag_vector)}) does not match evaluated crop count ({number_of_detected_particles_ch1})."
                    )
                if number_of_detected_particles_ch1 == 0 or number_of_detected_particles_ch1 < MIN_SPOTS_FOR_BACKGROUND:
                    scene_caption = list_images_names[selected_image] + '    Rejected : less than ' + str(MIN_SPOTS_FOR_BACKGROUND)+ ' spots detected'
                    list_quality_text.append(scene_caption)
                    list_tracking_success.append(False)
                else:
                    scene_caption = list_images_names[selected_image] + '    Accepted'
                    list_quality_text.append(scene_caption)
                    list_tracking_success.append(True)
                    particles_above_threshold = np.sum(flag_vector) 
                    efficiency = particles_above_threshold / number_of_detected_particles_ch1
                    mean_snr_fold = mean_snr[channel_folding] if channel_folding < len(mean_snr) else mean_snr[0]
                    mean_snr_track = mean_snr[channel_for_tracking] if channel_for_tracking < len(mean_snr) else mean_snr[-1]
                    med_int_fold = list_median_intensity[channel_folding] if channel_folding < len(list_median_intensity) else list_median_intensity[0]
                    med_int_track = list_median_intensity[channel_for_tracking] if channel_for_tracking < len(list_median_intensity) else list_median_intensity[-1]
                    df_folding_efficiency = pd.DataFrame({'Series': list_images_names[selected_image],'cell_index': np.array([selected_image]),
                                                        'spots_ch1':number_of_detected_particles_ch1, 
                                                        'spots_ch0_above_ts':particles_above_threshold,
                                                        'ts_int_ch1': np.round(thr_val, 2),
                                                        'ts_log_ch1': np.round(thr_log, 4),
                                                        'ts_snr': SNR_SELECTION_FOR_CHANNEL_0,
                                                        'mean_snr_ch0':np.round(mean_snr_fold,2),'mean_snr_ch1':np.round(mean_snr_track,2),
                                                        'median_int_ch0': np.round(med_int_fold,2), 'median_int_ch1': np.round(med_int_track,2),
                                                        'efficiency':np.round(efficiency,4) })
                    df_folding_efficiency['date'] = date_lif
                    df_folding_efficiency['construct'] = construct_lif
                    # save df_tracking to csv to the results folder
                    list_results_df.append(df_folding_efficiency)
                    df_folding_efficiency.to_csv(path_efficiency_df, index=False)
                    df_tracking.to_csv(path_tracking_df, index=False)
                # plotting the complete croparray
                mi.Plots().plot_croparray(croparray_filtered, crop_size, save_plots=True,plot_name= path_crop_array,suptitle=None,show_particle_labels=True, cmap='binary_r',max_percentile = 99,flag_vector=flag_vector, show_plot=show_plot)
                # save the results
                mi.Utilities().combine_images_vertically([plot_name_crops_filter, plot_name_selected_field], results_folder.joinpath('results_quantification.png'), delete_originals=True)
                mi.Utilities().combine_images_vertically([plot_name_original_image,plot_name_original_image_spots, plot_name_histogram,plot_name_snr], results_folder.joinpath('results_image_quality_processed.png'), delete_originals=True)
                mi.Utilities().combine_images_vertically([results_folder.joinpath('results_image_quality_processed.png'), results_folder.joinpath('results_quantification.png')], path_quantification_image, delete_originals=True)
                list_image_paths_for_pdf.append(path_quantification_image)
                pdf_page_entries.append((scene_caption, path_quantification_image))
    #  concatenate the final dataframes with the results
    if list_results_df:
        df_quantification = pd.concat(list_results_df).reset_index(drop=True)
        df_quantification = df_quantification[df_quantification.columns[-2:].tolist() + df_quantification.columns[:-2].tolist()]
        df_quantification.to_csv(path_summary_df, index=False)
        # create wisker plot on a local copy so returned df_quantification matches the CSV schema
        df_plot = df_quantification.copy()
        fig, ax = plt.subplots(figsize=(8, 5))
        df_plot['location'] = 1
        boxplot = df_plot.boxplot(column='efficiency', by='location', ax=ax, grid=False, showfliers=False,
                            boxprops=dict(color="k", linewidth=2),
                            whiskerprops=dict(color="k", linewidth=2),
                            medianprops=dict(color="orangered", linewidth=2))
        jitter = 0.02
        rng_jitter = np.random.default_rng(0)
        df_plot['jitter'] = rng_jitter.uniform(-jitter, jitter, df_plot.shape[0])
        df_plot['lif_name_jitter'] = df_plot['location'] + df_plot['jitter']
        scatter = ax.scatter(df_plot['lif_name_jitter'], df_plot['efficiency'], color='red', marker='o', edgecolor='black', s=50, alpha=0.7)
        # Customize plot aesthetics
        plt.title('Efficiency of Folding')
        plt.suptitle('')  # Remove the default suptitle
        plt.xticks([1], [original_lif_name], fontsize=14)  # Set tick labels (enclose original_lif_name in a list if it's a single string)
        plt.yticks(fontsize=14)  # Set y-tick labels
        plt.ylabel('Efficiency', fontsize=14)
        plt.xlabel('Dataset', fontsize=14)
        plt.ylim(0, 1)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(path_summary_wisker_plot, dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
    else:
        df_quantification = pd.DataFrame()
    # Create PDF with images and quality text (optional - requires fpdf)
    if FPDF is not None:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Arial", size=12)
        for caption_text, image_path in pdf_page_entries:
            pdf.add_page()
            pdf.set_xy(10, 10)
            safe_quality = str(caption_text).encode('latin-1', errors='replace').decode('latin-1')
            pdf.cell(0, 10, safe_quality, 0, 1, 'L')
            if low_quality_pdf:
                with Image.open(image_path) as img:
                    base_width = 150  # Desired width in mm in the PDF
                    w_percent = (base_width / float(img.size[0]))
                    h_size = int((float(img.size[1]) * float(w_percent)))  # Height in mm to maintain aspect ratio
                    # Temporarily save resized image for quality adjustment
                    temp_path = Path(image_path).with_name(Path(image_path).stem + '_temp').with_suffix('.jpg')
                    img.save(temp_path, 'JPEG', quality=85)  # You can adjust quality to manage file size
                try:
                    pdf.image(str(temp_path), x=25, y=25, w=base_width, h=h_size)  # Now specifying both width and height
                finally:
                    temp_path.unlink(missing_ok=True)  # Delete the temporary file
            else:
                # Directly embed the image at specified dimensions without resizing beforehand
                with Image.open(image_path) as img:
                    w_percent = (150 / float(img.size[0]))
                    h_size = int((float(img.size[1]) * float(w_percent)))  # Calculate height to maintain aspect ratio
                pdf.image(str(image_path), x=25, y=25, w=150, h=h_size)
        pdf.output(str(path_summary_pdf))
    else:
        print(f"Warning: fpdf not installed. Skipping PDF creation: {path_summary_pdf}")
        print("Install with: pip install fpdf2")
    
    # save metadata
    metadata_folding_efficiency(
        path_summary_metadata,
        computer_user_name=computer_user_name,
        original_lif_name=original_lif_name,
        SNR_SELECTION_FOR_CHANNEL_1=SNR_SELECTION_FOR_CHANNEL_1,
        SNR_SELECTION_FOR_CHANNEL_0=SNR_SELECTION_FOR_CHANNEL_0,
        MIN_LEN_TRAJECTORY=MIN_LEN_TRAJECTORY,
        MEMORY=MEMORY,
        SPOT_SIZE_PX=SPOT_SIZE_PX,
        PLOT_FILTERED_IMAGES=PLOT_FILTERED_IMAGES,
        MIN_INTENSITY_FOR_BACKGROUND=MIN_INTENSITY_FOR_BACKGROUND,
        MIN_SPOTS_FOR_BACKGROUND=MIN_SPOTS_FOR_BACKGROUND,
        use_max_tem_projection_for_plotting=use_max_tem_projection_for_plotting,
        max_spots_for_threshold=max_spots_for_threshold,
        channels_cytosol=channels_cytosol,
        channels_nucleus=channels_nucleus,
        pixel_xy_um=list_voxels[1],
        voxel_z_um=list_voxels[0], 
        channel_for_tracking=channel_for_tracking, 
        channel_folding=channel_folding, 
        CROP_SIZE_PX=crop_size,    
        max_crops_to_display=max_crops_to_display,  
        selected_time_point=selected_time_point,
        list_quality_text = list_quality_text,
        maximum_spots_cluster = maximum_spots_cluster,
        ml_threshold = ml_threshold,
        use_ml_for_spot_clasification = use_ml_for_spot_clasification,
        list_psfs = eff_psfs)

    return df_quantification