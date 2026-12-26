"""Experiment metadata writer extracted from ``microlive.gui.app``."""

import datetime
import getpass
import logging
import os
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np


class Metadata:
    def __init__(self, **kwargs):
        # Store all arguments as attributes
        for key, value in kwargs.items():
            setattr(self, key, value)

    def write_metadata(self):
        """Write comprehensive metadata report to text file."""
        line_width = 70
        separator = '=' * line_width
        sub_separator = '-' * line_width
        
        tmp_path = None
        try:
            target_path = Path(self.file_path)
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                dir=target_path.parent,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fd:
                tmp_path = Path(fd.name)
                # Helper functions
                def write_section(title):
                    fd.write(f'\n{separator}\n')
                    fd.write(f'{title.upper()}\n')
                    fd.write(f'{separator}\n')
                
                def write_subsection(title):
                    fd.write(f'\n{sub_separator}\n')
                    fd.write(f'{title}\n')
                    fd.write(f'{sub_separator}\n')
                
                def write_attr(label, attr_name, indent=4):
                    val = getattr(self, attr_name, 'N/A')
                    fd.write(f'{" " * indent}{label:.<40} {val}\n')
                
                def write_value(label, value, indent=4):
                    fd.write(f'{" " * indent}{label:.<40} {value}\n')
                
                # Header
                fd.write(separator + '\n')
                fd.write('MICROLIVE METADATA FILE\n')
                fd.write(separator + '\n\n')
                
                # Author Information
                write_section('Author Information')
                try:
                    write_value('Author', str(getpass.getuser()))
                    write_value('Hostname', str(socket.gethostname()))
                except Exception:
                    pass
                write_value('Created', datetime.datetime.today().strftime('%d %b %Y'))
                write_value('Time', datetime.datetime.now().strftime('%H:%M'))
                write_value('Operating System', sys.platform)
                
                # General Information
                write_section('General Information')
                write_attr('Data Folder Path', 'data_folder_path')
                n_images = len(self.list_images) if self.list_images else (len(self.list_names) if getattr(self, 'list_names', None) else 0)
                write_value('Number of Images', n_images)
                write_attr('Image Names', 'list_names')
                write_attr('Time Intervals', 'list_time_intervals')
                
                # Selected Image
                write_section('Selected Image')
                if (
                    self.list_names
                    and self.selected_image_index is not None
                    and 0 <= self.selected_image_index < len(self.list_names)
                ):
                    write_value('Image Name', str(self.list_names[self.selected_image_index]))
                write_attr('Time Interval (s)', 'time_interval_value')
                write_attr('Voxel Size YX (nm)', 'voxel_yx_nm')
                write_attr('Voxel Size Z (nm)', 'voxel_z_nm')
                write_attr('Channel Names', 'channel_names')
                write_attr('Number of Channels', 'number_color_channels')
                write_attr('Bit Depth', 'bit_depth')
                write_attr('Selected Image Index', 'selected_image_index')
                if self.image_stack is not None:
                    write_value('Image Dimensions (T,Z,Y,X,C)', str(self.image_stack.shape))
                else:
                    write_value('Image Dimensions', 'None')

                # Processing Frame Range (crop is the movie). Active frame/time are
                # zero-based within the crop; these bounds are the only record of cropping.
                write_subsection('Processing Frame Range')
                write_value('Frame Range Applied', getattr(self, 'frame_crop_applied', 'No'))
                write_value('Original Total Frames', getattr(self, 'source_total_frames', 'N/A'))
                write_value('Cropped Frames (0-based)',
                            f"{getattr(self, 'frame_crop_start', 0)} - {getattr(self, 'frame_crop_end', 0)}")
                write_value('Active Frame Count', getattr(self, 'active_frame_count', 'N/A'))
                
                # Registration
                write_subsection('Image Registration')
                registration_used = self.registered_image is not None
                write_value('Registration Applied', 'Yes' if registration_used else 'No')
                if registration_used:
                    write_value('Registration Mode', self.registration_mode)
                    if self.registration_roi:
                        write_value('ROI Bounds (y_min, y_max, x_min, x_max)', str(self.registration_roi))
                
                # Segmentation / Masks
                write_section('Segmentation / Masks')
                
                # Active mask source
                active_source = getattr(self, '_active_mask_source', 'none')
                write_value('Active Mask Source', active_source)
                
                write_subsection('Watershed / Manual Segmentation')
                segmentation_mode = getattr(self, 'segmentation_mode', None)
                has_segmentation_mask = self.segmentation_mask is not None
                write_value('Segmentation Mode', segmentation_mode if segmentation_mode else 'None')
                write_value('Mask Available', 'Yes' if has_segmentation_mask else 'No')
                
                # Report Z-slice used for segmentation
                z_used = getattr(self, 'segmentation_z_used_for_mask', -1)
                z_max = getattr(self, 'segmentation_z_max', 0)
                if z_used == -3:
                    z_info = 'Imported Mask'
                elif z_used == -2:
                    z_info = 'Cellpose Z-Optimized'
                elif z_used == -1:
                    z_info = 'Max Z-Projection'
                else:
                    z_info = f'{z_used} (of {z_max})' if z_max > 0 else str(z_used)
                write_value('Segmentation Z-Slice', z_info)
                
                # Check if masks were imported or generated by Cellpose
                masks_imported = getattr(self, 'masks_imported', False)
                has_cellpose_cyto = self.cellpose_masks_cyto is not None
                has_cellpose_nuc = self.cellpose_masks_nuc is not None
                
                if masks_imported and (has_cellpose_cyto or has_cellpose_nuc):
                    write_subsection('Imported Masks')
                    write_value('Source', 'Imported from TIFF files')
                    
                    # Check if TYX masks
                    use_tyx = getattr(self, 'use_tyx_masks', False)
                    write_value('Time-Varying (TYX)', 'Yes' if use_tyx else 'No (static YX)')
                    
                    if has_cellpose_cyto:
                        cyto_tyx = getattr(self, 'cellpose_masks_cyto_tyx', None)
                        cyto_src = cyto_tyx if (use_tyx and cyto_tyx is not None) else self.cellpose_masks_cyto
                        n_cells_cyto = int(np.sum(np.unique(cyto_src) > 0)) if cyto_src.size > 0 else 0
                        if use_tyx and cyto_tyx is not None:
                            write_value('Cytosol Mask', f'Yes ({n_cells_cyto} cells, {cyto_tyx.shape[0]} frames)')
                        else:
                            write_value('Cytosol Mask', f'Yes ({n_cells_cyto} cells)')
                    else:
                        write_value('Cytosol Mask', 'No')
                    
                    if has_cellpose_nuc:
                        nuc_tyx = getattr(self, 'cellpose_masks_nuc_tyx', None)
                        nuc_src = nuc_tyx if (use_tyx and nuc_tyx is not None) else self.cellpose_masks_nuc
                        n_cells_nuc = int(np.sum(np.unique(nuc_src) > 0)) if nuc_src.size > 0 else 0
                        if use_tyx and nuc_tyx is not None:
                            write_value('Nucleus Mask', f'Yes ({n_cells_nuc} cells, {nuc_tyx.shape[0]} frames)')
                        else:
                            write_value('Nucleus Mask', f'Yes ({n_cells_nuc} cells)')
                    else:
                        write_value('Nucleus Mask', 'No')
                else:
                    write_subsection('Cellpose Segmentation')
                    use_tyx = getattr(self, 'use_tyx_masks', False)
                    write_value('Time-Varying (TYX)', 'Yes' if use_tyx else 'No (static YX)')
                    
                    if has_cellpose_cyto:
                        cyto_tyx = getattr(self, 'cellpose_masks_cyto_tyx', None)
                        cyto_src = cyto_tyx if (use_tyx and cyto_tyx is not None) else self.cellpose_masks_cyto
                        n_cells_cyto = int(np.sum(np.unique(cyto_src) > 0)) if cyto_src.size > 0 else 0
                        if use_tyx and cyto_tyx is not None:
                            write_value('Cytosol Segmented', f'Yes ({n_cells_cyto} cells, {cyto_tyx.shape[0]} frames)')
                        else:
                            write_value('Cytosol Segmented', f'Yes ({n_cells_cyto} cells)')
                    else:
                        write_value('Cytosol Segmented', 'No')
                    
                    if has_cellpose_nuc:
                        nuc_tyx = getattr(self, 'cellpose_masks_nuc_tyx', None)
                        nuc_src = nuc_tyx if (use_tyx and nuc_tyx is not None) else self.cellpose_masks_nuc
                        n_cells_nuc = int(np.sum(np.unique(nuc_src) > 0)) if nuc_src.size > 0 else 0
                        if use_tyx and nuc_tyx is not None:
                            write_value('Nucleus Segmented', f'Yes ({n_cells_nuc} cells, {nuc_tyx.shape[0]} frames)')
                        else:
                            write_value('Nucleus Segmented', f'Yes ({n_cells_nuc} cells)')
                    else:
                        write_value('Nucleus Segmented', 'No')

                # Record non-contiguous external mask label mapping (FLOW-02)
                use_tyx_map = getattr(self, 'use_tyx_masks', False)
                ref_map_arr = None
                if use_tyx_map and getattr(self, 'cellpose_masks_cyto_tyx', None) is not None:
                    ref_map_arr = self.cellpose_masks_cyto_tyx
                elif getattr(self, 'cellpose_masks_cyto', None) is not None:
                    ref_map_arr = self.cellpose_masks_cyto
                elif use_tyx_map and getattr(self, 'cellpose_masks_nuc_tyx', None) is not None:
                    ref_map_arr = self.cellpose_masks_nuc_tyx
                elif getattr(self, 'cellpose_masks_nuc', None) is not None:
                    ref_map_arr = self.cellpose_masks_nuc
                if ref_map_arr is not None and ref_map_arr.size > 0:
                    sorted_lbls = sorted(int(v) for v in np.unique(ref_map_arr) if v > 0)
                    if sorted_lbls and sorted_lbls != list(range(1, len(sorted_lbls) + 1)):
                        mapping_str = ', '.join(f'{idx}->{lbl}' for idx, lbl in enumerate(sorted_lbls))
                        write_value('Mask Label Mapping (cell_id->px)', mapping_str)
                
                # Photobleaching
                write_section('Photobleaching')
                write_attr('Correction Applied', 'photobleaching_calculated')
                write_attr('Mode', 'photobleaching_mode')
                write_attr('Radius (px)', 'photobleaching_radius')
                # Add decay rates per channel if available
                if hasattr(self, 'photobleaching_data') and self.photobleaching_data is not None:
                    decay_rates = self.photobleaching_data.get('decay_rates', [])
                    if decay_rates is not None and len(decay_rates) > 0:
                        num_channels = len(decay_rates) // 2
                        for ch in range(num_channels):
                            k_fit = decay_rates[2 * ch]
                            I0_fit = decay_rates[2 * ch + 1]
                            k_str = f'{float(k_fit):.6e}' if (k_fit is not None and np.isfinite(float(k_fit))) else 'N/A'
                            i0_str = f'{float(I0_fit):.2f}' if (I0_fit is not None and np.isfinite(float(I0_fit))) else 'N/A'
                            write_value(f'Channel {ch} Decay Rate (k)', k_str)
                            write_value(f'Channel {ch} Initial Intensity (I0)', i0_str)
                
                # Tracking Parameters
                write_section('Tracking Parameters')
                
                # Report tracked channels summary
                tracked_channels = getattr(self, 'tracked_channels', [])
                if tracked_channels:
                    write_value('Tracked Channels', ', '.join([str(ch) for ch in sorted(tracked_channels)]))
                
                # Per-channel tracking parameters
                params_per_channel = getattr(self, 'tracking_parameters_per_channel', {})
                if params_per_channel:
                    write_subsection('Per-Channel Parameters')
                    for ch in sorted(params_per_channel.keys()):
                        params = params_per_channel[ch]
                        # Show if this was detection-only or full tracking
                        is_detection_only = params.get('detection_only', False)
                        analysis_type = 'Detection Only (no linking)' if is_detection_only else 'Full Tracking (with linking)'
                        write_value(f'Channel {ch} Analysis Type', analysis_type)
                        write_value(f'Channel {ch} Threshold', f"{params.get('threshold', 'N/A')}")
                        write_value(f'Channel {ch} YX Spot Size (px)', f"{params.get('yx_spot_size_in_px', 'N/A')}")
                        write_value(f'Channel {ch} Z Spot Size (px)', f"{params.get('z_spot_size_in_px', 'N/A')}")
                        write_value(f'Channel {ch} Cluster Radius (nm)', f"{params.get('cluster_radius_nm', 'N/A')}")
                        write_value(f'Channel {ch} Max Cluster Size', f"{params.get('maximum_spots_cluster', 'N/A')}")
                        write_value(f'Channel {ch} Max Range Search (px)', f"{params.get('maximum_range_search_pixels', 'N/A')}")
                        write_value(f'Channel {ch} Memory', f"{params.get('memory', 'N/A')}")
                        write_value(f'Channel {ch} Min Trajectory Length', f"{params.get('min_length_trajectory', 'N/A')}")
                        mode = '2D Projection' if params.get('use_maximum_projection', False) else '3D Volume'
                        write_value(f'Channel {ch} Tracking Mode', mode)
                        fixed_thresh = 'Yes' if params.get('use_fixed_threshold', False) else 'No'
                        write_value(f'Channel {ch} Fixed Threshold', fixed_thresh)
                        fast_fit = 'Yes' if params.get('fast_gaussian_fit', False) else 'No'
                        write_value(f'Channel {ch} Fast Gaussian Fit', fast_fit)
                        write_value(f'Channel {ch} SNR Method', params.get('snr_method', 'N/A'))
                        fd.write('\n')  # Blank line between channels
                else:
                    # Fallback to current parameters if no per-channel data
                    write_subsection('Spot Detection')
                    
                    # Report the final threshold used for tracking
                    final_threshold = getattr(self, 'user_selected_threshold', None)
                    if final_threshold is not None and final_threshold > 0:
                        write_value('Final Threshold for Tracking', f'{float(final_threshold):.6g}')
                    else:
                        write_value('Final Threshold for Tracking', 'Not set (use Auto)')
                    
                    write_attr('YX Spot Size (px)', 'yx_spot_size_in_px')
                    write_attr('Z Spot Size (px)', 'z_spot_size_in_px')
                    write_attr('Cluster Radius (nm)', 'cluster_radius_nm')
                    write_attr('Max Spots per Cluster', 'maximum_spots_cluster')
                    write_attr('Separate Clusters and Spots', 'separate_clusters_and_spots')
                    
                    write_subsection('Trajectory Linking')
                    write_attr('Min Trajectory Length', 'min_length_trajectory')
                    write_attr('Max Search Range (px)', 'maximum_range_search_pixels')
                    write_attr('Memory (frames)', 'memory')
                    write_attr('Link Using 3D Coordinates', 'link_using_3d_coordinates')
                
                write_subsection('Channels')
                # Report multi-channel tracking if available
                if hasattr(self, 'tracked_channels') and self.tracked_channels:
                    write_value('Tracked Channels', str(self.tracked_channels))
                else:
                    # Fall back to legacy single-channel attribute
                    write_attr('Spot Detection Channel', 'channels_spots')
                # Determine active compartment channels for metadata without fabricating IDs
                cyto_prov = getattr(self, '_cyto_mask_provenance', None)
                nuc_prov = getattr(self, '_nuc_mask_provenance', None)
                if cyto_prov is not None:
                    write_value('Cytosol Channel', cyto_prov)
                else:
                    write_attr('Cytosol Channel', 'channels_cytosol')
                if nuc_prov is not None:
                    write_value('Nucleus Channel', nuc_prov)
                else:
                    write_attr('Nucleus Channel', 'channels_nucleus')
                
                write_subsection('Options')
                write_attr('Use Fixed Threshold', 'use_fixed_threshold')
                write_value('Threshold Units', 'raw_intensity')
                write_attr('Use Fixed Spot Size for Intensity', 'use_fixed_size_for_intensity_calculation')
                write_attr('Fast Gaussian Fit', 'fast_gaussian_fit')
                write_attr('SNR Method', 'snr_method')
                if self.use_maximum_projection:
                    write_value('Projection Mode', '2D Maximum Projection (Trackpy)')
                else:
                    write_value('Projection Mode', '3D (Big-FISH + Trackpy)')
                combo_widget = getattr(self, 'image_source_combo', None)
                if hasattr(combo_widget, 'currentText'):
                    combo_text = combo_widget.currentText()
                elif isinstance(combo_widget, str) and combo_widget:
                    combo_text = combo_widget
                else:
                    combo_text = getattr(self, 'image_source_combo_value', '')
                params_per_channel = getattr(self, 'tracking_parameters_per_channel', {}) or {}
                used_flags = [
                    bool(p.get('used_photobleaching_corrected_image'))
                    for p in params_per_channel.values()
                    if isinstance(p, dict) and 'used_photobleaching_corrected_image' in p
                ]
                if used_flags:
                    using_corrected = 'Mixed' if any(used_flags) and not all(used_flags) else ('Yes' if all(used_flags) else 'No')
                else:
                    using_corrected = 'Yes' if ('Corrected' in str(combo_text) and bool(getattr(self, 'photobleaching_calculated', False))) else 'No'
                write_value('Using Photobleaching Corrected Image', using_corrected)
                
                # MSD Results (from dedicated MSD tab)
                write_subsection('MSD Results')
                msd_ch = getattr(self, 'tracking_msd_channel', None)
                msd_mode = getattr(self, 'tracking_msd_mode', None)
                msd_D = getattr(self, 'tracking_D_um2_s', None)
                msd_D_px = getattr(self, 'tracking_D_px2_s', None)
                fit_requested = getattr(self, 'tracking_msd_fit_points_requested', None)
                fit_used = getattr(self, 'tracking_msd_fit_points_used', None)
                fit_lag_start = getattr(self, 'tracking_msd_fit_lag_start_s', None)
                fit_lag_end = getattr(self, 'tracking_msd_fit_lag_end_s', None)
                display_D = getattr(self, 'tracking_msd_display_D_um2_s', None)
                display_D_px = getattr(self, 'tracking_msd_display_D_px2_s', None)
                display_std = getattr(self, 'tracking_msd_display_D_std_um2_s', None)
                display_std_px = getattr(self, 'tracking_msd_display_D_std_px2_s', None)
                msd_alpha = getattr(self, 'tracking_msd_alpha', None)
                msd_alpha_se = getattr(self, 'tracking_msd_alpha_std_err', None)
                msd_alpha_ci = (
                    getattr(self, 'tracking_msd_alpha_ci95_low', None),
                    getattr(self, 'tracking_msd_alpha_ci95_high', None),
                )
                msd_k_alpha = getattr(self, 'tracking_msd_K_alpha_um2_s_alpha', None)
                msd_k_alpha_px = getattr(self, 'tracking_msd_K_alpha_px2_s_alpha', None)
                k_alpha_pixel_label = (
                    'Generalized K_alpha (XY-equivalent px²/s^alpha)'
                    if msd_mode == '3D'
                    else 'Generalized K_alpha (px²/s^alpha)'
                )
                msd_k_alpha_se = getattr(self, 'tracking_msd_K_alpha_std_err_um2_s_alpha', None)
                msd_k_alpha_ci = (
                    getattr(self, 'tracking_msd_K_alpha_ci95_low', None),
                    getattr(self, 'tracking_msd_K_alpha_ci95_high', None),
                )
                anomalous_offset = getattr(self, 'tracking_msd_anomalous_offset_um2', None)
                anomalous_pseudo_r2 = getattr(self, 'tracking_msd_anomalous_pseudo_r_squared', None)
                anomalous_aicc = getattr(self, 'tracking_msd_anomalous_aicc', None)
                normal_aicc = getattr(self, 'tracking_msd_normal_aicc', None)
                normal_offset = getattr(self, 'tracking_msd_normal_offset_um2', None)
                normal_r_squared = getattr(self, 'tracking_msd_normal_r_squared', None)
                classification = getattr(self, 'tracking_msd_motion_classification', None)
                normal_equation = getattr(self, 'tracking_msd_normal_fit_equation', None)
                anomalous_equation = getattr(self, 'tracking_msd_anomalous_fit_equation', None)
                fit_domain = getattr(self, 'tracking_msd_fit_domain', None)
                display_model = getattr(self, 'tracking_msd_display_model', None)
                anomalous_status = getattr(self, 'tracking_msd_anomalous_fit_status', None)
                summary_method = getattr(self, 'tracking_msd_summary_method', None)
                if msd_ch is not None:
                    write_value('MSD Calculated for Channel', msd_ch)
                if msd_mode is not None:
                    write_value('MSD Mode', msd_mode)
                if fit_requested is not None:
                    write_value('Fit Lag Points Requested', fit_requested)
                if fit_used is not None:
                    write_value('Fit Lag Points Used', fit_used)
                if fit_lag_start is not None and fit_lag_end is not None:
                    write_value('Fitted Lag-Time Range (s)', f'{fit_lag_start:.6g} - {fit_lag_end:.6g}')
                if msd_D is not None:
                    write_value('Ensemble Diffusion Coefficient (µm²/s)', f'{msd_D:.4e}')
                if msd_D_px is not None:
                    write_value('Ensemble Diffusion Coefficient (px²/s)', f'{msd_D_px:.4e}')
                if summary_method is not None:
                    write_value('Displayed Summary Method', summary_method)
                if display_D is not None:
                    display_text = f'{display_D:.4e}'
                    if display_std is not None and np.isfinite(display_std):
                        display_text += f' +/- {display_std:.4e}'
                    else:
                        display_text += ' (SE unavailable)'
                    write_value('Displayed Diffusion Coefficient (µm²/s)', display_text)
                if display_D_px is not None:
                    display_px_text = f'{display_D_px:.4e}'
                    if display_std_px is not None and np.isfinite(display_std_px):
                        display_px_text += f' +/- {display_std_px:.4e}'
                    else:
                        display_px_text += ' (SE unavailable)'
                    write_value('Displayed Diffusion Coefficient (px²/s)', display_px_text)
                if msd_alpha is not None and np.isfinite(msd_alpha):
                    alpha_text = f'{msd_alpha:.6g}'
                    if msd_alpha_se is not None and np.isfinite(msd_alpha_se):
                        alpha_text += f' +/- {msd_alpha_se:.6g}'
                    write_value('Anomalous Exponent Alpha', alpha_text)
                if all(value is not None and np.isfinite(value) for value in msd_alpha_ci):
                    write_value('Approximate Alpha 95% CI', f'{msd_alpha_ci[0]:.6g} - {msd_alpha_ci[1]:.6g}')
                if msd_k_alpha is not None and np.isfinite(msd_k_alpha):
                    k_text = f'{msd_k_alpha:.6e}'
                    if msd_k_alpha_se is not None and np.isfinite(msd_k_alpha_se):
                        k_text += f' +/- {msd_k_alpha_se:.6e}'
                    write_value('Generalized K_alpha (µm²/s^alpha)', k_text)
                if msd_k_alpha_px is not None and np.isfinite(msd_k_alpha_px):
                    write_value(k_alpha_pixel_label, f'{msd_k_alpha_px:.6e}')
                if all(value is not None and np.isfinite(value) for value in msd_k_alpha_ci):
                    write_value('Approximate K_alpha 95% CI (µm²/s^alpha)', f'{msd_k_alpha_ci[0]:.6e} - {msd_k_alpha_ci[1]:.6e}')
                if anomalous_offset is not None and np.isfinite(anomalous_offset):
                    write_value('Anomalous MSD Offset (µm²)', f'{anomalous_offset:.6e}')
                if normal_aicc is not None and np.isfinite(normal_aicc):
                    write_value('Normal Fit AICc', f'{normal_aicc:.6g}')
                if normal_offset is not None and np.isfinite(normal_offset):
                    write_value('Normal MSD Offset (µm²)', f'{normal_offset:.6e}')
                if normal_r_squared is not None and np.isfinite(normal_r_squared):
                    write_value('Normal Fit R²', f'{normal_r_squared:.6g}')
                if anomalous_aicc is not None and np.isfinite(anomalous_aicc):
                    write_value('Anomalous Fit AICc', f'{anomalous_aicc:.6g}')
                if anomalous_pseudo_r2 is not None and np.isfinite(anomalous_pseudo_r2):
                    write_value('Anomalous Pseudo-R²', f'{anomalous_pseudo_r2:.6g}')
                if classification is not None:
                    write_value('Fit-Based Motion Classification', classification)
                if normal_equation:
                    write_value('Normal Fit Equation', normal_equation)
                if anomalous_equation:
                    write_value('Anomalous Fit Equation', anomalous_equation)
                if fit_domain:
                    write_value('Fit Domain', fit_domain)
                if display_model:
                    write_value('MSD Display Choice (plot only)', display_model)
                if anomalous_status:
                    write_value('Anomalous Fit Status', anomalous_status)
                write_value('Anomalous CI Caveat', 'Approximate covariance interval; MSD lag points are correlated')
                if msd_ch is None and msd_D is None:
                    write_value('Note', 'MSD not yet calculated in MSD tab')
                
                # Correlation Parameters
                write_section('Correlation Parameters')
                write_attr('Fit Type', 'correlation_fit_type')
                write_attr('Baseline Correction', 'correct_baseline')
                write_attr('Decorrelation Threshold', 'de_correlation_threshold')
                write_attr('Min Data in Trajectory (%)', 'min_percentage_data_in_trajectory')
                write_attr('Max Lag Index for Fit', 'index_max_lag_for_fit')
                write_attr('Multi-Tau', 'multi_tau')
                write_attr('Multi-Tau Raw Points', 'multi_tau_raw_points')
                write_attr('Multi-Tau Bins per Stage', 'multi_tau_bins_per_stage')
                
                # Colocalization / ML
                write_section('Colocalization Parameters')
                
                write_subsection('Visual (ML/Intensity)')
                write_attr('Method', 'colocalization_method')
                write_attr('Threshold Value', 'colocalization_threshold_value')
                write_attr('ML Threshold', 'ml_threshold_input')
                vis_res = getattr(self, 'colocalization_results', None)
                df_vis = getattr(self, 'df_colocalization', None)
                if vis_res or (df_vis is not None and not getattr(df_vis, 'empty', True)):
                    write_value('Analysis Performed', 'Yes')
                    if isinstance(vis_res, dict) and 'colocalization_percentage' in vis_res:
                        write_value('Colocalization %', f"{float(vis_res['colocalization_percentage']):.2f}%")
                else:
                    write_value('Analysis Performed', 'No')

                # Manual Verification Summary (FLOW-14)
                n_vv = int(getattr(self, '_n_verify_visual', 0) or 0)
                n_vv_pos = int(getattr(self, '_n_verify_visual_pos', 0) or 0)
                n_vd = int(getattr(self, '_n_verify_distance', 0) or 0)
                n_vd_pos = int(getattr(self, '_n_verify_distance_pos', 0) or 0)
                if n_vv > 0 or n_vd > 0:
                    write_subsection('Manual Verification')
                    if n_vv > 0:
                        write_value('Verify Visual', f'{n_vv_pos}/{n_vv} ({100.0 * n_vv_pos / n_vv:.2f}%)')
                    if n_vd > 0:
                        write_value('Verify Distance', f'{n_vd_pos}/{n_vd} ({100.0 * n_vd_pos / n_vd:.2f}%)')
                
                # Distance Colocalization
                write_subsection('Distance-Based')
                dist_results = getattr(self, 'distance_coloc_results', None)
                if dist_results:
                    ch0 = dist_results.get('channel_0', 'N/A')
                    ch1 = dist_results.get('channel_1', 'N/A')
                    threshold_px = dist_results.get('threshold_distance_px', 'N/A')
                    threshold_nm = dist_results.get('threshold_distance_nm', 'N/A')
                    use_3d = dist_results.get('use_3d', False)
                    
                    write_value('Analysis Performed', 'Yes')
                    write_value('Channel 0', ch0)
                    write_value('Channel 1', ch1)
                    write_value('Distance Threshold (px)', threshold_px)
                    write_value('Distance Threshold (nm)', threshold_nm)
                    write_value('3D Distance', 'Yes' if use_3d else 'No')
                    
                    # Add summary statistics from frame-correct tracking data
                    cell_selection = dist_results.get('cell_selection')
                    df_tracking = getattr(self, 'df_tracking', None)
                    if df_tracking is not None and 'is_colocalized_distance' in df_tracking.columns:
                        df_eval = df_tracking[
                            df_tracking['spot_type'].isin([ch0, ch1]) &
                            df_tracking['is_colocalized_distance'].notna()
                        ].copy()
                        if cell_selection is not None and cell_selection >= 0:
                            df_eval = df_eval[df_eval['cell_id'] == cell_selection]
                        coloc_mask = df_eval['is_colocalized_distance'].astype(bool)
                        total_coloc = int(((df_eval['spot_type'] == ch0) & coloc_mask).sum())
                        total_ch0_only = int(((df_eval['spot_type'] == ch0) & ~coloc_mask).sum())
                        total_ch1_only = int(((df_eval['spot_type'] == ch1) & ~coloc_mask).sum())
                        total_unique = total_ch0_only + total_ch1_only + total_coloc
                        pct_coloc = 100 * total_coloc / total_unique if total_unique > 0 else 0
                        
                        write_value('Colocalized Spots', total_coloc)
                        write_value(f'Ch{ch0} Only', total_ch0_only)
                        write_value(f'Ch{ch1} Only', total_ch1_only)
                        write_value('Total Unique Spots', total_unique)
                        write_value('Colocalization %', f'{pct_coloc:.2f}%')
                        # Append dual trajectory/frame metrics only when particle identity exists (FLOW-11)
                        if ('unique_particle' in df_eval.columns) or ('particle' in df_eval.columns):
                            ch0_eval = df_eval[df_eval['spot_type'] == ch0]
                            n_ch0_det = int(len(ch0_eval))
                            pct_frame = (100.0 * total_coloc / n_ch0_det) if n_ch0_det > 0 else 0.0
                            grp_key = 'unique_particle' if 'unique_particle' in ch0_eval.columns else 'particle'
                            if not ch0_eval.empty:
                                grp_any = ch0_eval['is_colocalized_distance'].astype(bool).groupby(ch0_eval[grp_key]).any()
                                n_ch0_traj = int(len(grp_any))
                                n_coloc_traj = int(grp_any.sum())
                                pct_traj = (100.0 * n_coloc_traj / n_ch0_traj) if n_ch0_traj > 0 else 0.0
                            else:
                                n_ch0_traj, n_coloc_traj, pct_traj = 0, 0, 0.0
                            write_value(f'Ch{ch0} Trajectory Colocalization %', f'{pct_traj:.2f}% ({n_coloc_traj}/{n_ch0_traj})')
                            write_value(f'Ch{ch0} Frame Colocalization %', f'{pct_frame:.2f}% ({total_coloc}/{n_ch0_det})')
                else:
                    write_value('Analysis Performed', 'No')
                
                # Reproducibility
                write_section('Environment')
                write_value('Python Version', sys.version.split()[0])
                
                # Footer
                fd.write(f'\n{separator}\n')
                fd.write('END OF METADATA\n')
                fd.write(separator + '\n')
            os.replace(tmp_path, target_path)
            tmp_path = None
            return True

        except Exception as e:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            logging.error("Error writing metadata: %s", e)
            return False
