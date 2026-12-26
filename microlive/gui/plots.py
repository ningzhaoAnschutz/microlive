"""Plotting helpers extracted from ``microlive.gui.app``."""

import logging
import weakref

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from scipy.optimize import curve_fit
from scipy.stats import linregress


def _percentile_ylim_bounds(values, min_pct, max_pct):
    """Compute finite y-axis bounds with percentiles clamped to [0, 100].

    Negative ``min_pct`` adds proportional padding below the lower percentile
    instead of raising a ``ValueError`` from ``np.percentile``.
    """
    vals = np.asarray(values, dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return np.nan, np.nan
    min_f = float(min_pct)
    max_f = float(max_pct)
    safe_lo = max(0.0, min(100.0, min_f))
    safe_hi = max(0.0, min(100.0, max_f))
    if safe_lo > safe_hi:
        safe_lo, safe_hi = safe_hi, safe_lo
    y_lo = float(np.percentile(finite, safe_lo))
    y_hi = float(np.percentile(finite, safe_hi))
    if min_f < 0.0:
        span = (y_hi - y_lo) if y_hi > y_lo else 1.0
        y_lo -= (abs(min_f) / 100.0) * span
    return y_lo, y_hi


class Plots:
    def __init__(self, gui):
        if gui is None:
            self._gui_ref = None
        else:
            try:
                self._gui_ref = weakref.ref(gui)
            except TypeError:
                self._gui_ref = lambda: gui

    @property
    def gui(self):
        """Return the owning GUI instance if still alive."""
        return self._gui_ref() if self._gui_ref is not None else None
    def plot_matrix_pair_crops(self, mean_crop, crop_size=11, plot_name=None, save_plots=False, plot_title=None,
                            max_crops_to_display=None, flag_vector=None, selected_channels=(0, 1), number_columns=20,
                            spacer_size=2, figure=None, show_text_ds=False, crop_spacing=5, flag_color="red"):
        """
        Plot pairs of image crops from different channels side by side in a grid layout.
        
        Creates a visualization where each crop shows two selected channels concatenated 
        horizontally with a spacer between them. Crops are arranged in a grid format
        and can be flagged with colored borders.
        
        Parameters
        ----------
        mean_crop : numpy.ndarray
            3D array of shape (height, width, channels) containing the crop data.
            Height should be divisible by crop_size to determine number of particles.
        crop_size : int, default=11
            Size of each individual crop in pixels (assumes square crops).
        plot_name : str, optional
            Name for the plot (not currently used in implementation).
        save_plots : bool, default=False
            Whether to save the plots (not currently used in implementation).
        plot_title : str, optional
            Title for the plot (not currently used in implementation).
        max_crops_to_display : int, optional
            Maximum number of crops to display. If None, displays all available crops.
        flag_vector : array-like, optional
            Boolean array indicating which crops to flag with colored borders.
            Must have same length as number of crops.
        selected_channels : tuple, default=(0, 1)
            Tuple of two channel indices to display side by side.
        number_columns : int, default=20
            Number of columns in the grid layout.
        spacer_size : int, default=2
            Width of the white spacer between the two channels in each crop pair.
        figure : matplotlib.figure.Figure, optional
            Existing figure to use for plotting. If None, creates a new Figure.
        show_text_ds : bool, default=False
            Whether to show text (not currently used in implementation).
        crop_spacing : int, default=5
            Spacing between crops in the grid layout.
        flag_color : str, default="red"
            Color for flagging crops (any Matplotlib color specification).
        
        Returns
        -------
        None
            Modifies the provided figure or creates a new one with the crop visualization.
        
        Notes
        -----
        - Each channel is individually normalized to 0-255 range for display
        - Flagged crops get a red border on the top 2 rows of pixels
        - The function assumes the input mean_crop has particles stacked vertically
        - Images are resized using LANCZOS interpolation for better quality
        """
        def resize_image_to_target(image, target_size):
            image_pil = Image.fromarray(image)
            image_pil = image_pil.resize(target_size, Image.LANCZOS)
            return np.array(image_pil)

        number_color_channels = mean_crop.shape[-1]
        num_particles = mean_crop.shape[0] // crop_size
        if max_crops_to_display is None:
            max_crops_to_display = num_particles
        num_crops = min(num_particles, max_crops_to_display)
        num_rows = int(np.ceil(num_crops / number_columns))
        single_crop_width = crop_size * 2 + spacer_size
        single_crop_height = crop_size
        total_crop_width = single_crop_width + crop_spacing * 2
        total_crop_height = single_crop_height + crop_spacing * 2
        canvas_width = number_columns * total_crop_width
        canvas_height = num_rows * total_crop_height
        background_color = 0
        big_image = np.full((canvas_height, canvas_width, 3), background_color, dtype=np.uint8)
        spacer = np.full((crop_size, spacer_size), 255, dtype=np.uint8)
        target_size = (single_crop_width, single_crop_height)
        flag_rgb = (
            (np.array(mcolors.to_rgb(flag_color)) * 255).astype(np.uint8)
            if flag_vector is not None
            else None
        )
        idx = 0
        for row in range(num_rows):
            for col in range(number_columns):
                if idx < num_crops:
                    crop_img = mean_crop[idx * crop_size: (idx + 1) * crop_size, :, :]
                    combined_img_list = []
                    for ch in selected_channels:
                        if ch < number_color_channels:
                            channel_img = crop_img[:, :, ch]
                            ch_min = np.nanmin(channel_img)
                            ch_max = np.nanmax(channel_img)
                            ch_range = ch_max - ch_min
                            if ch_range > 0:
                                norm_channel_img = ((channel_img - ch_min) / ch_range * 255).astype(np.uint8)
                            else:
                                norm_channel_img = np.zeros_like(channel_img, dtype=np.uint8)
                            combined_img_list.append(norm_channel_img)
                        else:
                            combined_img_list.append(np.zeros_like(crop_img[:, :, 0], dtype=np.uint8))
                    # Dynamically concatenate images with spacers
                    if len(combined_img_list) > 1:
                        combined_parts = []
                        for i, img in enumerate(combined_img_list):
                            combined_parts.append(img)
                            if i < len(combined_img_list) - 1:
                                combined_parts.append(spacer)
                        combined_img = np.concatenate(combined_parts, axis=1)
                    elif len(combined_img_list) == 1:
                        combined_img = combined_img_list[0]
                    else:
                        # Should not happen given logic above, but safe fallback
                        combined_img = np.zeros((crop_size, crop_size), dtype=np.uint8)
                    if combined_img.shape != (single_crop_height, single_crop_width):
                        combined_img = resize_image_to_target(combined_img, target_size)
                    combined_img_rgb = np.stack([combined_img, combined_img, combined_img], axis=-1)
                    if flag_rgb is not None and flag_vector[idx]:
                        combined_img_rgb[0:2, :, :] = flag_rgb
                    start_y = row * total_crop_height + crop_spacing
                    end_y = start_y + single_crop_height
                    start_x = col * total_crop_width + crop_spacing
                    end_x = start_x + single_crop_width
                    big_image[start_y:end_y, start_x:end_x, :] = combined_img_rgb
                idx += 1
        if figure is None:
            fig = Figure()
        else:
            fig = figure
            fig.clear()
        
        # Add subplot with no padding to maximize image display area
        ax = fig.add_subplot(111)
        ax.imshow(big_image)
        ax.axis('off')
        
        # Full-bleed layout - remove all padding to fill available space
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.patch.set_facecolor('black')


    def plot_autocorrelation(self, mean_correlation, error_correlation, lags, correlations_array=None,
                            time_interval_between_frames_in_seconds=1, channel_label=0,
                            index_max_lag_for_fit=None, start_lag=0, line_color='blue',
                            plot_title=None, fit_type='linear', de_correlation_threshold=0.05,
                            normalize_plot_with_g0=False, axes=None, max_lag_index=None, plot_individual_trajectories=False,
                            y_min_percentile=None, y_max_percentile=None, verbose=False, label_prefix=None):
        """Plot autocorrelation with optional linear or exponential decay fit."""
        
        def single_exponential_decay(tau, A, tau_c, C):
            return A * np.exp(-tau / tau_c) + C
        if axes is None:
            fig = Figure(figsize=(6, 4))
            ax = fig.add_subplot(111)
        else:
            ax = axes
        start_lag = int(start_lag)
        norm_val = mean_correlation[start_lag] if len(mean_correlation) > start_lag else np.nan
        if normalize_plot_with_g0 and np.isfinite(norm_val) and norm_val != 0:
            normalized_correlation = mean_correlation / norm_val
            err_to_plot = error_correlation / abs(norm_val)
        else:
            normalized_correlation = mean_correlation
            err_to_plot = error_correlation
        mean_label = f"{label_prefix} Mean" if label_prefix else "Mean"
        ax.plot(lags[start_lag:], normalized_correlation[start_lag:], 'o-', color=line_color, linewidth=2, label=mean_label, alpha=0.5)
        ax.fill_between(lags[start_lag:],
                        normalized_correlation[start_lag:] - err_to_plot[start_lag:],
                        normalized_correlation[start_lag:] + err_to_plot[start_lag:],
                        color=line_color, alpha=0.1)
        # plotting individual trajectories.
        if plot_individual_trajectories and correlations_array is not None:
            ind_scale = norm_val if (normalize_plot_with_g0 and np.isfinite(norm_val) and norm_val != 0) else 1.0
            for i in range(correlations_array.shape[0]):
                ax.plot(lags[start_lag:], correlations_array[i][start_lag:] / ind_scale, '-', color='cyan', linewidth=1, alpha=0.5)
        if fit_type == 'linear':
            decorrelation_successful = False
            if index_max_lag_for_fit is None:
                index_max_lag_for_fit = normalized_correlation.shape[0]
            else:
                index_max_lag_for_fit = int(index_max_lag_for_fit)
            de_correlation_threshold_value = None
            try:
                thresh_idx = min(
                    max(start_lag, index_max_lag_for_fit + start_lag),
                    normalized_correlation.shape[0] - 1,
                )
                de_correlation_threshold_value = normalized_correlation[thresh_idx]
                decorrelation_successful = True
                logging.debug(f"Decorrelation threshold value: {de_correlation_threshold_value}")
            except Exception as e:
                logging.debug(f"Could not find the decorrelation point automatically: {e}")
                decorrelation_successful = False

            if decorrelation_successful:
                lags_arr = np.asarray(lags, dtype=float)
                autocorrelations = np.asarray(normalized_correlation[start_lag:], dtype=float)
                start_lag_time = float(lags_arr[start_lag])
                fit_stop = min(
                    len(lags_arr),
                    len(normalized_correlation),
                    start_lag + max(0, index_max_lag_for_fit),
                )
                n_rel = max(0, fit_stop - start_lag)
                selected_lags = lags_arr[start_lag + 1:start_lag + n_rel]
                selected_autocorrelations = autocorrelations[1:n_rel]
                finite_mask = np.isfinite(selected_lags) & np.isfinite(selected_autocorrelations)
                selected_lags = selected_lags[finite_mask]
                selected_autocorrelations = selected_autocorrelations[finite_mask]

                if selected_lags.size >= 2 and np.ptp(selected_lags) > 0:
                    try:
                        slope, intercept, _, _, _ = linregress(selected_lags, selected_autocorrelations)
                        if np.isfinite(slope) and np.isfinite(intercept) and slope < 0:
                            dwell_time = float(-intercept / slope)
                            first_fit_lag = float(selected_lags[0])
                            if np.isfinite(dwell_time) and dwell_time > first_fit_lag:
                                proj_lags = np.array([start_lag_time, dwell_time], dtype=float)
                                proj_vals = np.array(
                                    [slope * start_lag_time + intercept, 0.0],
                                    dtype=float,
                                )
                                if label_prefix:
                                    fit_label = f'{label_prefix} Fit (Dwell={dwell_time:.1f}s)'
                                    ax.plot(proj_lags, proj_vals, 'r-', label=fit_label)
                                else:
                                    ax.plot(proj_lags, proj_vals, 'r-', label='Linear Fit')
                                    base_amp = (
                                        autocorrelations[0]
                                        if (autocorrelations.size > 0 and np.isfinite(autocorrelations[0]))
                                        else np.nanmax(selected_autocorrelations)
                                    )
                                    max_value = float(base_amp) * 0.8
                                    if np.isfinite(max_value):
                                        fit_end_idx = min(
                                            len(lags_arr) - 1,
                                            max(start_lag, start_lag + index_max_lag_for_fit),
                                        )
                                        text_x = 0.5 * (start_lag_time + float(lags_arr[fit_end_idx]))
                                        text_str = f"Dwell Time: {dwell_time:.1f} s"
                                        props = dict(boxstyle='round', facecolor='white', alpha=0.9)
                                        ax.text(text_x, max_value, s=text_str, color='black', bbox=props, fontsize=9)
                            else:
                                logging.debug(
                                    f"Skipping linear dwell-time projection: dwell_time={dwell_time} <= first_fit_lag={first_fit_lag}"
                                )
                        else:
                            logging.debug(
                                f"Skipping linear dwell-time fit: non-decaying slope={slope}, intercept={intercept}"
                            )
                    except Exception as e:
                        logging.error(f"Error in linear fit: {e}")
                else:
                    logging.debug("Skipping linear dwell-time fit: fewer than 2 finite lag points.")
            if de_correlation_threshold_value is not None and np.isfinite(de_correlation_threshold_value):
                decorr_line = ax.axhline(y=de_correlation_threshold_value, color='r', linestyle='--', linewidth=1, label='Decor. Threshold')
                decorr_line._is_decorr_line = True
            if plot_title is None:
                plot_title = f'Linear Fit (Signal {channel_label})'
            ax.set_title(plot_title, fontsize=10)
        elif fit_type == 'exponential':
            if index_max_lag_for_fit is not None:
                G_tau = normalized_correlation[start_lag:index_max_lag_for_fit]
                taus = lags[start_lag:index_max_lag_for_fit]
            else:
                G_tau = normalized_correlation[start_lag:]
                taus = lags[start_lag:]
            finite_mask = np.isfinite(G_tau) & np.isfinite(taus)
            G_tau = G_tau[finite_mask]
            taus = taus[finite_mask]
            if len(G_tau) < 3:
                logging.debug("Skipping exponential dwell-time fit: fewer than 3 finite lag points.")
                decorr_line = ax.axhline(y=de_correlation_threshold, color='r', linestyle='--', linewidth=1)
                decorr_line._is_decorr_line = True
            else:
                tail_length = max(1, len(G_tau) // 10)
                C_guess = np.mean(G_tau[-tail_length:])
                G0 = G_tau[0]
                A_guess = G0 - C_guess
                target_value = C_guess + A_guess / np.e
                idx_tau_c = np.argmin(np.abs(G_tau - target_value))
                tau_c_guess = 0.5 * taus[-1] if idx_tau_c == 0 else taus[idx_tau_c]
                initial_guess = [A_guess, tau_c_guess, C_guess]
                try:
                    params, _ = curve_fit(single_exponential_decay, taus, G_tau, p0=initial_guess)
                    A_fitted, tau_c_fitted, C_fitted = params
                    G_fitted = single_exponential_decay(taus, *params)
                    G0_fitted = single_exponential_decay(0, A_fitted, tau_c_fitted, C_fitted)
                    if verbose:
                        logging.info(f"Fitted G(0): {G0_fitted}")
                    threshold_value = de_correlation_threshold
                    dw_hits = np.where(G_fitted < threshold_value)[0]
                    if dw_hits.size > 0:
                        dw_index = dw_hits[0]
                        dwell_time = taus[dw_index]
                        ax.plot(taus, G_fitted, color='r', linestyle='-',
                                label=f'Fit: tau_c={tau_c_fitted:.1f}, Decorr={dwell_time:.1f}')
                        ax.plot(dwell_time, G_fitted[dw_index], 'ro', markersize=10)
                        decorr_line = ax.axhline(y=G_fitted[dw_index], color='r', linestyle='--', linewidth=1)
                        decorr_line._is_decorr_line = True
                        if plot_title is None:
                            plot_title = f'Exponential Fit (Signal {channel_label})'
                        ax.set_title(plot_title, fontsize=10)
                    else:
                        if verbose:
                            logging.warning("Could not find a time where G(τ) falls below threshold.")
                        decorr_line = ax.axhline(y=threshold_value, color='r', linestyle='--', linewidth=1)
                        decorr_line._is_decorr_line = True
                except Exception as exc:
                    logging.debug(f"Exponential fit failed: {exc}")
                    decorr_line = ax.axhline(y=de_correlation_threshold, color='r', linestyle='--', linewidth=1)
                    decorr_line._is_decorr_line = True
        ax.set_xlabel(r"$\tau$ (s)")
        if normalize_plot_with_g0:
            ax.set_ylabel(r"$G(\tau)/G(0)$")
        else:
            ax.set_ylabel(r"$G(\tau)$")
        ax.grid(True)
        if max_lag_index is not None:
            max_lag_index = int(max_lag_index)
            if max_lag_index >= len(lags):
                max_lag_index = len(lags) - 1
                if verbose:
                    logging.warning('max_lag_index is out of range. Setting it to the last index')
            left_lim = max(0.0, float(lags[start_lag]))
            right_lim = float(lags[max_lag_index])
            if right_lim > left_lim:
                ax.set_xlim(left_lim, right_lim)
        if y_min_percentile is None:
            y_min_percentile = 0.1
        if y_max_percentile is None:
            y_max_percentile = 99.9

        valid_data = normalized_correlation[start_lag:]
        if valid_data.size > 0:
            computed_y_min, computed_y_max = _percentile_ylim_bounds(
                valid_data, y_min_percentile, y_max_percentile
            )
            # leave some room for computed_y_max value, use 20% more than the maximum
            computed_y_max += 0.2 * abs(computed_y_max) if computed_y_max != 0 else 0.1
            
            if not (np.isfinite(computed_y_min) and np.isfinite(computed_y_max)):
                ax.relim()            
                ax.autoscale_view()   
            else:
                ax.set_ylim(computed_y_min, computed_y_max)
        else:
            ax.relim()
            ax.autoscale_view()
        if axes is None:
            fig.tight_layout()


    def plot_crosscorrelation(self, mean_correlation, error_correlation, lags,
                            line_color='blue', plot_title=None,
                            normalize_plot_with_g0=True, axes=None,
                            max_lag_index=None, y_min_percentile=None, y_max_percentile=None):
        """Plot cross-correlation with smoothed overlay and tau_max annotation."""
        if axes is None:
            fig = Figure(figsize=(6, 4))
            ax = fig.add_subplot(111)
        else:
            ax = axes
        zero_hits = np.where(lags == 0)[0]
        start_lag = int(zero_hits[0]) if zero_hits.size > 0 else len(lags) // 2
        if max_lag_index is not None:
            max_lag_index = int(max_lag_index)
            left_idx = max(0, start_lag - max_lag_index)
            right_idx = min(len(lags) - 1, start_lag + max_lag_index)
        else:
            left_idx = 0
            right_idx = len(lags) - 1
        lags_slice = lags[left_idx:right_idx + 1]
        mean_corr_slice = mean_correlation[left_idx:right_idx + 1]
        error_corr_slice = error_correlation[left_idx:right_idx + 1]
        if normalize_plot_with_g0 and len(mean_corr_slice) > 0:
            new_zero_index = start_lag - left_idx
            zero_val = mean_corr_slice[new_zero_index]
            if np.isfinite(zero_val) and zero_val != 0:
                mean_corr_slice = mean_corr_slice / zero_val
                error_corr_slice = error_corr_slice / abs(zero_val)
        ax.axvline(x=0, color='k', linestyle='-', linewidth=1)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=1)
        ax.plot(lags_slice, mean_corr_slice, 'o-', color=line_color, linewidth=2, alpha=0.5, label='Mean')
        ax.fill_between(lags_slice,
                        mean_corr_slice - error_corr_slice,
                        mean_corr_slice + error_corr_slice,
                        color=line_color, alpha=0.1)
        number_points_to_smooth = 5
        k_smooth = min(number_points_to_smooth, len(mean_corr_slice))
        if k_smooth > 0:
            mean_corr_smoothed = np.convolve(
                mean_corr_slice,
                np.ones(k_smooth) / k_smooth,
                mode='same',
            )
            ax.plot(lags_slice, mean_corr_smoothed, color=line_color, label='Smoothed', alpha=0.5)
        else:
            mean_corr_smoothed = np.array([])
        if plot_title is None:
            plot_title = 'Cross-correlation'
        ax.set_title(plot_title, fontsize=10)
        if y_min_percentile is None:
            y_min_percentile = 0.1
        if y_max_percentile is None:
            y_max_percentile = 99.9

        max_idx_local = 0
        max_lag = np.nan
        max_value = np.nan

        if mean_corr_smoothed.size > 0 and np.any(np.isfinite(mean_corr_smoothed)):
            max_idx_local = int(np.nanargmax(mean_corr_smoothed))
            max_lag = lags_slice[max_idx_local]
            max_value = mean_corr_smoothed[max_idx_local]
            ax.axvline(x=max_lag, color='r', linestyle='--', linewidth=2)
        text = r'$\tau_{max}$ = ' + f'{max_lag:.2f} s' if np.isfinite(max_lag) else ''
        props = dict(boxstyle='round', facecolor='white', alpha=0.9)
        
        finite_cc = mean_corr_slice[np.isfinite(mean_corr_slice)]
        if finite_cc.size > 0:
            y_lo, y_hi = _percentile_ylim_bounds(finite_cc, y_min_percentile, y_max_percentile)
            if np.isfinite(y_lo) and np.isfinite(y_hi) and y_hi > y_lo:
                ax.set_ylim(y_lo, y_hi)
            else:
                ax.autoscale()
        else:
            ax.autoscale()
        if text and np.isfinite(max_lag) and np.isfinite(max_value):
            # Safely retrieve axis limits for positioning the τₘₐₓ label
            x_limits = ax.get_xlim()
            if isinstance(x_limits, (tuple, list)) and len(x_limits) >= 2:
                delta_x = x_limits[1] - x_limits[0]
            else:
                delta_x = max_lag
            x_position = max_lag + 0.05 * delta_x
            y_limits = ax.get_ylim()
            if isinstance(y_limits, (tuple, list)) and len(y_limits) >= 2:
                delta_y = y_limits[1] - y_limits[0]
            else:
                delta_y = max_value
            y_position = max_value - 0.1 * delta_y
            # Clamp text inside the visible plot region
            x_position = min(
                max(x_position, x_limits[0] + 0.05 * delta_x),
                x_limits[1] - 0.05 * delta_x
            )
            y_position = min(
                max(y_position, y_limits[0] + 0.05 * delta_y),
                y_limits[1] - 0.05 * delta_y
            )
            ax.text(x_position, y_position, s=text, color='black', bbox=props, fontsize=10)
        ax.set_xlabel(r"$\tau$ (s)")
        if normalize_plot_with_g0:
            ax.set_ylabel(r"$G(\tau)/G(0)$")
        else:
            ax.set_ylabel(r"$G(\tau)$")
        ax.grid(False)
        if axes is None:
            fig.tight_layout()
        return max_lag
