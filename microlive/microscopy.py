# =============================================================================
# 1. IMPORTS, DEVICE PATCHING, COLORMAPS & BANNER
# =============================================================================

# !/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Authors: Luis U. Aguilera

'''

# Importing Libraries


import getpass
import html
import json
import atexit
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
import multiprocessing
import threading

from joblib import Parallel, delayed, cpu_count
import os

import logging
from pathlib import Path

import re
import shutil
import tempfile
import time
import weakref

import sys
import warnings
### Third-party imports
import pandas as pd
import numpy as np

import tifffile
import cv2
try:
    from IPython import get_ipython
except ImportError:
    get_ipython = None
import trackpy as tp
tp.quiet(suppress=True)
from PIL import Image
import imageio
from functools import lru_cache, wraps
import inspect
import traceback

### Skimage imports
from skimage import filters, feature
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import erosion
from skimage.measure import find_contours
from skimage.segmentation import watershed
from skimage.feature import blob_log

### Scipy imports
from scipy import signal, ndimage
from scipy.ndimage import gaussian_filter, binary_dilation, distance_transform_edt
from scipy.optimize import curve_fit, linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import linregress, t as student_t
from scipy.signal import find_peaks


### Big FISH imports
import bigfish.stack as stack
import bigfish.detection as detection
### Lazy optional/heavy loaders (keeps tracking worker subprocesses fast and lightweight)
import contextlib, io


def _get_torch():
    g = globals()
    if "torch" not in g:
        import torch as _torch
        g["torch"] = _torch
    return g["torch"]


def _get_cellpose_modules():
    g = globals()
    if "models" not in g or "denoise" not in g:
        _f = io.StringIO()
        with contextlib.redirect_stdout(_f), contextlib.redirect_stderr(_f):
            from cellpose import models as _cp_models, denoise as _cp_denoise
        logging.getLogger('cellpose').setLevel(logging.WARNING)
        logging.getLogger('cellpose.core').setLevel(logging.WARNING)
        logging.getLogger('cellpose.models').setLevel(logging.WARNING)
        g.setdefault("models", _cp_models)
        g.setdefault("denoise", _cp_denoise)
    return g["models"], g["denoise"]


def _get_seaborn():
    g = globals()
    if "sns" not in g:
        import seaborn as _sns
        g["sns"] = _sns
    return g["sns"]


def _get_bigfish_plot():
    g = globals()
    if "plot" not in g:
        import bigfish.plot as _bf_plot
        g["plot"] = _bf_plot
    return g["plot"]


def _get_bioimage():
    g = globals()
    if "BioImage" not in g:
        from bioio import BioImage as _BioImage
        g["BioImage"] = _BioImage
    return g["BioImage"]


def _get_lif_file():
    g = globals()
    if "LifFile" not in g:
        from readlif.reader import LifFile as _LifFile
        g["LifFile"] = _LifFile
    return g["LifFile"]


def _get_aicspylibczi():
    g = globals()
    if "aicspylibczi" not in g:
        import aicspylibczi as _aicspylibczi
        g["aicspylibczi"] = _aicspylibczi
    return g["aicspylibczi"]


def _get_stackreg():
    g = globals()
    if "StackReg" not in g:
        from pystackreg import StackReg as _StackReg
        g["StackReg"] = _StackReg
    return g["StackReg"]


def __getattr__(name):
    if name in ("models", "denoise"):
        _get_cellpose_modules()
        return globals()[name]
    if name == "torch":
        return _get_torch()
    if name == "sns":
        return _get_seaborn()
    if name == "plot":
        return _get_bigfish_plot()
    if name == "BioImage":
        return _get_bioimage()
    if name == "LifFile":
        return _get_lif_file()
    if name == "aicspylibczi":
        return _get_aicspylibczi()
    if name == "StackReg":
        return _get_stackreg()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
### Matplotlib imports
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar

from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
import xml.etree.ElementTree as ET
from microlive.utils.device import is_gpu_available, is_mps_available
from microlive.utils.runtime import is_frozen_bundle
        


class PatchMPSFloat64:
    """
    Context manager to safely monkeypatch torch.zeros on MPS devices 
    to force float32 instead of float64 (which is not supported).
    """
    def __init__(self):
        self.is_mps = is_mps_available()
        self._torch = None
        self.original_zeros = None
        if self.is_mps:
            self._torch = _get_torch()
            self.original_zeros = self._torch.zeros

    def __enter__(self):
        if not self.is_mps:
            return
        torch_mod = self._torch

        def patched_zeros(*args, **kwargs):
            # Check if device is MPS (either string or torch.device)
            device = kwargs.get('device', None)
            is_target_device = False
            if device is not None:
                if isinstance(device, str) and 'mps' in device:
                    is_target_device = True
                elif isinstance(device, torch_mod.device) and device.type == 'mps':
                    is_target_device = True
            
            # Check if dtype is float64/double
            dtype = kwargs.get('dtype', None)
            is_target_dtype = (dtype == torch_mod.float64 or dtype == torch_mod.double)

            if is_target_device and is_target_dtype:
                kwargs['dtype'] = torch_mod.float32
            
            return self.original_zeros(*args, **kwargs)
        
        torch_mod.zeros = patched_zeros

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.is_mps and self._torch is not None:
            self._torch.zeros = self.original_zeros


warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
mpl.rc('image', cmap='viridis')
plt.style.use('ggplot')
font_props = {'size': 16}
    

# Define a custom green colormap from black to green
cdict_green = {
    'red':   ((0.0, 0.0, 0.0),  # No red at any point
              (1.0, 0.0, 0.0)),
    'green': ((0.0, 0.0, 0.0),  # Start with no green
              (1.0, 1.0, 1.0)), # Full green at the end
    'blue':  ((0.0, 0.0, 0.0),  # No blue at any point
              (1.0, 0.0, 0.0))
}
cdict_magenta = {
    'red':   ((0.0, 0.0, 0.0),  # Start with no red
              (1.0, 1.0, 1.0)), # Full red at the end
    'green': ((0.0, 0.0, 0.0),  # No green at any point
              (1.0, 0.0, 0.0)),
    'blue':  ((0.0, 0.0, 0.0),  # Start with no blue
              (1.0, 1.0, 1.0))  # Full blue at the end
}
cdict_red = {
    'red':   ((0.0, 0.0, 0.0),  # Start with no red
              (1.0, 1.0, 1.0)), # Full red at the end
    'green': ((0.0, 0.0, 0.0),  # No green at any point
              (1.0, 0.0, 0.0)),
    'blue':  ((0.0, 0.0, 0.0),  # No blue at any point
              (1.0, 0.0, 0.0))
}
cdict_yellow = {
    'red':   ((0.0, 0.0, 0.0),  # Start with no red
              (1.0, 1.0, 1.0)), # Full red at the end
    'green': ((0.0, 0.0, 0.0),  # Start with no green
              (1.0, 1.0, 1.0)), # Full green at the end
    'blue':  ((0.0, 0.0, 0.0),  # No blue at any point
              (1.0, 0.0, 0.0))
}

# List of colors for plotting in GUI
color_green = (0.0, 1.0, 0.0)  # No Red, Full Green, No Blue
color_magenta = (1.0, 0.0, 1.0)  # Full Red, No Green, Full Blue
color_red = (1.0, 0.0, 0.0)  # Full Red, No Green, No Blue
color_yellow = (1.0, 1.0, 0.0)  # Full Red, Full Green, No Blue

list_colors_default = [ color_green, color_magenta, color_yellow, color_red]


# Define colormaps for multi-channel imaging (10 colors for flexibility)
# Colors: green, magenta, yellow, red, cyan, orange, blue, pink, lime, purple

# Additional colormaps for 10-channel support
cdict_cyan = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    'green': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
}
cdict_orange = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    'green': ((0.0, 0.0, 0.0), (1.0, 0.65, 0.65)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
}
cdict_blue = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    'green': ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
}
cdict_pink = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    'green': ((0.0, 0.0, 0.0), (1.0, 0.4, 0.4)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 0.7, 0.7))
}
cdict_lime = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 0.5, 0.5)),
    'green': ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
}
cdict_purple = {
    'red':   ((0.0, 0.0, 0.0), (1.0, 0.5, 0.5)),
    'green': ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    'blue':  ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
}

yellow_colormap = LinearSegmentedColormap('BlackYellow', cdict_yellow)
red_colormap = LinearSegmentedColormap('BlackRed', cdict_red)
green_colormap = LinearSegmentedColormap('BlackGreen', cdict_green)
magenta_colormap = LinearSegmentedColormap('BlackMagenta', cdict_magenta)
cyan_colormap = LinearSegmentedColormap('BlackCyan', cdict_cyan)
orange_colormap = LinearSegmentedColormap('BlackOrange', cdict_orange)
blue_colormap = LinearSegmentedColormap('BlackBlue', cdict_blue)
pink_colormap = LinearSegmentedColormap('BlackPink', cdict_pink)
lime_colormap = LinearSegmentedColormap('BlackLime', cdict_lime)
purple_colormap = LinearSegmentedColormap('BlackPurple', cdict_purple)

# 10 colormaps for multi-channel display (cycles back for >10 channels)
cmap_list_imagej = [
    green_colormap, magenta_colormap, yellow_colormap, red_colormap,
    cyan_colormap, orange_colormap, blue_colormap, pink_colormap,
    lime_colormap, purple_colormap
]


class Banner:
    TEXT = r"""


:*************************************************: 
.......-----=====+++++*****##########%%%%%%%°°°°°°° 
.......°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°° 
888b     d8888888888 .d8888b. 8888888b.  .d88888b.  
8888b   d8888  888  d88P  Y88b888   Y88bd88P" "Y88b 
88888b.d88888  888  888    888888    888888     888 
888Y88888P888  888  888       888   d88P888     888 
888 Y888P 888  888  888       8888888P" 888     888 
888  Y8P  888  888  888    888888 T88b  888     888 
888   "   888  888  Y88b  d88P888  T88b Y88b. .d88P 
888       8888888888 "Y8888P" 888   T88b "Y88888P"  
                                    by luisub, 2025 
.......°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°°° 
.......-----=====+++++*****##########%%%%%%%°°°°°°° 
:**************************************************: 

               
                            """


    IMAGE = r"""                    
                  @=#@     
                  #%-@     
                  ++*@     
            :+*@*%%@##    
          #%#%#%@@@**#   
         +@@@@@+*@@+*@ 
    =-@%@@%     @@#=*%
    *@-=#@+      #=-% 
      :          *=.%    
      :          *::%    
*****###%%------#:=%   
%=##**##*%#**##*++*    
    +##%%%-+*#**@:    
    ----##@##@%#-     
        %#%@%@@=      
    -@@@@#*=*+*-      
-=..:-::-===:-=*#-    
--=+*########%%%#-    
:****************:      
    """

    def __init__(self, text: str = None, image: str = None,
                 show: bool = True, padding: int = 5):
        """
        :param text:    Multiline ASCII banner text (defaults to Banner.TEXT)
        :param image:   Multiline ASCII art for the icon (defaults to Banner.IMAGE)
        :param show:    Whether to actually print when print_banner() is called
        :param padding: Number of spaces between text and image columns
        """
        self.text_lines  = (text  or self.TEXT ).strip("\n").splitlines()
        self.image_lines = (image or self.IMAGE).strip("\n").splitlines()
        self.show        = show
        self.padding     = " " * padding

    def print_banner(self):
        """Prints the banner (text + image) side by side."""
        if not self.show:
            return
        text_width = max(len(line) for line in self.text_lines)
        total_rows = max(len(self.text_lines), len(self.image_lines))
        for i in range(total_rows):
            t   = self.text_lines[i]  if i < len(self.text_lines)  else ""
            img = self.image_lines[i] if i < len(self.image_lines) else ""
            line = t.ljust(text_width) + self.padding + img
            try:
                print(line)
            except UnicodeEncodeError:
                enc = getattr(sys.stdout, "encoding", None) or "ascii"
                print(line.encode(enc, errors="replace").decode(enc, errors="replace"))

# =============================================================================
# 2. FILE READERS & FORMAT CONVERSION
# =============================================================================

class _BioImageSceneReader:
    """Shared scene/calibration/export helpers for BioImage-backed LIF and CZI readers."""

    def _init_bioimage_reader(self, path, show_metadata=True, save_tif=False,
                              save_png=False, format='TZYXC', lazy=False):
        self.path = Utilities.convert_str_to_path(path)

        self.show_metadata = show_metadata
        self.save_tif = save_tif
        self.save_png = save_png
        self.format = format
        self.lazy = lazy
        self._aics = _get_bioimage()(str(self.path))

    def get_scene_pixel_sizes_um(self, image_index=None):
        """Return the active scene's ``(XY, Z)`` pixel sizes in microns.

        Multi-scene files may contain scenes acquired with different objectives
        or Z steps. Call this after selecting a scene so downstream measurements
        use that scene's calibration rather than the first scene's values.
        """
        if image_index is not None:
            if not (0 <= image_index < len(self._aics.scenes)):
                raise IndexError("Scene index out of range")
            self._aics.set_scene(image_index)
        sizes = self._aics.physical_pixel_sizes
        xy_um = abs(sizes.Y or sizes.X or 0)
        z_um = abs(sizes.Z or 0)
        return float(xy_um), float(z_um)

    def _print_and_export_scene(self, idx, total_scenes, scene, arr, ch_names,
                                pixel_XY, pixel_Z, ti, bit_depth, ll, iv, wr):
        if self.show_metadata:
            if idx == 0:
                print(f"Number of images: {total_scenes}\n" + "-" * 40)
            print(f"[{idx}] {scene}")
            print(f"  shape={arr.shape}, dtype={arr.dtype}")
            print(f"  channels = {ch_names}")
            print(f"  pixel Z={pixel_Z:.3f}  XY={pixel_XY:.3f}")
            print(f"  time={ti}s  bitdepth={bit_depth}")
            print(f"  laser lines   = {ll}")
            print(f"  intensities    = {iv}")
            print(f"  spectral ranges= {wr}")
            print("-" * 40)
        stem = f"{self.path.stem}_{idx}"
        outdir = self.path.parent / "images_reformatted"
        if self.save_tif:
            outdir.mkdir(parents=True, exist_ok=True)
            # Ensure TZYXC internal layout before converting to TCZYX (OME-TIFF standard)
            arr_tzyxc = (
                arr
                if self.format == 'TZYXC'
                else ConvertFormat(arr, list(self.format), ['T', 'Z', 'Y', 'X', 'C']).convert()
            )
            arr_tczyx = np.transpose(arr_tzyxc, (0, 4, 1, 2, 3))
            ome_meta = {'axes': 'TCZYX'}
            if pixel_XY is not None and np.isfinite(pixel_XY) and pixel_XY > 0:
                ome_meta['PhysicalSizeX'] = float(pixel_XY)
                ome_meta['PhysicalSizeY'] = float(pixel_XY)
                ome_meta['PhysicalSizeXUnit'] = 'µm'
                ome_meta['PhysicalSizeYUnit'] = 'µm'
            if pixel_Z is not None and np.isfinite(pixel_Z) and pixel_Z > 0:
                ome_meta['PhysicalSizeZ'] = float(pixel_Z)
                ome_meta['PhysicalSizeZUnit'] = 'µm'
            if ti is not None and np.isfinite(ti) and ti > 0:
                ome_meta['TimeIncrement'] = float(ti)
                ome_meta['TimeIncrementUnit'] = 's'
            if (
                np.issubdtype(arr_tczyx.dtype, np.integer)
                and bit_depth is not None
                and 0 < int(bit_depth) <= np.iinfo(arr_tczyx.dtype).bits
            ):
                ome_meta['SignificantBits'] = int(bit_depth)
            n_ch = int(arr_tczyx.shape[1])
            if ch_names and len(ch_names) == n_ch:
                ome_meta['Channel'] = {'Name': [html.escape(str(c), quote=True) for c in ch_names]}
            tifffile.imwrite(
                outdir / f"{stem}.ome.tif",
                arr_tczyx,
                imagej=False,
                metadata=ome_meta,
            )
        if self.save_png:
            outdir.mkdir(parents=True, exist_ok=True)
            pngpath = outdir / f"{stem}.png"
            arr_tzyxc = (
                arr
                if self.format == 'TZYXC'
                else ConvertFormat(arr, list(self.format), ['T', 'Z', 'Y', 'X', 'C']).convert()
            )
            mp = np.max(arr_tzyxc, axis=0)
            Plots().plot_images(
                image=mp,
                figsize=(8, 4),
                plot_name=pngpath,
                save_plots=True,
                show_plot=False,
                use_maximum_projection=True,
                use_gaussian_filter=True,
                cmap='Greys',
                min_max_percentile=[0.5, 99.5]
            )


class ReadLif(_BioImageSceneReader):
    """Read Leica .lif files and extract images with metadata.
    
    Uses BioImage (aicsimageio) for image reading and readlif for metadata.
    Supports lazy loading, TIFF/PNG export, and laser/spectral info extraction.
    
    Args:
        path: Path to the .lif file (str or Path).
        show_metadata: Print metadata to stdout. Defaults to True.
        save_tif: Export each scene as OME-TIFF (TCZYX format). Defaults to False.
        save_png: Export each scene as PNG. Defaults to False.
        format: Axis order for returned arrays. Defaults to 'TZYXC'.
        lazy: If True, pixel data loads on demand. Defaults to False.
    
    Attributes:
        path: Path object to the .lif file.
        _aics: BioImage handle for the file.
    """
    
    def __init__(self, path, show_metadata=True, save_tif=False, save_png=False,
                 format='TZYXC', lazy=False):
        self._init_bioimage_reader(
            path, show_metadata=show_metadata, save_tif=save_tif,
            save_png=save_png, format=format, lazy=lazy,
        )

    def read(self):
        """Read all scenes from the .lif file.
        
        Returns:
            tuple: 11-element tuple containing:
                - list_images (list[np.ndarray]): Image arrays per scene, shape per format.
                - list_names (list[str]): Scene names.
                - pixel_XY (float): XY pixel size in microns.
                - pixel_Z (float): Z pixel size in microns.
                - channel_names (list[str]): Channel name labels.
                - num_channels (int): Number of channels.
                - list_time_intervals (list[float]): Time between frames per scene (s).
                - bit_depth (int): Image bit depth.
                - list_laser_lines (list[list[int]]): Laser wavelengths per scene.
                - list_intensities (list[list[float]]): Laser intensities per scene.
                - list_wave_ranges (list[list[tuple]]): Spectral ranges per scene.
        """
        # attempt to open LIF metadata
        xml_root = None
        try:
            lif_image = _get_lif_file()(self.path)
            read_meta = True
        except Exception as e:
            read_meta = False
            logging.warning(f"Could not read LIF metadata; proceeding without it: {e}")
        bit_depth = 0
        if read_meta:
            try:
                bit_depth = lif_image.get_image(0).bit_depth[0]
            except Exception:
                pass
            try:
                xml_root = ET.fromstring(lif_image.xml_header)
            except Exception:
                xml_root = None
        # scene list + pixel sizes + channel names
        images   = self._aics
        scenes   = list(images.scenes)        
        pixel_Z  = abs(images.physical_pixel_sizes.Z or 0)
        pixel_XY = abs(images.physical_pixel_sizes.Y or images.physical_pixel_sizes.X or 0)
        ch_names = list(images.channel_names)
        # prepare outputs
        list_images       = []
        list_names        = []
        list_time_intervals = []
        list_laser_lines  = []
        list_intensities  = []
        list_wave_ranges  = []
        for idx, scene in enumerate(scenes):
            ti = 0.0
            if read_meta:
                try:
                    im_meta = lif_image.get_image(idx)
                    raw_ct = im_meta.settings.get('CycleTime', None)
                    try:
                        ct_val = float(raw_ct) if raw_ct not in (None, '') else 0.0
                    except (TypeError, ValueError):
                        ct_val = 0.0
                    if np.isfinite(ct_val) and ct_val > 0.0:
                        ti = ct_val
                    elif im_meta.scale and len(im_meta.scale) > 3 and im_meta.scale[3]:
                        try:
                            sc_t = float(im_meta.scale[3])
                        except (TypeError, ValueError):
                            sc_t = 0.0
                        if np.isfinite(sc_t) and sc_t > 0.0:
                            ti = 1.0 / sc_t
                except Exception:
                    ti = 0.0
            list_time_intervals.append(float(ti))
            images.set_scene(idx)
            sc_sizes = images.physical_pixel_sizes
            scene_xy = float(abs(sc_sizes.Y or sc_sizes.X or 0))
            scene_z = float(abs(sc_sizes.Z or 0))
            if self.lazy and not (self.save_tif or self.save_png):
                arr = images.get_image_dask_data(self.format)
            else:
                arr = images.get_image_data(self.format)
            try:
                scene_ch_names = list(images.channel_names)
            except Exception:
                scene_ch_names = []
            c_axis = self.format.index('C') if 'C' in self.format else -1
            n_scene_ch = int(arr.shape[c_axis])
            if len(scene_ch_names) != n_scene_ch:
                scene_ch_names = [f"Ch {i}" for i in range(n_scene_ch)]
            list_images.append(arr)
            list_names.append(scene)
            ll, iv, wr = self.get_laser_info(idx, _xml_root=xml_root)
            list_laser_lines.append(ll)
            list_intensities.append(iv)
            list_wave_ranges.append(wr)
            self._print_and_export_scene(
                idx, len(scenes), scene, arr, scene_ch_names,
                scene_xy, scene_z, ti, bit_depth, ll, iv, wr,
            )

        return (
            list_images,
            list_names,
            pixel_XY,
            pixel_Z,
            ch_names,
            len(ch_names),
            list_time_intervals,
            bit_depth,
            list_laser_lines,
            list_intensities,
            list_wave_ranges,
        )
  
    def read_scene(self, image_index: int):
        """Read a single scene by index.
        
        Args:
            image_index: Zero-based scene index.
        
        Returns:
            np.ndarray: Image array with shape defined by self.format.
        
        Raises:
            IndexError: If image_index is out of range.
        """
        if not (0 <= image_index < len(self._aics.scenes)):
            raise IndexError("Scene index out of range")
        self._aics.set_scene(image_index)
        return self._aics.get_image_data(self.format)

    def get_laser_info(self, image_index: int, _xml_root=None):
        """Extract laser and spectral info for a scene from LIF XML metadata.
        
        Args:
            image_index: Zero-based scene index.
            _xml_root: Optional pre-parsed XML root element to avoid re-reading file.
        
        Returns:
            tuple: (laser_lines, intensities, wave_ranges)
                - laser_lines (list[int]): Wavelengths in nm, e.g., [405, 488, 561].
                - intensities (list[float]): Laser power percentages.
                - wave_ranges (list[tuple]): Spectral windows as (start_nm, end_nm).
        """
        if _xml_root is not None:
            root = _xml_root
        else:
            try:
                lif  = _get_lif_file()(self.path)
                root = ET.fromstring(lif.xml_header)
            except Exception:
                return [], [], []
        proj  = root.find('Element')
        parts = self._aics.scenes[image_index].split('/')
        elem  = proj
        for p in parts:
            ch = elem.find('Children')
            if ch is None:
                return [], [], []
            elem = next((e for e in ch.findall('Element') if e.get('Name')==p), None)
            if elem is None:
                return [], [], []
        seq_idx = None
        for cp in elem.findall('.//ChannelProperty'):
            if cp.findtext('Key') == 'SequentialSettingIndex':
                try:
                    seq_idx = int(cp.findtext('Value'))
                except (ValueError, TypeError):
                    pass
                break
        wave_ranges = []
        if seq_idx is not None:
            defs = root.findall('.//ATLConfocalSettingDefinition')
            if 0 <= seq_idx < len(defs):
                cg = defs[seq_idx]
                spec = cg.find('Spectro')
                if spec is not None:
                    for mb in spec.findall('MultiBand'):
                        try:
                            b = float(mb.get('TargetWaveLengthBegin',0))
                            e = float(mb.get('TargetWaveLengthEnd',0))
                            wave_ranges.append((int(round(b)), int(round(e))))
                        except (ValueError, TypeError):
                            pass
        laser_lines, intensities = [], []
        hw = elem.find('.//Attachment[@Name="HardwareSetting"]')
        if hw is not None:
            seq = hw.find('.//LDM_Block_Sequential_List') or \
                  hw.find('.//LDM_Block_Sequential')
            if seq is not None:
                cl = seq.find('ATLConfocalSettingDefinition')
                if cl is not None:
                    for aotf in cl.findall('.//Aotf'):
                        for lls in aotf.findall('LaserLineSetting'):
                            try:
                                wl  = int(lls.get('LaserLine',0))
                                idv = round(float(lls.get('IntensityDev',0)),3)
                                laser_lines.append(wl)
                                intensities.append(idv)
                            except (ValueError, TypeError):
                                pass
        return laser_lines, intensities, wave_ranges


class ReadCzi(_BioImageSceneReader):
    """Read Zeiss .czi files and extract images with metadata.

    Uses BioImage with bioio-czi plugin for image reading. Parses CZI XML
    metadata for Zeiss-specific info (laser lines, detectors, time intervals).

    The interface mirrors ReadLif exactly: same constructor signature, same
    11-element return tuple from read(), and same read_scene() method.

    Apotome / SIM Support:
        Automatically detects raw Apotome structured-illumination data
        (grid stripes) using metadata and FFT analysis. When raw data is
        found, a notch filter removes the grid frequency in Fourier space,
        producing a clean widefield-equivalent image. Properly processed
        CZI files (ZEN online processing) pass through unchanged.

    Args:
        path: Path to the .czi file (str or Path).
        show_metadata: Print metadata to stdout. Defaults to True.
        save_tif: Export each scene as OME-TIFF (TCZYX format). Defaults to False.
        save_png: Export each scene as PNG. Defaults to False.
        format: Axis order for returned arrays. Defaults to 'TZYXC'.
        lazy: If True, pixel data loads on demand. Defaults to False.

    Attributes:
        path: Path object to the .czi file.
        _aics: BioImage handle for the file.
        _apotome_info: Dict with Apotome detection results (populated on first read).
    """

    def __init__(self, path, show_metadata=True, save_tif=False, save_png=False,
                 format='TZYXC', lazy=False):
        self._init_bioimage_reader(
            path, show_metadata=show_metadata, save_tif=save_tif,
            save_png=save_png, format=format, lazy=lazy,
        )
        # Apotome detection cache (populated lazily)
        self._apotome_info = None

    def read(self):
        """Read all scenes from the .czi file.

        Returns:
            tuple: 11-element tuple matching ReadLif.read() signature:
                - list_images (list[np.ndarray]): Image arrays per scene, shape per format.
                - list_names (list[str]): Scene names.
                - pixel_XY (float): XY pixel size in microns.
                - pixel_Z (float): Z pixel size in microns.
                - channel_names (list[str]): Channel name labels.
                - num_channels (int): Number of channels.
                - list_time_intervals (list[float]): Time between frames per scene (s).
                - bit_depth (int): Image bit depth.
                - list_laser_lines (list[list[int]]): Laser wavelengths per scene.
                - list_intensities (list[list[float]]): Laser intensities per scene.
                - list_wave_ranges (list[list[tuple]]): Spectral ranges per scene.
        """
        # CZI XML metadata
        czi_meta = self._aics.metadata
        bit_depth = self._extract_bit_depth(czi_meta)

        # Scene list + pixel sizes + channel names (same API as ReadLif)
        images   = self._aics
        scenes   = list(images.scenes)
        pixel_Z  = abs(images.physical_pixel_sizes.Z or 0)
        pixel_XY = abs(images.physical_pixel_sizes.Y or images.physical_pixel_sizes.X or 0)
        ch_names = list(images.channel_names)

        # Prepare outputs
        list_images         = []
        list_names          = []
        list_time_intervals = []
        list_laser_lines    = []
        list_intensities    = []
        list_wave_ranges    = []

        for idx, scene in enumerate(scenes):
            # Time interval from CZI XML (scoped to scene when multiple distinct blocks exist)
            ti = self._extract_time_interval(czi_meta, scene_index=idx, total_scenes=len(scenes))
            list_time_intervals.append(ti)

            images.set_scene(idx)
            sc_sizes = images.physical_pixel_sizes
            scene_xy = float(abs(sc_sizes.Y or sc_sizes.X or 0))
            scene_z = float(abs(sc_sizes.Z or 0))
            if self.lazy and not (self.save_tif or self.save_png):
                arr = images.get_image_dask_data(self.format)
            else:
                arr = images.get_image_data(self.format)
                # Apply Apotome notch filter if raw SIM grid is detected
                arr = self._apply_apotome_filter(arr, czi_meta, scene_index=idx)

            try:
                scene_ch_names = list(images.channel_names)
            except Exception:
                scene_ch_names = []
            c_axis = self.format.index('C') if 'C' in self.format else -1
            n_scene_ch = int(arr.shape[c_axis])
            if len(scene_ch_names) != n_scene_ch:
                scene_ch_names = [f"Ch {i}" for i in range(n_scene_ch)]

            list_images.append(arr)
            list_names.append(scene)

            # Laser/spectral info from CZI XML
            ll, iv, wr = self.get_laser_info(idx)
            list_laser_lines.append(ll)
            list_intensities.append(iv)
            list_wave_ranges.append(wr)

            # Infer bit depth from array dtype if XML parsing failed
            if bit_depth == 0:
                dt = arr.dtype
                if np.issubdtype(dt, np.integer):
                    bit_depth = int(np.iinfo(dt).bits)

            self._print_and_export_scene(
                idx, len(scenes), scene, arr, scene_ch_names,
                scene_xy, scene_z, ti, bit_depth, ll, iv, wr,
            )

        return (
            list_images,
            list_names,
            pixel_XY,
            pixel_Z,
            ch_names,
            len(ch_names),
            list_time_intervals,
            bit_depth,
            list_laser_lines,
            list_intensities,
            list_wave_ranges,
        )

    def read_scene(self, image_index: int):
        """Read a single scene by index.

        Args:
            image_index: Zero-based scene index.

        Returns:
            np.ndarray: Image array with shape defined by self.format.

        Raises:
            IndexError: If image_index is out of range.
        """
        if not (0 <= image_index < len(self._aics.scenes)):
            raise IndexError("Scene index out of range")
        self._aics.set_scene(image_index)
        arr = self._aics.get_image_data(self.format)

        # Apply Apotome notch filter if raw SIM grid is detected
        arr = self._apply_apotome_filter(arr, self._aics.metadata, scene_index=image_index)

        return arr

    def get_laser_info(self, image_index: int):
        """Extract laser and spectral info from CZI XML metadata.

        Args:
            image_index: Zero-based scene index.

        Returns:
            tuple: (laser_lines, intensities, wave_ranges)
                - laser_lines (list[int]): Wavelengths in nm.
                - intensities (list[float]): Laser power values.
                - wave_ranges (list[tuple]): Spectral windows as (start_nm, end_nm).
        """
        laser_lines = []
        intensities = []
        wave_ranges = []

        root = self._aics.metadata
        if root is None:
            return laser_lines, intensities, wave_ranges

        try:
            # Laser wavelengths from Instrument/Lasers
            for laser in root.findall('.//Laser'):
                wl = laser.find('Wavelength')
                if wl is not None and wl.text:
                    try:
                        laser_lines.append(int(round(float(wl.text))))
                    except (ValueError, TypeError):
                        pass

            # Excitation wavelengths and power from Channels
            for channel in root.findall('.//Channels/Channel'):
                exc = channel.find('ExcitationWavelength')
                if exc is not None and exc.text:
                    try:
                        wl = int(round(float(exc.text)))
                        if wl > 0 and wl not in laser_lines:
                            laser_lines.append(wl)
                    except (ValueError, TypeError):
                        pass

                # Laser power / transmittance
                for power_path in ['LaserScanInfo/Power', 'Transmittance',
                                   'Power', 'Intensity']:
                    pwr = channel.find(power_path)
                    if pwr is not None and pwr.text:
                        try:
                            intensities.append(round(float(pwr.text), 3))
                        except (ValueError, TypeError):
                            pass
                        break

                # Detection wavelength ranges
                det_wl = channel.find('DetectionWavelength')
                if det_wl is not None:
                    ranges_elem = det_wl.find('Ranges')
                    if ranges_elem is not None and ranges_elem.text:
                        for rng in ranges_elem.text.split(','):
                            rng = rng.strip()
                            if '-' in rng:
                                parts = rng.split('-')
                                try:
                                    start = int(round(float(parts[0])))
                                    end   = int(round(float(parts[1])))
                                    wave_ranges.append((start, end))
                                except (ValueError, TypeError, IndexError):
                                    pass
        except Exception:
            pass

        return laser_lines, intensities, wave_ranges

    # ------------------------------------------------------------------
    #  Apotome / SIM grid detection and phase-averaging
    # ------------------------------------------------------------------

    def _detect_apotome(self, metadata_xml):
        """Detect whether this CZI contains raw Apotome structured-illumination data.

        Checks metadata for AcquisitionMode == 'StructuredIllumination' and
        IsOnlineProcessing == 'false', plus verifies an H dimension exists
        in the CZI sub-block structure.

        Results are cached in ``self._apotome_info`` so detection runs only once.

        Args:
            metadata_xml: XML Element tree from BioImage.metadata.

        Returns:
            dict: Keys:
                - 'is_raw_apotome' (bool): True if raw grid data is present.
                - 'num_phases' (int): Number of H-phases (0 if not Apotome).
                - 'online_processing' (bool): True if ZEN processed the file.
        """
        if self._apotome_info is not None:
            return self._apotome_info

        info = {
            'is_raw_apotome': False,
            'num_phases': 0,
            'online_processing': False,
        }

        if metadata_xml is None:
            self._apotome_info = info
            return info

        try:
            xml_str = ET.tostring(metadata_xml, encoding='unicode')

            # --- Layer 1: metadata inspection ---
            is_sim = 'StructuredIllumination' in xml_str
            is_apotome_tag = 'ApoTomeAcquisitionSetup' in xml_str

            if not (is_sim or is_apotome_tag):
                self._apotome_info = info
                return info

            # Check online processing flag
            online_elem = metadata_xml.find('.//IsOnlineProcessing')
            if online_elem is not None and online_elem.text:
                info['online_processing'] = online_elem.text.strip().lower() == 'true'

            # If ZEN already processed the data, no filtering needed
            if info['online_processing']:
                logging.info("CZI: Apotome data detected — ZEN online processing was applied. "
                             "No grid removal needed.")
                self._apotome_info = info
                return info

            # --- Layer 2: check for H dimension via aicspylibczi ---
            try:
                czi = _get_aicspylibczi().CziFile(str(self.path))
                dims = czi.get_dims_shape()
                if dims and 'H' in dims[0]:
                    h_range = dims[0]['H']
                    info['num_phases'] = h_range[1] - h_range[0]
                else:
                    # No H dimension — not Apotome raw data
                    self._apotome_info = info
                    return info
            except Exception as exc:
                logging.warning(f"CZI: Could not read H dimension — {exc}")
                self._apotome_info = info
                return info

            # Mark as raw Apotome
            info['is_raw_apotome'] = True
            logging.info(
                f"CZI: Raw Apotome/SIM data detected (IsOnlineProcessing=false, "
                f"{info['num_phases']} H-phases). "
                f"Phase averaging will be applied to remove grid stripes."
            )
        except Exception as exc:
            logging.warning(f"CZI: Apotome detection failed — {exc}")

        self._apotome_info = info
        return info

    def _apply_apotome_filter(self, image_array, metadata_xml, scene_index=0):
        """Remove Apotome grid by averaging all H-phases from the raw CZI file.

        When the CZI contains raw Apotome data (multiple H-phases with
        IsOnlineProcessing=false), this method reads all H-phases using
        aicspylibczi and averages them per timepoint/scene. Averaging
        phase-shifted grid images mathematically cancels the grid pattern while
        preserving the sample signal, producing a clean widefield-equivalent
        image.

        For properly processed CZI files (or non-Apotome files), the original
        array is returned unchanged.

        Args:
            image_array: Image array in self.format order (default TZYXC).
                This is the array from BioImage (which only reads H=0).
            metadata_xml: XML Element tree from BioImage.metadata.
            scene_index: Zero-based scene index for multi-scene CZI files.

        Returns:
            np.ndarray: Phase-averaged array (same shape/dtype as input), or
                the original array unchanged if not raw Apotome data.
        """
        apotome = self._detect_apotome(metadata_xml)
        if not apotome['is_raw_apotome'] or apotome['num_phases'] < 2:
            return image_array

        try:
            czi = _get_aicspylibczi().CziFile(str(self.path))
            dims = czi.get_dims_shape()[0]

            num_phases = apotome['num_phases']
            h_start = dims['H'][0]

            # Get image dimensions from the dims structure
            n_z = dims['Z'][1] - dims['Z'][0] if 'Z' in dims else 1
            n_c = dims['C'][1] - dims['C'][0] if 'C' in dims else 1
            z_start = dims['Z'][0] if 'Z' in dims else 0
            c_start = dims['C'][0] if 'C' in dims else 0
            has_t = 'T' in dims
            t_start = dims['T'][0] if has_t else 0
            has_s = 'S' in dims
            s_start = dims['S'][0] if has_s else 0

            # Build the averaged volume per timepoint/scene across all H-phases
            original_dtype = image_array.dtype
            T, Z, Y, X, C = image_array.shape
            result = np.empty_like(image_array)
            is_int = np.issubdtype(original_dtype, np.integer)
            iinfo = np.iinfo(original_dtype) if is_int else None

            for t in range(T):
                accumulator = np.zeros((Z, Y, X, C), dtype=np.float64)
                valid_counts = np.zeros((Z, C), dtype=np.int32)
                for h in range(num_phases):
                    for z in range(n_z):
                        for c in range(n_c):
                            read_kwargs = {
                                'H': h_start + h,
                                'Z': z_start + z,
                                'C': c_start + c,
                            }
                            if has_t:
                                read_kwargs['T'] = t_start + t
                            if has_s:
                                read_kwargs['S'] = s_start + int(scene_index)
                            try:
                                data, _ = czi.read_image(**read_kwargs)
                                plane = data.squeeze().astype(np.float64)
                                accumulator[z, :, :, c] += plane
                                valid_counts[z, c] += 1
                            except Exception:
                                # Skip unavailable phase planes and normalize by actual count
                                pass

                for z in range(min(Z, n_z)):
                    for c in range(min(C, n_c)):
                        cnt = valid_counts[z, c]
                        if cnt > 0:
                            plane_avg = accumulator[z, :, :, c] / cnt
                            if is_int:
                                plane_avg = np.clip(plane_avg, iinfo.min, iinfo.max)
                            result[t, z, :, :, c] = plane_avg.astype(original_dtype)
                        else:
                            result[t, z, :, :, c] = image_array[t, z, :, :, c]

            logging.info(
                f"CZI: Apotome grid removed by averaging up to {num_phases} H-phases "
                f"across {T} timepoint(s) (scene {scene_index})."
            )
            return result

        except Exception as exc:
            logging.warning(
                f"CZI: Phase averaging failed ({exc}). "
                f"Returning unfiltered image."
            )
            return image_array

    # ------------------------------------------------------------------
    #  Metadata extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_time_interval(metadata_xml, scene_index=None, total_scenes=None):
        """Extract time interval (seconds) from CZI metadata XML.

        Tries multiple locations in the CZI XML structure to find the time
        between frames. When multiple AcquisitionBlocks contain distinct
        positive intervals, resolves by ``scene_index`` when counts match,
        or warns and returns ``0.0`` if the mapping is ambiguous.

        Args:
            metadata_xml: XML Element tree from BioImage.metadata.
            scene_index: Optional zero-based scene index.
            total_scenes: Optional total number of scenes in the file.

        Returns:
            float: Time interval in seconds, or 0.0 if not found/ambiguous.
        """
        if metadata_xml is None:
            return 0.0

        def _parse_pos_float(text):
            try:
                val = float(text)
                return val if np.isfinite(val) and val > 0 else None
            except (ValueError, TypeError):
                return None

        try:
            # Strategy 0: Check per-AcquisitionBlock intervals for multi-block files
            blocks = metadata_xml.findall('.//AcquisitionBlock')
            block_intervals = []
            for blk in blocks:
                found_val = None
                for bpath in (
                    './/TimeSeriesSetup/Interval/Duration',
                    './/TimelapseSetup/Interval',
                    './/TimeSeriesSetup//Interval//Duration',
                ):
                    elem = blk.find(bpath)
                    if elem is not None and elem.text:
                        found_val = _parse_pos_float(elem.text)
                        if found_val is not None:
                            break
                if found_val is not None:
                    block_intervals.append(found_val)

            if len(block_intervals) > 1:
                unique_intervals = {round(v, 9) for v in block_intervals}
                if len(unique_intervals) == 1:
                    return block_intervals[0]
                if (
                    scene_index is not None
                    and total_scenes is not None
                    and int(total_scenes) == len(block_intervals)
                    and 0 <= int(scene_index) < len(block_intervals)
                ):
                    return block_intervals[int(scene_index)]
                warnings.warn(
                    f"Ambiguous multi-block CZI time intervals {block_intervals} "
                    f"for scene_index={scene_index}, total_scenes={total_scenes}; "
                    "returning 0.0 instead of guessing Block 0.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return 0.0
            if len(block_intervals) == 1:
                return block_intervals[0]

            # Strategy 1: Experiment block time series interval
            for path in [
                './/TimeSeriesSetup/Interval/Duration',
                './/TimelapseSetup/Interval',
                './/AcquisitionBlock//TimeSeriesSetup//Interval//Duration',
            ]:
                elem = metadata_xml.find(path)
                if elem is not None and elem.text:
                    val = _parse_pos_float(elem.text)
                    if val is not None:
                        return val

            # Strategy 2: Scaling distance for T dimension
            for path in [
                './/Scaling//Items//Distance[@Id="T"]//Value',
            ]:
                elem = metadata_xml.find(path)
                if elem is not None and elem.text:
                    val = _parse_pos_float(elem.text)
                    if val is not None:
                        return val
        except Exception:
            pass

        return 0.0

    @staticmethod
    def _extract_bit_depth(metadata_xml):
        """Extract bit depth from CZI metadata XML.

        Args:
            metadata_xml: XML Element tree from BioImage.metadata.

        Returns:
            int: Bit depth (e.g., 8, 12, 14, 16), or 0 if not found.
        """
        if metadata_xml is None:
            return 0

        try:
            for path in [
                './/ComponentBitCount',
                './/Information//Image//ComponentBitCount',
            ]:
                elem = metadata_xml.find(path)
                if elem is not None and elem.text:
                    try:
                        val = int(elem.text)
                        if val > 0:
                            return val
                    except (ValueError, TypeError):
                        pass
        except Exception:
            pass

        return 0


class ReadTif:
    """Read TIFF and OME-TIFF files and extract images with metadata.

    Parses JSON, OME-XML, and ImageJ ImageDescription headers plus standard
    TIFF XResolution/ZResolution tags, normalizing physical sizes and time
    increments and reordering axes to a 5D format (default ``'TZYXC'``).

    Mirrors the ``ReadLif`` / ``ReadCzi`` interface (constructor arguments,
    11-element ``read()`` return tuple, ``read_scene()``,
    ``get_scene_pixel_sizes_um()``, and ``get_laser_info()``) while also
    providing ``read_tiff()`` for callers (like the GUI) that distinguish
    missing metadata (``None``) and unmapped axes.
    """

    def __init__(
        self,
        path,
        show_metadata=True,
        save_tif=False,
        save_png=False,
        format="TZYXC",
        lazy=False,
        axes=None,
    ):
        self.path = Utilities.convert_str_to_path(path)

        fmt_str = "".join(format).upper() if not isinstance(format, str) else format.upper()
        if len(fmt_str) != 5 or set(fmt_str) != {"T", "Z", "Y", "X", "C"}:
            raise ValueError(
                f"Invalid format {format!r}; expected a permutation of 'TZYXC'."
            )
        self.format = fmt_str

        if axes is not None:
            axes_norm = "".join(axes).upper() if not isinstance(axes, str) else axes.upper()
            self.axes = axes_norm
        else:
            self.axes = None

        self.show_metadata = show_metadata
        self.save_tif = save_tif
        self.save_png = save_png
        self.lazy = lazy
        self.metadata = None

    @staticmethod
    def physical_size_to_nm(value, unit="µm"):
        """Convert OME/JSON physical-size metadata to nanometers."""
        if value is None:
            return None
        normalized = str(unit or "µm").strip().lower().replace("μ", "µ")
        factors = {
            "m": 1e9,
            "meter": 1e9,
            "metre": 1e9,
            "mm": 1e6,
            "millimeter": 1e6,
            "millimetre": 1e6,
            "µm": 1e3,
            "um": 1e3,
            "micrometer": 1e3,
            "micrometre": 1e3,
            "nm": 1.0,
            "nanometer": 1.0,
            "nanometre": 1.0,
            "pm": 1e-3,
        }
        if normalized not in factors:
            raise ValueError(f"Unsupported physical-size unit: {unit!r}")
        return float(value) * factors[normalized]

    @staticmethod
    def time_to_seconds(value, unit="s"):
        """Convert OME/JSON time metadata to seconds."""
        if value is None:
            return None
        normalized = str(unit or "s").strip().lower().replace("μ", "µ")
        factors = {
            "s": 1.0,
            "sec": 1.0,
            "second": 1.0,
            "ms": 1e-3,
            "millisecond": 1e-3,
            "µs": 1e-6,
            "us": 1e-6,
            "microsecond": 1e-6,
            "ns": 1e-9,
            "nanosecond": 1e-9,
            "ps": 1e-12,
            "min": 60.0,
            "minute": 60.0,
            "h": 3600.0,
            "hr": 3600.0,
            "hour": 3600.0,
        }
        if normalized not in factors:
            raise ValueError(f"Unsupported time unit: {unit!r}")
        return float(value) * factors[normalized]

    def read_tiff(self, allow_unmapped_axes=False):
        """Read a TIFF/OME-TIFF file and return ``(image, metadata_dict)``.

        Missing calibration values remain ``None`` rather than being filled with
        defaults so callers (such as the GUI) can prompt for them explicitly.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"TIFF file not found: {self.path}")

        voxel_x_nm = voxel_y_nm = voxel_z_nm = None
        dt_seconds = None
        detected_channel_names = None
        significant_bits = None
        desc_text = ""

        with tifffile.TiffFile(self.path) as tif:
            page0 = tif.pages[0]
            if len(tif.series) > 1 and len(tif.pages) == len(tif.series):
                first_shape, first_dtype = page0.shape, page0.dtype
                if all(p.shape == first_shape and p.dtype == first_dtype for p in tif.pages[1:]):
                    raw = np.stack([p.asarray() for p in tif.pages], axis=0)
                    axes_str = self.axes
                else:
                    logging.warning(
                        f"TIFF '{self.path.name}' contains {len(tif.series)} heterogeneous series; "
                        "reading series 0."
                    )
                    raw = tif.series[0].asarray()
                    axes_str = self.axes
                    if axes_str is None:
                        try:
                            axes_str = tif.series[0].axes
                        except Exception:
                            axes_str = None
            else:
                raw = tif.asarray()
                if self.axes is not None:
                    axes_str = self.axes
                else:
                    try:
                        axes_str = tif.series[0].axes
                    except Exception:
                        axes_str = None
            if self.axes is not None and len(self.axes) != raw.ndim:
                raise ValueError(
                    f"Provided axes {self.axes!r} does not match TIFF shape {raw.shape}."
                )
            desc = page0.tags.get("ImageDescription")
            is_rgb_photometric = int(getattr(page0, "photometric", 0)) == 2
            desc_stripped = ""

            if desc is not None:
                desc_text = (
                    desc.value
                    if isinstance(desc.value, str)
                    else desc.value.decode("utf-8", errors="replace")
                )
                desc_stripped = desc_text.strip()
                if desc_stripped.startswith("{"):
                    try:
                        md = json.loads(desc_text)
                        if md.get("PhysicalSizeX") is not None:
                            voxel_x_nm = self.physical_size_to_nm(
                                md["PhysicalSizeX"], md.get("PhysicalSizeXUnit", "µm")
                            )
                        if md.get("PhysicalSizeY") is not None:
                            voxel_y_nm = self.physical_size_to_nm(
                                md["PhysicalSizeY"], md.get("PhysicalSizeYUnit", "µm")
                            )
                        if md.get("PhysicalSizeZ") is not None:
                            voxel_z_nm = self.physical_size_to_nm(
                                md["PhysicalSizeZ"], md.get("PhysicalSizeZUnit", "µm")
                            )
                        if md.get("TimeIncrement") is not None:
                            dt_seconds = self.time_to_seconds(
                                md["TimeIncrement"], md.get("TimeIncrementUnit", "s")
                            )
                        if md.get("SignificantBits") is not None:
                            try:
                                sb = int(md["SignificantBits"])
                                if sb > 0:
                                    significant_bits = sb
                            except (TypeError, ValueError):
                                pass
                        ch_dict = md.get("Channel", {})
                        if isinstance(ch_dict, dict) and ch_dict.get("Name") is not None:
                            ch_names_raw = ch_dict.get("Name")
                            detected_channel_names = (
                                [str(ch_names_raw)]
                                if isinstance(ch_names_raw, str)
                                else [str(c) for c in ch_names_raw]
                            )
                    except (TypeError, ValueError, json.JSONDecodeError) as exc:
                        logging.warning(f"Could not parse JSON calibration metadata: {exc}")
                elif desc_stripped.startswith("ImageJ="):
                    ij_meta = {}
                    for line in desc_text.splitlines():
                        if "=" in line:
                            k, v = line.split("=", 1)
                            ij_meta[k.strip().lower()] = v.strip()
                    ij_unit = ij_meta.get("unit", "").replace("μ", "µ").lower()
                    if "spacing" in ij_meta and ij_unit in ("um", "µm", "micron", "microns", "nm", "mm", "m", "pm"):
                        try:
                            sp_nm = self.physical_size_to_nm(ij_meta["spacing"], ij_unit)
                            if sp_nm is not None and np.isfinite(sp_nm) and sp_nm > 0:
                                voxel_z_nm = sp_nm
                        except (TypeError, ValueError):
                            pass
                    if "finterval" in ij_meta:
                        try:
                            fi_s = float(ij_meta["finterval"])
                            if np.isfinite(fi_s) and fi_s > 0:
                                dt_seconds = fi_s
                        except (TypeError, ValueError):
                            pass
                elif desc_stripped.startswith("<") or desc_stripped.startswith("<?xml"):
                    try:
                        root = ET.fromstring(desc_text)
                        if "}" in root.tag:
                            ns = {"ome": root.tag.split("}")[0].strip("{")}
                            pixels = root.find(".//ome:Pixels", ns)
                            channel_elems = (
                                pixels.findall("ome:Channel", ns) if pixels is not None else []
                            )
                        else:
                            pixels = root.find(".//Pixels")
                            channel_elems = (
                                pixels.findall("Channel") if pixels is not None else []
                            )
                        if pixels is not None:
                            attrib = pixels.attrib
                            if "PhysicalSizeX" in attrib:
                                voxel_x_nm = self.physical_size_to_nm(
                                    attrib["PhysicalSizeX"],
                                    attrib.get("PhysicalSizeXUnit", "µm"),
                                )
                            if "PhysicalSizeY" in attrib:
                                voxel_y_nm = self.physical_size_to_nm(
                                    attrib["PhysicalSizeY"],
                                    attrib.get("PhysicalSizeYUnit", "µm"),
                                )
                            if "PhysicalSizeZ" in attrib:
                                voxel_z_nm = self.physical_size_to_nm(
                                    attrib["PhysicalSizeZ"],
                                    attrib.get("PhysicalSizeZUnit", "µm"),
                                )
                            if "TimeIncrement" in attrib:
                                dt_seconds = self.time_to_seconds(
                                    attrib["TimeIncrement"],
                                    attrib.get("TimeIncrementUnit", "s"),
                                )
                            if "SignificantBits" in attrib:
                                try:
                                    sb = int(attrib["SignificantBits"])
                                    if sb > 0:
                                        significant_bits = sb
                                except (TypeError, ValueError):
                                    pass
                            names = [
                                ch.attrib.get("Name")
                                for ch in channel_elems
                                if "Name" in ch.attrib
                            ]
                            if names:
                                detected_channel_names = names
                    except (ET.ParseError, TypeError, ValueError) as exc:
                        logging.warning(f"Could not parse OME calibration metadata: {exc}")
            else:
                logging.debug("No ImageDescription found in TIFF metadata.")

            # Fallback to XResolution tag if voxel_x_nm is still missing
            if voxel_x_nm is None:
                x_res = page0.tags.get("XResolution")
                if x_res:
                    num, den = x_res.value
                    resolution = float(num) / float(den) if den else 0.0
                    res_unit = page0.tags.get("ResolutionUnit")
                    res_unit_val = int(res_unit.value) if res_unit else 1
                    desc_lower = desc_text.lower().replace("μ", "µ")
                    has_explicit_um_unit = any(
                        token in desc_lower
                        for token in ("unit=um", "unit=µm", "unit=micron")
                    )
                    is_uncalibrated_placeholder = (
                        res_unit_val == 1
                        and num == 1
                        and den == 1
                        and not has_explicit_um_unit
                    )
                    if resolution > 0 and not is_uncalibrated_placeholder:
                        pixel_size_in_unit = 1.0 / resolution
                        if res_unit_val == 2:  # inch
                            candidate_nm = pixel_size_in_unit * 25400 * 1000
                        elif res_unit_val == 3:  # centimeter
                            candidate_nm = pixel_size_in_unit * 10000 * 1000
                        else:  # None or unknown - assume µm for calibrated microscopy images
                            candidate_nm = pixel_size_in_unit * 1000
                        if 10 <= candidate_nm <= 5000:
                            voxel_x_nm = candidate_nm

            if voxel_z_nm is None:
                z_res = page0.tags.get("ZResolution")
                if z_res:
                    num, den = z_res.value
                    resolution = float(num) / float(den) if den else 0.0
                    if resolution > 0:
                        candidate_nm = (1.0 / resolution) * 1000
                        if 50 <= candidate_nm <= 10000:
                            voxel_z_nm = candidate_nm

        # Axis normalization to self.format
        has_explicit_axes = (self.axes is not None) or bool(
            desc_stripped and desc_stripped.startswith(("{", "ImageJ=", "<"))
        )
        axes_mapped = False
        image = raw
        if axes_str is not None and len(axes_str) == raw.ndim:
            current_axes = list(axes_str.upper())
            data = raw
            standard_axes = {"T", "Z", "Y", "X", "C"}
            for i, ax in enumerate(current_axes):
                if ax == "S" and "C" not in current_axes:
                    # Only treat 'S' as channel when metadata/photometric confirms it
                    # or when 'S' is the trailing axis (RGB/RGBA 'YXS'). Leading bare
                    # 'SYX' uint16 stacks are ambiguous (could be 3-4 Z-slices or frames).
                    if has_explicit_axes or is_rgb_photometric or i == len(current_axes) - 1:
                        current_axes[i] = "C"
                    else:
                        current_axes = None
                        break
            if current_axes is not None:
                axes_to_remove = [i for i, ax in enumerate(current_axes) if ax not in standard_axes]
                for i in sorted(axes_to_remove, reverse=True):
                    if data.shape[i] == 1:
                        data = np.squeeze(data, axis=i)
                        current_axes.pop(i)
                    else:
                        msg = (
                            f"TIFF has non-singleton axis '{current_axes[i]}' "
                            f"(size {data.shape[i]})."
                        )
                        if self.axes is not None:
                            raise ValueError(msg)
                        logging.warning(msg)
                        current_axes = None
                        break
            if current_axes is not None and len(set(current_axes)) != len(current_axes):
                if self.axes is not None:
                    raise ValueError(f"Duplicate axes in {self.axes!r}.")
                current_axes = None
            if current_axes is not None:
                for ax in ["T", "Z", "Y", "X", "C"]:
                    if ax not in current_axes:
                        data = np.expand_dims(data, axis=-1)
                        current_axes.append(ax)
                target_axes = list(self.format)
                if current_axes != target_axes:
                    perm = [current_axes.index(ax) for ax in target_axes]
                    image = np.transpose(data, perm)
                else:
                    image = data
                axes_mapped = True

        if not axes_mapped and not allow_unmapped_axes:
            raise ValueError(
                f"Could not infer 5D axis order for '{self.path.name}' "
                f"(shape={raw.shape}, detected axes={axes_str!r}). "
                f"Pass axes='...' explicitly (e.g. ReadTif(path, axes='TCZYX'))."
            )

        if significant_bits is not None:
            bit_depth = significant_bits
        else:
            dt = image.dtype
            bit_depth = int(np.iinfo(dt).bits) if np.issubdtype(dt, np.integer) else 16

        scene_name = re.sub(r"\.ome$", "", self.path.stem, flags=re.IGNORECASE)
        meta = {
            "name": scene_name,
            "voxel_x_nm": voxel_x_nm,
            "voxel_y_nm": voxel_y_nm,
            "voxel_z_nm": voxel_z_nm,
            "time_interval_s": dt_seconds,
            "detected_channel_names": detected_channel_names,
            "bit_depth": bit_depth,
            "axes": axes_str,
            "axes_mapped": axes_mapped,
        }
        self.metadata = meta
        return image, meta

    def read(self):
        """Read the TIFF file and return an 11-tuple matching ``ReadLif.read()``."""
        arr, meta = self.read_tiff(allow_unmapped_axes=False)
        c_axis = self.format.index("C")
        num_channels = int(arr.shape[c_axis])
        detected = meta["detected_channel_names"]
        ch_names = (
            list(detected)
            if (detected and len(detected) == num_channels)
            else [f"Ch {i}" for i in range(num_channels)]
        )
        pixel_XY = float(meta["voxel_x_nm"]) / 1000.0 if meta["voxel_x_nm"] is not None else 0.0
        pixel_Z = float(meta["voxel_z_nm"]) / 1000.0 if meta["voxel_z_nm"] is not None else 0.0
        ti = float(meta["time_interval_s"]) if meta["time_interval_s"] is not None else 0.0
        bit_depth = meta["bit_depth"]
        scene = meta["name"]

        if self.show_metadata:
            print("Number of images: 1\n" + "-" * 40)
            print(f"[0] {scene}")
            print(f"  shape={arr.shape}, dtype={arr.dtype}")
            print(f"  channels = {ch_names}")
            print(f"  pixel Z={pixel_Z:.3f}  XY={pixel_XY:.3f}")
            print(f"  time={ti}s  bitdepth={bit_depth}")
            print("-" * 40)

        outdir = self.path.parent / "images_reformatted"
        if self.save_tif:
            outdir.mkdir(parents=True, exist_ok=True)
            arr_tczyx = ConvertFormat(arr, list(self.format), ["T", "C", "Z", "Y", "X"]).convert()
            ome_meta = {"axes": "TCZYX"}
            if pixel_XY is not None and np.isfinite(pixel_XY) and pixel_XY > 0:
                ome_meta["PhysicalSizeX"] = float(pixel_XY)
                ome_meta["PhysicalSizeY"] = float(pixel_XY)
                ome_meta["PhysicalSizeXUnit"] = "µm"
                ome_meta["PhysicalSizeYUnit"] = "µm"
            if pixel_Z is not None and np.isfinite(pixel_Z) and pixel_Z > 0:
                ome_meta["PhysicalSizeZ"] = float(pixel_Z)
                ome_meta["PhysicalSizeZUnit"] = "µm"
            if ti is not None and np.isfinite(ti) and ti > 0:
                ome_meta["TimeIncrement"] = float(ti)
                ome_meta["TimeIncrementUnit"] = "s"
            if (
                np.issubdtype(arr_tczyx.dtype, np.integer)
                and bit_depth is not None
                and 0 < int(bit_depth) <= np.iinfo(arr_tczyx.dtype).bits
            ):
                ome_meta["SignificantBits"] = int(bit_depth)
            if ch_names and len(ch_names) == arr_tczyx.shape[1]:
                ome_meta["Channel"] = {"Name": [html.escape(str(c), quote=True) for c in ch_names]}
            tifffile.imwrite(
                outdir / f"{scene}.ome.tif",
                arr_tczyx,
                imagej=False,
                metadata=ome_meta,
            )
        if self.save_png:
            outdir.mkdir(parents=True, exist_ok=True)
            pngpath = outdir / f"{scene}.png"
            arr_tzyxc = ConvertFormat(arr, list(self.format), ["T", "Z", "Y", "X", "C"]).convert()
            mp = np.max(arr_tzyxc, axis=0)
            Plots().plot_images(
                image=mp,
                figsize=(8, 4),
                plot_name=pngpath,
                save_plots=True,
                show_plot=False,
                use_maximum_projection=True,
                use_gaussian_filter=True,
                cmap="Greys",
                min_max_percentile=[0.5, 99.5],
            )

        return (
            [arr],
            [scene],
            pixel_XY,
            pixel_Z,
            ch_names,
            num_channels,
            [ti],
            bit_depth,
            [[]],
            [[]],
            [[]],
        )

    def read_scene(self, image_index: int = 0):
        """Read the single TIFF scene (only index 0 is valid)."""
        if image_index != 0:
            raise IndexError("Scene index out of range")
        return self.read_tiff(allow_unmapped_axes=False)[0]

    def get_scene_pixel_sizes_um(self, image_index=None):
        """Return ``(XY, Z)`` pixel sizes in microns for the TIFF file."""
        if image_index not in (None, 0):
            raise IndexError("Scene index out of range")
        if self.metadata is None:
            self.read_tiff(allow_unmapped_axes=False)
        xy_nm = self.metadata.get("voxel_x_nm")
        z_nm = self.metadata.get("voxel_z_nm")
        xy_um = float(xy_nm) / 1000.0 if xy_nm is not None else 0.0
        z_um = float(z_nm) / 1000.0 if z_nm is not None else 0.0
        return xy_um, z_um

    def get_laser_info(self, image_index: int = 0):
        """Return empty laser/spectral lists (not stored in standard TIFF metadata)."""
        if image_index != 0:
            raise IndexError("Scene index out of range")
        return [], [], []


class ConvertFormat:
    """Convert images between different dimension formats (axis orders).
    
    Handles adding missing dimensions, swapping axes, and reducing dimensions
    via max-projection.
    
    Args:
        image: Input image array (any shape).
        original_order: Current axis order, e.g., ['T', 'Z', 'Y', 'X', 'C'].
        desired_order: Target axis order, e.g., ['T', 'C', 'Z', 'Y', 'X'].
    
    Valid dimensions: 'T' (time), 'Z' (depth), 'Y' (height), 'X' (width), 'C' (channel).
    
    Example:
        >>> img_tczyx = ConvertFormat(img, ['T','Z','Y','X','C'], ['T','C','Z','Y','X']).convert()
    """

    def __init__(self, image: np.ndarray, original_order: list, desired_order: list):
        self.image = image
        self.original_order = original_order
        self.desired_order = desired_order
        self.valid_dims = {'T', 'Z', 'Y', 'X', 'C'}
        # Validate dimension orders
        self._validate_dimensions()

    def _validate_dimensions(self):
        """Validate that dimension labels are valid and match image shape."""
        for dim in self.original_order + self.desired_order:
            if dim not in self.valid_dims:
                raise ValueError(f"Invalid dimension '{dim}'. Valid dimensions are {self.valid_dims}.")
        if len(set(self.original_order)) != len(self.original_order):
            raise ValueError(f"Duplicate dimension labels in original_order: {self.original_order}.")
        if len(set(self.desired_order)) != len(self.desired_order):
            raise ValueError(f"Duplicate dimension labels in desired_order: {self.desired_order}.")
        if len(self.original_order) != self.image.ndim:
            raise ValueError(f"Length of original_order {len(self.original_order)} does not match "
                             f"number of dimensions in image {self.image.ndim}.")

    def convert(self):
        """Convert image to desired axis order.
        
        Returns:
            np.ndarray: Image with axes in desired_order.
                Missing dimensions are added with size 1.
                Extra dimensions are max-projected.
        """
        orig_dim_indices = {dim: idx for idx, dim in enumerate(self.original_order)}
        img = self.image
        dims_to_reduce = [dim for dim in self.original_order if dim not in self.desired_order]
        for dim in dims_to_reduce:
            axis = orig_dim_indices[dim]
            img = np.max(img, axis=axis, keepdims=False)
            orig_dim_indices = {d: (i - 1 if i > axis else i) for d, i in orig_dim_indices.items() if d != dim}
        dims_to_add = [dim for dim in self.desired_order if dim not in self.original_order]
        for dim in dims_to_add:
            img = np.expand_dims(img, axis=0)
            orig_dim_indices[dim] = 0
            orig_dim_indices = {d: (i + 1 if d != dim else i) for d, i in orig_dim_indices.items()}
        axis_order = [orig_dim_indices[dim] for dim in self.desired_order]
        img = np.transpose(img, axes=axis_order)
        return img

# =============================================================================
# 3. REGISTRATION & IMAGE PREPROCESSING
# =============================================================================

class Registration:
    """
    Image registration using pystackreg StackReg.
    
    Computes registration on Z-max projection of selected channel,
    then applies same transformations to all Z-planes and channels.
    
    Parameters
    ----------
    image : ndarray [T, Z, Y, X, C]
        5D image stack
    roi_bounds : tuple
        (y_min, y_max, x_min, x_max) defining region for registration
    reference_channel : int
        Channel to use for computing registration (default 0)
    mode : str
        StackReg mode: 'TRANSLATION', 'RIGID_BODY', 'SCALED_ROTATION', 'AFFINE'
    padding : int
        Pixels to add around ROI bounds (default 10)
    progress_callback : callable or None
        Function(message: str) called to report progress
    verbose : bool
        If True, print progress messages to console (default False)
    """
    
    MODES = {
        'TRANSLATION': 'TRANSLATION',
        'RIGID_BODY': 'RIGID_BODY',
        'SCALED_ROTATION': 'SCALED_ROTATION',
        'AFFINE': 'AFFINE',
    }
    
    def __init__(self, image, roi_bounds, reference_channel=0,
                 mode='RIGID_BODY', padding=10, progress_callback=None, verbose=False):
        if image.ndim != 5:
            raise ValueError(f"Expected 5D image [T,Z,Y,X,C], got {image.ndim}D")
        
        self.image = image
        self.T, self.Z, self.Y, self.X, self.C = image.shape
        self.roi_bounds = roi_bounds  # (y_min, y_max, x_min, x_max)
        self.reference_channel = reference_channel
        self.padding = padding
        self.progress_callback = progress_callback
        self.verbose = verbose
        
        if mode not in self.MODES:
            raise ValueError(f"Invalid mode '{mode}'. Choose from: {list(self.MODES.keys())}")
        self.mode = mode
        self.stackreg_mode = getattr(_get_stackreg(), self.MODES[mode])
        
        self.registered_image = None
        
        # Create ROI mask with padding
        y_min, y_max, x_min, x_max = self.roi_bounds
        y_min = max(0, y_min - self.padding)
        y_max = min(self.Y, y_max + self.padding)
        x_min = max(0, x_min - self.padding)
        x_max = min(self.X, x_max + self.padding)
        self.roi_mask = np.zeros((self.Y, self.X), dtype=bool)
        self.roi_mask[y_min:y_max, x_min:x_max] = True
    
    def _report_progress(self, message):
        """Report progress via callback if available."""
        if self.progress_callback:
            self.progress_callback(message)
        if self.verbose:
            print(f"[Registration] {message}")
    
    def register(self):
        """
        Perform registration on full 5D stack.
        
        1. Crop image to ROI + padding (to absorb edge artifacts)
        2. Compute registration from Z-max projection of reference channel (ONCE)
        3. Apply SAME transformation matrices to all Z-planes and channels
        4. Crop to exact ROI after transformation
        
        Returns
        -------
        registered_image : ndarray [T, Z, Y, X, C]
            Registered 5D image stack (exact ROI size)
        """
        self._report_progress("Preparing cropped region with padding...")
        
        # Get ROI bounds with padding
        y_min, y_max, x_min, x_max = self.roi_bounds
        
        # Expand ROI with padding (for absorbing edge artifacts during transformation)
        y_min_padded = max(0, y_min - self.padding)
        y_max_padded = min(self.Y, y_max + self.padding)
        x_min_padded = max(0, x_min - self.padding)
        x_max_padded = min(self.X, x_max + self.padding)
        
        # Step 1: Crop image to ROI + padding from ORIGINAL image
        cropped_image = self.image[:, :, y_min_padded:y_max_padded, x_min_padded:x_max_padded, :]
        crop_T, crop_Z, crop_H, crop_W, crop_C = cropped_image.shape
        
        self._report_progress(f"Cropped region: {crop_H}x{crop_W} (ROI + {self.padding}px padding)")
        
        # Step 2: Compute registration from Z-max projection of reference channel
        # This is computed ONCE and applied to all slices
        stack_TYX = np.max(cropped_image[:, :, :, :, self.reference_channel], axis=1)
        
        sr = _get_stackreg()(self.stackreg_mode)
        # Compute transformation matrices
        tmats = sr.register_stack(stack_TYX.astype(np.float64), reference='first')
        
        self._report_progress(f"Computed {self.mode} transformation matrices for {crop_T} frames")
        
        # Step 3: Stream transformed (z, c) slices directly into output (same dtype)
        roi_y_start = y_min - y_min_padded
        roi_y_end = roi_y_start + (y_max - y_min)
        roi_x_start = x_min - x_min_padded
        roi_x_end = roi_x_start + (x_max - x_min)
        dtype_info = np.iinfo(self.image.dtype) if np.issubdtype(self.image.dtype, np.integer) else None
        has_negative = (
            not np.issubdtype(cropped_image.dtype, np.unsignedinteger)
        ) and bool(np.min(cropped_image) < 0)

        registered = np.zeros_like(self.image)
        total_ops = crop_Z * crop_C
        current_op = 0

        for z in range(crop_Z):
            for c in range(crop_C):
                slice_TYX = cropped_image[:, z, :, :, c].astype(np.float64)
                transformed = sr.transform_stack(slice_TYX, tmats=tmats)
                roi_slice = transformed[:, roi_y_start:roi_y_end, roi_x_start:roi_x_end]
                if dtype_info:
                    roi_slice = np.clip(roi_slice, dtype_info.min if has_negative else 0, dtype_info.max)
                elif not has_negative:
                    roi_slice = np.clip(roi_slice, 0.0, None)
                registered[:, z, y_min:y_max, x_min:x_max, c] = roi_slice.astype(self.image.dtype, copy=False)

                current_op += 1
                progress_pct = int(100 * current_op / total_ops)
                self._report_progress(f"Progress: {progress_pct}%")

        self.registered_image = registered
        self._report_progress("Registration complete.")
        return self.registered_image
    
    def get_registered_image(self):
        """Return registered [T,Z,Y,X,C] image."""
        if self.registered_image is None:
            self.register()
        return self.registered_image


class Photobleaching:
    """Apply photobleaching correction to time-lapse microscopy images.
    
    Fits exponential decay I(t) = I0 * exp(-k * t) per channel and corrects
    intensities to restore signal lost to photobleaching.
    
    Args:
        image_TZYXC: 5D image array with shape [T, Z, Y, X, C].
        mask_YX: 2D binary mask [Y, X] defining ROI. If 3D [T, Y, X], max-projected.
        show_plot: Display fitting and correction plots. Defaults to True.
        mode: ROI selection mode. Options:
            - 'inside_cell': Use mask_YX as ROI (default)
            - 'outside_cell': Use inverse of mask_YX
            - 'use_circular_region': Circular ROI centered on mask or image center
            - 'entire_image': Use full image
        precalulated_list_decay_rates: Pre-computed [k, I0] pairs per channel.
        plot_name: File path to save plots. Defaults to None (no save).
        radius: Radius in pixels for 'use_circular_region' mode. Defaults to 50.
        time_interval_seconds: Time between frames in seconds. Defaults to 1.0.
        min_intensity_threshold: Skip correction if initial intensity below this. Defaults to 10.
        verbose: Print progress messages. Defaults to False.
    
    Attributes:
        mean_intensities: Mean intensity per frame per channel, shape [T, C].
        err_intensities: Standard error of intensities, shape [T, C].
        mask: Final 2D binary mask [Y, X] used for calculations.
        list_decay_rates: Fitted parameters [k0, I0_0, k1, I0_1, ...] for each channel.
    """
    
    def __init__(
        self,
        image_TZYXC,
        mask_YX=None,
        show_plot=True,
        mode='inside_cell',
        precalulated_list_decay_rates=None,
        plot_name=None,
        radius=50,
        time_interval_seconds = None,
        min_intensity_threshold = 10,
        verbose = False
    ):
        self.verbose = verbose
        if mode not in ['inside_cell', 'outside_cell', 'use_circular_region', 'entire_image']:
            raise ValueError(
                "mode must be 'inside_cell', 'outside_cell', 'use_circular_region', or 'entire_image'"
            )
        if mode == 'outside_cell' and mask_YX is None:
            raise ValueError("When mode='outside_cell', mask_YX must be provided.")
        if mode == 'entire_image':  
            mask_YX = None      
        if time_interval_seconds is not None:
            dt_val = float(time_interval_seconds)
            if image_TZYXC.shape[0] > 1:
                if not np.isfinite(dt_val) or dt_val <= 0:
                    raise ValueError(
                        f"time_interval_seconds must be a finite positive number, got {time_interval_seconds!r}."
                    )
                self.time_interval_seconds = dt_val
            else:
                self.time_interval_seconds = dt_val if (np.isfinite(dt_val) and dt_val > 0) else 1.0
        else:
            self.time_interval_seconds = 1.0
        self.image_TZYXC = image_TZYXC
        self.show_plot = show_plot
        self.mode = mode
        self.precalculated_list_decay_rates = precalulated_list_decay_rates
        self.plot_name = plot_name
        self.radius = radius
        if mask_YX is not None:
            mask_arr = np.asarray(mask_YX)
            T_img, _, H_img, W_img, _ = image_TZYXC.shape
            if mask_arr.ndim == 2:
                if mask_arr.shape != (H_img, W_img):
                    raise ValueError(
                        f"2D mask_YX shape {mask_arr.shape} does not match image XY shape {(H_img, W_img)}."
                    )
                mask_2d = mask_arr
            elif mask_arr.ndim == 3:
                if mask_arr.shape != (T_img, H_img, W_img):
                    raise ValueError(
                        f"3D mask_YX shape {mask_arr.shape} does not match expected TYX shape {(T_img, H_img, W_img)}."
                    )
                # TYX mask - convert to 2D union across time
                mask_2d = np.max(mask_arr, axis=0)
            else:
                raise ValueError(
                    f"mask_YX must be 2D (Y, X) or 3D (T, Y, X), got shape {mask_arr.shape}."
                )
            self.mask_YX = (mask_2d > 0)
            self.user_provided_mask = True
        else:
            self.mask_YX = np.ones((image_TZYXC.shape[2], image_TZYXC.shape[3]), dtype=bool)
            self.user_provided_mask = False
        self.min_intensity_threshold = min_intensity_threshold
    
    def _build_roi_mask(self):
        """Construct and cache the 2D boolean ROI mask according to self.mode."""
        h, w = self.image_TZYXC.shape[2], self.image_TZYXC.shape[3]
        if self.mode == 'use_circular_region':
            if self.user_provided_mask:
                if not self.mask_YX.any():
                    raise ValueError("Provided mask_YX for mode='use_circular_region' is empty.")
                cy, cx = np.mean(np.argwhere(self.mask_YX), axis=0).astype(int)
            else:
                cy, cx = h // 2, w // 2
            Y_grid, X_grid = np.ogrid[:h, :w]
            dist = np.sqrt((X_grid - cx) ** 2 + (Y_grid - cy) ** 2)
            mask = dist <= self.radius
        elif self.mode == 'inside_cell':
            mask = self.mask_YX
        elif self.mode == 'outside_cell':
            mask = ~self.mask_YX
        elif self.mode == 'entire_image':
            mask = np.ones((h, w), dtype=bool)
        else:
            raise ValueError(f"Unsupported photobleaching mode: {self.mode!r}")
        if not np.any(mask):
            raise ValueError(f"Photobleaching ROI mask is empty for mode={self.mode!r}.")
        self.mask = mask
        return mask

    def calculate_photobleaching(self):
        """Fit exponential decay model to mean intensities per channel.
        
        Uses constrained nonlinear curve fitting with log-linear fallback.
        Skips channels with <5% intensity decrease or insufficient data.
        
        Returns:
            list: Flattened list [k0, I0_0, k1, I0_1, ...] where:
                - k: Decay rate constant (1/s)
                - I0: Fitted initial intensity
        
        Side Effects:
            Sets self.mean_intensities [T, C] and self.err_intensities [T, C].
        """
        mask = self._build_roi_mask()
        T, Z, Y, X, C = self.image_TZYXC.shape
        mean_intensities = np.zeros((T, C), dtype=np.float64)
        err_intensities = np.zeros((T, C), dtype=np.float64)
        sample_counts = np.zeros((T, C), dtype=np.float64)
        for i in range(T):
            for ch in range(C):
                stack_ch = self.image_TZYXC[i, :, :, :, ch]
                max_proj = np.max(stack_ch, axis=0)
                masked_pixels = max_proj[mask]
                masked_pixels = masked_pixels[np.isfinite(masked_pixels) & (masked_pixels != 0)]
                if masked_pixels.size > 0:
                    mean_intensities[i, ch] = np.mean(masked_pixels)
                    err_intensities[i, ch] = np.std(masked_pixels)
                    sample_counts[i, ch] = float(masked_pixels.size)
        self.mean_intensities = mean_intensities
        self.sample_counts = sample_counts
        # Standard error of the mean using actual retained nonzero sample counts per frame/channel
        self.err_intensities = np.divide(
            err_intensities,
            np.sqrt(sample_counts),
            out=np.zeros_like(err_intensities),
            where=sample_counts > 0,
        )
        time_array = np.arange(T, dtype=float) * self.time_interval_seconds
        params = []
        for ch in range(C):
            raw_intensities = mean_intensities[:, ch]
            if len(raw_intensities) < 2:
                i0_val = float(raw_intensities[0]) if (len(raw_intensities) > 0 and np.isfinite(raw_intensities[0])) else 0.0
                params.extend([0.0, i0_val])  # [k_fit, I0_fit]
                logging.debug(f"Photobleaching: Not enough data for channel {ch}. No correction applied.")
                continue
            if not np.isfinite(raw_intensities[0]) or raw_intensities[0] <= 0:
                params.extend([0.0, 0.0])
                logging.debug(f"Photobleaching: Initial intensity is zero or non-finite for channel {ch}. No correction applied.")
                continue
            if not np.isfinite(raw_intensities[-1]):
                params.extend([0.0, float(raw_intensities[0])])
                logging.debug(f"Photobleaching: Non-finite final intensity for channel {ch}. No correction applied.")
                continue
            intensity_decrease = (raw_intensities[0] - raw_intensities[-1]) / raw_intensities[0]
            if not np.isfinite(intensity_decrease) or intensity_decrease < 0.05 or np.nanmean(np.diff(raw_intensities)) >= 0:
                params.extend([0.0, raw_intensities[0]])  # [k_fit=0, I0_fit=initial_intensity]
                logging.debug(f"Photobleaching: Correction not necessary for channel {ch}. No correction applied.")
                continue
            
            def exp_decay(t, I0, k):
                return I0 * np.exp(-k * t)
            
            # Estimate k from log-linear fit strictly over finite positive frame means
            valid = np.isfinite(raw_intensities) & (raw_intensities > 0)
            if np.count_nonzero(valid) < 2:
                params.extend([0.0, float(raw_intensities[0])])
                logging.debug(f"Photobleaching: Fewer than 2 positive frames for channel {ch}. No correction applied.")
                continue
            eps = 1e-9
            log_int = np.log(raw_intensities[valid] + eps)
            try:
                slope, intercept = np.polyfit(time_array[valid], log_int, 1)
            except Exception:
                slope, intercept = 0.0, float(np.log(raw_intensities[0] + eps))
            if not np.isfinite(slope) or not np.isfinite(intercept):
                slope, intercept = 0.0, float(np.log(raw_intensities[0] + eps))
            I0_guess = float(raw_intensities[0])
            k_guess = max(-float(slope), 1e-6)
            
            # Bounds: I0 between 0 and 1.1x the max observed positive value
            max_intensity = float(np.max(raw_intensities[valid]))
            bounds = ([0, 0], [max_intensity * 1.1, 1.0])
            
            try:
                popt, pcov = curve_fit(
                    exp_decay, 
                    time_array[valid], 
                    raw_intensities[valid],
                    p0=[I0_guess, k_guess],
                    bounds=bounds,
                    maxfev=5000
                )
                I0_fit, k_fit = popt
            except Exception as e:
                logging.debug(f"Photobleaching: curve_fit failed for channel {ch}, using log-linear fit. Error: {e}")
                k_fit = max(-float(slope), 0.0)
                I0_fit = float(np.exp(intercept))
            if not (np.isfinite(k_fit) and np.isfinite(I0_fit)):
                k_fit, I0_fit = 0.0, float(raw_intensities[0])
            
            params.extend([float(k_fit), float(I0_fit)])
        if self.show_plot:
            fig, axes = plt.subplots(1, C, figsize=(5*C, 5))
            if C == 1:
                axes = [axes]
            for ch in range(C):
                ax = axes[ch]
                raw_data = mean_intensities[:, ch]
                k_fit, I0_fit = params[2*ch], params[2*ch+1]
                fitted_curve = I0_fit * np.exp(-k_fit * time_array)
                ax.plot(time_array, raw_data, 'o', color='gray', label='Raw Data')
                ax.plot(time_array, fitted_curve, '-', color='blue', label='Exponential Fit')
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Intensity')
                ax.set_title(f"Exponential Fit ch={ch}\nI0={I0_fit:.2f}, k={k_fit:.4f}")
                ax.legend()
            plt.tight_layout()
            plt.show()
            plt.close(fig)
        return params

    def apply_photobleaching_correction(self):
        """Apply photobleaching correction normalized to initial intensity.
        
        Correction factor: I_fit(0) / I_fit(t), so t=0 frame is unchanged.
        Memory-optimized: processes one frame at a time.
        
        Returns:
            tuple: (corrected_image, photobleaching_data)
                - corrected_image: np.ndarray [T, Z, Y, X, C] uint16
                - photobleaching_data: dict with keys:
                    - 'decay_rates': [k0, I0_0, k1, I0_1, ...]
                    - 'time_array': np.ndarray [T] in seconds
                    - 'mean_intensities': np.ndarray [T, C] original
                    - 'err_intensities': np.ndarray [T, C] original SEM
                    - 'mean_intensities_corrected': np.ndarray [T, C]
                    - 'err_intensities_corrected': np.ndarray [T, C]
        """
        T, Z, Y, X, C = self.image_TZYXC.shape
        if self.precalculated_list_decay_rates is not None:
            raw_params = self.precalculated_list_decay_rates
            if isinstance(raw_params, (str, bytes)):
                raise ValueError(
                    f"precalculated_list_decay_rates must be a numeric sequence of length {2 * C}, got {type(raw_params).__name__}."
                )
            try:
                params_arr = np.asarray(raw_params, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"precalculated_list_decay_rates contains non-numeric entries: {raw_params!r}"
                ) from exc
            if params_arr.ndim != 1 or params_arr.size != 2 * C:
                raise ValueError(
                    f"precalculated_list_decay_rates must have length {2 * C} (2 values per channel), "
                    f"got shape {params_arr.shape}."
                )
            if not np.all(np.isfinite(params_arr)):
                raise ValueError(
                    f"precalculated_list_decay_rates must contain only finite values, got {params_arr.tolist()}."
                )
            for ch_idx in range(C):
                k_val = params_arr[2 * ch_idx]
                i0_val = params_arr[2 * ch_idx + 1]
                if k_val < 0 or i0_val < 0 or (k_val > 0 and i0_val <= 0):
                    raise ValueError(
                        f"precalculated_list_decay_rates for ch={ch_idx} must satisfy k >= 0 and I0 > 0 "
                        f"(or k=0, I0=0 for a no-op channel), got k={k_val}, I0={i0_val}."
                    )
            params = params_arr.tolist()
        else:
            params = list(self.calculate_photobleaching())
        time_array = np.arange(T, dtype=float) * self.time_interval_seconds
        # Track the actual parameters used to build correction factors (per channel: [k, I0]).
        applied_params = [0.0] * (2 * C)
        
        # Ensure mask exists
        if not hasattr(self, 'mask'):
            self._build_roi_mask()
        
        # Pre-compute correction factors for each channel
        correction_factors_per_ch = {}
        channels_to_correct = []
        raw_intensities_per_ch = {}  # Store per-channel intensities for fallback
        
        for ch in range(C):
            # Get mean intensities (already calculated or need to calculate)
            if hasattr(self, 'mean_intensities'):
                raw_intensities = self.mean_intensities[:, ch]
            else:
                # Calculate if not available
                raw_intensities = np.zeros(T)
                for i in range(T):
                    stack_ch = self.image_TZYXC[i, :, :, :, ch]
                    max_proj = np.max(stack_ch, axis=0)
                    masked_pixels = max_proj[self.mask]
                    masked_pixels = masked_pixels[np.isfinite(masked_pixels) & (masked_pixels != 0)]
                    if masked_pixels.size > 0:
                        raw_intensities[i] = np.mean(masked_pixels)
            
            # Store per-channel raw intensities for later use
            raw_intensities_per_ch[ch] = raw_intensities.copy()
            
            # Check if correction should be skipped based on INITIAL intensity
            # (For normalized float movies in [0, 1], bypass the default integer floor of 10.)
            initial_intensity = float(raw_intensities[0]) if len(raw_intensities) > 0 else 0.0
            eff_min_threshold = (
                0.0
                if (
                    np.issubdtype(self.image_TZYXC.dtype, np.floating)
                    and self.min_intensity_threshold == 10
                    and 0.0 < initial_intensity < 10.0
                )
                else self.min_intensity_threshold
            )
            if not np.isfinite(initial_intensity) or initial_intensity <= 0 or initial_intensity < eff_min_threshold:
                logging.debug(f"Photobleaching: Correction skipped for channel {ch} "
                      f"(initial intensity {initial_intensity:.2f} < {eff_min_threshold}).")
                correction_factors_per_ch[ch] = np.ones(T)  # No correction
                applied_params[2 * ch] = 0.0
                applied_params[2 * ch + 1] = float(initial_intensity) if np.isfinite(initial_intensity) else 0.0
                continue
            
            if len(time_array) < 2 or not np.all(np.isfinite(raw_intensities)):
                logging.debug(f"Photobleaching: Skipping correction for channel {ch} (insufficient/non-finite data points).")
                correction_factors_per_ch[ch] = np.ones(T)
                applied_params[2 * ch] = 0.0
                applied_params[2 * ch + 1] = float(initial_intensity)
                continue
            
            intensity_decrease = (raw_intensities[0] - raw_intensities[-1]) / (raw_intensities[0] + 1e-9)
            
            # Skip if intensity doesn't decrease significantly (< 5% decrease)
            if intensity_decrease < 0.05 or np.mean(np.diff(raw_intensities)) >= 0:
                if self.verbose:
                    logging.debug(f"Photobleaching: Correction not necessary for channel {ch}. No correction applied.")
                correction_factors_per_ch[ch] = np.ones(T)
                applied_params[2 * ch] = 0.0
                applied_params[2 * ch + 1] = float(initial_intensity)
                continue
            
            # Skip if intensity decays too much (> 95% decrease) - correction would be unreliable
            # because we'd be dividing by near-zero values at the end
            if intensity_decrease > 0.95:
                logging.debug(f"Photobleaching: Correction skipped for channel {ch} "
                      f"(extreme decay {intensity_decrease*100:.1f}% - correction would be unreliable).")
                correction_factors_per_ch[ch] = np.ones(T)  # No correction
                applied_params[2 * ch] = 0.0
                applied_params[2 * ch + 1] = float(initial_intensity)
                continue
            
            # Prefer provided fit params (e.g. from raw image), fallback to log-linear fit.
            k_fit = None
            I0_fit = None
            if len(params) >= 2 * (ch + 1):
                try:
                    k_candidate = float(params[2 * ch])
                    I0_candidate = float(params[2 * ch + 1])
                    if np.isfinite(k_candidate) and np.isfinite(I0_candidate) and I0_candidate > 0:
                        k_fit = max(k_candidate, 0.0)
                        I0_fit = I0_candidate
                except Exception as exc:
                    logging.warning(
                        "Photobleaching: Ignoring malformed decay rate entry for ch=%d (%r): %s",
                        ch, params[2 * ch:2 * (ch + 1)], exc,
                    )
                    k_fit = None
                    I0_fit = None

            if k_fit is None or I0_fit is None:
                valid = np.isfinite(raw_intensities) & (raw_intensities > 0)
                if np.count_nonzero(valid) >= 2:
                    eps = 1e-9
                    log_int = np.log(raw_intensities[valid] + eps)
                    try:
                        slope, intercept = np.polyfit(time_array[valid], log_int, 1)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Photobleaching log-linear fit failed for channel {ch}: {exc}"
                        ) from exc
                    if np.isfinite(slope) and np.isfinite(intercept):
                        k_fit = max(-float(slope), 0.0)
                        I0_fit = float(np.exp(intercept))
                if k_fit is None or I0_fit is None or not (np.isfinite(k_fit) and np.isfinite(I0_fit)):
                    correction_factors_per_ch[ch] = np.ones(T)
                    applied_params[2 * ch] = 0.0
                    applied_params[2 * ch + 1] = float(initial_intensity)
                    continue

            applied_params[2 * ch] = float(k_fit)
            applied_params[2 * ch + 1] = float(I0_fit)
            I_fit = I0_fit * np.exp(-k_fit * time_array)
            I_fit = np.clip(I_fit, 1e-9, None)
            correction_factors_per_ch[ch] = I0_fit / I_fit  # exp(k_fit * time_array)
            channels_to_correct.append(ch)
        
        # MEMORY-EFFICIENT: Stream frame-by-frame while preserving input dtype
        out_dtype = self.image_TZYXC.dtype
        is_int_out = np.issubdtype(out_dtype, np.integer)
        int_info = np.iinfo(out_dtype) if is_int_out else None
        corrected_image = np.zeros_like(self.image_TZYXC, dtype=out_dtype)
        
        if self.verbose:
            logging.debug(f"Photobleaching: Applying correction frame-by-frame ({T} frames)...")
        work_dtype = np.float64 if out_dtype == np.float64 else np.float32
        for i in range(T):
            frame_float = self.image_TZYXC[i].astype(work_dtype, copy=True)
            for ch in channels_to_correct:
                frame_float[..., ch] *= correction_factors_per_ch[ch][i]
            if is_int_out:
                frame_float = np.nan_to_num(frame_float, nan=0.0, posinf=float(int_info.max), neginf=float(int_info.min))
                corrected_image[i] = np.clip(frame_float, int_info.min, int_info.max).astype(out_dtype)
            else:
                corrected_image[i] = frame_float.astype(out_dtype)
            
            # Progress indicator every 50 frames
            if ((i + 1) % 50 == 0 or i == T - 1) and self.verbose:
                logging.debug(f"Photobleaching: Frame {i + 1}/{T} completed")
        
        # Compute corrected mean intensities analytically (no need to re-scan image)
        # corrected_intensity = original_intensity * correction_factor
        mean_intensities_corr = np.zeros((T, C), dtype=float)
        err_intensities_corr = np.zeros((T, C), dtype=float)
        
        if hasattr(self, 'mean_intensities'):
            for ch in range(C):
                mean_intensities_corr[:, ch] = self.mean_intensities[:, ch] * correction_factors_per_ch.get(ch, np.ones(T))
                err_intensities_corr[:, ch] = self.err_intensities[:, ch] * correction_factors_per_ch.get(ch, np.ones(T))
        else:
            # Fallback: use stored per-channel raw intensities
            for ch in range(C):
                mean_intensities_corr[:, ch] = raw_intensities_per_ch[ch] * correction_factors_per_ch.get(ch, np.ones(T))
        
        if self.show_plot or (self.plot_name is not None):
            orig = [self.image_TZYXC[i].mean() for i in range(T)]
            corr = [corrected_image[i].mean() for i in range(T)]
            fig = plt.figure(figsize=(5, 4))
            plt.plot(orig, 'o-', label='Original', color='gray')
            plt.plot(corr, 'o-', label='Corrected', color='blue')
            plt.xlabel('Frame')
            plt.ylabel('Mean Intensity')
            plt.legend()
            plt.tight_layout()
            if self.plot_name is not None:
                plt.savefig(self.plot_name, dpi=300, bbox_inches='tight')
            if self.show_plot:
                plt.show()
            else:
                plt.close(fig)
        
        mean_intensities_out = (
            self.mean_intensities
            if hasattr(self, 'mean_intensities')
            else (
                np.column_stack([raw_intensities_per_ch[c] for c in range(C)])
                if len(raw_intensities_per_ch) == C
                else np.zeros((T, C))
            )
        )
        photobleaching_data = {
            'decay_rates': applied_params,
            'time_array': time_array,
            'mean_intensities': mean_intensities_out,
            'err_intensities': self.err_intensities if hasattr(self, 'err_intensities') else np.zeros((T, C)),
            'mean_intensities_corrected': mean_intensities_corr,
            'err_intensities_corrected': err_intensities_corr,
        }
        return corrected_image, photobleaching_data


class RemoveExtrema:
    """Clip image intensity values based on percentile thresholds.
    
    Args:
        image: Image array with shape [Y, X], [Y, X, C], [Z, Y, X, C], or [T, Z, Y, X, C].
        min_percentile: Lower percentile for clipping. Defaults to 1.
        max_percentile: Upper percentile for clipping. Defaults to 99.
        selected_channels: Channel indices to process, or None for all. Defaults to None.
    """

    def __init__(self, image: np.ndarray, min_percentile: float = 1, max_percentile: float = 99, selected_channels=None):
        self.image = image
        self.min_percentile = min_percentile
        self.max_percentile = max_percentile
        if selected_channels is None:
            self.selected_channels = None
        elif isinstance(selected_channels, int):
            self.selected_channels = [selected_channels]
        elif isinstance(selected_channels, list):
            self.selected_channels = selected_channels
        else:
            raise ValueError("selected_channels must be an int, list of ints, or None.")

    def remove_outliers(self):
        """Clip extreme intensity values based on percentile thresholds while preserving dtype."""
        src = np.asarray(self.image)
        out = src.copy()
        num_dims = out.ndim
        is_trailing_channels = (
            num_dims in (3, 4)
            and (
                self.selected_channels is not None
                or (
                    out.shape[-1] <= 16
                    and out.shape[-2] > 16
                    and out.shape[-3] > 16
                )
            )
        )
        out_dtype = out.dtype
        is_int = np.issubdtype(out_dtype, np.integer)
        info = np.iinfo(out_dtype) if is_int else None
        work_dtype = np.float64 if out_dtype == np.float64 else np.float32

        def _clip_into(sl):
            proc = self._process_slice(np.asarray(sl, dtype=work_dtype))
            if is_int:
                proc = np.clip(proc, info.min, info.max)
            return proc.astype(out_dtype)

        if num_dims == 2:
            out[:, :] = _clip_into(out)
        elif num_dims == 3:
            if is_trailing_channels:
                for c in range(out.shape[2]):
                    if self.selected_channels is None or c in self.selected_channels:
                        out[:, :, c] = _clip_into(out[:, :, c])
            else:
                for z in range(out.shape[0]):
                    out[z, :, :] = _clip_into(out[z, :, :])
        elif num_dims == 4:
            if is_trailing_channels:
                for c in range(out.shape[3]):
                    if self.selected_channels is None or c in self.selected_channels:
                        for z in range(out.shape[0]):
                            out[z, :, :, c] = _clip_into(out[z, :, :, c])
            else:
                for t in range(out.shape[0]):
                    for z in range(out.shape[1]):
                        out[t, z, :, :] = _clip_into(out[t, z, :, :])
        elif num_dims == 5:
            for c in range(out.shape[4]):
                if self.selected_channels is None or c in self.selected_channels:
                    for t in range(out.shape[0]):
                        for z in range(out.shape[1]):
                            out[t, z, :, :, c] = _clip_into(out[t, z, :, :, c])
        else:
            raise ValueError("Unsupported image dimensions.")
        return out

    def _process_slice(self, image_slice):
        """Clip a single 2D slice based on finite percentiles."""
        arr = np.asarray(image_slice, dtype=np.float64 if image_slice.dtype == np.float64 else np.float32)
        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            return np.zeros_like(arr)
        if not np.all(finite_mask):
            finite_vals = arr[finite_mask]
            arr = arr.copy()
            arr[np.isnan(arr)] = float(np.median(finite_vals))
            arr[np.isposinf(arr)] = float(np.max(finite_vals))
            arr[np.isneginf(arr)] = float(np.min(finite_vals))
        else:
            finite_vals = arr
        if float(finite_vals.max()) <= float(finite_vals.min()):
            return arr
        min_val, max_val = np.percentile(finite_vals, [self.min_percentile, self.max_percentile])
        return np.clip(arr, min_val, max_val)

# =============================================================================
# 4. CELL SEGMENTATION
# =============================================================================

class Cellpose():
    """Cell segmentation using Cellpose deep learning models.
    
    Supports automatic parameter optimization to maximize cell detection.
    See https://cellpose.readthedocs.io for Cellpose documentation.
    
    Args:
        image: Image array with shape [Y, X, C] or [Z, Y, X, C].
        num_iterations: Number of optimization iterations. Defaults to 3.
        channels: Cellpose channel specification [cytosol, nucleus]. Defaults to [0, 0].
        diameter: Expected cell diameter in pixels. Use None or <= 0 to auto-estimate.
            Defaults to 120.
        model_type: Cellpose model ('cyto', 'cyto2', 'cyto3', 'cyto3_no_denoise', or
            'nuclei'). 'cyto3' wraps CellposeDenoiseModel (denoise_cyto3);
            'cyto3_no_denoise' runs plain CellposeModel(model_type='cyto3').
            Defaults to 'cyto3'.
        selection_method: Optimization target. Options:
            - 'max_cells': Maximize number of detected cells
            - 'max_area': Maximize total cell area  
            - 'max_cells_and_area': Balance both (default)
            - None: No optimization, use default parameters
        NUMBER_OF_CORES: CPU cores for parallel optimization. Defaults to 1.
        pretrained_model: Path to custom pretrained model. Defaults to None.
        selection_metric: Metric for best parameter selection. Defaults to 'max_cells'.
        max_size_fraction: Maximum mask area as a fraction of the image (0..1].
            Defaults to 1.0 so large single cells (>40% FOV) are not dropped.
    """
    
    @staticmethod
    def _min_area_for_diameter(diameter):
        if diameter is None or diameter <= 0:
            return 15
        return max(15, int(round(np.pi * (float(diameter) / 4.0) ** 2)))

    def __init__(self, image:np.ndarray, num_iterations:int = 3, channels:list = None, diameter:float = 120, model_type:str = 'cyto3', selection_method:str = 'max_cells_and_area', NUMBER_OF_CORES:int=1,pretrained_model=None,selection_metric='max_cells', max_size_fraction:float = 1.0):
        if channels is None:
            channels = [0, 0]
        self.image = image
        self.num_iterations = num_iterations
        self.minimum_flow_threshold = 0.0
        self.maximum_flow_threshold = 0.5
        self.channels = channels
        self.diameter = diameter
        self.model_type = model_type # options are 'cyto', 'cyto2', 'cyto3', 'cyto3_no_denoise', or 'nuclei'
        self.selection_method = selection_method # options are 'max_area' or 'max_cells'
        self.NUMBER_OF_CORES = NUMBER_OF_CORES
        self.default_flow_threshold = 0.4 # default is 0.4
        self.MINIMUM_CELL_AREA = self._min_area_for_diameter(diameter)
        self.BATCH_SIZE = 80
        self.pretrained_model=pretrained_model
        self.max_size_fraction = float(max_size_fraction)
    
    def calculate_masks(self):
        """Run Cellpose segmentation with optional parameter optimization.
        
        Returns:
            np.ndarray: Labeled mask array [Y, X] where each cell has unique integer ID.
                0 = background, 1..N = cell IDs.
        """
        # Check if GPU is available
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        use_gpu = is_gpu_available()
        # Initialize Cellpose model
        cp_models, cp_denoise = _get_cellpose_modules()
        def _build_cellpose_model(gpu_flag):
            if self.pretrained_model is None:
                if self.model_type == 'cyto3':
                    loaded_model = cp_denoise.CellposeDenoiseModel(
                        gpu=gpu_flag, model_type="cyto3", restore_type="denoise_cyto3"
                    )
                    logging.debug('Cellpose: Model cyto3 (with denoise_cyto3) loaded')
                    return loaded_model
                if self.model_type == 'cyto3_no_denoise':
                    loaded_model = cp_models.CellposeModel(
                        gpu=gpu_flag, model_type="cyto3"
                    )
                    logging.debug('Cellpose: Model cyto3 (no denoise) loaded')
                    return loaded_model
                return cp_models.Cellpose(gpu=gpu_flag, model_type=self.model_type)  # model_type = 'cyto', 'cyto2', or 'nuclei'
            pretrained = (
                os.fspath(Path(self.pretrained_model).expanduser())
                if isinstance(self.pretrained_model, os.PathLike)
                else (
                    os.fspath(Path(self.pretrained_model).expanduser())
                    if isinstance(self.pretrained_model, str) and self.pretrained_model.startswith("~")
                    else self.pretrained_model
                )
            )
            return cp_models.CellposeModel(gpu=gpu_flag, pretrained_model=pretrained)

        model = _build_cellpose_model(use_gpu)
        try:
            if self.selection_method is not None:
                # Define parameter ranges
                flow_thresholds = [0.25, 0.45, 0.8]
                if self.diameter is None or self.diameter <= 0:
                    diameters = [None]
                else:
                    diameter_ratios = np.array([0.5, 1.0, 1.5])
                    diameters = [int(d) for d in (self.diameter * diameter_ratios)]
                # Create grid of parameter combinations
                param_grid = [(flow, dia) for flow in flow_thresholds for dia in diameters]
            # Initialize variables to store the best results
            best_metric = -np.inf
            best_masks = None
            best_min_area = self.MINIMUM_CELL_AREA

            # Ensure image is float32 for MPS compatibility
            image_input = self.image.astype(np.float32)

            def _eval_model(m, flow_threshold, diameter, min_size, resample=True):
                eff_diam = None if (diameter is None or diameter <= 0) else diameter
                if cp_denoise is not None and isinstance(m, cp_denoise.CellposeDenoiseModel):
                    # Cellpose 3.1.1.3 CellposeDenoiseModel.eval() omits max_size_fraction;
                    # run its denoiser and segmenter directly so max_size_fraction is honored.
                    img_restore = m.dn.eval(
                        image_input,
                        batch_size=self.BATCH_SIZE,
                        channels=self.channels,
                        normalize=True,
                        diameter=eff_diam,
                    )
                    channels_new = (
                        ([0, 0] if self.channels[0] == 0 else [1, 2])
                        if self.channels is not None
                        else None
                    )
                    cp_diam = m.dn.diam_mean if m.dn.ratio > 1 else eff_diam
                    z_axis = (
                        0
                        if (
                            not isinstance(img_restore, list)
                            and img_restore.ndim > 3
                            and img_restore.shape[0] > 0
                        )
                        else None
                    )
                    eval_kw = dict(
                        batch_size=self.BATCH_SIZE,
                        channels=channels_new,
                        channel_axis=-1,
                        z_axis=z_axis,
                        normalize=True,
                        diameter=cp_diam,
                        flow_threshold=flow_threshold,
                        min_size=min_size,
                        max_size_fraction=self.max_size_fraction,
                    )
                    if not resample:
                        eval_kw['resample'] = False
                    return m.cp.eval(img_restore, **eval_kw)[0]
                eval_kw = dict(
                    batch_size=self.BATCH_SIZE,
                    normalize=True,
                    flow_threshold=flow_threshold,
                    diameter=eff_diam,
                    min_size=min_size,
                    channels=self.channels,
                    max_size_fraction=self.max_size_fraction,
                )
                if not resample:
                    eval_kw['resample'] = False
                return m.eval(image_input, **eval_kw)[0]

            def run_cellpose(flow_threshold, diameter):
                nonlocal model
                min_area = self._min_area_for_diameter(diameter)
                gpu_status = getattr(model, 'gpu', 'unknown')
                logging.debug(f"Cellpose: Running with flow_threshold={flow_threshold}, diameter={diameter}, gpu={gpu_status}")
                try:
                    with PatchMPSFloat64():
                        masks = _eval_model(model, flow_threshold, diameter, min_area)
                    logging.debug(f"Cellpose: Eval finished. Masks max: {np.max(masks) if masks is not None else 'None'}")
                    # Removing artifacts
                    masks = Utilities().remove_artifacts_from_mask_image(masks, minimal_mask_area_size=min_area)
                except Exception as e:
                    err_msg = str(e)
                    is_mps_error = is_mps_available() and (
                        "sparse" in err_msg or "out of bounds" in err_msg
                        or "expanded size" in err_msg
                    )
                    if is_mps_error:
                        logging.warning(f"MPS error detected: {e}. Attempting to run on GPU with resample=False.")
                        try:
                            # Retry on GPU with resample=False
                            with PatchMPSFloat64():
                                masks = _eval_model(model, flow_threshold, diameter, min_area, resample=False)
                            logging.info(f"Retry on GPU (resample=False) finished. Masks max: {np.max(masks) if masks is not None else 'None'}")
                            masks = Utilities().remove_artifacts_from_mask_image(masks, minimal_mask_area_size=min_area)
                        except Exception as e2:
                            logging.warning(f"MPS error persisted with resample=False: {e2}. Falling back to CPU.")
                            # Re-initialize on CPU (preserving custom pretrained_model if set)
                            model = _build_cellpose_model(False)
                            # Retry on CPU (with default resample=True)
                            masks = _eval_model(model, flow_threshold, diameter, min_area)
                            logging.info(f"Retry on CPU finished. Masks max: {np.max(masks) if masks is not None else 'None'}")
                            masks = Utilities().remove_artifacts_from_mask_image(masks, minimal_mask_area_size=min_area)
                    else:
                        logging.error(f"Error during cellpose_max_cells evaluation: {e}")
                        logging.error(traceback.format_exc())
                        masks = np.zeros(image_input.shape[:2], dtype=np.int32)
                if np.max(masks):
                    metric = Utilities().metric_max_cells_and_area(masks, mode=self.selection_method)
                else:
                    metric = 0
                return metric, masks
            # Function to evaluate masks based on the selection method
            def evaluate_masks(params):
                flow_threshold, diameter = params
                metric, masks = run_cellpose(flow_threshold, diameter) 
                return metric, masks, params
            # If no optimization is desired (selection_method is None)
            if self.selection_method is None:
                logging.debug("Cellpose: Running (no optimization)")
                try:
                    with PatchMPSFloat64():
                        selected_masks = _eval_model(model, self.default_flow_threshold, self.diameter, self.MINIMUM_CELL_AREA)
                    logging.debug(f"Cellpose: Eval finished. Masks max: {np.max(selected_masks) if selected_masks is not None else 'None'}")
                except Exception as e:
                    err_msg = str(e)
                    is_mps_error = is_mps_available() and (
                        "sparse" in err_msg or "out of bounds" in err_msg
                        or "expanded size" in err_msg
                    )
                    if is_mps_error:
                        logging.warning(f"MPS error detected: {e}. Attempting to run on GPU with resample=False.")
                        try:
                            # Retry on GPU with resample=False
                            with PatchMPSFloat64():
                                selected_masks = _eval_model(model, self.default_flow_threshold, self.diameter, self.MINIMUM_CELL_AREA, resample=False)
                            logging.info(f"Retry on GPU (resample=False) finished. Masks max: {np.max(selected_masks) if selected_masks is not None else 'None'}")
                        except Exception as e2:
                            logging.warning(f"MPS error persisted with resample=False: {e2}. Falling back to CPU.")
                            # Re-initialize on CPU (preserving custom pretrained_model if set)
                            model = _build_cellpose_model(False)
                            # Retry on CPU
                            selected_masks = _eval_model(model, self.default_flow_threshold, self.diameter, self.MINIMUM_CELL_AREA)
                            logging.info(f"Retry on CPU finished. Masks max: {np.max(selected_masks) if selected_masks is not None else 'None'}")
                    else:
                        logging.error(f"Error during cellpose evaluation: {e}")
                        raise e
            else:
                # Evaluate parameter combinations (skip process spawning when GPU model is active)
                if self.NUMBER_OF_CORES <= 1 or use_gpu:
                    results = [evaluate_masks(params) for params in param_grid]
                elif is_frozen_bundle():
                    results = Parallel(n_jobs=self.NUMBER_OF_CORES, prefer="threads")(
                        delayed(evaluate_masks)(params) for params in param_grid
                    )
                else:
                    results = Parallel(n_jobs=self.NUMBER_OF_CORES)(
                        delayed(evaluate_masks)(params) for params in param_grid
                    )
                # Find the best result
                for metric, masks, params in results:
                    if metric > best_metric:
                        best_metric = metric
                        best_masks = masks
                        best_min_area = self._min_area_for_diameter(params[1])
                if best_masks is not None and np.max(best_masks) > 0:
                    selected_masks = best_masks
                else:
                    #print("No masks detected with any parameter combination. Returning empty mask.")
                    if len(self.image.shape) >= 3:
                        selected_masks = np.zeros_like(self.image[:, :, 0])
                    else:
                        selected_masks = np.zeros_like(self.image)
            selected_masks = Utilities().remove_artifacts_from_mask_image(selected_masks, minimal_mask_area_size=best_min_area)
            return selected_masks
        finally:
            model = None
            if use_gpu:
                try:
                    torch_mod = _get_torch()
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                    elif is_mps_available() and hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
                        torch_mod.mps.empty_cache()
                except Exception:
                    pass


class CellposeTimeSeries:
    """
    Generate Cellpose masks across multiple time points with consistent cell ID tracking.
    
    Uses IoU-based overlap linking with Hungarian algorithm to maintain cell IDs across time.
    Supports temporal downsampling with nearest-mask assignment for non-sampled frames.
    
    Parameters
    ----------
    image : ndarray
        5D image array with shape [T, Z, Y, X, C].
    channels_cytosol : int or None
        Channel index for cytosol segmentation.
    channels_nucleus : int or None
        Channel index for nucleus segmentation.
    diameter_cytosol : int
        Expected cell diameter for cytosol segmentation.
    diameter_nucleus : int
        Expected nucleus diameter.
    max_timepoints : int
        Maximum number of timepoints to sample. If less than T, temporal downsampling is applied.
    linking_memory : int
        Maximum number of consecutive missing sampled masks tolerated before a cell gets a new ID.
        A cell reappearing after up to ``linking_memory`` missing masks keeps its ID and expires on
        the ``linking_memory + 1``-th missing mask (matching ``trackpy.link(..., memory=m)``). Default is 5.
    min_iou_threshold : float
        Minimum IoU for cell linking. Default is 0.3.
    model_type_cyto : str
        Cellpose model for cytosol. Default 'cyto3'.
    model_type_nuc : str
        Cellpose model for nucleus. Default 'nuclei'.
    use_memmap : bool
        If True, use memory-mapped arrays for large TYX masks. Default False.
    """
    
    def __init__(
        self,
        image: np.ndarray,
        channels_cytosol: int = None,
        channels_nucleus: int = None,
        diameter_cytosol: int = 120,
        diameter_nucleus: int = 60,
        max_timepoints: int = 10,
        linking_memory: int = 5,
        min_iou_threshold: float = 0.3,
        model_type_cyto: str = 'cyto3',
        model_type_nuc: str = 'nuclei',
        use_memmap: bool = False,
        progress_callback=None,
        selection_metric_cyto: str = None,
        selection_metric_nuc: str = None,
        min_frames: int = 1,
        max_size_fraction: float = 1.0
    ):
        if image.ndim != 5:
            raise ValueError("Image must be 5D with shape [T, Z, Y, X, C]")
        
        self.image = image
        self.T, self.Z, self.Y, self.X, self.C = image.shape
        self.channels_cytosol = channels_cytosol
        self.channels_nucleus = channels_nucleus
        self.diameter_cytosol = diameter_cytosol
        self.diameter_nucleus = diameter_nucleus
        self.max_timepoints = min(max_timepoints, self.T)
        self.linking_memory = linking_memory
        self.min_iou_threshold = min_iou_threshold
        self.model_type_cyto = model_type_cyto
        self.model_type_nuc = model_type_nuc
        self.use_memmap = use_memmap
        self.progress_callback = progress_callback
        self.selection_metric_cyto = selection_metric_cyto
        self.selection_metric_nuc = selection_metric_nuc
        self.min_frames = max(1, int(min_frames))
        self.max_size_fraction = float(max_size_fraction)
    
    def calculate_tyx_masks(self):
        """
        Calculate TYX masks with consistent cell IDs across time.
        
        Returns
        -------
        masks_cyto_tyx : ndarray or None
            3D array [T, Y, X] with labeled cytosol masks, or None if no cytosol channel.
        masks_nuc_tyx : ndarray or None
            3D array [T, Y, X] with labeled nucleus masks, or None if no nucleus channel.
        """
        # Determine which timepoints to sample
        if self.max_timepoints >= self.T:
            sampled_indices = list(range(self.T))
        else:
            sampled_indices = np.linspace(0, self.T - 1, self.max_timepoints, dtype=int).tolist()
        
        masks_cyto_tyx = None
        masks_nuc_tyx = None
        
        def _filter_sampled_short_lived(masks_list):
            if self.min_frames <= 1 or not masks_list:
                return masks_list
            counts = {}
            for m in masks_list:
                for lbl in np.unique(m):
                    if lbl > 0:
                        counts[int(lbl)] = counts.get(int(lbl), 0) + 1
            keep = {lbl for lbl, cnt in counts.items() if cnt >= self.min_frames}
            filtered = []
            for m in masks_list:
                out = m.copy()
                for lbl in np.unique(out):
                    if lbl > 0 and int(lbl) not in keep:
                        out[out == lbl] = 0
                filtered.append(out)
            return filtered

        # Calculate cytosol masks
        if self.channels_cytosol is not None:
            sampled_masks = self._calculate_masks_at_timepoints(
                sampled_indices, 
                self.channels_cytosol, 
                self.diameter_cytosol, 
                self.model_type_cyto,
                "cytosol"
            )
            linked_masks = self._link_cells_across_time(sampled_masks)
            linked_masks = _filter_sampled_short_lived(linked_masks)
            masks_cyto_tyx = self._expand_to_full_time(linked_masks, sampled_indices)
        
        # Calculate nucleus masks
        if self.channels_nucleus is not None:
            sampled_masks = self._calculate_masks_at_timepoints(
                sampled_indices, 
                self.channels_nucleus, 
                self.diameter_nucleus, 
                self.model_type_nuc,
                "nucleus"
            )
            linked_masks = self._link_cells_across_time(sampled_masks)
            linked_masks = _filter_sampled_short_lived(linked_masks)
            masks_nuc_tyx = self._expand_to_full_time(linked_masks, sampled_indices)
        
        return masks_cyto_tyx, masks_nuc_tyx
    
    def _calculate_masks_at_timepoints(self, indices, channel, diameter, model_type, label):
        """Calculate Cellpose masks at specified timepoints."""
        masks_list = []
        total = len(indices)
        
        for i, t in enumerate(indices):
            if self.progress_callback:
                self.progress_callback(f"Calculating {label} masks: frame {t+1}/{self.T} ({i+1}/{total})")
            
            # Get ZYXC image for this timepoint
            image_t = self.image[t]  # [Z, Y, X, C]
            
            # Use CellSegmentation which properly handles ZYXC images
            # Use selection_metric if provided (for optimization)
            if label == "cytosol":
                segmenter = CellSegmentation(
                    image_t,
                    channels_cytosol=[channel],
                    channels_nucleus=None,
                    diameter_cytosol=diameter,
                    selection_metric=self.selection_metric_cyto,
                    show_plot=False,
                    model_cyto_segmentation=model_type,
                    max_size_fraction=self.max_size_fraction
                )
                mask, _, _ = segmenter.calculate_masks()
            else:  # nucleus
                segmenter = CellSegmentation(
                    image_t,
                    channels_cytosol=None,
                    channels_nucleus=[channel],
                    diameter_nucleus=diameter,
                    selection_metric=self.selection_metric_nuc,
                    show_plot=False,
                    model_nuc_segmentation=model_type,
                    max_size_fraction=self.max_size_fraction
                )
                _, mask, _ = segmenter.calculate_masks()
            
            if mask is None:
                mask = np.zeros((self.Y, self.X), dtype=np.uint16)
            
            masks_list.append(mask)
        
        return masks_list
    
    def _calculate_iou(self, mask1, id1, mask2, id2):
        """Calculate IoU between two cell regions."""
        region1 = (mask1 == id1)
        region2 = (mask2 == id2)
        intersection = np.sum(region1 & region2)
        union = np.sum(region1 | region2)
        return intersection / union if union > 0 else 0
    
    def _link_cells_across_time(self, masks_list):
        """
        Link cells across time using IoU-based overlap and Hungarian algorithm.
        
        Parameters
        ----------
        masks_list : list of ndarray
            List of 2D labeled mask arrays, one per sampled timepoint.
        
        Returns
        -------
        linked_masks : list of ndarray
            List of masks with consistent cell IDs across time.
        """
        if len(masks_list) == 0:
            return []
        
        linked_masks = [masks_list[0].copy()]
        next_new_id = int(np.max(masks_list[0])) + 1
        
        # Track disappeared cells for memory-based re-linking
        # Format: {original_id: (last_seen_frame_idx, frames_since_seen)}
        disappeared_cells = {}
        
        for t in range(1, len(masks_list)):
            prev_mask = linked_masks[-1]
            curr_mask = masks_list[t].copy()
            
            prev_ids = [i for i in np.unique(prev_mask) if i > 0]
            curr_ids = [i for i in np.unique(curr_mask) if i > 0]
            
            # Include disappeared cells that are still within memory (tolerate up to linking_memory gaps)
            active_prev_ids = prev_ids.copy()
            for old_id, (last_mask_idx, frames_gone) in list(disappeared_cells.items()):
                if frames_gone <= self.linking_memory and old_id not in active_prev_ids:
                    active_prev_ids.append(old_id)
            
            if len(active_prev_ids) == 0 or len(curr_ids) == 0:
                # No cells to link - just assign new IDs
                new_mask = np.zeros_like(curr_mask)
                for cid in curr_ids:
                    new_mask[curr_mask == cid] = next_new_id
                    next_new_id += 1
                linked_masks.append(new_mask)
                
                # Update disappeared cells (advance both previously disappeared and newly lost IDs)
                for pid in list(disappeared_cells.keys()):
                    disappeared_cells[pid] = (disappeared_cells[pid][0], disappeared_cells[pid][1] + 1)
                for pid in prev_ids:
                    if pid not in disappeared_cells:
                        disappeared_cells[pid] = (t - 1, 1)
                to_remove = [
                    pid for pid, (_, frames) in disappeared_cells.items()
                    if frames > self.linking_memory
                ]
                for pid in to_remove:
                    del disappeared_cells[pid]
                continue
            
            # Build IoU cost matrix
            cost_matrix = np.zeros((len(active_prev_ids), len(curr_ids)))
            
            for i, pid in enumerate(active_prev_ids):
                # Get the mask to compare against (either current prev or last seen)
                if pid in prev_ids:
                    ref_mask = prev_mask
                else:
                    # Use the mask from when cell was last seen
                    last_idx = disappeared_cells[pid][0]
                    ref_mask = linked_masks[last_idx]
                
                for j, cid in enumerate(curr_ids):
                    iou = self._calculate_iou(ref_mask, pid, curr_mask, cid)
                    # Cost = negative IoU (we want to maximize IoU)
                    cost_matrix[i, j] = -iou
            
            # Hungarian algorithm for optimal assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            # Create new mask with linked IDs
            new_mask = np.zeros_like(curr_mask)
            assigned_curr_ids = set()
            
            for r, c in zip(row_ind, col_ind):
                pid = active_prev_ids[r]
                cid = curr_ids[c]
                iou = -cost_matrix[r, c]
                
                if iou >= self.min_iou_threshold:
                    # Link: assign previous ID to current cell
                    new_mask[curr_mask == cid] = pid
                    assigned_curr_ids.add(cid)
                    # Remove from disappeared if it reappeared
                    if pid in disappeared_cells:
                        del disappeared_cells[pid]
            
            # Assign new IDs to unassigned cells (new cells or failed links)
            for cid in curr_ids:
                if cid not in assigned_curr_ids:
                    new_mask[curr_mask == cid] = next_new_id
                    next_new_id += 1
            
            # Update disappeared cells tracking
            matched_prev_ids = set()
            for r, c in zip(row_ind, col_ind):
                if -cost_matrix[r, c] >= self.min_iou_threshold:
                    matched_prev_ids.add(active_prev_ids[r])
            
            for pid in list(disappeared_cells.keys()):
                if pid not in matched_prev_ids:
                    disappeared_cells[pid] = (disappeared_cells[pid][0], disappeared_cells[pid][1] + 1)
            for pid in prev_ids:
                if pid not in matched_prev_ids and pid not in disappeared_cells:
                    disappeared_cells[pid] = (t - 1, 1)
            
            # Remove cells that exceeded memory
            to_remove = [pid for pid, (_, frames) in disappeared_cells.items() 
                        if frames > self.linking_memory]
            for pid in to_remove:
                del disappeared_cells[pid]
            
            linked_masks.append(new_mask)
        
        return linked_masks
    
    def _expand_to_full_time(self, sampled_masks, sampled_indices):
        """
        Expand sampled masks to full time range using nearest-mask assignment.
        
        Parameters
        ----------
        sampled_masks : list of ndarray
            Masks at sampled timepoints.
        sampled_indices : list of int
            Indices of sampled timepoints.
        
        Returns
        -------
        full_masks : ndarray
            3D array [T, Y, X] with masks for all timepoints.
        """
        if len(sampled_masks) == 0:
            return None
        
        # Create output array
        if self.use_memmap:
            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.dat')
            tmp_path = tmp_file.name
            tmp_file.close()
            full_masks = np.memmap(
                tmp_path,
                dtype=np.uint16,
                mode='w+',
                shape=(self.T, self.Y, self.X),
            )
            def _cleanup_memmap_file(path, mmap_obj):
                try:
                    if mmap_obj is not None and not mmap_obj.closed:
                        mmap_obj.close()
                except OSError:
                    pass
                try:
                    os.remove(path)
                except OSError:
                    pass
            weakref.finalize(
                full_masks,
                _cleanup_memmap_file,
                tmp_path,
                getattr(full_masks, '_mmap', None),
            )
        else:
            full_masks = np.zeros((self.T, self.Y, self.X), dtype=np.uint16)
        
        # Assign nearest sampled mask to each timepoint
        sampled_indices = np.array(sampled_indices)
        
        for t in range(self.T):
            # Find nearest sampled index
            distances = np.abs(sampled_indices - t)
            nearest_idx = np.argmin(distances)
            full_masks[t] = sampled_masks[nearest_idx]
        
        return full_masks
    
    @staticmethod
    def filter_short_lived_masks(masks_tyx, min_frames=2):
        """
        Remove masks that exist for fewer than min_frames and reindex IDs.
        
        Parameters
        ----------
        masks_tyx : ndarray
            3D array [T, Y, X] with labeled masks.
        min_frames : int
            Minimum number of frames a cell must exist to be kept.
        
        Returns
        -------
        filtered_masks : ndarray
            3D array [T, Y, X] with short-lived masks removed and IDs reindexed.
        """
        if masks_tyx is None or min_frames < 1:
            return masks_tyx
        
        T = masks_tyx.shape[0]
        min_frames = min(min_frames, T)  # Cap at total frames
        
        # Count frames each cell ID appears in
        all_ids = np.unique(masks_tyx)
        all_ids = all_ids[all_ids > 0]  # Exclude background
        
        id_frame_counts = {}
        for cell_id in all_ids:
            # Count how many frames this ID appears in
            frames_present = np.sum(np.any(masks_tyx == cell_id, axis=(1, 2)))
            id_frame_counts[cell_id] = frames_present
        
        # Identify IDs to keep
        ids_to_keep = {cid for cid, count in id_frame_counts.items() if count >= min_frames}
        
        # Create filtered mask
        filtered_masks = np.zeros_like(masks_tyx)
        
        # Reindex: map old IDs to new continuous IDs
        new_id = 1
        id_mapping = {}
        for old_id in sorted(ids_to_keep):
            id_mapping[old_id] = new_id
            new_id += 1
        
        # Apply filtering and reindexing
        for old_id, new_id in id_mapping.items():
            filtered_masks[masks_tyx == old_id] = new_id
        
        return filtered_masks


class CellSegmentationWatershed:
    """Fast spot-despeckled Watershed cell segmentation for fluorescence cytosol.

    Separates diffuse cytosolic fluorescence from bright diffraction-limited
    puncta via a 2x-downsampled median/Gaussian filter, compresses dynamic range
    with monotonic ``log1p`` scaling, thresholds with calibrated Log-Otsu
    (default), splits touching cells with intensity-modulated distance watershed
    guarded by geometric-neck and linear-valley checks, and selects the target
    cell using center proximity, saturating area, and puncta activity.

    Args:
        image: Input image [Y, X], [Y, X, C], [Z, Y, X], or [Z, Y, X, C].
        footprint_size: Morphological footprint size (kept for API compatibility).
        expected_radius: Approximate cell radius in pixels. Defaults to 200.
        threshold_method: 'log_otsu' (default), 'otsu', or 'li' for foreground detection.
        threshold_factor: Multiplier for threshold adjustment (higher = larger mask). Defaults to 1.0.
        markers_method: 'local' (validated watershed split) or 'distance' (connected components). Defaults to 'local'.
        canny_sigma: Kept for API compatibility. Defaults to 2.0.
        min_object_size: Minimum object size in pixels. Defaults to 500.
        separation_size: Kept for API compatibility. Defaults to 1.
    """

    _PREPROC_CACHE = OrderedDict()
    _MAX_CACHE_ENTRIES = 2

    def __init__(self,
                 image: np.ndarray,
                 footprint_size=3,
                 expected_radius=200,
                 threshold_method='log_otsu',
                 threshold_factor=1.0,
                 markers_method='local',
                 canny_sigma=2.0,
                 min_object_size=500,
                 separation_size=1):
        if threshold_method not in ('log_otsu', 'otsu', 'li'):
            raise ValueError("Use 'log_otsu', 'otsu', or 'li' threshold_method.")
        if markers_method not in ('local', 'distance'):
            raise ValueError("Use 'local' or 'distance' markers_method.")
        self.image = image
        self.footprint_size = footprint_size
        self.expected_radius = expected_radius
        self.threshold_method = threshold_method
        self.threshold_factor = threshold_factor
        self.markers_method = markers_method
        self.canny_sigma = canny_sigma
        self.min_object_size = min_object_size
        self.separation_size = separation_size

    def _extract_2d_grayscale(self):
        if self.image is None:
            raise ValueError("Input image must not be None.")
        arr = np.asarray(self.image)
        if arr.size == 0 or arr.ndim < 2 or arr.ndim > 4:
            raise ValueError(
                f"Expected a non-empty 2D, 3D, or 4D image, got shape {arr.shape}."
            )
        if arr.ndim == 4:  # [Z, Y, X, C]
            image_2d = np.max(arr, axis=0)
            image_gray = np.mean(image_2d, axis=2) if image_2d.shape[2] > 1 else image_2d[:, :, 0]
        elif arr.ndim == 3 and arr.shape[2] <= 16 and arr.shape[0] > arr.shape[2] and arr.shape[1] > arr.shape[2]:  # [Y, X, C]
            image_gray = np.mean(arr, axis=2) if arr.shape[2] > 1 else arr[:, :, 0]
        elif arr.ndim == 3:  # [Z, Y, X]
            image_gray = np.max(arr, axis=0)
        else:  # [Y, X]
            image_gray = arr
        if not np.all(np.isfinite(image_gray)):
            image_gray = np.nan_to_num(image_gray, nan=0.0, posinf=0.0, neginf=0.0)
        return image_gray

    @classmethod
    def _prepare_fields(cls, image_gray):
        h, w = image_gray.shape
        vmin = float(image_gray.min())
        vmax = float(image_gray.max())
        if vmax <= vmin:
            return None

        step_y = max(1, h // 8)
        step_x = max(1, w // 8)
        cache_key = (
            h,
            w,
            str(image_gray.dtype),
            vmin,
            vmax,
            float(image_gray.sum(dtype=np.float64)),
            image_gray[::step_y, ::step_x].tobytes(),
        )
        cached = cls._PREPROC_CACHE.get(cache_key)
        if cached is not None:
            cls._PREPROC_CACHE.move_to_end(cache_key)
            return cached

        f = image_gray.astype(np.float32, copy=False)
        if min(h, w) >= 32:
            f_sub = f[::2, ::2]
            med_sub = ndimage.median_filter(f_sub, size=5)
            sm_sub = ndimage.gaussian_filter(med_sub, sigma=1.8)
            diffuse = ndimage.zoom(
                sm_sub, (h / f_sub.shape[0], w / f_sub.shape[1]), order=1
            )[:h, :w]
            diffuse = ndimage.gaussian_filter(diffuse, sigma=1.5)
        else:
            diffuse = ndimage.gaussian_filter(ndimage.median_filter(f, size=3), sigma=1.0)

        puncta = np.maximum(0.0, ndimage.gaussian_filter(f, sigma=1.0) - diffuse)
        bg_p10 = float(np.percentile(diffuse, 10))
        p995 = float(np.percentile(diffuse, 99.5))
        dyn = max(p995 - bg_p10, 1.0)
        scale = max(dyn / 35.0, 0.5)
        log_img = np.log1p(np.maximum(0.0, diffuse - bg_p10) / scale)
        lmax = float(log_img.max())
        if lmax <= 0.0:
            return None
        log_img = log_img / lmax

        diff_norm = np.clip((diffuse - bg_p10) / dyn, 0.0, 1.0)
        t_otsu_log = float(filters.threshold_otsu(log_img))
        t_li_diff = (
            float(filters.threshold_li(diff_norm))
            if float(diff_norm.max()) > float(diff_norm.min())
            else 0.0
        )

        result = (diffuse, bg_p10, log_img, diff_norm, puncta, t_otsu_log, t_li_diff)
        cls._PREPROC_CACHE[cache_key] = result
        cls._PREPROC_CACHE.move_to_end(cache_key)
        while len(cls._PREPROC_CACHE) > cls._MAX_CACHE_ENTRIES:
            cls._PREPROC_CACHE.popitem(last=False)
        return result

    @staticmethod
    def _split_with_neck_valley_guard(
        clean_mask,
        diffuse,
        bg_p10,
        log_img,
        scale_hw,
        min_obj,
        min_dist=65,
        neck_thr=0.66,
        lin_valley_thr=0.62,
        min_lobe_area=8000,
    ):
        lbl_cc, n_cc = ndimage.label(clean_mask)
        if n_cc == 0:
            return np.zeros_like(clean_mask, dtype=np.int32)
        out_labels = np.zeros_like(lbl_cc, dtype=np.int32)
        next_id = 1
        eff_min_dist = max(15, int(round(min_dist * scale_hw)))
        eff_min_lobe = max(int(min_obj), int(round(min_lobe_area * (scale_hw ** 2))))
        dist_full = ndimage.distance_transform_edt(clean_mask)
        dist_sm = ndimage.gaussian_filter(
            dist_full.astype(np.float32), sigma=max(1.5, 5.0 * scale_hw)
        )
        diff_net = np.maximum(0.0, diffuse - bg_p10)
        weighted = dist_sm * (0.30 + 0.70 * log_img)
        seed_map = ndimage.gaussian_filter(weighted, sigma=max(1.2, 4.0 * scale_hw))
        elev = -weighted

        for cc_id in range(1, n_cc + 1):
            comp = lbl_cc == cc_id
            if int(comp.sum()) < 2 * eff_min_lobe:
                out_labels[comp] = next_id
                next_id += 1
                continue
            coords = feature.peak_local_max(
                seed_map, min_distance=eff_min_dist, labels=comp, exclude_border=False
            )
            if len(coords) <= 1:
                out_labels[comp] = next_id
                next_id += 1
                continue
            lmax = np.zeros_like(comp)
            lmax[tuple(coords.T)] = True
            markers, n_mk = ndimage.label(lmax)
            if n_mk <= 1:
                out_labels[comp] = next_id
                next_id += 1
                continue

            ws = watershed(elev, markers=markers, mask=comp)
            merged = True
            while merged:
                merged = False
                ids = [int(x) for x in np.unique(ws) if x > 0]
                if len(ids) <= 1:
                    break
                for a_id in ids:
                    mask_a = ws == a_id
                    if not mask_a.any():
                        continue
                    dil_a = ndimage.binary_dilation(mask_a, iterations=2)
                    nbrs = [
                        int(x)
                        for x in np.unique(ws[dil_a & (~mask_a)])
                        if x > 0 and x != a_id
                    ]
                    for b_id in nbrs:
                        mask_b = ws == b_id
                        dil_b = ndimage.binary_dilation(mask_b, iterations=2)
                        bnd = (dil_a & mask_b) | (dil_b & mask_a)
                        if not bnd.any():
                            continue
                        aa, ab = int(mask_a.sum()), int(mask_b.sum())
                        if min(aa, ab) < eff_min_lobe:
                            ws[mask_b] = a_id
                            merged = True
                            break
                        dma = float(dist_sm[mask_a].max())
                        dmb = float(dist_sm[mask_b].max())
                        dsad = float(dist_sm[bnd].max())
                        neck_r = dsad / max(min(dma, dmb), 1.0)
                        ca = mask_a & (dist_sm >= 0.4 * dma)
                        cb = mask_b & (dist_sm >= 0.4 * dmb)
                        ia = float(np.median(diff_net[ca if ca.any() else mask_a]))
                        ib = float(np.median(diff_net[cb if cb.any() else mask_b]))
                        ibnd = float(np.median(diff_net[bnd]))
                        lin_val_r = ibnd / max(min(ia, ib), 1e-3)
                        is_real = (neck_r < neck_thr) or (
                            lin_val_r < lin_valley_thr and neck_r < 0.88
                        )
                        if not is_real:
                            ws[mask_b] = a_id
                            merged = True
                            break
                    if merged:
                        break
            for uid in [int(x) for x in np.unique(ws) if x > 0]:
                out_labels[ws == uid] = next_id
                next_id += 1
        return out_labels

    def apply_watershed(self):
        """Apply spot-despeckled watershed segmentation to detect the target cell.

        Returns:
            np.ndarray: Binary mask [Y, X] (int, 0/1) of the selected target cell.
        """
        image_gray = self._extract_2d_grayscale()
        h, w = image_gray.shape
        fields = self._prepare_fields(image_gray)
        if fields is None:
            return np.zeros((h, w), dtype=int)

        diffuse, bg_p10, log_img, diff_norm, puncta, t_otsu_log, t_li_diff = fields
        factor = max(float(self.threshold_factor), 1e-3)

        if self.threshold_method == 'log_otsu':
            field, base_thresh = log_img, 1.18 * t_otsu_log
        elif self.threshold_method == 'otsu':
            field, base_thresh = log_img, t_otsu_log
        elif self.threshold_method == 'li':
            field, base_thresh = diff_norm, t_li_diff
        else:
            raise ValueError("Use 'log_otsu', 'otsu', or 'li' threshold_method.")

        binary_mask = field > (base_thresh / factor)
        scale_hw = min(h, w) / 512.0
        min_obj = (
            int(self.min_object_size)
            if (min(h, w) < 256 or self.min_object_size != 500)
            else max(500, int(round(1000 * (scale_hw ** 2))))
        )

        # Connected-component size filtering (avoids skimage single-label warning)
        lbl, n_cc = ndimage.label(binary_mask)
        if n_cc == 0:
            return np.zeros((h, w), dtype=int)
        sizes = np.bincount(lbl.ravel())
        keep = sizes >= min_obj
        keep[0] = False
        clean_mask = keep[lbl]
        if not clean_mask.any():
            return np.zeros((h, w), dtype=int)

        # Fill interior non-border holes (e.g. dim nuclei inside cytosol markers)
        max_hole = max(5 * min_obj, int(round(15000 * (scale_hw ** 2))))
        inv = ~clean_mask
        hlbl, hn = ndimage.label(inv)
        if hn > 0:
            hsizes = np.bincount(hlbl.ravel())
            border_ids = (
                set(np.unique(hlbl[0, :]))
                | set(np.unique(hlbl[-1, :]))
                | set(np.unique(hlbl[:, 0]))
                | set(np.unique(hlbl[:, -1]))
            )
            fill = hsizes <= max_hole
            for bid in border_ids:
                fill[bid] = False
            fill[0] = False
            clean_mask = clean_mask | fill[hlbl]

        if self.markers_method == 'distance':
            labels, _ = ndimage.label(clean_mask)
        else:
            labels = self._split_with_neck_valley_guard(
                clean_mask, diffuse, bg_p10, log_img, scale_hw, min_obj
            )

        uids = [int(x) for x in np.unique(labels) if x > 0]
        if not uids:
            return np.zeros((h, w), dtype=int)

        if len(uids) == 1:
            best_mask = ndimage.binary_fill_holes(labels == uids[0])
        else:
            cy0, cx0 = h / 2.0, w / 2.0
            diag_scale = max(10.0, 0.28 * min(h, w))
            area_scale = max(float(min_obj), 30000.0 * (scale_hw ** 2))
            p_thr = float(np.percentile(puncta, 98.5))
            best_score = -np.inf
            best_uid = uids[0]
            for uid in uids:
                m = labels == uid
                area = float(m.sum())
                if area < min_obj:
                    continue
                ys, xs = np.nonzero(m)
                dist_c = np.hypot(float(ys.mean()) - cy0, float(xs.mean()) - cx0)
                w_center = np.exp(-0.5 * (dist_c / diag_scale) ** 2)
                w_area = area / (area + area_scale)
                sp = puncta[m]
                sp_ex = float(np.mean(sp[sp > p_thr])) if np.any(sp > p_thr) else 0.0
                w_spots = 1.0 + 0.25 * min(sp_ex / max(p_thr, 1.0), 2.0)
                score = w_area * w_center * w_spots
                if score > best_score:
                    best_score = score
                    best_uid = uid
            best_mask = ndimage.binary_fill_holes(labels == best_uid)

        relabeled, count = ndimage.label(best_mask)
        if count > 1:
            comp_areas = np.bincount(relabeled.ravel())[1:]
            best_mask = relabeled == (int(np.argmax(comp_areas)) + 1)

        return best_mask.astype(int)


class CellSegmentation():
    """Dual-compartment cell segmentation using Cellpose.
    
    Segments both nucleus and cytosol for each cell using Cellpose models,
    with automatic parameter optimization for best segmentation quality.
    
    Args:
        image: Image array [Z, Y, X, C], [Y, X, C], or [Y, X].
        channels_cytosol: Channel indices for cytosol segmentation. Defaults to None.
        channels_nucleus: Channel indices for nucleus segmentation. Defaults to None.
        diameter_cytosol: Expected cell diameter in pixels. Defaults to 150.
        diameter_nucleus: Expected nucleus diameter in pixels. Defaults to 100.
        optimization_segmentation_method: Optimization method. Options:
            - 'default': Use Cellpose defaults
            - 'intensity_segmentation': Optimize by intensity
            - 'z_slice_segmentation_marker': Optimize across Z slices
            - 'gaussian_filter_segmentation': Apply Gaussian filter
            - 'diameter_segmentation': Optimize diameter
            - None: No optimization
        remove_fragmented_cells: Remove masks touching image border. Defaults to False.
        show_plot: Display segmentation plot. Defaults to True.
        image_name: Base name for saving images. Defaults to None.
        NUMBER_OF_CORES: CPU cores for parallel processing. Defaults to 1.
        running_in_pipeline: Pipeline mode flag. Defaults to False.
        model_nuc_segmentation: Cellpose model for nucleus. Defaults to 'nuclei'.
        model_cyto_segmentation: Cellpose model for cytosol. Defaults to 'cyto3'.
        pretrained_model_nuc_segmentation: Custom model path for nucleus. Defaults to None.
        pretrained_model_cyto_segmentation: Custom model path for cytosol. Defaults to None.
        selection_metric: Optimization metric ('max_cells', 'max_area', 'max_cells_and_area').
        num_iterations: Optimization iterations. Defaults to 5.
    
    Returns:
        tuple: (masks_cytosol, masks_nuclei, masks_cytosol_no_nuclei)
            Each is a labeled mask [Y, X] with 0=background, N=cell ID.
    """
    
    def __init__(self, image:np.ndarray, channels_cytosol = None, channels_nucleus= None, diameter_cytosol:float = 150, diameter_nucleus:float = 100, optimization_segmentation_method='default', remove_fragmented_cells:bool=False, show_plot: bool = True, image_name = None,NUMBER_OF_CORES=1, running_in_pipeline = False, model_nuc_segmentation= 'nuclei', model_cyto_segmentation = 'cyto3',pretrained_model_nuc_segmentation=None, pretrained_model_cyto_segmentation=None,selection_metric='max_cells_and_area', num_iterations=5, max_size_fraction:float=1.0):
        self.image = image
        self.channels_cytosol = channels_cytosol
        self.channels_nucleus = channels_nucleus
        self.diameter_cytosol = diameter_cytosol
        self.diameter_nucleus = diameter_nucleus
        self.show_plot = show_plot
        self.remove_fragmented_cells = remove_fragmented_cells
        self.image_name = image_name
        self.number_z_slices = image.shape[0]
        self.NUMBER_OPTIMIZATION_VALUES= np.min((self.number_z_slices,8))
        self.optimization_segmentation_method = optimization_segmentation_method  # optimization_segmentation_method = 'intensity_segmentation' 'default', 'gaussian_filter_segmentation' , None # 'diameter_segmentation'
        if self.optimization_segmentation_method == 'z_slice_segmentation_marker':
            self.NUMBER_OPTIMIZATION_VALUES= self.number_z_slices
        self.NUMBER_OF_CORES=NUMBER_OF_CORES
        self.running_in_pipeline = running_in_pipeline
        self.model_nuc_segmentation=model_nuc_segmentation                                                                                       
        self.model_cyto_segmentation=model_cyto_segmentation
        self.pretrained_model_nuc_segmentation=pretrained_model_nuc_segmentation
        self.pretrained_model_cyto_segmentation=pretrained_model_cyto_segmentation
        self.MAX_PERCENTILE = 99.5
        self.MIN_PERCENTILE = 0.1
        self.selection_metric = selection_metric #'max_cells_and_area' # 'max_cells' or 'max_area' or 'max_cells_and_area'
        # For Z-slice optimization, use a default mode if selection_metric is None
        self.selection_metric_for_zslice = selection_metric if selection_metric is not None else 'max_cells_and_area'
        self.num_iterations = num_iterations
        self.max_size_fraction = float(max_size_fraction)
        

    @staticmethod
    def synchronize_masks(masks_cyto, masks_nuclei, relabel_cyto=True):
        # Handle cases where one or both masks are None or empty
        if masks_cyto is None or np.max(masks_cyto) == 0:
            return masks_cyto, masks_nuclei
        if masks_nuclei is None or np.max(masks_nuclei) == 0:
            return masks_cyto, masks_nuclei

        def _relabel_contiguous(mask_arr):
            uniq, inv = np.unique(mask_arr, return_inverse=True)
            if uniq[0] == 0:
                remap = np.arange(len(uniq), dtype=mask_arr.dtype)
            else:
                remap = np.arange(1, len(uniq) + 1, dtype=mask_arr.dtype)
            return remap[inv].reshape(mask_arr.shape)

        if relabel_cyto:
            masks_cyto = _relabel_contiguous(masks_cyto)
        nuc_contig = _relabel_contiguous(masks_nuclei)

        n_mask_cyto = int(np.max(masks_cyto))
        n_mask_nuc = int(np.max(nuc_contig))

        if n_mask_cyto > 0 and n_mask_nuc > 0:
            nuc_counts = np.bincount(nuc_contig.ravel(), minlength=n_mask_nuc + 1)
            both = (masks_cyto > 0) & (nuc_contig > 0)
            out_dtype = np.result_type(masks_cyto.dtype, masks_nuclei.dtype)
            nuc_lut = np.zeros(n_mask_nuc + 1, dtype=out_dtype)
            if np.any(both):
                stride = np.int64(n_mask_nuc + 1)
                pair_keys = (
                    masks_cyto[both].astype(np.int64) * stride
                    + nuc_contig[both].astype(np.int64)
                )
                # np.unique returns keys sorted by (mc, mn) ascending, preserving first-match order
                uniq_pairs, overlaps = np.unique(pair_keys, return_counts=True)
                matched = np.zeros(n_mask_nuc + 1, dtype=bool)
                for key, ov in zip(uniq_pairs, overlaps):
                    mc = int(key // stride)
                    mn = int(key % stride)
                    if not matched[mn] and nuc_counts[mn] > 0 and (ov / nuc_counts[mn]) > 0.5:
                        nuc_lut[mn] = mc
                        matched[mn] = True
            masks_nuclei = nuc_lut[nuc_contig]
        elif n_mask_nuc == 0 and n_mask_cyto > 0:
            masks_nuclei = np.zeros_like(masks_nuclei)

        return masks_cyto, masks_nuclei

    @staticmethod
    def synchronize_masks_tyx(masks_cyto_tyx, masks_nuc_tyx, relabel_cyto=False):
        """
        Synchronizes 3D (TYX) masks frame-by-frame.
        Defaults to relabel_cyto=False so temporal cytosol track IDs are preserved
        and masks_cyto_tyx is reused without duplicating memory.
        """
        if masks_cyto_tyx is None or masks_nuc_tyx is None:
            return masks_cyto_tyx, masks_nuc_tyx
            
        if masks_cyto_tyx.ndim != 3 or masks_nuc_tyx.ndim != 3:
            # Fallback for 2D inputs or errors
            return masks_cyto_tyx, masks_nuc_tyx
             
        T = min(masks_cyto_tyx.shape[0], masks_nuc_tyx.shape[0])
        out_dtype = np.result_type(masks_cyto_tyx.dtype, masks_nuc_tyx.dtype)
        synced_cyto_tyx = np.zeros_like(masks_cyto_tyx) if relabel_cyto else masks_cyto_tyx
        synced_nuc_tyx = np.zeros(masks_nuc_tyx.shape, dtype=out_dtype)
        
        for t in range(T):
            c_frame = masks_cyto_tyx[t]
            n_frame = masks_nuc_tyx[t]
            s_c, s_n = CellSegmentation.synchronize_masks(
                c_frame, n_frame, relabel_cyto=relabel_cyto
            )
            if relabel_cyto:
                synced_cyto_tyx[t] = s_c
            synced_nuc_tyx[t] = s_n
            
        return synced_cyto_tyx, synced_nuc_tyx
    @staticmethod
    def is_nucleus_in_cytosol(mask_n, mask_c):
        """
        Check if a nucleus mask is contained within a cytosol mask.
        
        Returns True if >50% of the nucleus pixels overlap with the cytosol.
        """
        mask_n = (mask_n > 0).astype(np.uint8)
        mask_c = (mask_c > 0).astype(np.uint8)
        size_mask_n = np.count_nonzero(mask_n)
        size_mask_c = np.count_nonzero(mask_c)
        
        if size_mask_n == 0 or size_mask_c == 0:
            return False
        
        # Calculate overlap
        overlap = np.count_nonzero(mask_n & mask_c)
        
        # Nucleus is "in" cytosol if >50% of nucleus pixels overlap with cytosol
        overlap_ratio = overlap / size_mask_n
        return overlap_ratio > 0.5

    def calculate_masks(self):
        '''
        This method performs the process of cell detection for microscope images using **Cellpose**.
        
        Returns
        
        masks_complete_cells : NumPy array. np.uint8
            Image containing the masks for every cell detected in the image. Numpy array with format [Y, X].
        masks_nuclei : NumPy array. np.uint8
            Image containing the masks for every nuclei detected in the image. Numpy array with format [Y, X].
        masks_cytosol_no_nuclei : NumPy array. np.uint8
            Image containing the masks for every cytosol (removing the nucleus) detected in the image. Numpy array with format [Y, X].
        '''
        ##### IMPLEMENTATION #####
        if len(self.image.shape) > 3:  # [ZYXC]
            if self.image.shape[0] ==1:
                max_image = self.image[0,:,:,:]
            else:
                max_image = np.max(self.image[:,:,:,:],axis=0)    # maximum intensity projection
                max_image = RemoveExtrema(max_image,min_percentile=1, max_percentile=98).remove_outliers() 
        else:
            max_image = self.image # [YXC] 
            max_image = RemoveExtrema(max_image,min_percentile=1, max_percentile=98).remove_outliers() 
        # Function to find masks
        def function_to_find_masks (image, diameter_cytosol=None,diameter_nucleus=None): 
            if (self.channels_cytosol in (None, [None])) and (self.channels_nucleus in (None, [None])):
                raise ValueError("Error: No nucleus or cytosol channels were selected.")
            if diameter_cytosol is None:
                diameter_cytosol = self.diameter_cytosol
            if diameter_nucleus is None:
                diameter_nucleus = self.diameter_nucleus
            if not (self.channels_cytosol in (None,[None])):
                masks_cyto = Cellpose(image[:, :, self.channels_cytosol],diameter = diameter_cytosol, model_type = self.model_cyto_segmentation, selection_method = self.selection_metric ,NUMBER_OF_CORES=self.NUMBER_OF_CORES,pretrained_model=self.pretrained_model_cyto_segmentation, num_iterations=self.num_iterations, max_size_fraction=self.max_size_fraction).calculate_masks()
            else:
                masks_cyto = np.zeros_like(image[:, :, 0])
            if not (self.channels_nucleus in (None,[None])):
                masks_nuclei = Cellpose(image[:, :, self.channels_nucleus],  diameter = diameter_nucleus, model_type = self.model_nuc_segmentation, selection_method = self.selection_metric,NUMBER_OF_CORES=self.NUMBER_OF_CORES,pretrained_model=self.pretrained_model_nuc_segmentation, num_iterations=self.num_iterations, max_size_fraction=self.max_size_fraction).calculate_masks()
            else:
                masks_nuclei= np.zeros_like(image[:, :, 0])
            if not (self.channels_cytosol in (None,[None])) and not(self.channels_nucleus in (None,[None])):
                masks_cyto, masks_nuclei = CellSegmentation.synchronize_masks(masks_cyto, masks_nuclei)
                # Generating mask for cyto without nuc (unsigned-safe, avoids uint16 underflow)
                masks_cytosol_no_nuclei = masks_cyto.copy()
                masks_cytosol_no_nuclei[masks_nuclei > 0] = 0
                # Renaming 
                masks_complete_cells = masks_cyto
            else:
                if not (self.channels_cytosol in (None,[None])):
                    masks_complete_cells = masks_cyto
                    masks_nuclei = None 
                    masks_cytosol_no_nuclei = None
                if not (self.channels_nucleus in (None, [None])):
                    masks_complete_cells = masks_nuclei
                    masks_cytosol_no_nuclei = None
            return masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei

        # OPTIMIZATION METHODS FOR SEGMENTATION
        if (self.optimization_segmentation_method == 'intensity_segmentation') and (len(self.image.shape) > 3) and (self.image.shape[0]>1):
            # Intensity Based Optimization to find the maximum number of index_paired_masks. 
            sigma_value_for_gaussian = 2
            list_masks_complete_cells = []
            list_masks_nuclei = []
            list_masks_cytosol_no_nuclei = []
            if not (self.channels_cytosol in (None,[None])) or not(self.channels_nucleus in (None,[None])):
                tested_thresholds = np.round(np.linspace(0, 5, self.NUMBER_OPTIMIZATION_VALUES), 0)
                array_number_paired_masks  = np.zeros( len(tested_thresholds))
                for idx, threshold in enumerate(tested_thresholds):
                    image_temp = RemoveExtrema(max_image,min_percentile=self.MIN_PERCENTILE, max_percentile=100-threshold).remove_outliers() 
                    image_filtered = stack.gaussian_filter(image_temp,sigma=sigma_value_for_gaussian)  #max_image.copy()
                    masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(image_filtered)
                    list_masks_complete_cells.append(masks_complete_cells)
                    list_masks_nuclei.append(masks_nuclei)
                    list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei)
                    metric = Utilities().metric_max_cells_and_area(masks_complete_cells, mode=self.selection_metric_for_zslice)
                    array_number_paired_masks[idx] = metric
                selected_index = np.argmax(array_number_paired_masks)
                masks_complete_cells = list_masks_complete_cells[selected_index]
                masks_nuclei = list_masks_nuclei [selected_index]
                masks_cytosol_no_nuclei = list_masks_cytosol_no_nuclei [selected_index]
            else:
                raise ValueError("Error: No nucleus or cytosol channels were selected. ")        
        
        elif (self.optimization_segmentation_method == 'z_slice_segmentation_marker') and (len(self.image.shape) > 3) and (self.image.shape[0] > 1):
            # Optimization based on selecting a z-slice or combination of z-slices to find the maximum number of index_paired_masks.
            list_idx = np.round(np.linspace(0, self.number_z_slices - 1, self.NUMBER_OPTIMIZATION_VALUES), 0).astype(int)
            list_idx = np.unique(list_idx)
            
            if not (self.channels_cytosol in (None, [None])) or not (self.channels_nucleus in (None, [None])):                
                # Lists to store results
                list_masks_complete_cells = []
                list_masks_nuclei = []
                list_masks_cytosol_no_nuclei = []
                array_number_paired_masks = np.zeros(len(list_idx) + 1)
                # Function to process each Z-slice or combination
                def process_slice(idx_value):
                    # You can adjust the range of slices combined here
                    slice_range = range(max(0, idx_value - 1), min(self.number_z_slices, idx_value + 2))
                    test_image_optimization = np.max(self.image[slice_range, :, :, :], axis=0)
                    test_image_optimization = RemoveExtrema(test_image_optimization, min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()
                    masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(test_image_optimization)
                    metric = Utilities().metric_max_cells_and_area(masks_complete_cells, mode=self.selection_metric_for_zslice)
                    return masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei, metric
                # Process the maximum projection of all slices first
                test_image_optimization = np.max(self.image[:, :, :, :], axis=0)
                test_image_optimization = RemoveExtrema(test_image_optimization, min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()
                masks_complete_cells_max, masks_nuclei_max, masks_cytosol_no_nuclei_max = function_to_find_masks(test_image_optimization)
                metric_max = Utilities().metric_max_cells_and_area(masks_complete_cells_max, mode=self.selection_metric_for_zslice)
                # Store the result from the maximum projection
                list_masks_complete_cells.append(masks_complete_cells_max)
                list_masks_nuclei.append(masks_nuclei_max)
                list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei_max)
                array_number_paired_masks[0] = metric_max
                # Process slices (sequential when GPU is active or single core to avoid spawn/VRAM issues)
                if self.NUMBER_OF_CORES <= 1 or is_gpu_available():
                    results = [process_slice(idx_value) for idx_value in list_idx]
                elif is_frozen_bundle():
                    results = Parallel(n_jobs=self.NUMBER_OF_CORES, prefer="threads")(
                        delayed(process_slice)(idx_value) for idx_value in list_idx
                    )
                else:
                    results = Parallel(n_jobs=self.NUMBER_OF_CORES)(
                        delayed(process_slice)(idx_value) for idx_value in list_idx
                    )
                # Collect results
                for idx, (masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei, metric) in enumerate(results):
                    list_masks_complete_cells.append(masks_complete_cells)
                    list_masks_nuclei.append(masks_nuclei)
                    list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei)
                    array_number_paired_masks[idx + 1] = metric
                # Select the best result
                selected_index = np.argmax(array_number_paired_masks)
                masks_complete_cells = list_masks_complete_cells[selected_index]
                masks_nuclei = list_masks_nuclei[selected_index]
                masks_cytosol_no_nuclei = list_masks_cytosol_no_nuclei[selected_index]
            else:
                raise ValueError("Error: No nucleus or cytosol channels were selected.")
        elif (self.optimization_segmentation_method == 'default') and (len(self.image.shape) > 3) and (self.image.shape[0]>1):
            # Optimization based on selecting a z-slice to find the maximum number of index_paired_masks.
            if self.number_z_slices > 20:
                num_slices_range = 3  # range to consider above and below a selected z-slice
            else:
                num_slices_range = 1
            low_idx = min(num_slices_range, self.number_z_slices - 1)
            high_idx = max(low_idx, self.number_z_slices - 1 - num_slices_range)
            list_idx = np.round(np.linspace(low_idx, high_idx, self.NUMBER_OPTIMIZATION_VALUES), 0).astype(int)
            list_idx = np.unique(list_idx)  #list(set(list_idx))
            # Optimization based on slice
            if not (self.channels_cytosol in (None,[None])) or not(self.channels_nucleus in (None,[None])):
                list_masks_complete_cells = []
                list_masks_nuclei = []
                list_masks_cytosol_no_nuclei = []
                array_number_paired_masks = np.zeros( len(list_idx) +1)
                # performing the segmentation on a maximum projection
                if self.number_z_slices > 2 * num_slices_range:
                    test_image_optimization = np.max(self.image[num_slices_range:-num_slices_range,:,:,:],axis=0)
                else:
                    test_image_optimization = np.max(self.image[:,:,:,:],axis=0)
                test_image_optimization = RemoveExtrema(test_image_optimization,min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()  
                masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(test_image_optimization)     
                list_masks_complete_cells.append(masks_complete_cells)
                list_masks_nuclei.append(masks_nuclei)
                list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei)           
                metric = Utilities().metric_max_cells_and_area(masks_complete_cells, mode=self.selection_metric_for_zslice)
                array_number_paired_masks[0] = metric
                # performing segmentation for a subsection of z-slices
                for idx, idx_value in enumerate(list_idx):
                    z0 = max(0, idx_value - num_slices_range)
                    z1 = min(self.number_z_slices, idx_value + num_slices_range + 1)
                    test_image_optimization = np.max(self.image[z0:z1,:,:,:],axis=0)  
                    test_image_optimization = RemoveExtrema(test_image_optimization,min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()  
                    masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(test_image_optimization)
                    list_masks_complete_cells.append(masks_complete_cells)
                    list_masks_nuclei.append(masks_nuclei)
                    list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei)
                    metric = Utilities().metric_max_cells_and_area(masks_complete_cells, mode=self.selection_metric_for_zslice)
                    array_number_paired_masks[idx+1] = metric
                selected_index = np.argmax(array_number_paired_masks)
                masks_complete_cells = list_masks_complete_cells[selected_index]
                masks_nuclei = list_masks_nuclei [selected_index]
                masks_cytosol_no_nuclei = list_masks_cytosol_no_nuclei [selected_index]
            else:
                raise ValueError("Error: No nucleus or cytosol channels were selected. ")      
        elif (self.optimization_segmentation_method == 'center_slice') and (len(self.image.shape) > 3) and (self.image.shape[0]>1):
            # Optimization based on selecting the center z-slice.
            center_slice = self.number_z_slices//2
            # Optimization based on slice
            test_image_optimization = self.image[center_slice,:,:,:] 
            test_image_optimization = RemoveExtrema(test_image_optimization,min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()  
            masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(test_image_optimization)
        elif (self.optimization_segmentation_method == 'gaussian_filter_segmentation') and (len(self.image.shape) > 3) and (self.image.shape[0]>1):
            # Optimization based on testing different sigmas in a gaussian filter to find the maximum number of index_paired_masks. 
            list_sigmas = np.round(np.linspace(0.5, 4, self.NUMBER_OPTIMIZATION_VALUES), 1) 
            # Optimization based on slice
            if not (self.channels_cytosol in (None,[None])) or not(self.channels_nucleus in (None,[None])):
                #list_sorting_number_paired_masks = []
                list_masks_complete_cells = []
                list_masks_nuclei = []
                list_masks_cytosol_no_nuclei = []
                array_number_paired_masks = np.zeros( len(list_sigmas)  )
                for idx, sigma_value in enumerate(list_sigmas):
                    test_image_optimization = stack.gaussian_filter(np.max(self.image[:,:,:,:],axis=0),sigma=sigma_value) 
                    test_image_optimization = RemoveExtrema(test_image_optimization,min_percentile=self.MIN_PERCENTILE, max_percentile=self.MAX_PERCENTILE).remove_outliers()   
                    masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(test_image_optimization)
                    list_masks_complete_cells.append(masks_complete_cells)
                    list_masks_nuclei.append(masks_nuclei)
                    list_masks_cytosol_no_nuclei.append(masks_cytosol_no_nuclei)  
                    metric = Utilities().metric_max_cells_and_area(masks_complete_cells, mode=self.selection_metric_for_zslice)
                    array_number_paired_masks[idx] = metric
                selected_index = np.argmax(array_number_paired_masks)
                masks_complete_cells = list_masks_complete_cells[selected_index]
                masks_nuclei = list_masks_nuclei [selected_index]
                masks_cytosol_no_nuclei = list_masks_cytosol_no_nuclei [selected_index]
            else:
                raise ValueError("Error: No nucleus or cytosol channels were selected. ")
        else:
            # no optimization is applied if a 2D image is passed
            masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei = function_to_find_masks(max_image)
        if self.running_in_pipeline == False :
            Plots().plotting_masks_and_original_image(image = max_image, 
                                                    masks_complete_cells = masks_complete_cells, 
                                                    masks_nuclei = masks_nuclei, 
                                                    channels_cytosol = self.channels_cytosol, 
                                                    channels_nucleus = self.channels_nucleus,
                                                    image_name = self.image_name,
                                                    show_plot = self.show_plot)
        return masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei 


class ManualSegmentation():
    '''
    Create a mask object from user-drawn polygons. The image format must be [Y, X].

    Parameters:
        image : NumPy array
            Image with dimensions [Y, X].
        cmap : str
            Color map to use for the image display. Default is 'Spectral'.
        polygon_color : tuple 
            RGB color of the polygon as a tuple (255,0,0).
    '''

    def __init__(self, image, cmap='Spectral', polygon_color=(255,0,0)):        
        self.ipython = get_ipython() if get_ipython is not None else None
        if self.ipython:
            self.ipython.run_line_magic('matplotlib', 'widget')

        def process_image(image):
            processed_image = RemoveExtrema(image, min_percentile=0.1, max_percentile=99).remove_outliers()
            pmin, pmax = processed_image.min(), processed_image.max()
            processed_image = (
                (processed_image - pmin) / (pmax - pmin) * 255
                if pmax > pmin
                else np.zeros_like(processed_image, dtype=float)
            )
            return processed_image
        self.image = process_image(image)
        self.polygon_color = polygon_color
        self.selected_points = []
        self.figure_to_draw_points, self.axes_in_figure = plt.subplots(figsize=(5, 5))
        self.new_image = self.axes_in_figure.imshow(self.image, cmap=cmap)
        self.click = self.figure_to_draw_points.canvas.mpl_connect('button_press_event', self.onclick)

    def polygon(self, new_image, points_in_polygon):
        points_in_polygon = np.array(points_in_polygon, np.int32)
        points_in_polygon = points_in_polygon.reshape((-1, 1, 2))
        cv2.polylines(new_image, [points_in_polygon], isClosed=True, color=self.polygon_color, thickness=3)
        return new_image
    
    def switch_to_inline(self):
        if self.ipython:
            self.ipython.run_line_magic('matplotlib', 'inline')
            plt.show()  # Ensure that any existing plots are displayed
        return None

    def onclick(self, event):
        if event.xdata is not None and event.ydata is not None:
            self.selected_points.append([int(event.xdata), int(event.ydata)])
            updated_image = self.polygon(np.copy(self.image), self.selected_points)
            for point in self.selected_points:
                cv2.circle(updated_image, tuple(point), radius=3, color=self.polygon_color, thickness=-1)
            self.new_image.set_data(updated_image)
        return None
    
    def close_and_save(self, filename='temp_mask.tif',save_mask=True):
        if self.selected_points:
            # Create an empty array with the same shape as the image slice
            mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
            # Convert selected points to a numpy array for cv2.fillPoly
            mask_array = np.array([self.selected_points], dtype=np.int32)
            # Create the mask
            cv2.fillPoly(mask, mask_array, 255)  # Fill with white (255)
            if save_mask == True:   
                # Save the mask as a tif file
                print(f'Mask saved as {filename}')
                image = mask.astype(np.uint8)
                imageio.imwrite(filename, image)
            # close the figure and disconnect the click
            self.figure_to_draw_points.canvas.mpl_disconnect(self.click)
            plt.close(self.figure_to_draw_points)
            self.switch_to_inline()  # Switch back to inline when closing the plot
            return mask.astype(bool)
        else:
            print('No points selected to create a mask.')
            self.figure_to_draw_points.canvas.mpl_disconnect(self.click)
            plt.close(self.figure_to_draw_points)
            return None

# =============================================================================
# 5. SPOT DETECTION, PSF INTENSITY & PARTICLE TRACKING
# =============================================================================

def _sanitize_spot_detection_image(image):
    """Preserve Big-FISH-supported native dtypes and fail loudly on non-finite or lossy values."""
    arr = np.asarray(image)
    if arr.dtype in (np.float32, np.float64):
        bad_mask = ~np.isfinite(arr)
        if np.any(bad_mask):
            raise ValueError(
                f"Spot detection image contains {int(np.count_nonzero(bad_mask))} non-finite "
                f"pixel(s) (shape={arr.shape}, dtype={arr.dtype})."
            )
        if arr.dtype == np.float64 and arr.size > 0:
            f32_max = float(np.finfo(np.float32).max)
            if float(np.max(np.abs(arr))) > f32_max:
                raise ValueError(
                    f"Spot detection float64 image exceeds float32 range (max abs={float(np.max(np.abs(arr)))})."
                )
        return arr
    if arr.dtype in (np.uint8, np.uint16):
        return arr
    if np.issubdtype(arr.dtype, np.integer) and arr.size > 0:
        max_abs = max(abs(int(np.min(arr))), abs(int(np.max(arr))))
        if max_abs > (1 << 24):
            raise ValueError(
                f"Spot detection integer image (dtype={arr.dtype}, max_abs={max_abs}) "
                "exceeds exact float32 integer range (2^24)."
            )
    return arr.astype(np.float32)


def _validate_list_voxels(list_voxels, use_maximum_projection, default_voxels=None):
    """Validate and normalize [voxel_z_nm, voxel_yx_nm] to positive finite floats."""
    if list_voxels is None:
        list_voxels = [500, 160] if default_voxels is None else list(default_voxels)
    if len(list_voxels) < 2:
        raise ValueError(f"list_voxels must have [voxel_z_nm, voxel_yx_nm], got {list_voxels!r}.")
    voxel_yx_raw = list_voxels[1]
    if voxel_yx_raw is None or not np.isfinite(float(voxel_yx_raw)) or float(voxel_yx_raw) <= 0:
        raise ValueError(f"voxel_size_yx must be finite and > 0, got {voxel_yx_raw!r}.")
    voxel_yx_val = float(voxel_yx_raw)
    voxel_z_raw = list_voxels[0]
    if use_maximum_projection:
        voxel_z_val = (
            float(voxel_z_raw)
            if (voxel_z_raw is not None and np.isfinite(float(voxel_z_raw)) and float(voxel_z_raw) > 0)
            else voxel_yx_val
        )
    else:
        if voxel_z_raw is None or not np.isfinite(float(voxel_z_raw)) or float(voxel_z_raw) <= 0:
            raise ValueError(f"voxel_size_z must be finite and > 0 in 3D mode, got {voxel_z_raw!r}.")
        voxel_z_val = float(voxel_z_raw)
    return [voxel_z_val, voxel_yx_val]


def _normalize_channel_thresholds(values, n_channels):
    """Normalize a scalar or sequence threshold specification to length n_channels."""
    if isinstance(values, (list, tuple, np.ndarray)):
        out = list(values)
    else:
        out = [values]
    if len(out) == 0:
        return [None] * n_channels
    if len(out) == 1 and n_channels > 1:
        return out * n_channels
    if len(out) < n_channels:
        out.extend([out[-1]] * (n_channels - len(out)))
        return out
    if len(out) > n_channels:
        return out[:n_channels]
    return out


class AutoThreshold:
    """Automatically determine optimal spot detection threshold.

    Uses a 2-pass outlier-clipped upper-tail Median Absolute Deviation (MAD)
    estimator directly on the active detector's candidate-peak response:
    - 2D mode (TrackPy): candidate ``mass`` from ``tp.locate(..., minmass=0)``
    - 3D mode (Big-FISH): 3D LoG local maxima values

    Maps between detector quality units and raw image intensity units using
    the cellular foreground median background and a cached deterministic PSF
    impulse-response gain, avoiding baseline-offset distortion and percentile
    ceiling lock-out.

    Note:
        MicroLive retains two distinct auto-threshold methods:
        - ``AutoThreshold`` (this class): foreground-masked LoG 2-pass clipped
          upper-MAD SNR threshold used by ``SpotDetection``, ``ParticleTracking``,
          and interactive GUI detection.
        - ``Utilities.calculate_threshold_for_spot_detection``: deterministic
          multi-frame Big-FISH elbow first-derivative picker used by batch
          pipelines (including ``pipeline_FISH`` ``'elbow'`` mode).

    Args:
        image: 2D (Y,X) or 3D (Z,Y,X) fluorescence image.
        voxel_size_yx: Pixel size in nm for XY dimensions. Defaults to 130.
        voxel_size_z: Pixel size in nm for Z dimension (3D only). Defaults to 300.
        yx_spot_size_in_px: Expected spot size in XY pixels. Defaults to 5.
        z_spot_size_in_px: Expected spot size in Z pixels. Defaults to 2.
        use_3d: Force 3D processing. Defaults to None (auto-detect from image).
        mask: Optional 2D (or 3D) foreground mask isolating cell pixels.

    Attributes:
        optimal_threshold: Automatically determined threshold in detector units.
        method_used: Algorithm label ('mad_2d', 'mad_3d', or 'fallback').
        background_raw: Estimated cellular foreground raw median intensity.
        psf_gain: Deterministic PSF impulse-response gain (detector units / raw amp).
        delta_raw: Threshold excess above background_raw in raw intensity units.
    """

    def __init__(self, image, voxel_size_yx=130, voxel_size_z=300,
                 yx_spot_size_in_px=5, z_spot_size_in_px=2, use_3d=None,
                 mask=None):
        # Preserve Big-FISH-supported native dtypes so AutoThreshold matches detector behavior
        self.image = _sanitize_spot_detection_image(image)
        self.voxel_size_yx = voxel_size_yx
        self.voxel_size_z = voxel_size_z
        self.yx_spot_size_in_px = yx_spot_size_in_px
        self.z_spot_size_in_px = z_spot_size_in_px
        self.mask = mask

        # Determine dimensionality
        if use_3d is not None:
            self.is_3d = bool(use_3d)
        else:
            # Auto-detect: 3D if image has 3+ dimensions with Z > 1
            self.is_3d = (self.image.ndim >= 3 and self.image.shape[0] > 1)

        # Initialize outputs
        self.optimal_threshold = None
        self.method_used = None
        self.filtered_image = None
        self.local_max_mask = None
        self.background_raw = 0.0
        self.psf_gain = 1.0
        self.delta_raw = 0.0

    @staticmethod
    @lru_cache(maxsize=64)
    def _cached_psf_gain(sigma_tuple, odd_diameter, is_3d, dtype_key='float32', z_planes_key=None):
        """Compute deterministic detector response per unit raw Gaussian peak amplitude."""
        if dtype_key == 'uint8':
            base, amp, patch_dtype = 20.0, 200.0, np.uint8
        elif dtype_key == 'uint16':
            base, amp, patch_dtype = 1000.0, 1000.0, np.uint16
        else:
            base, amp, patch_dtype = 1000.0, 1000.0, np.float32

        if not is_3d:
            if len(sigma_tuple) == 1:
                sy = sx = sigma_tuple[0]
            else:
                sy, sx = sigma_tuple[0], sigma_tuple[1]
            sy_eff = max(float(sy), 0.5)
            sx_eff = max(float(sx), 0.5)
            rad = max(15, int(odd_diameter) * 3)
            yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
            patch = (
                base
                + amp * np.exp(-(yy ** 2 / (2.0 * sy_eff ** 2) + xx ** 2 / (2.0 * sx_eff ** 2)))
            ).astype(patch_dtype)
            rf = stack.log_filter(patch, (sy, sx))
            f = tp.locate(rf, diameter=int(odd_diameter), minmass=0, threshold=0, characterize=False)
            if len(f) == 0:
                return 1.0
            d2 = (f['y'].values - rad) ** 2 + (f['x'].values - rad) ** 2
            peak_mass = float(f['mass'].values[int(np.argmin(d2))])
            return max(1e-6, peak_mass / amp)

        sz, sy, sx = sigma_tuple[0], sigma_tuple[1], sigma_tuple[2]
        sz_eff = max(float(sz), 0.5)
        sy_eff = max(float(sy), 0.5)
        sx_eff = max(float(sx), 0.5)
        rz = max(6, int(np.ceil(sz_eff * 4)))
        ry = max(12, int(np.ceil(sy_eff * 4)))
        rx = max(12, int(np.ceil(sx_eff * 4)))
        if z_planes_key is None:
            zz, yy, xx = np.mgrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
            z_center = rz
        else:
            z_center = z_planes_key // 2
            zz = (np.arange(z_planes_key) - z_center)[:, None, None]
            yy_2d, xx_2d = np.mgrid[-ry:ry + 1, -rx:rx + 1]
            yy = yy_2d[None, :, :]
            xx = xx_2d[None, :, :]
        patch = (
            base
            + amp
            * np.exp(
                -(
                    zz ** 2 / (2.0 * sz_eff ** 2)
                    + yy ** 2 / (2.0 * sy_eff ** 2)
                    + xx ** 2 / (2.0 * sx_eff ** 2)
                )
            )
        ).astype(patch_dtype)
        rf = stack.log_filter(patch, (sz, sy, sx))
        return max(1e-6, float(rf[z_center, ry, rx]) / amp)

    @classmethod
    def compute_psf_gain(cls, sigma, diameter=5, is_3d=False, image_dtype=None, z_planes=None):
        """Return cached PSF impulse-response gain for the given filter sigma, diameter, dtype, and Z depth."""
        if np.isscalar(sigma):
            sigma_tuple = (round(float(sigma), 4),) * (3 if is_3d else 2)
        else:
            sigma_tuple = tuple(round(float(s), 4) for s in sigma)
        odd_diameter = int(diameter)
        if odd_diameter % 2 == 0:
            odd_diameter += 1
        if image_dtype is not None and np.dtype(image_dtype) == np.uint16:
            dtype_key = 'uint16'
        elif image_dtype is not None and np.dtype(image_dtype) == np.uint8:
            dtype_key = 'uint8'
        else:
            dtype_key = 'float32'
        z_planes_key = None
        if bool(is_3d) and z_planes is not None:
            sz_eff = max(float(sigma_tuple[0]), 0.5)
            rz = max(6, int(np.ceil(sz_eff * 4)))
            nz = max(1, int(z_planes))
            if nz < (2 * rz + 1):
                z_planes_key = nz
        return cls._cached_psf_gain(sigma_tuple, odd_diameter, bool(is_3d), dtype_key, z_planes_key)

    @staticmethod
    def resolve_foreground_mask_2d(image_2d, mask=None):
        """Return boolean 2D cellular foreground mask (explicit mask or Otsu fallback)."""
        img2 = np.asarray(image_2d)
        if mask is not None:
            m = np.asarray(mask)
            if m.ndim == 3:
                m = m[0] if m.shape[0] == 1 else np.max(m, axis=0)
            if m.shape == img2.shape and np.any(m > 0):
                return m > 0
        pos = img2[np.isfinite(img2) & (img2 > 0)]
        if pos.size >= 16 and float(np.max(pos)) > float(np.min(pos)):
            fg = np.isfinite(img2) & (img2 > float(threshold_otsu(pos)))
            if np.any(fg):
                return fg
        return np.ones(img2.shape, dtype=bool)

    @classmethod
    def estimate_background_raw(cls, image_2d, mask=None):
        """Estimate cellular foreground raw median intensity."""
        img2 = np.asarray(image_2d, dtype=np.float64)
        fg = cls.resolve_foreground_mask_2d(img2, mask=mask)
        finite_fg = img2[fg & np.isfinite(img2)]
        if finite_fg.size > 0 and np.any(finite_fg < 0):
            return float(np.median(finite_fg))
        vals = finite_fg[finite_fg > 0]
        if vals.size == 0:
            vals = img2[np.isfinite(img2) & (img2 > 0)]
        if vals.size == 0 and finite_fg.size > 0:
            return float(np.median(finite_fg))
        return float(np.median(vals)) if vals.size > 0 else 0.0

    @staticmethod
    def clipped_upper_mad_threshold(scores, k):
        """Compute 2-pass outlier-clipped upper-tail MAD threshold: med + k * MAD_+."""
        q = np.asarray(scores, dtype=np.float64)
        q = q[np.isfinite(q) & (q > 0)]
        if q.size < 5:
            return None
        med0 = float(np.median(q))
        up0 = q[q >= med0] - med0
        mad0 = float(1.4826 * np.median(up0)) if up0.size > 0 else 0.0
        if mad0 > 0:
            q_bg = q[q <= (med0 + 4.0 * mad0)]
            if q_bg.size >= 5:
                q = q_bg
        med = float(np.median(q))
        up = q[q >= med] - med
        mad_u = float(1.4826 * np.median(up)) if up.size > 0 else mad0
        return float(med + float(k) * mad_u)

    def _calculate_sigma(self):
        """Calculate sigma for LoG filter using same formula as BigFISH/TrackPy."""
        if self.is_3d:
            # 3D sigma calculation (matches BigFISH)
            sigma = detection.get_object_radius_pixel(
                voxel_size_nm=(self.voxel_size_z, self.voxel_size_yx, self.voxel_size_yx),
                object_radius_nm=(
                    self.voxel_size_z * (self.z_spot_size_in_px // 2),
                    self.voxel_size_yx * (self.yx_spot_size_in_px // 2),
                    self.voxel_size_yx * (self.yx_spot_size_in_px // 2)
                ),
                ndim=3
            )
        else:
            # 2D sigma calculation (matches TrackPy)
            sigma = detection.get_object_radius_pixel(
                voxel_size_nm=(self.voxel_size_yx, self.voxel_size_yx),
                object_radius_nm=(
                    self.voxel_size_yx * (self.yx_spot_size_in_px // 2),
                    self.voxel_size_yx * (self.yx_spot_size_in_px // 2)
                ),
                ndim=2
            )
        return sigma

    def _apply_log_filter(self):
        """Apply LoG filter using same method as BigFISH/TrackPy."""
        sigma = self._calculate_sigma()

        # Handle image shape
        if self.is_3d:
            img = self.image
            if img.ndim == 2:
                img = img[np.newaxis, :, :]  # Add Z dimension
        else:
            # For 2D, take max projection if 3D
            if self.image.ndim >= 3:
                img = np.max(self.image, axis=0)
            else:
                img = self.image

        # Apply LoG filter (same as BigFISH)
        try:
            self.filtered_image = stack.log_filter(img, sigma)
        except ValueError:
            # Fallback to Gaussian background removal
            self.filtered_image = stack.remove_background_gaussian(img, sigma)

        return sigma

    def _find_local_maxima(self, sigma):
        """Find local maxima using same method as BigFISH."""
        self.local_max_mask = detection.local_maximum_detection(
            self.filtered_image,
            min_distance=sigma
        )

    def calculate(self):
        """Calculate optimal threshold using foreground-masked 2-pass clipped Peak-MAD.

        Returns:
            float: Optimal threshold value in RAW image intensity space.
        """
        img_2d = np.max(self.image, axis=0) if self.image.ndim >= 3 else self.image
        fg_2d = self.resolve_foreground_mask_2d(img_2d, mask=self.mask)
        self.background_raw = self.estimate_background_raw(img_2d, mask=fg_2d)

        sigma = self._apply_log_filter()
        diameter = int(self.yx_spot_size_in_px)
        if diameter % 2 == 0:
            diameter += 1

        if not self.is_3d:
            f_cand = tp.locate(self.filtered_image, diameter=diameter, minmass=0, threshold=0, characterize=False)
            if len(f_cand) > 0:
                iy = np.clip(np.round(f_cand['y'].values).astype(int), 0, fg_2d.shape[0] - 1)
                ix = np.clip(np.round(f_cand['x'].values).astype(int), 0, fg_2d.shape[1] - 1)
                keep = fg_2d[iy, ix] & (f_cand['x'].values >= 0) & (f_cand['y'].values >= 0)
                if np.count_nonzero(keep) >= 5:
                    scores = f_cand.loc[keep, 'mass'].values.astype(np.float64)
                else:
                    scores = f_cand['mass'].values.astype(np.float64)
            else:
                scores = np.empty(0, dtype=np.float64)
            q_star = self.clipped_upper_mad_threshold(scores, k=5.8)
            self.psf_gain = self.compute_psf_gain(
                sigma, diameter=diameter, is_3d=False, image_dtype=self.image.dtype
            )
            method_label = 'mad_2d'
        else:
            self._find_local_maxima(sigma)
            spots_init, _ = detection.spots_thresholding(
                self.filtered_image, self.local_max_mask, 0.0, remove_duplicate=False
            )
            if len(spots_init) > 0:
                if self.mask is not None and np.any(np.asarray(self.mask) > 0):
                    m_arr = np.asarray(self.mask)
                    if m_arr.ndim == 3 and m_arr.shape == self.filtered_image.shape:
                        in_fg = (m_arr > 0)[spots_init[:, 0], spots_init[:, 1], spots_init[:, 2]]
                    else:
                        in_fg = fg_2d[spots_init[:, 1], spots_init[:, 2]]
                else:
                    pos3 = self.image[np.isfinite(self.image) & (self.image > 0)]
                    if pos3.size >= 16 and float(np.max(pos3)) > float(np.min(pos3)):
                        fg_3d = np.isfinite(self.image) & (self.image > float(threshold_otsu(pos3)))
                    else:
                        fg_3d = np.broadcast_to(fg_2d[np.newaxis, :, :], self.filtered_image.shape)
                    in_fg = fg_3d[spots_init[:, 0], spots_init[:, 1], spots_init[:, 2]]
                sp_fg = spots_init[in_fg] if np.count_nonzero(in_fg) >= 5 else spots_init
                scores = self.filtered_image[
                    sp_fg[:, 0], sp_fg[:, 1], sp_fg[:, 2]
                ].astype(np.float64)
            else:
                scores = np.empty(0, dtype=np.float64)
            k_3d = float(np.clip(np.sqrt(2.0 * np.log(max(10, len(scores)))), 3.8, 5.0))
            q_star = self.clipped_upper_mad_threshold(scores, k=k_3d)
            self.psf_gain = self.compute_psf_gain(
                sigma, diameter=diameter, is_3d=True, image_dtype=self.image.dtype,
                z_planes=int(self.filtered_image.shape[0]),
            )
            method_label = 'mad_3d'

        if q_star is None or not np.isfinite(q_star) or q_star <= 0:
            finite_fg = img_2d[fg_2d & np.isfinite(img_2d)]
            pos_raw = finite_fg[finite_fg > 0]
            if pos_raw.size > 0:
                raw_fallback = float(np.percentile(pos_raw, 99.5))
            elif finite_fg.size > 0:
                raw_fallback = float(np.percentile(finite_fg, 99.5))
            else:
                raw_fallback = 1.0
            ptp = float(np.ptp(finite_fg)) if finite_fg.size > 0 else 1.0
            floor = 1.0 if np.issubdtype(self.image.dtype, np.integer) else max(1e-12, 0.05 * ptp)
            self.delta_raw = max(floor, raw_fallback - self.background_raw)
            self.optimal_threshold = float(self.delta_raw * self.psf_gain)
            self.method_used = 'fallback'
            return float(self.background_raw + self.delta_raw)

        self.optimal_threshold = float(q_star)
        self.method_used = method_label
        self.delta_raw = float(q_star / self.psf_gain)
        return float(self.background_raw + self.delta_raw)


class TrackPyDetection:
    """Detect spots in microscopy images using TrackPy.
    
    Applies LoG filter and TrackPy's locate function for spot detection.
    Returns raw coordinates; spot_type column is assigned by SpotDetection.
    
    Args:
        image: Image array [Z, Y, X, C] or [Y, X, C].
        channels_spots: Channel index containing spot signal.
        voxel_size_yx: XY pixel size in nanometers. Defaults to 150.
        yx_spot_size_in_px: Expected spot size in pixels. Defaults to 5.
        show_plot: Display detection plots. Defaults to False.
        image_name: Base name for saving images. Defaults to None.
        save_all_images: Save plots for all z-slices. Defaults to False.
        spot_diameter: Diameter for TrackPy locate (must be odd). Defaults to 5.
        display_spots_on_multiple_z_planes: Show spots on adjacent Z. Defaults to False.
        use_max_projection: Use Z max-projection. Defaults to True.
        threshold_for_spot_detection: Detection threshold. If None, uses Otsu. Defaults to None.
        save_files: Save output plots. Defaults to False.
    """

    def __init__(self, image, channels_spots, voxel_size_yx=150, yx_spot_size_in_px=5,
                 show_plot=False, image_name=None, save_all_images=False, spot_diameter=5,
                 display_spots_on_multiple_z_planes=False, use_max_projection=True,
                 threshold_for_spot_detection=None, save_files=False, reference_threshold=None,
                 mask=None):
        image = _sanitize_spot_detection_image(image)
        if len(image.shape) < 4:
            image = np.expand_dims(image, axis=0)  # Add Z dimension if missing
        self.image = image
        self.channels_spots = channels_spots
        self.voxel_size_yx = voxel_size_yx
        self.yx_spot_size_in_px = yx_spot_size_in_px
        self.show_plot = show_plot
        self.image_name = image_name
        self.save_all_images = save_all_images
        self.display_spots_on_multiple_z_planes = display_spots_on_multiple_z_planes
        self.threshold_for_spot_detection = threshold_for_spot_detection
        self.save_files = save_files
        self.spot_diameter = spot_diameter
        self.reference_threshold = reference_threshold
        self.mask = mask

    def detect(self):
        """Run TrackPy spot detection.
        
        Returns:
            tuple: (clusters_and_spots, rna_filtered, threshold)
                - clusters_and_spots: np.ndarray [N, 4] with columns (z, y, x, cluster_size).
                - rna_filtered: LoG-filtered image, same shape as input.
                - threshold: Detection threshold used.
        """
        if len(self.image.shape) == 4:
            # 3D image: [Z, Y, X, C]
            spot_channel = np.max(self.image[:, :, :, self.channels_spots], axis=0)   
        else:
            spot_channel = self.image[:, :, self.channels_spots]
        
        # Ensure diameter is odd (TrackPy requirement)
        diameter = int(self.spot_diameter)
        if diameter % 2 == 0:
            diameter += 1  # Make it odd
        
        # Calculating Sigma with the parameters for the PSF.
        spot_radius_px = detection.get_object_radius_pixel(
                        voxel_size_nm=(self.voxel_size_yx, self.voxel_size_yx), 
                        object_radius_nm=(self.voxel_size_yx*(self.yx_spot_size_in_px//2), 
                                         self.voxel_size_yx*(self.yx_spot_size_in_px//2)), ndim=2)  
        sigma = spot_radius_px
        
        ## SPOT DETECTION
        try:
            rna_filtered = stack.log_filter(spot_channel, sigma)  # LoG filter
        except ValueError as exc:
            if self.reference_threshold is not None:
                raise ValueError(
                    f"LoG filter failed while a LoG-space reference_threshold={self.reference_threshold!r} was supplied: {exc}"
                ) from exc
            logging.warning('Error during the log filter calculation, try using larger parameters values for the psf')
            rna_filtered = stack.remove_background_gaussian(spot_channel, sigma)

        # Determine threshold for spot detection
        # Fixed threshold mode: use pre-computed reference threshold directly
        # (bypasses per-frame background re-estimation for decreasing-signal experiments)
        if self.reference_threshold is not None:
            threshold = float(self.reference_threshold)
        elif self.threshold_for_spot_detection is not None and (
            float(self.threshold_for_spot_detection) > 0 or np.any(spot_channel < 0)
        ):
            bg_raw = AutoThreshold.estimate_background_raw(spot_channel, mask=self.mask)
            gain = AutoThreshold.compute_psf_gain(
                sigma, diameter=diameter, is_3d=False, image_dtype=spot_channel.dtype
            )
            threshold = gain * max(0.0, float(self.threshold_for_spot_detection) - bg_raw)
        else:
            auto = AutoThreshold(
                spot_channel,
                voxel_size_yx=self.voxel_size_yx,
                yx_spot_size_in_px=self.yx_spot_size_in_px,
                use_3d=False,
                mask=self.mask,
            )
            auto.calculate()
            threshold = float(auto.optimal_threshold) if auto.optimal_threshold is not None else 0.0
        
        # Ensure threshold is not negative (LoG can produce negative values)
        threshold = max(0, threshold)
        
        # Detect spots using TrackPy (threshold=0 avoids silent 1/255 float pre-filtering)
        f = tp.locate(rna_filtered, diameter=diameter, minmass=threshold, threshold=0, characterize=True)
        
        # Extract coordinates and intensity
        if len(f) > 0:
            x = f['x'].values  # x-coordinate
            y = f['y'].values  # y-coordinate
        else:
            x = np.array([])
            y = np.array([])
            
        # Since the image is 2D after projection, z can be set to 0
        z = np.zeros_like(x)
        
        # Sigma-based cluster classification for 2D detection:
        # TrackPy's 'size' column represents the spatial extent (sigma) of each spot.
        # A cluster should be identified by its larger sigma (wider profile), NOT by intensity.
        # Physical basis: multiple overlapping spots create a wider Gaussian profile.
        if 'size' in f.columns and len(f) > 0:
            sizes = f['size'].values  # TrackPy's size = spatial extent (sigma-like)
            
            # Calculate reference size (single spot reference)
            # Use median of lower 50% to avoid skewing by clusters
            sorted_sizes = np.sort(sizes)
            num_lower = max(1, len(sorted_sizes) // 2)
            reference_size = np.median(sorted_sizes[:num_lower])
            
            if reference_size <= 0:
                reference_size = np.median(sizes)  # Fallback to standard median
            
            if reference_size > 0:
                # Threshold: spots with size > 1.5x reference are likely clusters
                sigma_threshold_ratio = 1.5
                
                # Estimate cluster size from area ratio (size^2)
                # size = 1 for ratio <= 1.5, then scales with area
                size_ratio = sizes / reference_size
                # Only classify as cluster if size_ratio > threshold
                estimated_size = np.where(
                    size_ratio > sigma_threshold_ratio,
                    np.maximum(2, np.round((size_ratio) ** 2)),  # Area scales with sigma^2
                    1  # Single spot
                ).astype(int)
                size = estimated_size
            else:
                size = np.ones_like(x, dtype=int)
        else:
            # Fallback if no size column or no spots
            size = np.ones_like(x, dtype=int)

        clusters_and_spots = np.column_stack((z, y, x, size)) if len(x) > 0 else np.empty((0, 4))
       
        return clusters_and_spots, rna_filtered, threshold


class BigFISH():
    """Detect spots in microscopy images using Big-FISH library.
    
    Uses LoG filtering and DBSCAN clustering for 3D spot detection.
    See https://big-fish.readthedocs.io for full documentation.
    Copyright © 2020, Arthur Imbert (BSD 3-Clause License).
    
    Args:
        image: Image array [Z, Y, X, C] or [Y, X, C].
        channels_spots: Channel index containing spot signal.
        voxel_size_z: Z voxel size in nanometers. Defaults to 300.
        voxel_size_yx: XY voxel size in nanometers. Defaults to 103.
        cluster_radius_nm: Max distance for DBSCAN clustering in nm. Defaults to 350.
        yx_spot_size_in_px: Expected XY spot size in pixels. Defaults to 5.
        z_spot_size_in_px: Expected Z spot size in pixels. Defaults to 2.
        show_plot: Display detection plots. Defaults to False.
        image_name: Base name for saving images. Defaults to None.
        save_all_images: Save all z-plane plots. Defaults to False.
        display_spots_on_multiple_z_planes: Show spots on adjacent Z. Defaults to False.
        use_log_filter_for_spot_detection: Apply LoG filter. Defaults to True.
        threshold_for_spot_detection: Detection threshold. If None, uses auto. Defaults to None.
        save_files: Save output files. Defaults to False.
        decompose_alpha: Dense region decomposition alpha. Defaults to 0.3.
        decompose_beta: Dense region decomposition beta. Defaults to 2.
        decompose_gamma: Dense region decomposition gamma. Defaults to 5.
        decompose_dense_regions: Enable dense region decomposition. Defaults to False.
        min_spots_per_cluster: DBSCAN minimum spots to form a cluster. Defaults to 2.
    
    Note:
        Returns raw coordinates; spot_type column is assigned by SpotDetection.
    """
    
    def __init__(self,image, channels_spots , voxel_size_z = 300,voxel_size_yx = 103, cluster_radius_nm = 350,yx_spot_size_in_px=5, z_spot_size_in_px=2, show_plot =False,image_name=None,save_all_images=False,display_spots_on_multiple_z_planes=False,use_log_filter_for_spot_detection=True,threshold_for_spot_detection=None,save_files=False, decompose_alpha=0.3, decompose_beta=2, decompose_gamma=5, decompose_dense_regions=False, min_spots_per_cluster=2, reference_threshold=None, mask=None):
        image = _sanitize_spot_detection_image(image)
        if len(image.shape)<4:
            image= np.expand_dims(image,axis =0)
        self.image = image
        self.channels_spots = channels_spots
        self.voxel_size_z = voxel_size_z
        self.voxel_size_yx = voxel_size_yx
        self.yx_spot_size_in_px = yx_spot_size_in_px
        self.z_spot_size_in_px = z_spot_size_in_px
        self.cluster_radius_nm = cluster_radius_nm
        self.show_plot = show_plot
        self.image_name=image_name
        self.save_all_images = save_all_images                                  # Displays all the z-planes
        self.display_spots_on_multiple_z_planes = display_spots_on_multiple_z_planes  # Displays the ith-z_plane and the detected spots in the planes ith-z_plane+1 and ith-z_plane
        self.use_log_filter_for_spot_detection =use_log_filter_for_spot_detection
        self.threshold_for_spot_detection=threshold_for_spot_detection
        # OPTIMIZATION: Default to False for speed
        self.decompose_dense_regions = decompose_dense_regions 
        self.save_files = save_files
        self.neighborhood_min_spots_for_cluster = min_spots_per_cluster
        # Configurable decompose_dense parameters
        self.decompose_alpha = decompose_alpha  # impacts number of spots per candidate region (lower = more spots)
        self.decompose_beta = decompose_beta    # impacts number of candidate regions (higher = more regions)
        self.decompose_gamma = decompose_gamma  # filtering step to denoise
        self.reference_threshold = reference_threshold
        self.mask = mask

    def detect(self):
        """Run Big-FISH spot detection with optional dense region decomposition.
        
        Returns:
            tuple: (clusters_and_spots, rna_filtered, threshold)
                - clusters_and_spots: np.ndarray [N, 4] with columns (z, y, x, cluster_size).
                - rna_filtered: LoG-filtered image [Z, Y, X].
                - threshold: Detection threshold used.
        """
        # Setting the colormap
        if self.show_plot or self.save_files:
            mpl.rc('image', cmap='viridis')
        rna=self.image[:,:,:,self.channels_spots] # [Z,Y,X]
        
        # Calculating Sigma with  the parameters for the PSF.
        spot_radius_px = detection.get_object_radius_pixel(
                        voxel_size_nm=(self.voxel_size_z, self.voxel_size_yx, self.voxel_size_yx), 
                        object_radius_nm=(self.voxel_size_z*(self.z_spot_size_in_px//2), self.voxel_size_yx*(self.yx_spot_size_in_px//2) , self.voxel_size_yx*(self.yx_spot_size_in_px//2)), ndim=3)     
        sigma = spot_radius_px
        spot_radius_nm =detection.get_object_radius_nm(voxel_size_nm=(self.voxel_size_z, self.voxel_size_yx, self.voxel_size_yx), 
                                                       object_radius_px=spot_radius_px, 
                                                       ndim=3)
        ## SPOT DETECTION
        if self.use_log_filter_for_spot_detection== True:
            try:
                rna_filtered = stack.log_filter(rna, sigma) # LoG filter
            except ValueError as exc:
                if self.reference_threshold is not None:
                    raise ValueError(
                        f"LoG filter failed while a LoG-space reference_threshold={self.reference_threshold!r} was supplied: {exc}"
                    ) from exc
                logging.warning('Error during the log filter calculation, try using larger parameters values for the psf')
                rna_filtered = stack.remove_background_gaussian(rna, sigma)
        else:
            rna_filtered = stack.remove_background_gaussian(rna, sigma)
        
        # Automatic local maximum detection
        mask = detection.local_maximum_detection(rna_filtered, min_distance=sigma)
        
        # Threshold determination
        # Fixed threshold mode: use pre-computed reference threshold directly
        # (bypasses per-frame background re-estimation for decreasing-signal experiments)
        if self.reference_threshold is not None:
            threshold = float(self.reference_threshold)
        elif self.threshold_for_spot_detection is not None and (
            float(self.threshold_for_spot_detection) > 0 or np.any(rna < 0)
        ):
            rna_2d = np.max(rna, axis=0) if rna.ndim >= 3 else rna
            bg_raw = AutoThreshold.estimate_background_raw(rna_2d, mask=self.mask)
            gain = AutoThreshold.compute_psf_gain(
                sigma, diameter=self.yx_spot_size_in_px, is_3d=True, image_dtype=rna.dtype,
                z_planes=int(rna.shape[0]),
            )
            threshold = gain * max(0.0, float(self.threshold_for_spot_detection) - bg_raw)
        else:
            auto = AutoThreshold(
                rna,
                voxel_size_yx=self.voxel_size_yx,
                voxel_size_z=self.voxel_size_z,
                yx_spot_size_in_px=self.yx_spot_size_in_px,
                z_spot_size_in_px=self.z_spot_size_in_px,
                use_3d=True,
                mask=self.mask,
            )
            auto.calculate()
            threshold = (
                float(auto.optimal_threshold)
                if auto.optimal_threshold is not None
                else float(detection.automated_threshold_setting(rna_filtered, mask))
            )
        
        # Ensure threshold is not negative (LoG can produce negative values)
        threshold = max(0, threshold)
        
        spots, _ = detection.spots_thresholding(rna_filtered, mask, threshold, remove_duplicate=True)
        
        # Decomposing dense regions
        if self.decompose_dense_regions == True and len(spots) > 0:
            try:
                spots_post_decomposition, _, _ = detection.decompose_dense(
                    image=rna, 
                    spots=spots, 
                    voxel_size=(self.voxel_size_z, self.voxel_size_yx, self.voxel_size_yx), 
                    spot_radius=spot_radius_nm,
                    alpha=self.decompose_alpha,
                    beta=self.decompose_beta,
                    gamma=self.decompose_gamma)
            except Exception:
                # decompose_dense failed - keep original spots
                spots_post_decomposition = spots
        else:
            spots_post_decomposition = spots
            
        # Handle empty spots array
        if len(spots_post_decomposition) == 0:
            clusters_and_spots = np.zeros((0, 4), dtype=np.float64)
            return clusters_and_spots, rna_filtered, threshold
            
        ### CLUSTER DETECTION
        # clusters_and_spots_big_fish: Array with shape (nb_spots, 4). [z, y, x, cluster_id] where cluster_id=-1 for isolated spots
        # clusters: Array with shape (nb_clusters, 5). [z_centroid, y_centroid, x_centroid, nb_spots, cluster_id]
        spots_post_decomposition = spots_post_decomposition.astype(np.float64)

        clusters_and_spots_big_fish, clusters = detection.detect_clusters(
            spots_post_decomposition, 
            voxel_size=(self.voxel_size_z, self.voxel_size_yx, self.voxel_size_yx),
            radius=self.cluster_radius_nm,
            nb_min_spots=self.neighborhood_min_spots_for_cluster)
        
        # Select isolated spots (cluster_id < 0) and set cluster_size to 1
        spots_no_clusters = clusters_and_spots_big_fish[clusters_and_spots_big_fish[:,-1] < 0].copy()
        if len(spots_no_clusters) > 0:
            spots_no_clusters[:,-1] = 1  # Replace cluster_id with cluster_size=1
        
        # Select cluster centroids with cluster_size > 1
        clusters_no_spots = clusters[clusters[:,-2] > 1]
        clusters_no_spots = clusters_no_spots[:,0:-1]  # Remove cluster_id, keep [z, y, x, nb_spots]
        
        # Concatenate isolated spots and cluster centroids
        if len(spots_no_clusters) > 0 and len(clusters_no_spots) > 0:
            clusters_and_spots = np.concatenate((spots_no_clusters, clusters_no_spots), axis=0)
        elif len(spots_no_clusters) > 0:
            clusters_and_spots = spots_no_clusters
        elif len(clusters_no_spots) > 0:
            clusters_and_spots = clusters_no_spots
        else:
            clusters_and_spots = np.zeros((0, 4), dtype=np.float64)
        
        # Note: For 3D detection, we trust Big-FISH's geometric cluster detection
        # (DBSCAN-based) which uses spatial proximity. No additional sigma-based
        # classification is applied here.
        
        ## PLOTTING
        # OPTIMIZATION: Only plot if explicitly requested
        if self.save_files == True:
            bf_plot = _get_bigfish_plot()
            try:
                if not(self.image_name is None):
                    path_output_elbow= str(self.image_name) +'__elbow_'+ '_ch_' + str(self.channels_spots) + '.png'
                    bf_plot.plot_elbow(rna, 
                                    voxel_size=(self.voxel_size_z, self.voxel_size_yx,self.voxel_size_yx), 
                                    spot_radius= spot_radius_nm,
                                    path_output = path_output_elbow, show=bool(self.show_plot) )
                    if self.show_plot ==True:
                        plt.show()
                    else:
                        plt.close()
            except Exception:
                logging.debug('not showing elbow plot')
            
            central_slice = rna.shape[0]//2
            if self.save_all_images:
                range_plot_images = range(0, rna.shape[0])
            else:
                range_plot_images = range(central_slice,central_slice+1)      
            
            for i in range_plot_images:
                if (i==central_slice) and (self.show_plot ==True):
                    logging.debug('Z-Slice: %s', i)
                image_2D = rna_filtered[i,:,:]
                if i > 1 and i<rna.shape[0]-1:
                    if self.display_spots_on_multiple_z_planes == True:
                        # Displays the ith-z_plane and the detected spots in the planes ith-z_plane+1 and ith-z_plane-1
                        clusters_and_spots_z = clusters_and_spots[(clusters_and_spots[:,0]>=i-1) & (clusters_and_spots[:,0]<=i+2) ] 
                    else:
                        clusters_and_spots_z = clusters_and_spots[clusters_and_spots[:,0]==i]
                else:
                    clusters_and_spots_z = clusters_and_spots[clusters_and_spots[:,0]==i]
                if self.save_all_images:
                    path_output= str(self.image_name) + '_ch_' + str(self.channels_spots) +'_slice_'+ str(i) +'.png'
                else:
                    path_output= str(self.image_name) + '_ch_' + str(self.channels_spots) +'.png'
                if not(self.image_name is None) and (i==central_slice) and (self.show_plot ==True): # saving only the central slice
                    show_figure_in_cli = True
                else:
                    show_figure_in_cli = False                
                if not(self.image_name is None):
                    try:
                        # spots_to_plot are clusters where clusters_to_plot[3]< 2
                        spots_to_plot = clusters_and_spots_z[clusters_and_spots_z[:,3]<=1]
                        clusters_to_plot = clusters_and_spots_z[clusters_and_spots_z[:,3]>1]
                        bf_plot.plot_detection(image_2D, 
                                        spots=[spots_to_plot[:, :3], clusters_to_plot[:, :3]], 
                                        shape=["circle", "polygon"], 
                                        radius=[3, 6], 
                                        color=["orangered", "blue"],
                                        linewidth=[1, 1], 
                                        fill=[False, False], 
                                        framesize=(12, 7), 
                                        contrast=True,
                                        rescale=True,
                                        show=show_figure_in_cli,
                                        path_output = path_output)
                    except Exception as exc:
                        logging.debug("BigFISH plot_detection failed: %s", exc)
                    if self.show_plot ==True:
                        plt.show()
                    else:
                        plt.close()
                del clusters_and_spots_z
        return clusters_and_spots, rna_filtered, threshold


class SpotDetection():
    """Multi-channel spot detection orchestrator using BigFISH or TrackPy.
    
    Coordinates spot detection across multiple channels, integrates with
    cell masks, and produces a DataFrame with spot locations, intensities,
    and cellular localization.
    
    Args:
        image: Image array [Z, Y, X, C] or [Y, X, C].
        channels_spots: Channel index or list of indices for spot detection.
        channels_cytosol: List of channel indices for cytosol visualization.
        channels_nucleus: List of channel indices for nucleus visualization.
        cluster_radius_nm: DBSCAN cluster radius in nm. Defaults to 500.
        masks_complete_cells: Labeled mask [Y, X] where 0=background, N=cell ID.
        masks_nuclei: Labeled nucleus mask [Y, X].
        masks_cytosol_no_nuclei: Labeled cytosol mask (excluding nucleus) [Y, X].
        dataframe: Existing DataFrame to append to. Defaults to None.
        image_counter: Image counter for multi-image processing. Defaults to 0.
        list_voxels: [voxel_z_nm, voxel_yx_nm]. Defaults to [500, 160].
        show_plot: Display detection plots. Defaults to True.
        image_name: Base name for saving images. Defaults to None.
        save_all_images: Save plots for all z-slices. Defaults to True.
        display_spots_on_multiple_z_planes: Show spots on adjacent Z. Defaults to False.
        use_log_filter_for_spot_detection: Apply LoG filter. Defaults to True.
        threshold_for_spot_detection: Detection threshold(s). Defaults to None (auto).
        save_files: Save output files. Defaults to True.
        yx_spot_size_in_px: Expected XY spot size in pixels.
        z_spot_size_in_px: Expected Z spot size in pixels.
        use_trackpy: Use TrackPy instead of BigFISH. Defaults to False.
        use_maximum_projection: Use 2D max-projection. Defaults to False.
        calculate_intensity: Calculate spot intensities. Defaults to True.
        use_fixed_size_for_intensity_calculation: Use fixed spot size. Defaults to True.
        fast_gaussian_fit: Use moment-based PSF estimation. Defaults to False.
        snr_method: SNR calculation method ('disk_doughnut' or 'peak'). Defaults to 'disk_doughnut'.
    
    Note:
        The spot_type column contains the actual imaging channel number
        (not an index). E.g., if channels_spots=[2,1], spots from channel 2
        will have spot_type=2.
    """
    
    def __init__(self,image,  channels_spots ,channels_cytosol,channels_nucleus, cluster_radius_nm=500,masks_complete_cells = None, masks_nuclei  = None, masks_cytosol_no_nuclei = None,
                dataframe=None, image_counter=0, list_voxels=None, show_plot=True,image_name=None,save_all_images=True,display_spots_on_multiple_z_planes=False,
                use_log_filter_for_spot_detection=True,threshold_for_spot_detection=None,save_files=True,yx_spot_size_in_px=None, z_spot_size_in_px=None, 
                use_trackpy=False,use_maximum_projection=False,calculate_intensity=True,use_fixed_size_for_intensity_calculation=True, fast_gaussian_fit=False, reference_threshold=None, snr_method='disk_doughnut',
                decompose_dense_regions=False, decompose_alpha=0.3, decompose_beta=2, decompose_gamma=5, min_spots_per_cluster=2):
        yx_spot_size_in_px = 5 if yx_spot_size_in_px is None else yx_spot_size_in_px
        z_spot_size_in_px = 2 if z_spot_size_in_px is None else z_spot_size_in_px
        list_voxels = _validate_list_voxels(list_voxels, use_maximum_projection, default_voxels=[500, 160])
        if len(image.shape)<4:
            image= np.expand_dims(image,axis =0)
        # calculate the maximum projection of the axis 0 keeping the same dimensions.
        if use_maximum_projection == True:
            image = np.max(image, axis=0, keepdims=True)
        self.image = image
        self.number_color_channels = image.shape[-1]
        self.channels_cytosol=channels_cytosol
        self.channels_nucleus=channels_nucleus
        self.snr_method = snr_method
        self._empty_input_mask = False
        if masks_complete_cells is None and masks_nuclei is None:
            masks_complete_cells = np.ones(self.image.shape[1:3], dtype=np.uint8)
        elif (
            (masks_complete_cells is not None and (np.asarray(masks_complete_cells).size == 0 or np.max(masks_complete_cells) == 0))
            and (masks_nuclei is None or np.asarray(masks_nuclei).size == 0 or np.max(masks_nuclei) == 0)
        ):
            self._empty_input_mask = True
        
        
        # Store 2D labeled masks directly when provided (avoids materializing 3*N_cells FOV arrays)
        self._masks_complete_cells_2d = None
        self._masks_nuclei_2d = None
        self._masks_cytosol_no_nuclei_2d = None
        if not (masks_complete_cells is None):
            if isinstance(masks_complete_cells, list):
                self.list_masks_complete_cells = masks_complete_cells
            else:
                self._masks_complete_cells_2d = np.asarray(masks_complete_cells)
                self.list_masks_complete_cells = None
        elif (masks_complete_cells is None) and not (masks_nuclei is None):
            if isinstance(masks_nuclei, list):
                self.list_masks_complete_cells = masks_nuclei
            else:
                self._masks_complete_cells_2d = np.asarray(masks_nuclei)
                self.list_masks_complete_cells = None
        else:
            self.list_masks_complete_cells = None

        if not (masks_nuclei is None):
            if isinstance(masks_nuclei, list):
                self.list_masks_nuclei = masks_nuclei
            else:
                self._masks_nuclei_2d = np.asarray(masks_nuclei)
                self.list_masks_nuclei = None
        else:
            self.list_masks_nuclei = None

        if not (masks_complete_cells is None) and not (masks_nuclei is None) and masks_cytosol_no_nuclei is not None:
            if isinstance(masks_cytosol_no_nuclei, list):
                self.list_masks_cytosol_no_nuclei = masks_cytosol_no_nuclei
            else:
                self._masks_cytosol_no_nuclei_2d = np.asarray(masks_cytosol_no_nuclei)
                self.list_masks_cytosol_no_nuclei = None
        else:
            self.list_masks_cytosol_no_nuclei = None
        
        self.dataframe = dataframe
        self.image_counter = image_counter
        self.show_plot = show_plot
        self.list_voxels = list_voxels  
        # converting spot channels to a list
        self.channels_spots = channels_spots
        if not (type(channels_spots) is list):
            self.list_channels_spots = [channels_spots]
        else:
            self.list_channels_spots = channels_spots
        # spot properties
        self.cluster_radius_nm = cluster_radius_nm
        self.yx_spot_size_in_px =yx_spot_size_in_px
        self.z_spot_size_in_px = z_spot_size_in_px
        self.image_name = image_name
        self.save_all_images = save_all_images                                  # Displays all the z-planes
        self.display_spots_on_multiple_z_planes = display_spots_on_multiple_z_planes  # Displays the ith-z_plane and the detected spots in the planes ith-z_plane+1 and ith-z_plane
        self.use_log_filter_for_spot_detection =use_log_filter_for_spot_detection
        # Normalize thresholds to one value per spot channel.
        n_spot_channels = len(self.list_channels_spots)
        self.threshold_for_spot_detection = _normalize_channel_thresholds(
            threshold_for_spot_detection, n_spot_channels
        )
        self.save_files = save_files
        self.MINIMUM_SPOT_SIZE_IN_PX = 3
        self.use_maximum_projection = use_maximum_projection
        self.spot_radius_px = detection.get_object_radius_pixel(
                voxel_size_nm=(list_voxels[0], list_voxels[1], list_voxels[1]),
                object_radius_nm=(list_voxels[0]*(z_spot_size_in_px//2), list_voxels[1]*(yx_spot_size_in_px//2), list_voxels[1]*(yx_spot_size_in_px//2)), ndim=3)
        self.calculate_intensity =calculate_intensity
        self.use_fixed_size_for_intensity_calculation = use_fixed_size_for_intensity_calculation
        self.fast_gaussian_fit = fast_gaussian_fit
        self.reference_threshold = reference_threshold
        self._threshold_mask = (
            masks_complete_cells if masks_complete_cells is not None else masks_nuclei
        )
        self.reference_thresholds = _normalize_channel_thresholds(
            reference_threshold, n_spot_channels
        )
        # Cluster decomposition / stringency (forwarded to BigFISH only)
        self.decompose_dense_regions = decompose_dense_regions
        self.decompose_alpha = decompose_alpha
        self.decompose_beta = decompose_beta
        self.decompose_gamma = decompose_gamma
        self.min_spots_per_cluster = min_spots_per_cluster

    def get_dataframe(self):
        if getattr(self, '_empty_input_mask', False):
            base_cols = [
                'image_id', 'cell_id', 'spot_id', 'nuc_loc_y', 'nuc_loc_x',
                'cyto_loc_y', 'cyto_loc_x', 'nuc_area_px', 'cyto_area_px',
                'cell_area_px', 'z', 'y', 'x', 'is_nuc', 'is_cluster',
                'cluster_size', 'spot_type', 'is_cell_fragmented',
            ]
            empty_df = pd.DataFrame(columns=base_cols)
            return empty_df, [], [None] * len(self.list_channels_spots)
        list_images = []
        list_thresholds_spot_detection = []
        no_int_dfs = []
        if not self.calculate_intensity and self.dataframe is not None and not self.dataframe.empty:
            no_int_dfs.append(self.dataframe)
        for i in range(0,len(self.list_channels_spots)):
            if (i ==0):
                df_detected_spots = self.dataframe 
                reset_cell_counter = False
            if self.use_maximum_projection == True:
                # ensure that the image is a 2D image
                #print('Using trackpy for spot detection')
                clusters_and_spots, image_filtered, threshold = TrackPyDetection(self.image, 
                                                                                self.list_channels_spots[i],
                                                                                voxel_size_yx = self.list_voxels[1], 
                                                                                yx_spot_size_in_px=self.yx_spot_size_in_px, 
                                                                                show_plot=self.show_plot,
                                                                                image_name=self.image_name,
                                                                                save_all_images=self.save_all_images,
                                                                                display_spots_on_multiple_z_planes=self.display_spots_on_multiple_z_planes, 
                                                                                spot_diameter=self.yx_spot_size_in_px,
                                                                                threshold_for_spot_detection=self.threshold_for_spot_detection[i],save_files=self.save_files,
                                                                                reference_threshold=self.reference_thresholds[i],
                                                                                mask=self._threshold_mask).detect()
            else:
                #print('Using BigFISH for spot detection')
                clusters_and_spots, image_filtered, threshold = BigFISH(self.image, 
                                                                        self.list_channels_spots[i], 
                                                                        voxel_size_z = self.list_voxels[0],
                                                                        voxel_size_yx = self.list_voxels[1],
                                                                        cluster_radius_nm=self.cluster_radius_nm, 
                                                                        show_plot=self.show_plot,image_name=self.image_name,
                                                                        yx_spot_size_in_px=self.yx_spot_size_in_px, 
                                                                        z_spot_size_in_px=self.z_spot_size_in_px, 
                                                                        save_all_images=self.save_all_images,
                                                                        display_spots_on_multiple_z_planes=self.display_spots_on_multiple_z_planes,
                                                                        use_log_filter_for_spot_detection =self.use_log_filter_for_spot_detection,
                                                                        threshold_for_spot_detection=self.threshold_for_spot_detection[i],save_files=self.save_files,
                                                                        reference_threshold=self.reference_thresholds[i],
                                                                        mask=self._threshold_mask,
                                                                        decompose_dense_regions=self.decompose_dense_regions,
                                                                        decompose_alpha=self.decompose_alpha,
                                                                        decompose_beta=self.decompose_beta,
                                                                        decompose_gamma=self.decompose_gamma,
                                                                        min_spots_per_cluster=self.min_spots_per_cluster).detect()
            list_thresholds_spot_detection.append(threshold)
            # converting the psf to pixles
            spot_diameter_for_intensity_px = int(np.max((self.spot_radius_px[1]*2, self.MINIMUM_SPOT_SIZE_IN_PX)))
            
            if self.calculate_intensity:
                # Use actual channel number for spot_type (not index)
                actual_channel = self.list_channels_spots[i]
                arg_complete = self._masks_complete_cells_2d if self._masks_complete_cells_2d is not None else self.list_masks_complete_cells
                arg_nuclei = self._masks_nuclei_2d if self._masks_nuclei_2d is not None else self.list_masks_nuclei
                arg_cyto_no_nuc = self._masks_cytosol_no_nuclei_2d if self._masks_cytosol_no_nuclei_2d is not None else self.list_masks_cytosol_no_nuclei
                df_detected_spots = DataProcessing(clusters_and_spots, self.image, arg_complete, arg_nuclei, arg_cyto_no_nuc, self.channels_cytosol,self.channels_nucleus,
                                            yx_spot_size_in_px=spot_diameter_for_intensity_px, dataframe =df_detected_spots,reset_cell_counter=reset_cell_counter,image_counter = self.image_counter ,spot_type=actual_channel,use_fixed_size_for_intensity_calculation=self.use_fixed_size_for_intensity_calculation,
                                            number_color_channels=self.number_color_channels, use_maximum_projection=self.use_maximum_projection, fast_gaussian_fit=self.fast_gaussian_fit, snr_method=self.snr_method ).get_dataframe()
            else:
                # If intensity calculation is skipped, only append spot locations
                df_detected_spots = pd.DataFrame(clusters_and_spots, columns=['z', 'y', 'x', 'cluster_size'])
                df_detected_spots['image_id'] = self.image_counter
                # Use actual channel number for spot_type (not index)
                df_detected_spots['spot_type'] = self.list_channels_spots[i]
                # Filter per cell mask using the exact same 7px border + 2px cell-edge rule as DataProcessing
                use_nuc_only = (
                    self.channels_cytosol in (None, [None])
                    and self.channels_nucleus not in (None, [None])
                    and (self._masks_nuclei_2d is not None or (self.list_masks_nuclei is not None and len(self.list_masks_nuclei) > 0))
                )
                active_2d = self._masks_nuclei_2d if use_nuc_only else self._masks_complete_cells_2d
                active_list = self.list_masks_nuclei if use_nuc_only else self.list_masks_complete_cells
                if active_2d is not None and len(df_detected_spots) > 0:
                    util = Utilities()
                    keep_any = np.zeros(len(df_detected_spots), dtype=bool)
                    m_arr = np.asarray(active_2d)
                    if m_arr.ndim == 2:
                        h, w = m_arr.shape
                        label_arr = m_arr.astype(np.uint8, copy=False) if m_arr.dtype == np.bool_ else m_arr
                        objs = ndimage.find_objects(label_arr)
                        pad = 10
                        ys_all = np.round(df_detected_spots['y'].values).astype(int)
                        xs_all = np.round(df_detected_spots['x'].values).astype(int)
                        for lbl, sl in enumerate(objs, start=1):
                            if sl is None:
                                continue
                            y0 = max(0, sl[0].start - pad)
                            y1 = min(h, sl[0].stop + pad)
                            x0 = max(0, sl[1].start - pad)
                            x1 = min(w, sl[1].stop + pad)
                            crop_m = (m_arr[y0:y1, x0:x1] == lbl).astype(np.uint8)
                            # Apply 7px global image border zeroing
                            if y0 < 7:
                                crop_m[:7 - y0, :] = 0
                            if y1 > h - 7:
                                crop_m[h - 7 - y0:, :] = 0
                            if x0 < 7:
                                crop_m[:, :7 - x0] = 0
                            if x1 > w - 7:
                                crop_m[:, w - 7 - x0:] = 0
                            in_box = (ys_all >= y0) & (ys_all < y1) & (xs_all >= x0) & (xs_all < x1)
                            if not np.any(in_box):
                                continue
                            dist_crop = distance_transform_edt(crop_m)
                            yb = ys_all[in_box] - y0
                            xb = xs_all[in_box] - x0
                            keep_any[in_box] |= (crop_m[yb, xb] > 0) & (dist_crop[yb, xb] > 2)
                    else:
                        for cell_mask in util.separate_masks(m_arr):
                            if cell_mask is None:
                                continue
                            df_cell = util.spots_in_mask(
                                df_detected_spots, cell_mask, edge_exclusion_px=2, border_zero_px=7
                            )
                            keep_any |= df_cell['In Mask'].to_numpy(dtype=bool)
                    df_detected_spots = df_detected_spots[keep_any].copy()
                elif active_list is not None and len(active_list) > 0 and len(df_detected_spots) > 0:
                    util = Utilities()
                    keep_any = np.zeros(len(df_detected_spots), dtype=bool)
                    for cell_mask in active_list:
                        if cell_mask is None:
                            continue
                        df_cell = util.spots_in_mask(
                            df_detected_spots, cell_mask, edge_exclusion_px=2, border_zero_px=7
                        )
                        keep_any |= df_cell['In Mask'].to_numpy(dtype=bool)
                    df_detected_spots = df_detected_spots[keep_any].copy()
                no_int_dfs.append(df_detected_spots)
            # reset counter for image and cell number
            reset_cell_counter = True
            list_images.append(image_filtered)
            # exclude explicit -1 sentinel rows while preserving valid row-0/col-0 spots
            sentinel_mask = ~((df_detected_spots['y'] == -1) & (df_detected_spots['x'] == -1))
            if 'spot_id' in df_detected_spots.columns:
                sentinel_mask &= df_detected_spots['spot_id'] != -1
            df_detected_spots = df_detected_spots[sentinel_mask]
        if not self.calculate_intensity:
            if no_int_dfs:
                df_detected_spots = pd.concat(no_int_dfs, ignore_index=True)
                sentinel_mask = ~((df_detected_spots['y'] == -1) & (df_detected_spots['x'] == -1))
                if 'spot_id' in df_detected_spots.columns:
                    sentinel_mask &= df_detected_spots['spot_id'] != -1
                df_detected_spots = df_detected_spots[sentinel_mask]
            else:
                df_detected_spots = pd.DataFrame(columns=['z', 'y', 'x', 'cluster_size', 'image_id', 'spot_type'])
        return df_detected_spots, list_images, list_thresholds_spot_detection


class Intensity():
    """Calculate spot intensities using disk-doughnut background subtraction.
    
    Measures spot intensity with local background correction, PSF fitting,
    and signal-to-noise ratio calculation for each spot across all channels.
    
    Args:
        original_image: Image array with shape [Z, Y, X, C].
        spot_size: Diameter in pixels for intensity measurement. Defaults to 5.
            Can be int (same for all) or array of ints (per-spot).
        array_spot_location_z_y_x: Spot coordinates as [N, 3] array with (z, y, x).
        use_max_projection: Use Z max-projection instead of exact Z slice. Defaults to False.
        optimize_spot_size: Search for optimal spot size (5-11 px). Slower. Defaults to False.
        allow_subpixel_repositioning: Search ±2px for better center. Defaults to False.
        fast_gaussian_fit: Use moment-based (fast) vs full Gaussian fit. Defaults to False.
        snr_method: Method for calculating signal-to-noise ratio. Options:
            - 'disk_doughnut' (default): Uses mean disk intensity as signal instead of peak value.
              Calculates SNR as: (mean_disk - mean_bg) / std_bg.
              More robust when data is very noisy or spots are dim.
            - 'peak': Uses the maximum pixel value in the spot region as signal.
              This is the standard definition of SNR: (max_spot - mean_bg) / std_bg.
    
    Attributes:
        number_spots: Number of spots to measure.
        number_channels: Number of imaging channels.
    """
    
    def __init__(self, original_image, spot_size=5, array_spot_location_z_y_x=None, 
                 use_max_projection=False, optimize_spot_size=False, allow_subpixel_repositioning=False,
                 fast_gaussian_fit=False, snr_method='disk_doughnut'):
        self.original_image = original_image
        if array_spot_location_z_y_x is None:
            self.array_spot_location_z_y_x = np.array([[0, 0, 0]])
        else:
            self.array_spot_location_z_y_x = array_spot_location_z_y_x
        self.number_spots = self.array_spot_location_z_y_x.shape[0]
        self.number_channels = original_image.shape[-1]
        self.PIXELS_AROUND_SPOT = 3
        self.MAXIMUM_SPOT_SIZE = 11
        if isinstance(spot_size, (int, np.integer)):
            self.spot_size = np.full(self.number_spots, spot_size, dtype=int) 
        else:
            self.spot_size = np.array(spot_size, dtype=int) 
        self.use_maximum_projection = use_max_projection
        self.optimize_spot_size = optimize_spot_size
        self.allow_subpixel_repositioning = allow_subpixel_repositioning
        self.fast_gaussian_fit = fast_gaussian_fit
        self.snr_method = snr_method

    def two_dimensional_gaussian(self, xy, amplitude, x0, y0, sigma_x, sigma_y, offset):
        """Evaluate 2D Gaussian at given coordinates."""
        (x, y) = xy
        g = offset + amplitude * np.exp(
            -(((x - x0) ** 2) / (2 * sigma_x**2) + ((y - y0) ** 2) / (2 * sigma_y**2))
        )
        return g.ravel()

    def fit_2D_gaussian(self, data):
        y_size, x_size = data.shape
        x = np.linspace(0, x_size - 1, x_size)
        y = np.linspace(0, y_size - 1, y_size)
        x, y = np.meshgrid(x, y)

        data = np.asarray(data, dtype=np.float64)
        if not np.all(np.isfinite(data)):
            finite_vals = data[np.isfinite(data)]
            if finite_vals.size == 0:
                return None, np.inf
            data = np.where(np.isfinite(data), data, float(np.median(finite_vals)))
        offset_guess = float(np.percentile(data, 5))
        data_pos = np.maximum(data - offset_guess, 0.0)
        total_intensity = float(data_pos.sum()) + 1e-12
        x_center = (np.arange(x_size) * data_pos.sum(axis=0)).sum() / total_intensity
        y_center = (np.arange(y_size) * data_pos.sum(axis=1)).sum() / total_intensity
        amplitude_guess = max(float(np.percentile(data, 95)) - offset_guess, 1e-6)
        sigma_x_guess = float(np.sqrt(max(0.0, np.sum(((np.arange(x_size) - x_center) ** 2) * data_pos.sum(axis=0)) / total_intensity)))
        sigma_y_guess = float(np.sqrt(max(0.0, np.sum(((np.arange(y_size) - y_center) ** 2) * data_pos.sum(axis=1)) / total_intensity)))
        sigma_x_guess = float(np.clip(sigma_x_guess, 0.8, max(x_size, y_size)))
        sigma_y_guess = float(np.clip(sigma_y_guess, 0.8, max(x_size, y_size)))
        x_center = float(np.clip(x_center, 0.0, max(0, x_size - 1)))
        y_center = float(np.clip(y_center, 0.0, max(0, y_size - 1)))
        initial_guess = (amplitude_guess, x_center, y_center, sigma_x_guess, sigma_y_guess, offset_guess)
        # Lower bound for sigma set to 0.8 pixels to match fast moment-based path
        # and prevent unrealistically small sub-pixel PSF estimates
        d_min = float(data.min())
        d_max = float(data.max())
        off_lo = d_min - max(abs(d_min), 1e-6)
        off_hi = d_max + max(abs(d_max), 1e-6)
        bounds = (
            [0, 0, 0, 0.8, 0.8, off_lo],
            [amplitude_guess * 5.0, max(x_size - 1, 1e-6), max(y_size - 1, 1e-6), max(x_size, y_size), max(x_size, y_size), off_hi]
        )
        try:
            popt, _ = curve_fit(
                self.two_dimensional_gaussian,
                (x, y),
                data.ravel(),
                p0=initial_guess,
                bounds=bounds
            )
            amplitude, x_pos, y_pos, sigma_x, sigma_y, offset = popt
            if amplitude <= 0 or sigma_x <= 0 or sigma_y <= 0:
                return None, np.inf
            fitted_data = self.two_dimensional_gaussian((x, y), *popt).reshape(data.shape)
            residuals = data - fitted_data
            ss_res = np.sum(residuals**2)
            return {
                'amplitude': amplitude,
                'x_position': x_pos,
                'y_position': y_pos,
                'sigma_x': abs(sigma_x),
                'sigma_y': abs(sigma_y),
                'offset': offset,
            }, ss_res
        except (RuntimeError, ValueError):
            return None, np.inf

    def optimize_spot_size_method(self, frame_data, x_pos, y_pos):
        best_fit = None
        best_residual = np.inf
        best_spot_size = None
        for spot_size in range(5, self.MAXIMUM_SPOT_SIZE + 1, 2):
            half = spot_size // 2
            y_min = max(y_pos - half, 0)
            y_max = min(y_pos + half + 1, frame_data.shape[0])
            x_min = max(x_pos - half, 0)
            x_max = min(x_pos + half + 1, frame_data.shape[1])
            spot_data = frame_data[y_min:y_max, x_min:x_max]
            if spot_data.size < 9:
                continue
            fit_result, ss_res = self.fit_2D_gaussian(spot_data)
            mse = ss_res / max(1, spot_data.size - 6)
            if mse < best_residual:
                best_residual = mse
                best_fit = fit_result
                best_spot_size = spot_size
        return best_fit, best_spot_size

    def search_best_center(self, frame_data, x_pos, y_pos, spot_size):
        # If allow_subpixel_repositioning is True, search within +/- 2 px in x and y
        # to find the position with best Gaussian fit (lowest reduced MSE).
        best_fit = None
        best_residual = np.inf
        best_x = x_pos
        best_y = y_pos
        half = spot_size // 2
        h, w = frame_data.shape[:2]
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                test_y = y_pos + dy
                test_x = x_pos + dx
                if not (0 <= test_y < h and 0 <= test_x < w):
                    continue
                # Extract spot_data for this test position
                y_min = max(test_y - half, 0)
                y_max = min(test_y + half + 1, h)
                x_min = max(test_x - half, 0)
                x_max = min(test_x + half + 1, w)
                spot_data = frame_data[y_min:y_max, x_min:x_max]
                if spot_data.size < 9:
                    continue
                fit_result, ss_res = self.fit_2D_gaussian(spot_data)
                mse = ss_res / max(1, spot_data.size - 6)
                if mse < best_residual:
                    best_residual = mse
                    best_fit = fit_result
                    best_x = test_x
                    best_y = test_y
        return best_fit, best_x, best_y

    def calculate_intensity(self):
        """Calculate intensity metrics for all spots across all channels.
        
        The signal-to-noise ratio (SNR) calculation method is controlled by the
        `snr_method` parameter set during class initialization:
        
        - **'disk_doughnut'** (default): Uses the mean disk intensity as signal instead 
          of the peak value. This method is more robust for very noisy data 
          or dim spots where the maximum value may be unreliable due to noise.
          SNR = (mean_disk - mean_background) / std_background.
          
        - **'peak'**: Uses the maximum pixel value in the spot region 
          as the signal. This is the standard definition of SNR commonly used 
          in microscopy: SNR = (max_spot - mean_background) / std_background.
        
        Returns:
            tuple: 8-element tuple of arrays, each with shape [N_spots, N_channels]:
                - intensities: Background-subtracted intensity (disk - doughnut mean).
                - intensities_std: Standard deviation within disk region.
                - intensities_snr: Signal-to-noise ratio (calculation depends on snr_method).
                - intensities_background_mean: Mean background from doughnut.
                - intensities_background_std: Std of background from doughnut.
                - psfs_amplitude: PSF peak amplitude from Gaussian fit (or NaN).
                - psfs_sigma: Average PSF sigma in pixels (or NaN if fit failed).
                - intensities_total: Total integrated intensity (sum of disk pixels).
        """
        def _estimate_2d_moments(spot_patch):
            bg_val = np.percentile(spot_patch, 5)
            img_sub = spot_patch - bg_val
            img_sub[img_sub < 0] = 0
            total_mass = np.sum(img_sub) + 1e-9

            h_crop, w_crop = img_sub.shape
            Y, X = np.indices((h_crop, w_crop))
            com_x = np.sum(X * img_sub) / total_mass
            com_y = np.sum(Y * img_sub) / total_mass

            var_x = np.sum((X - com_x)**2 * img_sub) / total_mass
            var_y = np.sum((Y - com_y)**2 * img_sub) / total_mass

            sigma_x_est = max(np.sqrt(var_x), 0.8)
            sigma_y_est = max(np.sqrt(var_y), 0.8)
            # True Gaussian amplitude: A = Total / (2π × σ_x × σ_y)
            # This gives the peak height of the equivalent 2D Gaussian
            amplitude_est = total_mass / (2 * np.pi * sigma_x_est * sigma_y_est)
            return {
                'amplitude': amplitude_est,
                'x_position': com_x,
                'y_position': com_y,
                'sigma_x': sigma_x_est,
                'sigma_y': sigma_y_est,
                'offset': bg_val,
            }

        def signal_to_noise_ratio(values_disk, values_donut, snr_method='disk_doughnut'):
            """Calculate signal-to-noise ratio for a spot.
            
            Args:
                values_disk: Pixel values in the spot disk region.
                values_donut: Pixel values in the background doughnut region.
                snr_method: 'peak' uses max pixel value as signal (standard),
                           'disk_doughnut' uses mean disk intensity (robust for noisy data).
            
            Returns:
                tuple: (SNR, mean_background, std_background)
            """
            if values_disk.size == 0 or values_donut.size == 0:
                return 0.0, 0.0, 0.0
            mean_donut = np.mean(values_donut.astype(float))
            std_donut = np.std(values_donut.astype(float))
            
            if snr_method == 'peak':
                # Standard SNR: use peak (maximum) pixel value as signal
                max_disk = np.max(values_disk.astype(float))
                signal = max_disk - mean_donut
            else:
                # disk_doughnut method: use mean disk intensity as signal
                mean_disk = np.mean(values_disk.astype(float))
                signal = mean_disk - mean_donut
            
            SNR = signal / std_donut if std_donut > 0 else 0
            return SNR, mean_donut, std_donut

        def disk_donut(values_disk, values_donut):
            if values_disk.size == 0 or values_donut.size == 0:
                return 0.0, 0.0
            mean_disk = np.mean(values_disk.astype(float))
            std_disk = np.std(values_disk.astype(float))
            mean_donut = np.mean(values_donut.astype(float))
            spot_intensity = mean_disk - mean_donut
            return spot_intensity, std_disk

        intensities_snr = np.zeros((self.number_spots, self.number_channels ))
        intensities_background_mean = np.zeros((self.number_spots, self.number_channels ))
        intensities_background_std = np.zeros((self.number_spots, self.number_channels ))
        intensities = np.zeros((self.number_spots, self.number_channels ))
        intensities_total = np.zeros((self.number_spots, self.number_channels ))
        intensities_std = np.zeros((self.number_spots, self.number_channels ))
        psfs_amplitude = np.zeros((self.number_spots, self.number_channels ))*np.nan
        psfs_sigma = np.zeros((self.number_spots, self.number_channels ))*np.nan

        mip_frame_data = np.max(self.original_image[:, :, :, :], axis=0) if self.use_maximum_projection else None
        img_z_max = self.original_image.shape[0] - 1
        img_y_max = self.original_image.shape[1] - 1
        img_x_max = self.original_image.shape[2] - 1
        for sp in range(self.number_spots):
            z_pos = int(np.clip(round(float(self.array_spot_location_z_y_x[sp, 0])), 0, img_z_max))
            y_pos = int(np.clip(round(float(self.array_spot_location_z_y_x[sp, 1])), 0, img_y_max))
            x_pos = int(np.clip(round(float(self.array_spot_location_z_y_x[sp, 2])), 0, img_x_max))
            frame_data = mip_frame_data if self.use_maximum_projection else self.original_image[z_pos, :, :, :]
            for i in range(self.number_channels):
                # Save the original coordinates for this spot for each channel
                orig_x, orig_y = x_pos, y_pos
                
                # --- OPTIMIZATION START ---
                # Only perform heavy Gaussian fitting if optimization is requested
                if self.optimize_spot_size:
                    best_fit, best_size = self.optimize_spot_size_method(frame_data[:,:,i], orig_x, orig_y)
                    if best_fit is None:
                        best_size = self.spot_size[sp]
                else:
                    # Keep photometry aperture at spot_size while padding the PSF-fit crop by +2 px
                    best_size = self.spot_size[sp]
                    fit_size = self.spot_size[sp] + 2
                    half_fit = fit_size // 2
                    y_min = max(orig_y - half_fit, 0)
                    y_max = min(orig_y + half_fit + 1, frame_data.shape[0])
                    x_min = max(orig_x - half_fit, 0)
                    x_max = min(orig_x + half_fit + 1, frame_data.shape[1])
                    spot_data = frame_data[y_min:y_max, x_min:x_max, i].astype(float)
                    
                    try:
                        if self.fast_gaussian_fit:
                            # FAST PATH: Moment-based estimation (faster but less accurate)
                            best_fit = _estimate_2d_moments(spot_data)
                        else:
                            # ACCURATE PATH: Full 2D Gaussian fitting (slower but accurate)
                            best_fit, _ = self.fit_2D_gaussian(spot_data)
                            
                            # If Gaussian fit failed, fall back to moment-based estimation
                            if best_fit is None:
                                best_fit = _estimate_2d_moments(spot_data)
                    except Exception:
                        best_fit = None
                # --- OPTIMIZATION END ---

                # Use temporary variables for subpixel repositioning so as not to override the original spot center
                current_x, current_y = orig_x, orig_y
                
                # Only perform iterative search if explicitly requested (and optimization is likely on)
                if self.allow_subpixel_repositioning and self.optimize_spot_size:
                    improved_fit, improved_x, improved_y = self.search_best_center(frame_data[:,:,i], current_x, current_y, best_size)
                    if improved_fit is not None:
                        best_fit = improved_fit
                        current_x = improved_x
                        current_y = improved_y
                
                # If using fast CoM/Moments AND repositioning is enabled, shift to nearest integer CoM
                elif self.allow_subpixel_repositioning and not self.optimize_spot_size and best_fit is not None:
                    # Convert local CoM to global coordinates using the PSF-fit crop bounds
                    half_fit = fit_size // 2
                    y_min_static = max(orig_y - half_fit, 0)
                    x_min_static = max(orig_x - half_fit, 0)
                    
                    global_com_x = x_min_static + best_fit['x_position']
                    global_com_y = y_min_static + best_fit['y_position']
                    
                    if not np.isnan(global_com_x) and not np.isnan(global_com_y):
                        current_x = int(round(global_com_x))
                        current_y = int(round(global_com_y))

                if best_fit is not None:
                    amplitude = best_fit['amplitude']
                    sigma_x = best_fit['sigma_x']
                    sigma_y = best_fit['sigma_y']    
                    # Fill the arrays with the calculated (or fitted) values
                    psfs_amplitude[sp,i] = amplitude
                    psfs_sigma[sp,i] = (sigma_x + sigma_y)/2 if (not np.isnan(sigma_x) and not np.isnan(sigma_y)) else np.nan
                else:
                    psfs_amplitude[sp,i] = np.nan
                    psfs_sigma[sp,i] = np.nan
                
                # use current_x and current_y instead of x_pos and y_pos in the cropping operations
                half = best_size // 2
                # Ensure integer coordinates for slicing
                current_y_int = int(current_y)
                current_x_int = int(current_x)
                
                y_min = max(current_y_int - half, 0)
                y_max = min(current_y_int + half + 1, frame_data.shape[0])
                x_min = max(current_x_int - half, 0)
                x_max = min(current_x_int + half + 1, frame_data.shape[1])
                
                values_disk = frame_data[y_min:y_max, x_min:x_max, i]
                half_outer = (best_size + self.PIXELS_AROUND_SPOT - 1) // 2
                oy_min = max(current_y_int - half_outer, 0)
                oy_max = min(current_y_int + half_outer + 1, frame_data.shape[0])
                ox_min = max(current_x_int - half_outer, 0)
                ox_max = min(current_x_int + half_outer + 1, frame_data.shape[1])
                outer_patch = frame_data[oy_min:oy_max, ox_min:ox_max, i]
                donut_mask = np.ones(outer_patch.shape, dtype=bool)
                donut_mask[y_min - oy_min:y_max - oy_min, x_min - ox_min:x_max - ox_min] = False
                values_donut = outer_patch[donut_mask]
                intensities_snr[sp,i], intensities_background_mean[sp,i], intensities_background_std[sp,i] = signal_to_noise_ratio(values_disk, values_donut, self.snr_method)
                # disk_donut calculation
                intensities[sp,i], intensities_std[sp,i] = disk_donut(values_disk, values_donut)
                intensities_total[sp,i] = np.sum(values_disk, dtype=np.float64)

        def _round_preserving_small(arr):
            if arr.size == 0:
                return arr
            finite = arr[np.isfinite(arr)]
            if finite.size == 0 or float(np.max(np.abs(finite))) < 1.0:
                return arr
            return np.round(arr, 4)

        return (
            _round_preserving_small(intensities),
            _round_preserving_small(intensities_std),
            np.round(intensities_snr, 4),
            _round_preserving_small(intensities_background_mean),
            _round_preserving_small(intensities_background_std),
            _round_preserving_small(psfs_amplitude),
            np.round(psfs_sigma, 4),
            _round_preserving_small(intensities_total),
        )


class DataProcessing():
    """Convert spot detection results to DataFrame with cell localization.
    
    Processes detected spots, assigns them to cells based on masks,
    calculates intensities, and produces a comprehensive DataFrame.
    
    Args:
        clusters_and_spots: Spot coordinates [N, 4] with columns (z, y, x, cluster_size).
        image: Image array [Z, Y, X, C].
        masks_complete_cells: List of cell masks [Y, X] or single combined mask.
        masks_nuclei: List of nucleus masks [Y, X] or single combined mask.
        masks_cytosol_no_nuclei: List of cytosol masks [Y, X] or single combined mask.
        channels_cytosol: Channel indices for cytosol. Defaults to None.
        channels_nucleus: Channel indices for nucleus. Defaults to None.
        yx_spot_size_in_px: Spot diameter in pixels for intensity measurement.
        spot_type: Actual imaging channel number (not index). Defaults to 0.
        dataframe: Existing DataFrame to append to. Defaults to None.
        reset_cell_counter: Reset cell counter. Defaults to False.
        image_counter: Image counter for multi-image. Defaults to 0.
        number_color_channels: Number of channels. Defaults to None.
        use_maximum_projection: Use Z max-projection for intensity. Defaults to False.
        use_fixed_size_for_intensity_calculation: Fixed spot size. Defaults to True.
        fast_gaussian_fit: Use moment-based PSF estimation. Defaults to False.
        snr_method: SNR calculation method ('disk_doughnut' or 'peak'). Defaults to 'disk_doughnut'.
    
    Returns:
        pd.DataFrame: Columns include:
            - image_id, cell_id, spot_id: Identifiers
            - nuc_loc_y, nuc_loc_x: Nucleus centroid
            - cyto_loc_y, cyto_loc_x: Cytosol centroid
            - nuc_area_px, cyto_area_px, cell_area_px: Areas
            - z, y, x: Spot coordinates in pixels
            - is_nuc: Boolean, spot in nucleus
            - is_cluster, cluster_size: Cluster info
            - spot_type: Imaging channel number
            - intensity, intensity_snr: Spot measurements
    """
    
    def __init__(self, clusters_and_spots, image, masks_complete_cells, masks_nuclei, masks_cytosol_no_nuclei,  channels_cytosol, channels_nucleus, yx_spot_size_in_px,  spot_type=0, dataframe =None,reset_cell_counter=False,image_counter=0,number_color_channels=None,use_maximum_projection=False,use_fixed_size_for_intensity_calculation=True, fast_gaussian_fit=False, snr_method='disk_doughnut'):
        self.clusters_and_spots=clusters_and_spots
        self.channels_cytosol=channels_cytosol
        self.channels_nucleus=channels_nucleus
        self.number_color_channels=number_color_channels
        self.yx_spot_size_in_px =yx_spot_size_in_px
        if len(image.shape)<4:
            image= np.expand_dims(image,axis =0)
        self.image = image
        if self.number_color_channels is None:
            self.number_color_channels = int(self.image.shape[-1])
        
        # Helper to ensure masks are 2D [Y, X] before separation
        def _ensure_2d_mask(mask, name="mask"):
            if mask is None:
                return None
            if mask.ndim == 2:
                return mask
            elif mask.ndim == 3:
                # Check for channel-like third dimension (small value like 1-10)
                if mask.shape[2] <= 10 and mask.shape[0] > mask.shape[2] and mask.shape[1] > mask.shape[2]:
                    logging.debug("[DataProcessing] %s has shape %s - squeezing channel dimension", name, mask.shape)
                    if mask.shape[2] == 1:
                        return mask[:, :, 0]
                    else:
                        return np.max(mask, axis=-1)
                # Check for T=1 case: (1, Y, X)
                elif mask.shape[0] == 1:
                    logging.debug("[DataProcessing] %s has shape %s - squeezing first dimension", name, mask.shape)
                    return mask[0]
                else:
                    # Take first frame if T > 1 (shouldn't happen in DataProcessing but handle gracefully)
                    logging.warning("[DataProcessing] %s has unexpected 3D shape %s, using first slice", name, mask.shape)
                    return mask[0]
            else:
                logging.warning("[DataProcessing] %s has unexpected ndim=%s, shape=%s", name, mask.ndim, mask.shape)
                return mask
        
        any_list = (
            isinstance(masks_complete_cells, list)
            or isinstance(masks_nuclei, list)
            or isinstance(masks_cytosol_no_nuclei, list)
        )
        self._use_2d_bboxes = not any_list
        if self._use_2d_bboxes:
            self._masks_complete_2d = _ensure_2d_mask(masks_complete_cells, "masks_complete_cells") if masks_complete_cells is not None else None
            self._masks_nuclei_2d = _ensure_2d_mask(masks_nuclei, "masks_nuclei") if masks_nuclei is not None else None
            self._masks_cyto_no_nuc_2d = _ensure_2d_mask(masks_cytosol_no_nuclei, "masks_cytosol_no_nuclei") if masks_cytosol_no_nuclei is not None else None
            self.masks_complete_cells = None
            self.masks_nuclei = None
            self.masks_cytosol_no_nuclei = None
        else:
            self._masks_complete_2d = None
            self._masks_nuclei_2d = None
            self._masks_cyto_no_nuc_2d = None
            if isinstance(masks_complete_cells, list) or (masks_complete_cells is None):
                self.masks_complete_cells = masks_complete_cells
            else:
                masks_complete_cells = _ensure_2d_mask(masks_complete_cells, "masks_complete_cells")
                self.masks_complete_cells = Utilities().separate_masks(masks_complete_cells)
            if isinstance(masks_nuclei, list) or (masks_nuclei is None):
                self.masks_nuclei = masks_nuclei
            else:
                masks_nuclei = _ensure_2d_mask(masks_nuclei, "masks_nuclei")
                self.masks_nuclei = Utilities().separate_masks(masks_nuclei)
            if isinstance(masks_cytosol_no_nuclei, list) or (masks_cytosol_no_nuclei is None):
                self.masks_cytosol_no_nuclei = masks_cytosol_no_nuclei
            else:
                masks_cytosol_no_nuclei = _ensure_2d_mask(masks_cytosol_no_nuclei, "masks_cytosol_no_nuclei")
                self.masks_cytosol_no_nuclei = Utilities().separate_masks(masks_cytosol_no_nuclei)
        self.dataframe=dataframe
        self.spot_type = spot_type
        self.reset_cell_counter = reset_cell_counter
        self.image_counter = image_counter
        self.use_maximum_projection = use_maximum_projection
        self.use_fixed_size_for_intensity_calculation = use_fixed_size_for_intensity_calculation
        self.fast_gaussian_fit = fast_gaussian_fit
        self.snr_method = snr_method
        # This number represent the number of columns that doesnt change with the number of color channels in the image
        self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME = 18
        
    def get_dataframe(self):
        '''
        This method extracts data from the class SpotDetection and returns the data as a dataframe.
        
        Returns
        
        dataframe : Pandas dataframe
            Pandas dataframe with the following columns. image_id, cell_id, spot_id, nuc_loc_y, nuc_loc_x, cyto_loc_y, cyto_loc_x, nuc_area_px, cyto_area_px, cell_area_px, z, y, x, is_nuc, is_cluster, cluster_size, spot_type, is_cell_fragmented.
        '''
        full_h, full_w = self.image.shape[1], self.image.shape[2]

        def mask_selector(mask, calculate_centroid=True, y0=0, x0=0):
            mask_area = np.count_nonzero(mask)
            if calculate_centroid == True and mask_area > 0:
                coords = ndimage.center_of_mass(mask)
                if len(coords) >= 2:
                    centroid_y, centroid_x = coords[-2] + y0, coords[-1] + x0
                else:
                    centroid_y, centroid_x = 0, 0
            else:
                centroid_y, centroid_x = 0, 0
            return mask_area, int(centroid_y), int(centroid_x)

        def replace_border_px_zeros(mask, number_of_pixels_to_replace_in_border=7, y0=0, x0=0):
            # Ensure mask is a writable copy
            mask = mask.copy()
            y1 = y0 + mask.shape[0]
            x1 = x0 + mask.shape[1]
            b = number_of_pixels_to_replace_in_border
            if y0 < b:
                mask[:b - y0, :] = 0
            if y1 > full_h - b:
                mask[max(0, full_h - b - y0):, :] = 0
            if x0 < b:
                mask[:, :b - x0] = 0
            if x1 > full_w - b:
                mask[:, max(0, full_w - b - x0):] = 0
            return mask

        def separate_clusters_and_spots_in_mask(clusters_and_spots, mask, edge_exclusion_px=2, y0=0, x0=0):
            """Filter spots to only those inside the mask, excluding spots near mask edges.

            Parameters:
                clusters_and_spots: array with columns [Z, Y, X, cluster_size, ...]
                mask: 2D binary mask (full FOV or crop anchored at (y0, x0))
                edge_exclusion_px: exclude spots within this many pixels of mask edge (default=2)
            """
            if clusters_and_spots is None or len(clusters_and_spots) == 0:
                ncols = (
                    clusters_and_spots.shape[1]
                    if (clusters_and_spots is not None and clusters_and_spots.ndim == 2 and clusters_and_spots.shape[1] >= 4)
                    else 4
                )
                empty = np.empty((0, ncols), dtype=float)
                return empty, empty

            mask = replace_border_px_zeros(mask, y0=y0, x0=x0)

            coords = np.array([clusters_and_spots[:, 1], clusters_and_spots[:, 2]]).T  # Y, X coordinates
            coords_int = np.round(coords).astype(int)
            in_bounds = (
                (coords_int[:, 0] >= y0)
                & (coords_int[:, 0] < y0 + mask.shape[0])
                & (coords_int[:, 1] >= x0)
                & (coords_int[:, 1] < x0 + mask.shape[1])
            )
            valid_spots = np.zeros(len(clusters_and_spots), dtype=bool)
            if np.any(in_bounds):
                yb = coords_int[in_bounds, 0] - y0
                xb = coords_int[in_bounds, 1] - x0
                inside = mask[yb, xb] > 0
                if edge_exclusion_px > 0 and np.any(inside):
                    distance_to_edge = distance_transform_edt(mask > 0)
                    inside = inside & (distance_to_edge[yb, xb] > edge_exclusion_px)
                valid_spots[in_bounds] = inside

            clusters_in_mask = clusters_and_spots[valid_spots]  # [Z,Y,X,size,idx_foci]
            spots = clusters_in_mask[clusters_in_mask[:, 3] <= 1]
            clusters = clusters_in_mask[clusters_in_mask[:, 3] > 1]
            return spots, clusters

        def data_to_df(base_columns, clusters_and_spots, mask_nuc = None, mask_cytosol_only=None,masks_complete_cells=None, nuc_area = 0, cyto_area =0, cell_area=0,
                        nuc_centroid_y=0, nuc_centroid_x=0, cyto_centroid_y=0, cyto_centroid_x=0, image_counter=0, is_cell_in_border = 0, spot_type=0, cell_counter =0,
                        nuc_int=None, cyto_int = None, complete_cell_int=None,pseudo_cyto_int=None,nucleus_cytosol_intensity_ratio=None,nucleus_pseudo_cytosol_intensity_ratio=None,
                        y0=0, x0=0):
            has_nuc_ch = not (self.channels_nucleus in (None, [None]))
            has_cyto_ch = not (self.channels_cytosol in (None, [None]))
            if has_nuc_ch and has_cyto_ch and masks_complete_cells is not None and mask_nuc is not None:
                # Filter once against the outer cell boundary (no ±2px dead zone around nuclear envelope)
                spots_cell, clusters_cell = separate_clusters_and_spots_in_mask(
                    clusters_and_spots, mask=masks_complete_cells, y0=y0, x0=x0
                )
                nuc_bool = np.asarray(mask_nuc) > 0

                def _split_compartment(arr):
                    if arr is None or len(arr) == 0:
                        ncols = arr.shape[1] if (arr is not None and arr.ndim == 2 and arr.shape[1] >= 4) else 4
                        empty = np.empty((0, ncols), dtype=float)
                        return empty, empty
                    yi = np.clip(np.round(arr[:, 1]).astype(int) - y0, 0, nuc_bool.shape[0] - 1)
                    xi = np.clip(np.round(arr[:, 2]).astype(int) - x0, 0, nuc_bool.shape[1] - 1)
                    in_n = nuc_bool[yi, xi]
                    return arr[in_n], arr[~in_n]

                spots_nuc, spots_cytosol_only = _split_compartment(spots_cell)
                ts, clusters_cytosol_only = _split_compartment(clusters_cell)
            else:
                # detect spots in nucleus
                if has_nuc_ch and mask_nuc is not None:
                    spots_nuc, ts = separate_clusters_and_spots_in_mask(clusters_and_spots, mask=mask_nuc, y0=y0, x0=x0)
                else:
                    spots_nuc, ts = None, None
                # Detecting spots in the cytosol only
                if has_cyto_ch and has_nuc_ch and mask_cytosol_only is not None:
                    spots_cytosol_only, clusters_cytosol_only = separate_clusters_and_spots_in_mask(
                        clusters_and_spots, mask=mask_cytosol_only, y0=y0, x0=x0
                    )
                # detecting spots in complete cell if no nucleus is detected
                elif has_cyto_ch and (not has_nuc_ch) and masks_complete_cells is not None:
                    spots_cytosol_only, clusters_cytosol_only = separate_clusters_and_spots_in_mask(
                        clusters_and_spots, mask=masks_complete_cells, y0=y0, x0=x0
                    )
                elif (not has_cyto_ch) and (not has_nuc_ch) and masks_complete_cells is not None:
                    spots_cytosol_only, clusters_cytosol_only = separate_clusters_and_spots_in_mask(
                        clusters_and_spots, mask=masks_complete_cells, y0=y0, x0=x0
                    )
                else:
                    spots_cytosol_only = None
                    clusters_cytosol_only = None
            # spots and clusters are reported in the format [Z,Y,X,size]
            number_columns = len(base_columns)
            if not(spots_nuc is None):
                num_ts = ts.shape[0]
                num_nuc = spots_nuc.shape[0]
            else:
                num_ts = 0
                num_nuc = 0
            if not(spots_cytosol_only is None) :
                num_cyto = spots_cytosol_only.shape[0] 
                num_cyto_clusters = clusters_cytosol_only.shape[0]
            else:
                num_cyto = 0
                num_cyto_clusters = 0
            # creating empty arrays if spots are detected in nucleus and cytosol
            if num_ts > 0:
                array_ts =                  np.zeros( ( num_ts, number_columns)  )
                spot_idx_ts =  np.arange(0,                  num_ts                                                 ,1 )
                detected_ts = True
            else:
                spot_idx_ts = []
                detected_ts = False
            
            if num_nuc > 0:
                array_spots_nuc =           np.zeros( ( num_nuc, number_columns) )
                spot_idx_nuc = np.arange(num_ts,             num_ts + num_nuc                                       ,1 )
                detected_nuc = True
            else:
                spot_idx_nuc = []
                detected_nuc = False
            
            if num_cyto>0:
                array_spots_cytosol_only =  np.zeros( ( num_cyto  ,number_columns) )
                spot_idx_cyt = np.arange(num_ts + num_nuc,   num_ts + num_nuc + num_cyto  ,1 )
                detected_cyto = True
            else:
                spot_idx_cyt = []
                detected_cyto = False

            if num_cyto_clusters>0:
                array_clusters_cytosol_only =  np.zeros( ( num_cyto_clusters  ,number_columns) )
                cluster_idx_cyt = np.arange(num_ts + num_nuc + num_cyto,   num_ts + num_nuc + num_cyto + num_cyto_clusters  ,1 )
                detected_cyto_clusters = True
            else:
                cluster_idx_cyt = []
                detected_cyto_clusters = False
            # Spot index
            spot_idx = np.concatenate((spot_idx_ts,  spot_idx_nuc, spot_idx_cyt,cluster_idx_cyt )).astype(int)
            
            # Populating arrays
            if not (self.channels_nucleus in (None,[None]) ):
                if detected_ts == True:
                    array_ts[:,10:13] = ts[:,:3]        # populating coord 
                    array_ts[:,13] = 1                  # is_nuc
                    array_ts[:,14] = 1                  # is_cluster
                    array_ts[:,15] =  ts[:,3]           # cluster_size
                    array_ts[:,16] = spot_type          # spot_type
                    array_ts[:,17] = is_cell_in_border  # is_cell_fragmented
                if (detected_nuc == True):
                    array_spots_nuc[:,10:13] = spots_nuc[:,:3]   # populating coord 
                    array_spots_nuc[:,13] = 1                   # is_nuc
                    array_spots_nuc[:,14] = 0                   # is_cluster
                    array_spots_nuc[:,15] = spots_nuc[:,3]      # cluster_size (use actual detected value)
                    array_spots_nuc[:,16] =  spot_type          # spot_type
                    array_spots_nuc[:,17] =  is_cell_in_border  # is_cell_fragmented
            
            if (not (self.channels_cytosol in (None, [None]))) or (self.channels_nucleus in (None, [None])):
                if (detected_cyto == True): # and (detected_cyto_clusters == False):
                    array_spots_cytosol_only[:,10:13] = spots_cytosol_only[:,:3]    # populating coord 
                    array_spots_cytosol_only[:,13] = 0                             # is_nuc
                    array_spots_cytosol_only[:,14] = 0                             # is_cluster
                    array_spots_cytosol_only[:,15] = spots_cytosol_only[:,3]       # cluster_size (use actual detected value)
                    array_spots_cytosol_only[:,16] =  spot_type                    # spot_type
                    array_spots_cytosol_only[:,17] =  is_cell_in_border            # is_cell_fragmented
                if (detected_cyto_clusters == True): #(detected_cyto == True) and 
                    array_clusters_cytosol_only[:,10:13] = clusters_cytosol_only[:,:3]    # populating coord
                    array_clusters_cytosol_only[:,13] = 0                             # is_nuc
                    array_clusters_cytosol_only[:,14] = 1                             # is_cluster
                    array_clusters_cytosol_only[:,15] = clusters_cytosol_only[:,3]    # cluster_size
                    array_clusters_cytosol_only[:,16] =  spot_type                    # spot_type
                    array_clusters_cytosol_only[:,17] =  is_cell_in_border            # is_cell_fragmented
            
            # Combine arrays
            arrays_to_combine = []
            # Append arrays conditionally based on detection flags
            if detected_ts:
                arrays_to_combine.append(array_ts)
            if detected_nuc:
                arrays_to_combine.append(array_spots_nuc)
            if detected_cyto:
                arrays_to_combine.append(array_spots_cytosol_only)
            if detected_cyto_clusters:
                arrays_to_combine.append(array_clusters_cytosol_only)
            # Check if any arrays have been added; if none, initialize with zeros
            if arrays_to_combine:
                array_complete = np.vstack(arrays_to_combine)
            else:
                # If no arrays meet the conditions, initialize with zeros for structure
                array_complete = np.zeros((1, number_columns))
            # Saves a dataframe with zeros when no spots are detected on the cell.
            if not arrays_to_combine:
                # if NO spots are detected populate  with -1
                array_complete[:,2] = -1     # spot_id
                array_complete[:,8:self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME] = -1
                array_complete[:,13] = 0                             # is_nuc
                array_complete[:,14] = 0                             # is_cluster
                array_complete[:,15] = 0                             # cluster_size
                array_complete[:,16] = -1                           # spot_type
                array_complete[:,17] =  is_cell_in_border            # is_cell_fragmented
            else:
                # Preserve caller-supplied 5th column (e.g. random control ID) when present
                has_explicit_ids = (
                    clusters_and_spots is not None
                    and clusters_and_spots.ndim == 2
                    and clusters_and_spots.shape[1] >= 5
                )
                if has_explicit_ids:
                    id_parts = []
                    if detected_ts:
                        id_parts.append(ts[:, 4])
                    if detected_nuc:
                        id_parts.append(spots_nuc[:, 4])
                    if detected_cyto:
                        id_parts.append(spots_cytosol_only[:, 4])
                    if detected_cyto_clusters:
                        id_parts.append(clusters_cytosol_only[:, 4])
                    array_complete[:, 2] = np.concatenate(id_parts)
                else:
                    array_complete[:, 2] = spot_idx.T     # spot_id
            # populating  array with cell  information
            array_complete[:,0] = image_counter  # image_id
            array_complete[:,1] = cell_counter   # cell_id
            array_complete[:,3] = nuc_centroid_y     #'nuc_y_centoid'
            array_complete[:,4] = nuc_centroid_x     #'nuc_x_centoid'
            array_complete[:,5] = cyto_centroid_y     #'cyto_y_centoid'
            array_complete[:,6] = cyto_centroid_x     #'cyto_x_centoid'
            array_complete[:,7] = nuc_area       #'nuc_area_px'
            array_complete[:,8] = cyto_area      # cyto_area_px
            array_complete[:,9] = cell_area      #'cell_area_px'
            
            # Populating array to add the average intensity in the cell
            for c in range (self.number_color_channels):
                if not (self.channels_nucleus in (None,[None]) ) and nuc_int is not None:
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+c] = nuc_int[c] 
                if not (self.channels_cytosol in (None,[None]) ) and cyto_int is not None:
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+self.number_color_channels+c] = cyto_int[c]    
                if not (self.channels_cytosol in (None,[None]) ) and complete_cell_int is not None:
                    # populating with complete_cell_int
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+self.number_color_channels*2 +c] = complete_cell_int[c]  
                # populating with pseudo_cyto_int
                if pseudo_cyto_int is not None:
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+self.number_color_channels*3 +c] = pseudo_cyto_int[c]  
                # populating with nucleus_cytosol_intensity_ratio
                if nucleus_cytosol_intensity_ratio is not None:
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+self.number_color_channels*4 +c] = nucleus_cytosol_intensity_ratio[c]  
                # populating with nucleus_pseudo_cytosol_intensity_ratio
                if nucleus_pseudo_cytosol_intensity_ratio is not None:
                    array_complete[:,self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME+self.number_color_channels*5 +c] = nucleus_pseudo_cytosol_intensity_ratio[c]  
            
            NUMBER_INTENSITY_MEASUREMENTS = 6  # Update this if you add/remove types of measurements. This considers the following columns: nuc_int, cyto_int, complete_cell_int, pseudo_cyto_int, nucleus_cytosol_intensity_ratio, nucleus_pseudo_cytosol_intensity_ratio                        
            # This section calculates the intenisty fo each spot and cluster
            # ts                     n x [Z,Y,X,size,idx_ts]
            # spots_nuc              n x [Z,Y,X]
            # spots_cytosol_only     n x [Z,Y,X]
            if num_ts >0:
                if self.use_fixed_size_for_intensity_calculation == False:
                    #cluster_spot_size = (ts[:,3]*self.yx_spot_size_in_px).astype('int')
                    area_per_spot_px2 = np.pi * (self.yx_spot_size_in_px / 2) ** 2
                    cluster_spot_size = 2 * np.sqrt(
                    ts[:,3] * area_per_spot_px2 / np.pi
                    )
                else:
                    cluster_spot_size = self.yx_spot_size_in_px
                intensity_ts,_,snr_ts, _, _, psf_amplitude_ts, psf_sigma_ts,intensities_total_ts = Intensity(original_image=self.image, spot_size=cluster_spot_size, array_spot_location_z_y_x=ts[:,0:3],  use_max_projection=self.use_maximum_projection, fast_gaussian_fit=self.fast_gaussian_fit, snr_method=self.snr_method).calculate_intensity()
            if num_nuc >0:
                intensity_spots_nuc, _ ,snr_spots_nuc, _, _, psf_amplitude_nuc, psf_sigma_nuc,intensities_total_spots_nuc = Intensity(original_image=self.image, spot_size=self.yx_spot_size_in_px, array_spot_location_z_y_x=spots_nuc[:,0:3],  use_max_projection=self.use_maximum_projection, fast_gaussian_fit=self.fast_gaussian_fit, snr_method=self.snr_method).calculate_intensity()
            if num_cyto >0 :
                intensity_spots_cyto, _ ,snr_spots_cyto, _, _,psf_amplitude_cyto, psf_sigma_cyto,intensities_total_spots_cyto = Intensity(original_image=self.image, spot_size=self.yx_spot_size_in_px, array_spot_location_z_y_x=spots_cytosol_only[:,0:3],  use_max_projection=self.use_maximum_projection, fast_gaussian_fit=self.fast_gaussian_fit, snr_method=self.snr_method).calculate_intensity()
            if num_cyto_clusters >0:
                if self.use_fixed_size_for_intensity_calculation == False:
                    #cluster_cyto_spot_size = (clusters_cytosol_only[:,3]*self.yx_spot_size_in_px).astype('int')
                    area_per_spot_px2 = np.pi * (self.yx_spot_size_in_px / 2) ** 2
                    cluster_cyto_spot_size = 2 * np.sqrt(
                    clusters_cytosol_only[:,3] * area_per_spot_px2 / np.pi
                    )
                else:
                    cluster_cyto_spot_size = self.yx_spot_size_in_px
                intensity_clusters_cytosol_only, _ ,snr_clusters_cytosol_only,_,_,psf_amplitude_clusters_cytosol_only, psf_sigma_clusters_cytosol_only, intensities_total_clusters_cyto_only= Intensity(original_image=self.image, spot_size=cluster_cyto_spot_size, array_spot_location_z_y_x=clusters_cytosol_only[:,0:3], use_max_projection=self.use_maximum_projection, fast_gaussian_fit=self.fast_gaussian_fit, snr_method=self.snr_method).calculate_intensity()

            # Check each condition and append the relevant arrays if detected
            intensity_arrays = []
            snr_arrays = []
            amplitude_psf_arrays = []
            sigma_psf_arrays = []
            total_intensity_arrays = []
            if detected_ts:
                intensity_arrays.append(intensity_ts)
                snr_arrays.append(snr_ts)
                amplitude_psf_arrays.append(psf_amplitude_ts)
                sigma_psf_arrays.append(psf_sigma_ts)
                total_intensity_arrays.append(intensities_total_ts)
            if detected_nuc:
                intensity_arrays.append(intensity_spots_nuc)
                snr_arrays.append(snr_spots_nuc)
                amplitude_psf_arrays.append(psf_amplitude_nuc)
                sigma_psf_arrays.append(psf_sigma_nuc)
                total_intensity_arrays.append(intensities_total_spots_nuc)
            if detected_cyto:
                intensity_arrays.append(intensity_spots_cyto)
                snr_arrays.append(snr_spots_cyto)
                amplitude_psf_arrays.append(psf_amplitude_cyto)
                sigma_psf_arrays.append(psf_sigma_cyto)
                total_intensity_arrays.append(intensities_total_spots_cyto)
            if detected_cyto_clusters:
                intensity_arrays.append(intensity_clusters_cytosol_only)
                snr_arrays.append(snr_clusters_cytosol_only)
                amplitude_psf_arrays.append(psf_amplitude_clusters_cytosol_only)
                sigma_psf_arrays.append(psf_sigma_clusters_cytosol_only)
                total_intensity_arrays.append(intensities_total_clusters_cyto_only)
            # Check if any arrays have been added; if none, initialize arrays with zeros
            if intensity_arrays:
                array_spot_int = np.vstack(intensity_arrays)
                array_snr = np.vstack(snr_arrays)
                array_amplitude_psf = np.vstack(amplitude_psf_arrays)
                array_sigma_psf = np.vstack(sigma_psf_arrays)
                array_total_intensity = np.vstack(total_intensity_arrays)
            else:
                # No detections at all, initialize with zeros
                array_spot_int = np.zeros((1, self.number_color_channels))
                array_snr = np.zeros((1, self.number_color_channels))
                array_amplitude_psf = np.zeros((1, self.number_color_channels))
                array_sigma_psf = np.zeros((1, self.number_color_channels))
                array_total_intensity = np.zeros((1, self.number_color_channels))

            # INDEX OF LAST COLUMNS WITH INTENSITY VALUES 
            INDEX_COLUMN_INTENSITY = self.NUMBER_OF_CONSTANT_COLUMNS_IN_DATAFRAME +  (self.number_color_channels * NUMBER_INTENSITY_MEASUREMENTS)
            # this section populates the intensity of the spots in the cell 
            array_complete[:, INDEX_COLUMN_INTENSITY: INDEX_COLUMN_INTENSITY+self.number_color_channels] = array_spot_int
            # this section populates the amplitude of the psf in the cell
            INDEX_COLUMN_PSF_AMPLITUDE = INDEX_COLUMN_INTENSITY + self.number_color_channels
            array_complete[:, INDEX_COLUMN_PSF_AMPLITUDE: INDEX_COLUMN_PSF_AMPLITUDE+self.number_color_channels] = array_amplitude_psf
            # this section populates the sigma of the psf in the cell
            INDEX_COLUMN_PSF_SIGMA = INDEX_COLUMN_PSF_AMPLITUDE + self.number_color_channels
            array_complete[:, INDEX_COLUMN_PSF_SIGMA: INDEX_COLUMN_PSF_SIGMA+self.number_color_channels] = array_sigma_psf
            # this section populates the signal to noise ratio of the spots in the cell
            INDEX_COLUMN_SNR = INDEX_COLUMN_PSF_SIGMA + self.number_color_channels
            array_complete[:, INDEX_COLUMN_SNR: INDEX_COLUMN_SNR+self.number_color_channels] = array_snr
            # this section populates the total intensity of the spots in the cell
            INDEX_COLUMN_TOTAL_INTENSITY = INDEX_COLUMN_SNR + self.number_color_channels
            array_complete[:, INDEX_COLUMN_TOTAL_INTENSITY: INDEX_COLUMN_TOTAL_INTENSITY+self.number_color_channels] = array_total_intensity

            # Creating single-cell dataframe (concatenated once after the loop)
            cell_df = pd.DataFrame(array_complete, columns=base_columns)
            # Add spot size columns for each color channel using the exact FWHM formula:
            # FWHM = 2 * sqrt(2 * ln(2)) * sigma ≈ 2.355 * sigma
            fwhm_factor = 2 * np.sqrt(2 * np.log(2))
            for c in range(self.number_color_channels):
                sigma_col = 'psf_sigma_ch_' + str(c)
                spot_size_col = 'spot_size_ch_' + str(c)
                cell_df[spot_size_col] = (fwhm_factor * cell_df[sigma_col]).round(4)
            return cell_df

        def _index_2d_labels(arr):
            if arr is None:
                return None, {}
            nz = np.unique(arr[arr > 0])
            if len(nz) == 0:
                return arr, {}
            max_lbl = int(nz[-1])
            if max_lbl <= max(4096, 4 * len(nz)):
                label_arr = arr.astype(np.uint8, copy=False) if arr.dtype == np.bool_ else arr
                objs = ndimage.find_objects(label_arr)
                return arr, {int(lbl): objs[int(lbl) - 1] for lbl in nz}
            remapped = np.zeros(arr.shape, dtype=np.int32)
            pos = arr > 0
            remapped[pos] = np.searchsorted(nz, arr[pos]) + 1
            objs = ndimage.find_objects(remapped)
            return arr, {int(lbl): objs[idx] for idx, lbl in enumerate(nz)}

        def _safe_masked_mean(img_arr, mask_arr):
            m = np.asarray(mask_arr) > 0
            if not np.any(m):
                return np.nan
            vals = np.asarray(img_arr, dtype=np.float64)[m]
            vals = vals[np.isfinite(vals)]
            return float(np.round(vals.mean(), 5)) if vals.size > 0 else np.nan

        if self._use_2d_bboxes:
            nuc_arr, nuc_map = _index_2d_labels(self._masks_nuclei_2d)
            comp_arr, comp_map = _index_2d_labels(self._masks_complete_2d)
            cyto_arr, cyto_map = _index_2d_labels(self._masks_cyto_no_nuc_2d)
            if comp_arr is not None:
                cell_labels = sorted(comp_map.keys()) if comp_map else [0]
            elif nuc_arr is not None:
                cell_labels = sorted(nuc_map.keys()) if nuc_map else [0]
            else:
                cell_labels = [0]
            n_masks = len(cell_labels)
        else:
            nuc_arr = comp_arr = cyto_arr = None
            nuc_map = comp_map = cyto_map = {}
            cell_labels = []
            if self.masks_nuclei is not None:
                n_masks = len(self.masks_nuclei)
            else:
                n_masks = len(self.masks_complete_cells)

        # Build base column list (excluding dynamically appended spot_size_ch_*)
        list_columns_intensity_nuc = ['nuc_int_ch_' + str(c) for c in range(self.number_color_channels)]
        list_columns_intensity_cyto = ['cyto_int_ch_' + str(c) for c in range(self.number_color_channels)]
        list_columns_intensity_complete_cell = ['complete_cell_int_ch_' + str(c) for c in range(self.number_color_channels)]
        list_intensity_spots = ['spot_int_ch_' + str(c) for c in range(self.number_color_channels)]
        list_nucleus_cytosol_intensity_ratio = ['nuc_cyto_int_ratio_ch_' + str(c) for c in range(self.number_color_channels)]
        list_columns_intensity_pseudo_cyto = ['pseudo_cyto_int_ch_' + str(c) for c in range(self.number_color_channels)]
        list_nucleus_pseudo_cytosol_intensity_ratio = ['nuc_pseudo_cyto_int_ratio_ch_' + str(c) for c in range(self.number_color_channels)]
        list_psfs_amplitude = ['psf_amplitude_ch_' + str(c) for c in range(self.number_color_channels)]
        list_psfs_sigma = ['psf_sigma_ch_' + str(c) for c in range(self.number_color_channels)]
        list_snr = ['snr_ch_' + str(c) for c in range(self.number_color_channels)]
        list_total_intensity = ['total_spot_int_ch_' + str(c) for c in range(self.number_color_channels)]
        base_columns = (
            ['image_id', 'cell_id', 'spot_id', 'nuc_loc_y', 'nuc_loc_x', 'cyto_loc_y', 'cyto_loc_x',
             'nuc_area_px', 'cyto_area_px', 'cell_area_px', 'z', 'y', 'x', 'is_nuc', 'is_cluster',
             'cluster_size', 'spot_type', 'is_cell_fragmented']
            + list_columns_intensity_nuc + list_columns_intensity_cyto + list_columns_intensity_complete_cell
            + list_columns_intensity_pseudo_cyto + list_nucleus_cytosol_intensity_ratio
            + list_nucleus_pseudo_cytosol_intensity_ratio + list_intensity_spots + list_psfs_amplitude
            + list_psfs_sigma + list_snr + list_total_intensity
        )
        spot_size_cols = ['spot_size_ch_' + str(c) for c in range(self.number_color_channels)]
        new_dtypes = {
            'image_id': 'Int64', 'cell_id': 'Int64', 'spot_id': 'Int64', 'is_nuc': 'Int64',
            'is_cluster': 'Int64', 'nuc_loc_y': 'Int64', 'nuc_loc_x': 'Int64',
            'cyto_loc_y': 'Int64', 'cyto_loc_x': 'Int64', 'nuc_area_px': 'Int64',
            'cyto_area_px': 'Int64', 'cell_area_px': 'Int64', 'cluster_size': 'Int64',
            'spot_type': 'Int64', 'is_cell_fragmented': 'Int64',
        }

        # Initializing cell counter and dataframe accumulator
        cell_dfs = []
        if (self.dataframe is not None) and (self.reset_cell_counter == False):
            if not self.dataframe.empty:
                cell_dfs.append(self.dataframe)
                counter_total_cells = np.max(self.dataframe['cell_id'].values) + 1
            else:
                counter_total_cells = 0
        elif (self.dataframe is not None) and (self.reset_cell_counter == True):
            if not self.dataframe.empty:
                cell_dfs.append(self.dataframe)
                counter_total_cells = np.max(self.dataframe['cell_id'].values) - n_masks + 1
            else:
                counter_total_cells = 0
        else:
            counter_total_cells = 0

        # Precompute Z max-projections once for all cells
        max_proj_channels = [np.max(self.image[:, :, :, k], axis=0) for k in range(self.number_color_channels)]
        num_pixels_to_dilate = 30
        bbox_pad = 32

        for id_cell in range(0, n_masks):
            tested_mask_for_border = None

            if self._use_2d_bboxes:
                lbl = cell_labels[id_cell]
                active_slices = [
                    sl for sl in (nuc_map.get(lbl), comp_map.get(lbl), cyto_map.get(lbl))
                    if sl is not None
                ]
                if active_slices:
                    min_y = min(sl[0].start for sl in active_slices)
                    max_y = max(sl[0].stop for sl in active_slices)
                    min_x = min(sl[1].start for sl in active_slices)
                    max_x = max(sl[1].stop for sl in active_slices)
                    y0 = max(0, min_y - bbox_pad)
                    y1 = min(full_h, max_y + bbox_pad)
                    x0 = max(0, min_x - bbox_pad)
                    x1 = min(full_w, max_x + bbox_pad)
                else:
                    y0, y1, x0, x1 = 0, min(full_h, 1), 0, min(full_w, 1)

                cell_mask_comp = (
                    None
                    if comp_arr is None
                    else (
                        np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                        if (lbl == 0 or lbl not in comp_map)
                        else (comp_arr[y0:y1, x0:x1] == lbl).astype(np.uint8)
                    )
                )
                cell_mask_nuc = (
                    None
                    if nuc_arr is None
                    else (
                        np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                        if (lbl == 0 or lbl not in nuc_map)
                        else (nuc_arr[y0:y1, x0:x1] == lbl).astype(np.uint8)
                    )
                )
                if cyto_arr is None:
                    cell_mask_cyto_no_nuc = None
                elif lbl != 0 and lbl in cyto_map:
                    cell_mask_cyto_no_nuc = (cyto_arr[y0:y1, x0:x1] == lbl).astype(np.uint8)
                elif cell_mask_comp is not None and lbl not in nuc_map:
                    cell_mask_cyto_no_nuc = cell_mask_comp.copy()
                else:
                    cell_mask_cyto_no_nuc = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                crop_imgs = [mp[y0:y1, x0:x1] for mp in max_proj_channels]
            else:
                y0, y1, x0, x1 = 0, full_h, 0, full_w
                cell_mask_nuc = self.masks_nuclei[id_cell] if (self.masks_nuclei is not None and len(self.masks_nuclei) > id_cell) else None
                cell_mask_comp = self.masks_complete_cells[id_cell] if (self.masks_complete_cells is not None and len(self.masks_complete_cells) > id_cell) else None
                cell_mask_cyto_no_nuc = self.masks_cytosol_no_nuclei[id_cell] if (self.masks_cytosol_no_nuclei is not None and len(self.masks_cytosol_no_nuclei) > id_cell) else None
                crop_imgs = max_proj_channels

            # calculating nuclear area and center of mass
            if not (self.channels_nucleus in (None, [None])) and cell_mask_nuc is not None:
                nuc_area, nuc_centroid_y, nuc_centroid_x = mask_selector(cell_mask_nuc, calculate_centroid=True, y0=y0, x0=x0)
                selected_mask_nuc = cell_mask_nuc
                dilated_image_mask = binary_dilation(selected_mask_nuc, iterations=num_pixels_to_dilate).astype('int')
                pseudo_cytosol_mask = np.subtract(dilated_image_mask, selected_mask_nuc)
                pseudo_cyto_int = np.zeros(self.number_color_channels)
                tested_mask_for_border = cell_mask_nuc
                nuc_int = np.zeros(self.number_color_channels)
                for k in range(self.number_color_channels):
                    temp_img = crop_imgs[k]
                    nuc_int[k] = _safe_masked_mean(temp_img, cell_mask_nuc)
                    pseudo_cyto_int[k] = _safe_masked_mean(temp_img, pseudo_cytosol_mask)
            else:
                nuc_area, nuc_centroid_y, nuc_centroid_x = 0, 0, 0
                selected_mask_nuc = None
                nuc_int = None
                pseudo_cyto_int = np.zeros(self.number_color_channels)

            # calculating cytosol area and center of mass
            if not (self.channels_cytosol in (None, [None])) and cell_mask_comp is not None:
                cell_area, cyto_centroid_y, cyto_centroid_x = mask_selector(cell_mask_comp, calculate_centroid=True, y0=y0, x0=x0)
                tested_mask_for_border = cell_mask_comp
                complete_cell_int = np.zeros(self.number_color_channels)
                cyto_int = np.zeros(self.number_color_channels)
                for k in range(self.number_color_channels):
                    temp_img = crop_imgs[k]
                    complete_cell_int[k] = _safe_masked_mean(temp_img, cell_mask_comp)
                    if cell_mask_cyto_no_nuc is not None:
                        cyto_int[k] = _safe_masked_mean(temp_img, cell_mask_cyto_no_nuc)
                    else:
                        cyto_int[k] = np.nan
            else:
                complete_cell_int = None
                cell_area, cyto_centroid_y, cyto_centroid_x = 0, 0, 0
                cyto_int = None

            # Calculating ratio between nucleus and cytosol intensity
            nucleus_cytosol_intensity_ratio = np.zeros(self.number_color_channels)
            nucleus_pseudo_cytosol_intensity_ratio = np.zeros(self.number_color_channels)
            if not (self.channels_cytosol in (None, [None])) and not (self.channels_nucleus in (None, [None])) and nuc_int is not None and cyto_int is not None:
                for k in range(self.number_color_channels):
                    if not np.isnan(cyto_int[k]) and cyto_int[k] != 0:
                        nucleus_cytosol_intensity_ratio[k] = nuc_int[k] / cyto_int[k]
                    else:
                        nucleus_cytosol_intensity_ratio[k] = np.nan
                    if np.isfinite(pseudo_cyto_int[k]) and pseudo_cyto_int[k] != 0:
                        nucleus_pseudo_cytosol_intensity_ratio[k] = nuc_int[k] / pseudo_cyto_int[k]
                    else:
                        nucleus_pseudo_cytosol_intensity_ratio[k] = np.nan
            elif (self.channels_cytosol in (None, [None])) and not (self.channels_nucleus in (None, [None])) and nuc_int is not None:
                for k in range(self.number_color_channels):
                    if np.isfinite(pseudo_cyto_int[k]) and pseudo_cyto_int[k] != 0:
                        nucleus_pseudo_cytosol_intensity_ratio[k] = nuc_int[k] / pseudo_cyto_int[k]
                    else:
                        nucleus_pseudo_cytosol_intensity_ratio[k] = np.nan

            if not (self.channels_cytosol in (None, [None])) and not (self.channels_nucleus in (None, [None])) and cell_mask_cyto_no_nuc is not None and cell_mask_comp is not None:
                slected_masks_cytosol_no_nuclei = cell_mask_cyto_no_nuc
                cyto_area, _, _ = mask_selector(cell_mask_cyto_no_nuc, calculate_centroid=False)
                selected_masks_complete_cells = cell_mask_comp
            elif (self.channels_cytosol in (None, [None])) and not (self.channels_nucleus in (None, [None])):
                slected_masks_cytosol_no_nuclei = None
                cyto_area = 0
                selected_masks_complete_cells = None
            elif not (self.channels_cytosol in (None, [None])) and (self.channels_nucleus in (None, [None])) and cell_mask_comp is not None:
                slected_masks_cytosol_no_nuclei = cell_mask_comp
                cyto_area, _, _ = mask_selector(cell_mask_comp, calculate_centroid=False)
                selected_masks_complete_cells = cell_mask_comp
            else:
                slected_masks_cytosol_no_nuclei = None
                if cell_mask_comp is not None:
                    selected_masks_complete_cells = cell_mask_comp
                    cyto_area, _, _ = mask_selector(cell_mask_comp, calculate_centroid=False)
                else:
                    selected_masks_complete_cells = None
                    cyto_area = 0

            # determining if the cell is in the border of the image
            if tested_mask_for_border is None:
                if cell_mask_comp is not None:
                    tested_mask_for_border = cell_mask_comp
                elif cell_mask_nuc is not None:
                    tested_mask_for_border = cell_mask_nuc

            if tested_mask_for_border is not None:
                is_cell_in_border = bool(
                    (y0 == 0 and np.any(tested_mask_for_border[0, :]))
                    or (y1 == full_h and np.any(tested_mask_for_border[-1, :]))
                    or (x0 == 0 and np.any(tested_mask_for_border[:, 0]))
                    or (x1 == full_w and np.any(tested_mask_for_border[:, -1]))
                )
            else:
                is_cell_in_border = False

            cell_df = data_to_df(
                base_columns,
                self.clusters_and_spots,
                mask_nuc=selected_mask_nuc,
                mask_cytosol_only=slected_masks_cytosol_no_nuclei,
                masks_complete_cells=selected_masks_complete_cells,
                nuc_area=nuc_area,
                cyto_area=cyto_area,
                cell_area=cell_area,
                nuc_centroid_y=nuc_centroid_y,
                nuc_centroid_x=nuc_centroid_x,
                cyto_centroid_y=cyto_centroid_y,
                cyto_centroid_x=cyto_centroid_x,
                image_counter=self.image_counter,
                is_cell_in_border=is_cell_in_border,
                spot_type=self.spot_type,
                cell_counter=counter_total_cells,
                nuc_int=nuc_int,
                cyto_int=cyto_int,
                complete_cell_int=complete_cell_int,
                pseudo_cyto_int=pseudo_cyto_int,
                nucleus_cytosol_intensity_ratio=nucleus_cytosol_intensity_ratio,
                nucleus_pseudo_cytosol_intensity_ratio=nucleus_pseudo_cytosol_intensity_ratio,
                y0=y0,
                x0=x0,
            )
            cell_dfs.append(cell_df)
            counter_total_cells += 1

        if cell_dfs:
            result_df = pd.concat(cell_dfs, ignore_index=True)
            result_df = result_df.astype(new_dtypes)
        else:
            result_df = pd.DataFrame(columns=base_columns + spot_size_cols).astype(new_dtypes)
        return result_df


# =============================================================================
# Frozen-safe multi-process helpers for ParticleTracking
# =============================================================================
_TRACKING_SPAWN_POOL = None
_TRACKING_SPAWN_POOL_WORKERS = 0
_TRACKING_SPAWN_POOL_LOCK = threading.Lock()


def _tracking_worker_init():
    """Keep spawned tracking workers headless and avoid BLAS thread oversubscription."""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


def _tracking_probe_pid(task):
    """Top-level picklable probe returning the executing worker process ID."""
    if isinstance(task, (int, float)) and task > 0:
        time.sleep(float(task))
    return os.getpid()


def _shutdown_tracking_pool():
    """Shut down the cached tracking spawn pool cleanly on process exit."""
    global _TRACKING_SPAWN_POOL, _TRACKING_SPAWN_POOL_WORKERS
    with _TRACKING_SPAWN_POOL_LOCK:
        pool = _TRACKING_SPAWN_POOL
        _TRACKING_SPAWN_POOL = None
        _TRACKING_SPAWN_POOL_WORKERS = 0
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


atexit.register(_shutdown_tracking_pool)


def _resolve_worker_count(n_jobs, n_tasks):
    """Resolve joblib-style n_jobs against total CPU count and task count."""
    total_cpus = max(1, cpu_count() or 1)
    if n_jobs is None:
        resolved = total_cpus
    else:
        n_jobs_int = int(n_jobs)
        if n_jobs_int == -1:
            resolved = total_cpus
        elif n_jobs_int < -1:
            resolved = max(1, total_cpus + 1 + n_jobs_int)
        else:
            resolved = max(1, n_jobs_int)
    return max(1, min(resolved, max(1, int(n_tasks))))


def _get_tracking_spawn_pool(n_workers):
    """Return a reusable spawn ProcessPoolExecutor for frozen-bundle tracking."""
    global _TRACKING_SPAWN_POOL, _TRACKING_SPAWN_POOL_WORKERS
    with _TRACKING_SPAWN_POOL_LOCK:
        if _TRACKING_SPAWN_POOL is None or n_workers > _TRACKING_SPAWN_POOL_WORKERS:
            old_pool = _TRACKING_SPAWN_POOL
            _TRACKING_SPAWN_POOL = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_tracking_worker_init,
            )
            _TRACKING_SPAWN_POOL_WORKERS = n_workers
            if old_pool is not None:
                try:
                    old_pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        return _TRACKING_SPAWN_POOL


def _reset_tracking_spawn_pool():
    """Discard a broken spawn pool so the next call creates a fresh one."""
    global _TRACKING_SPAWN_POOL, _TRACKING_SPAWN_POOL_WORKERS
    with _TRACKING_SPAWN_POOL_LOCK:
        old_pool = _TRACKING_SPAWN_POOL
        _TRACKING_SPAWN_POOL = None
        _TRACKING_SPAWN_POOL_WORKERS = 0
    if old_pool is not None:
        try:
            old_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def _run_tracking_parallel(worker_fn, tasks, n_jobs, force_spawn_pool=False):
    """Run per-frame tracking tasks across CPU cores (frozen-safe on macOS/Windows).

    In PyInstaller frozen bundles (or when ``force_spawn_pool=True``), uses a
    cached stdlib ``ProcessPoolExecutor`` with ``spawn`` context so PyInstaller's
    ``multiprocessing.freeze_support()`` dispatches ``--multiprocessing-fork key=value``
    cleanly without spawning duplicate GUI windows. In standard Python/Jupyter
    sessions, uses joblib's default ``loky`` multiprocessing backend.
    """
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []
    n_workers = _resolve_worker_count(n_jobs, n_tasks)
    if n_workers <= 1 or n_tasks <= 1 or multiprocessing.current_process().daemon:
        return [worker_fn(task) for task in tasks]
    if force_spawn_pool or is_frozen_bundle():
        if not force_spawn_pool and n_tasks < 4 and _TRACKING_SPAWN_POOL is None:
            return [worker_fn(task) for task in tasks]
        pool_workers = _resolve_worker_count(n_jobs, max(n_tasks, cpu_count() or 1))
        chunksize = max(1, n_tasks // (n_workers * 4))
        for attempt in range(2):
            pool = _get_tracking_spawn_pool(pool_workers)
            try:
                return list(pool.map(worker_fn, tasks, chunksize=chunksize))
            except BrokenProcessPool:
                _reset_tracking_spawn_pool()
                if attempt == 1:
                    raise
    return Parallel(n_jobs=n_workers, batch_size=1)(
        delayed(worker_fn)(task) for task in tasks
    )


def _track_random_frame_worker(task):
    """Top-level picklable worker for ParticleTracking random-control frames."""
    t, clusters_array, image_frame, mask_t, mask_nuc_t, mask_cyto_t, cfg = task
    dp = DataProcessing(
        clusters_and_spots=clusters_array,
        image=image_frame,
        masks_complete_cells=mask_t,
        masks_nuclei=mask_nuc_t,
        masks_cytosol_no_nuclei=mask_cyto_t,
        channels_cytosol=cfg['channels_cytosol'],
        channels_nucleus=cfg['channels_nucleus'],
        yx_spot_size_in_px=cfg['yx_spot_size_in_px'],
        spot_type=cfg['spot_type'],
        dataframe=None,
        reset_cell_counter=True,
        image_counter=0,
        number_color_channels=cfg['number_color_channels'],
        use_maximum_projection=cfg['use_maximum_projection'],
        use_fixed_size_for_intensity_calculation=cfg['use_fixed_size_for_intensity_calculation'],
        fast_gaussian_fit=cfg['fast_gaussian_fit'],
        snr_method=cfg['snr_method'],
    )
    df_processed = dp.get_dataframe()
    df_processed['frame'] = t
    return df_processed


def _track_spot_frame_worker(task):
    """Top-level picklable worker for ParticleTracking per-frame spot detection."""
    i, image_frame, mask_frame, mask_nuc_frame, mask_cyto_no_nuc_frame, cfg = task
    if cfg.get('verbose') and mask_frame is not None:
        unique_ids = np.unique(mask_frame)
        n_cells = len(unique_ids[unique_ids > 0])
        print(f"[Frame {i:03d}] Complete Cell Mask: {n_cells} cells, IDs={unique_ids[unique_ids > 0]}, Shape={mask_frame.shape}")

    dataframe, _, _ = SpotDetection(
        image_frame,
        channels_spots=cfg['channels_spots'],
        channels_cytosol=cfg['channels_cytosol'],
        channels_nucleus=cfg['channels_nucleus'],
        masks_complete_cells=mask_frame,
        masks_nuclei=mask_nuc_frame,
        masks_cytosol_no_nuclei=mask_cyto_no_nuc_frame,
        list_voxels=cfg['list_voxels'],
        show_plot=False,
        save_files=False,
        cluster_radius_nm=cfg['cluster_radius_nm'],
        threshold_for_spot_detection=cfg['threshold_for_spot_detection'],
        yx_spot_size_in_px=cfg['yx_spot_size_in_px'],
        z_spot_size_in_px=cfg['z_spot_size_in_px'],
        use_trackpy=cfg['use_trackpy'],
        use_maximum_projection=cfg['use_maximum_projection'],
        use_fixed_size_for_intensity_calculation=cfg['use_fixed_size_for_intensity_calculation'],
        fast_gaussian_fit=cfg['fast_gaussian_fit'],
        snr_method=cfg['snr_method'],
        reference_threshold=cfg['reference_threshold'],
    ).get_dataframe()
    dataframe['frame'] = i
    return dataframe


class ParticleTracking:
    """Multi-frame spot detection and particle linking for time-lapse imaging.
    
    Detects spots in each frame and links them into trajectories using TrackPy
    or BigFISH. Supports 3D coordinates, cluster separation, and random control.
    
    Args:
        image: 5D image array [T, Z, Y, X, C].
        channels_spots: Channel index or list of indices for spot detection.
        list_voxels: [voxel_z_nm, voxel_yx_nm] voxel sizes.
        channels_cytosol: Channel indices for cytosol visualization.
        channels_nucleus: Channel indices for nucleus visualization.
        remove_clusters: Remove spots in clusters. Defaults to False.
        maximum_spots_cluster: Max spots per cluster to keep. Defaults to None.
        min_length_trajectory: Minimum trajectory length. Defaults to 10.
        threshold_for_spot_detection: Detection threshold. Defaults to None (auto).
        masks: Cell mask [Y, X] or [T, Y, X]. Defaults to None.
        masks_nuclei: Nucleus mask [Y, X] or [T, Y, X]. Defaults to None.
        masks_cytosol_no_nuclei: Cytosol mask [Y, X] or [T, Y, X]. Defaults to None.
        memory: Frames a particle can disappear. Defaults to 0.
        yx_spot_size_in_px: XY spot size in pixels. Defaults to 5.
        z_spot_size_in_px: Z spot size in pixels. Defaults to 2.
        cluster_radius_nm: Cluster radius in nm. Defaults to voxel_yx * 4.
        link_particles: Link spots into trajectories. Defaults to True.
        use_trackpy: Use TrackPy (2D). Defaults to False (uses BigFISH 3D).
        use_maximum_projection: Use Z max-projection. Defaults to False.
        separate_clusters_and_spots: Separate cluster/spot tracking. Defaults to False.
        maximum_range_search_pixels: Linking search range in pixels. Defaults to 10.
        link_using_3d_coordinates: Use 3D coordinates for linking. Defaults to False.
        neighbor_strategy: 'KDTree' or 'BTree'. Defaults to 'KDTree'.
        generate_random_particles: Generate random control spots. Defaults to False.
        number_of_random_particles_trajectories: Number of random trajectories.
        step_size_in_sec: Time step for trajectories. Defaults to 1.0.
        fast_gaussian_fit: Use moment-based PSF estimation. Defaults to False.
        verbose: Print progress messages. Defaults to False.
        use_fixed_threshold: Compute frame-0 reference threshold for all frames. Defaults to True.
        snr_method: SNR calculation method ('disk_doughnut' or 'peak'). Defaults to 'disk_doughnut'.
        random_seed: Optional RNG seed for reproducible random-control spots. Defaults to None.
    
    Attributes:
        list_dfs_traj: List of DataFrames per channel with trajectory data.
            DataFrame columns include: frame, particle, x, y, z, spot_type, 
            intensity, intensity_snr, is_nuc, is_cluster, cluster_size.
            spot_type contains the actual imaging channel number (not index).
    """
    
    def __init__(self, image, channels_spots, list_voxels, channels_cytosol, channels_nucleus,
                 remove_clusters=False, maximum_spots_cluster=None, min_length_trajectory=10,
                 threshold_for_spot_detection=None, masks=None, masks_nuclei=None, masks_cytosol_no_nuclei=None,
                 memory=0, yx_spot_size_in_px=5, z_spot_size_in_px=2,
                 cluster_radius_nm=None, link_particles=True, use_trackpy=False,
                 use_fixed_size_for_intensity_calculation=True, number_cores=None,
                 use_maximum_projection=False, separate_clusters_and_spots=False,
                 maximum_range_search_pixels=10, link_using_3d_coordinates=False,
                 neighbor_strategy='KDTree', generate_random_particles=False,
                 number_of_random_particles_trajectories=None, step_size_in_sec=1.0, 
                 fast_gaussian_fit=False, verbose=False, use_fixed_threshold=True,
                 snr_method='disk_doughnut', random_seed=None, reference_threshold=None):

        self.verbose = verbose
        if len(image.shape) != 5:
            raise ValueError('The image must have 5 dimensions [T, Z, Y, X, C].')
        if neighbor_strategy not in ('KDTree', 'BTree'):
            raise ValueError(f"neighbor_strategy must be 'KDTree' or 'BTree', got {neighbor_strategy!r}.")

        self.image = image
        # Ensure channels_spots is a list.
        if not isinstance(channels_spots, list):
            self.channels_spots = [channels_spots]
        else:
            self.channels_spots = channels_spots
        self.masks = masks if masks is not None else np.ones(image.shape[2:4], dtype=bool)
        self.masks_nuclei = masks_nuclei
        self.masks_cytosol_no_nuclei = masks_cytosol_no_nuclei
        
        
        # Normalize masks to TYX format for per-frame tracking support
        # If YX [Y,X] mask is passed, expand to TYX [T,Y,X] by tiling
        T = image.shape[0]
        self.masks_tyx = self._normalize_mask_to_tyx(self.masks, T)
        self.masks_nuclei_tyx = self._normalize_mask_to_tyx(masks_nuclei, T)
        self.masks_cytosol_no_nuclei_tyx = self._normalize_mask_to_tyx(masks_cytosol_no_nuclei, T)
        self.channels_cytosol = channels_cytosol
        self.channels_nucleus = channels_nucleus
        if isinstance(threshold_for_spot_detection, (list, tuple, np.ndarray)):
            if len(threshold_for_spot_detection) == 1 and len(self.channels_spots) > 1:
                self.threshold_for_spot_detection = [threshold_for_spot_detection[0]] * len(self.channels_spots)
            else:
                self.threshold_for_spot_detection = list(threshold_for_spot_detection)
        else:
            self.threshold_for_spot_detection = [threshold_for_spot_detection] * len(self.channels_spots)
        if reference_threshold is None:
            self.reference_threshold = None
        elif isinstance(reference_threshold, (list, tuple, np.ndarray)):
            if len(reference_threshold) == 1 and len(self.channels_spots) > 1:
                self.reference_threshold = [reference_threshold[0]] * len(self.channels_spots)
            else:
                self.reference_threshold = list(reference_threshold)
        else:
            self.reference_threshold = [reference_threshold] * len(self.channels_spots)
        self.number_time_points = image.shape[0]
        self.number_color_channels = image.shape[-1]
        self.min_length_trajectory = min_length_trajectory
        self.memory = memory
        if number_cores is None:
            self.NUMBER_OF_CORES = cpu_count()
        else:
            self.NUMBER_OF_CORES = number_cores
        # Spot properties & voxel validation
        self.list_voxels = _validate_list_voxels(list_voxels, use_maximum_projection, default_voxels=[500, 160])
        voxel_z_val, voxel_yx_val = self.list_voxels
        self.yx_spot_size_in_px = yx_spot_size_in_px
        self.z_spot_size_in_px = z_spot_size_in_px
        # Cluster properties.
        if cluster_radius_nm is None:
            self.cluster_radius_nm = int(voxel_yx_val * 4)
        else:
            self.cluster_radius_nm = cluster_radius_nm
        self.remove_clusters = remove_clusters
        self.maximum_spots_cluster = maximum_spots_cluster
        self.separate_clusters_and_spots = separate_clusters_and_spots
        
        # Compute spot radius in pixels.
        self.spot_radius_px = detection.get_object_radius_pixel(
            voxel_size_nm=(voxel_z_val, voxel_yx_val, voxel_yx_val),
            object_radius_nm=(voxel_z_val*(z_spot_size_in_px//2),
                              voxel_yx_val*(yx_spot_size_in_px//2),
                              voxel_yx_val*(yx_spot_size_in_px//2)),
            ndim=3
        )
        self.link_particles = link_particles
        self.use_trackpy = use_trackpy
        self.maximum_range_search_pixels = maximum_range_search_pixels
        self.use_maximum_projection = use_maximum_projection
        self.use_fixed_size_for_intensity_calculation = use_fixed_size_for_intensity_calculation
        self.snr_method = snr_method
        self.link_using_3d_coordinates = link_using_3d_coordinates
        self.neighbor_strategy = neighbor_strategy
        # Random control parameters.
        self.generate_random_particles = generate_random_particles
        if self.generate_random_particles and (number_of_random_particles_trajectories is None):
            logging.warning("Number of random particles not specified; defaulting to 50.")
            number_of_random_particles_trajectories = 50
        self.number_of_random_particles_trajectories = number_of_random_particles_trajectories
        if step_size_in_sec is None or not np.isfinite(float(step_size_in_sec)) or float(step_size_in_sec) <= 0:
            raise ValueError(f"step_size_in_sec must be finite and > 0, got {step_size_in_sec!r}.")
        self.step_size_in_sec = float(step_size_in_sec)
        self.fast_gaussian_fit = fast_gaussian_fit
        self.use_fixed_threshold = use_fixed_threshold
        self.random_seed = random_seed

    def _compute_reference_threshold(self):
        """Compute detection threshold from the first non-empty mask frame for fixed-threshold mode.

        Runs spot detection on the first frame containing foreground pixels
        (without intensity fitting) to determine the absolute threshold on the
        filtered image. This threshold is then reused for all subsequent frames,
        bypassing per-frame normalization.

        Returns:
            float or list or None: Absolute threshold(s) on the filtered image.
        """
        use_nuc_only = (
            self.channels_cytosol in (None, [None])
            and self.channels_nucleus not in (None, [None])
            and self.masks_nuclei_tyx is not None
        )
        scan_masks = self.masks_nuclei_tyx if use_nuc_only else self.masks_tyx
        ref_t = None
        if scan_masks is None:
            ref_t = 0
        else:
            mask_is_static = hasattr(scan_masks, 'strides') and scan_masks.strides[0] == 0
            if mask_is_static:
                ref_t = 0 if np.any(scan_masks[0] > 0) else None
            else:
                for t in range(self.number_time_points):
                    if np.any(scan_masks[t] > 0):
                        ref_t = t
                        break
        if ref_t is None:
            return None

        frame_ref = self.image[ref_t]
        mask_frame_ref = self.masks_tyx[ref_t] if self.masks_tyx is not None else None
        mask_nuc_frame_ref = self.masks_nuclei_tyx[ref_t] if self.masks_nuclei_tyx is not None else None
        mask_cyto_frame_ref = self.masks_cytosol_no_nuclei_tyx[ref_t] if self.masks_cytosol_no_nuclei_tyx is not None else None

        _, _, thresholds = SpotDetection(
            frame_ref,
            channels_spots=self.channels_spots,
            channels_cytosol=self.channels_cytosol,
            channels_nucleus=self.channels_nucleus,
            masks_complete_cells=mask_frame_ref,
            masks_nuclei=mask_nuc_frame_ref,
            masks_cytosol_no_nuclei=mask_cyto_frame_ref,
            list_voxels=self.list_voxels,
            show_plot=False,
            save_files=False,
            cluster_radius_nm=self.cluster_radius_nm,
            threshold_for_spot_detection=self.threshold_for_spot_detection,
            yx_spot_size_in_px=self.yx_spot_size_in_px,
            z_spot_size_in_px=self.z_spot_size_in_px,
            use_trackpy=self.use_trackpy,
            use_maximum_projection=self.use_maximum_projection,
            calculate_intensity=False,
            use_fixed_size_for_intensity_calculation=self.use_fixed_size_for_intensity_calculation,
            fast_gaussian_fit=self.fast_gaussian_fit,
            snr_method=self.snr_method,
        ).get_dataframe()
        # Return scalar for single-channel callers, or per-channel list for multi-channel callers
        if not thresholds:
            return None
        return thresholds[0] if len(thresholds) == 1 else thresholds

    def _normalize_mask_to_tyx(self, mask, T):
        """
        Normalize a mask to TYX [T, Y, X] format for per-frame tracking.
        STRICT MODE: Raises error if mask dimensions do not match T.
        
        Parameters
        ----------
        mask : ndarray or None
            Input mask - can be YX [Y,X] (static) or TYX [T,Y,X] (dynamic).
        T : int
            Number of timepoints
            
        Returns
        -------
        ndarray or None
            Mask in TYX format, or None if input is None
        """
        if mask is None:
            return None

        # Normalize single-label binary masks (e.g. 0/255 TIFF exports) to 0/1
        mask = np.asarray(mask)
        nz = np.unique(mask[mask > 0])
        if len(nz) == 1 and nz[0] > 1:
            mask = (mask > 0).astype(np.int32)
        
        # Log original mask info for debugging (only if verbose)
        if self.verbose:
            print(f"[ParticleTracking._normalize_mask_to_tyx] Input mask shape: {mask.shape}, ndim: {mask.ndim}, T={T}")
        
        if mask.ndim == 2:
            # YX [Y, X] -> tile to TYX [T, Y, X]
            if self.verbose:
                print(f"[ParticleTracking] Expanding YX mask {mask.shape} to TYX [{T}, {mask.shape[0]}, {mask.shape[1]}] (static mask across all frames)")
            return np.broadcast_to(mask[np.newaxis, :, :], (T, mask.shape[0], mask.shape[1]))
        elif mask.ndim == 3:
            # Handle edge case: 3D mask with unusual dimensions that suggest incorrect indexing
            # e.g., (1, 512, 3) or (512, 512, 3) where 3 is channels, not X dimension
            if mask.shape[2] <= 10 and mask.shape[0] > mask.shape[2] and mask.shape[1] > mask.shape[2]:
                # This looks like [Y, X, C] or [T, Y, C] where C was kept by mistake
                # Try to squeeze or reduce to 2D
                if self.verbose:
                    print(f"[WARNING] 3D mask {mask.shape} appears to have small third dimension (likely channels). Attempting to fix.")
                if mask.shape[2] == 1:
                    # Just squeeze the last dimension
                    mask_2d = mask[:, :, 0]
                else:
                    # Take max across what looks like a channel dimension
                    mask_2d = np.max(mask, axis=-1)
                if self.verbose:
                    print(f"[ParticleTracking] Reduced to 2D mask {mask_2d.shape}, expanding to TYX [{T}, {mask_2d.shape[0]}, {mask_2d.shape[1]}]")
                return np.broadcast_to(mask_2d[np.newaxis, :, :], (T, mask_2d.shape[0], mask_2d.shape[1]))
            
            # Handle edge case: (1, Y, X) where first dimension is singleton
            if mask.shape[0] == 1 and mask.shape[1] > 10 and mask.shape[2] > 10:
                # Single frame mask, tile to T frames
                if self.verbose:
                    print(f"[ParticleTracking] Expanding single-frame 3D mask {mask.shape} to TYX [{T}, {mask.shape[1]}, {mask.shape[2]}]")
                return np.broadcast_to(mask, (T, mask.shape[1], mask.shape[2]))
            
            # Standard TYX case: Check if first dim matches T
            if mask.shape[0] == T:
                # TYX format - verify masks actually vary across time
                unique_per_frame = np.array([len(np.unique(mask[t])) for t in range(min(T, 5))])
                if self.verbose:
                    if np.any(unique_per_frame > 1):  # At least one frame has cells
                        print(f"[ParticleTracking] Using TYX mask as-is: {mask.shape} (time-varying)")
                    else:
                        print(f"[WARNING] TYX mask {mask.shape} is all zeros/background. Using as-is.")
                return mask
            else:
                # Dimension mismatch: T != mask.shape[0]
                error_msg = (
                    f"Mask dimension mismatch! Expected {T} frames, but mask has {mask.shape[0]} frames/slices.\n"
                    f"Cellpose may have segmented fewer frames than the video contains.\n"
                    f"Please ensure segmentation covers all frames or start/end points match."
                )
                raise ValueError(error_msg)
        else:
            if self.verbose:
                print(f"[WARNING] Unknown mask format {mask.shape}, using as-is (may cause errors)")
            return mask

    def run(self):
        use_nuc_only_mask = (
            self.channels_cytosol in (None, [None])
            and self.channels_nucleus not in (None, [None])
            and self.masks_nuclei is not None
        )
        mask_for_assign = self.masks_nuclei if use_nuc_only_mask else self.masks
        mask_tyx_for_assign = self.masks_nuclei_tyx if use_nuc_only_mask else self.masks_tyx

        # --- RANDOM MODE: Process frame-by-frame for random spot trajectories ---
        if self.generate_random_particles:
            T = self.number_time_points
            rows = []
            # Build rows in the same format as TrackPyDetection output:
            # Each row: [image_id, cell_id, spot_id, nuc_loc_y, nuc_loc_x, cyto_loc_y, cyto_loc_x,
            #            nuc_area_px, cyto_area_px, cell_area_px, z, y, x, cluster_size, spot_type, is_cell_fragmented, frame]
            expected_columns = ['image_id', 'cell_id', 'spot_id', 'nuc_loc_y', 'nuc_loc_x',
                                'cyto_loc_y', 'cyto_loc_x', 'nuc_area_px', 'cyto_area_px', 'cell_area_px',
                                'z', 'y', 'x', 'cluster_size', 'spot_type', 'is_cell_fragmented', 'frame']
            if mask_for_assign.ndim == 2:
                mask_spatial = mask_for_assign
            elif mask_tyx_for_assign is not None:
                mask_spatial = (
                    mask_tyx_for_assign[0]
                    if (hasattr(mask_tyx_for_assign, 'strides') and mask_tyx_for_assign.strides[0] == 0)
                    else np.max(mask_tyx_for_assign, axis=0)
                )
            elif mask_for_assign.ndim >= 3:
                mask_spatial = np.max(mask_for_assign, axis=0)
            else:
                raise ValueError("Invalid mask dimensions.")

            # Build movie-wide sorted positive-label -> cell_id map matching ordinary tracking
            mask_is_static_rand = (
                mask_tyx_for_assign is None
                or (hasattr(mask_tyx_for_assign, 'strides') and mask_tyx_for_assign.strides[0] == 0)
            )
            if mask_is_static_rand:
                rand_active_labels = sorted(int(v) for v in np.unique(mask_spatial) if v > 0)
            else:
                rand_lbl_set = set()
                for t in range(T):
                    for v in np.unique(mask_tyx_for_assign[t]):
                        if v > 0:
                            rand_lbl_set.add(int(v))
                rand_active_labels = sorted(rand_lbl_set)
            rand_label_to_cell_id = {lbl: idx for idx, lbl in enumerate(rand_active_labels)}

            indices = np.argwhere(mask_spatial > 0)  # Only non-zero (inside mask)
            n_rand = self.number_of_random_particles_trajectories
            if len(indices) == 0:
                raise ValueError("The mask is empty; cannot generate random locations.")
            replace = n_rand > len(indices)
            rng = np.random.default_rng(self.random_seed)
            chosen = indices[rng.choice(len(indices), size=n_rand, replace=replace)]
            if self.use_maximum_projection:
                z_vals = np.zeros(n_rand, dtype=int)
            else:
                z_vals = rng.integers(0, int(self.image.shape[1]), size=n_rand)

            for i in range(n_rand):
                y, x = int(chosen[i, 0]), int(chosen[i, 1])
                z = int(z_vals[i])
                mask_value = int(mask_spatial[y, x])
                cell_id = rand_label_to_cell_id.get(mask_value, 0)
                for t in range(T):
                    rows.append({
                        'image_id': 0,
                        'cell_id': cell_id,
                        'spot_id': i,
                        'nuc_loc_y': np.nan,
                        'nuc_loc_x': np.nan,
                        'cyto_loc_y': np.nan,
                        'cyto_loc_x': np.nan,
                        'nuc_area_px': np.nan,
                        'cyto_area_px': np.nan,
                        'cell_area_px': np.nan,
                        'z': z,
                        'y': y,
                        'x': x,
                        'cluster_size': 1,
                        'spot_type': self.channels_spots[0],  # Use actual channel number
                        'is_cell_fragmented': 0,
                        'frame': t
                    })
            df_random = pd.DataFrame(rows, columns=expected_columns)
            # Prepare image and mask for intensity extraction.
            if self.use_maximum_projection:
                # Max projection of IMAGE along Z (axis 1) -> [T, Y, X, C]
                image_proj = np.max(self.image, axis=1, keepdims=False) 
            else:
                image_proj = self.image

            # Process each frame in parallel (frozen-safe multiprocessing).
            random_cfg = {
                'channels_cytosol': self.channels_cytosol,
                'channels_nucleus': self.channels_nucleus,
                'yx_spot_size_in_px': self.yx_spot_size_in_px,
                'spot_type': self.channels_spots[0],
                'number_color_channels': self.number_color_channels,
                'use_maximum_projection': self.use_maximum_projection,
                'use_fixed_size_for_intensity_calculation': self.use_fixed_size_for_intensity_calculation,
                'fast_gaussian_fit': self.fast_gaussian_fit,
                'snr_method': self.snr_method,
            }
            empty_clusters = np.empty((0, 5), dtype=float)
            grouped_random = {
                int(f_idx): grp[['z', 'y', 'x', 'cluster_size', 'spot_id']].to_numpy(dtype=float)
                for f_idx, grp in df_random.groupby('frame', sort=False)
            } if not df_random.empty else {}
            random_tasks = [
                (
                    t,
                    grouped_random.get(t, empty_clusters),
                    image_proj[t],
                    self.masks_tyx[t] if self.masks_tyx is not None else None,
                    self.masks_nuclei_tyx[t] if self.masks_nuclei_tyx is not None else None,
                    self.masks_cytosol_no_nuclei_tyx[t] if self.masks_cytosol_no_nuclei_tyx is not None else None,
                    random_cfg,
                )
                for t in range(T)
            ]
            processed_frames = _run_tracking_parallel(
                _track_random_frame_worker, random_tasks, self.NUMBER_OF_CORES
            )
            # Filter out None results and check for empty list
            processed_frames = [df for df in processed_frames if df is not None and len(df) > 0]
            if not processed_frames:
                logging.warning("No spots detected in any frame")
                return [pd.DataFrame()], self.image
            df_complete = pd.concat(processed_frames, ignore_index=True)
            if 'spot_id' in df_complete.columns:
                df_complete = df_complete[df_complete['spot_id'] >= 0].reset_index(drop=True)
                if df_complete.empty:
                    return [pd.DataFrame()], self.image
                df_complete['particle'] = df_complete['spot_id'].astype(int)
            # Overwrite DataProcessing's frame-local cell_id with the movie-wide mapping
            if rand_label_to_cell_id and not df_complete.empty and {'frame', 'y', 'x'}.issubset(df_complete.columns):
                mh, mw = mask_spatial.shape[-2], mask_spatial.shape[-1]
                rf = df_complete['frame'].astype(int).to_numpy()
                ry = np.round(df_complete['y'].astype(float).to_numpy()).astype(int)
                rx = np.round(df_complete['x'].astype(float).to_numpy()).astype(int)
                in_b = (ry >= 0) & (ry < mh) & (rx >= 0) & (rx < mw)
                raw_lbls = np.zeros(len(df_complete), dtype=int)
                if mask_tyx_for_assign is not None:
                    raw_lbls[in_b] = mask_tyx_for_assign[rf[in_b], ry[in_b], rx[in_b]].astype(int)
                else:
                    raw_lbls[in_b] = mask_for_assign[ry[in_b], rx[in_b]].astype(int)
                mapped_cids = [
                    rand_label_to_cell_id[int(l)] if int(l) in rand_label_to_cell_id else int(c)
                    for l, c in zip(raw_lbls, df_complete['cell_id'].fillna(0).astype(int).to_numpy())
                ]
                df_complete['cell_id'] = pd.array(mapped_cids, dtype='Int64')
            if not df_complete.empty and {'cell_id', 'spot_type', 'particle'}.issubset(df_complete.columns):
                df_complete['unique_particle'] = (
                    df_complete['cell_id'].astype(int).astype(str) + '_' +
                    df_complete['spot_type'].astype(int).astype(str) + '_' +
                    df_complete['particle'].astype(int).astype(str)
                )
            df_complete['time'] = df_complete['frame'] * self.step_size_in_sec
            return [df_complete], self.image
        else:
            # Resolve reference threshold(s): explicit caller reference_threshold takes priority;
            # otherwise fixed-threshold mode derives from the first non-empty mask frame even when
            # threshold_for_spot_detection is None / [None].
            reference_threshold = None
            if self.reference_threshold is not None:
                if any(r is None for r in self.reference_threshold) and self.use_fixed_threshold:
                    auto_ref = self._compute_reference_threshold()
                    auto_list = (
                        auto_ref
                        if isinstance(auto_ref, list)
                        else [auto_ref] * len(self.channels_spots)
                    )
                    reference_threshold = [
                        r if r is not None else a
                        for r, a in zip(self.reference_threshold, auto_list)
                    ]
                else:
                    reference_threshold = self.reference_threshold
                if len(reference_threshold) == 1:
                    reference_threshold = reference_threshold[0]
            elif self.use_fixed_threshold:
                reference_threshold = self._compute_reference_threshold()
                if self.verbose:
                    print(f"[ParticleTracking] Fixed threshold mode: reference_threshold={reference_threshold}")

            spot_cfg = {
                'channels_spots': self.channels_spots,
                'channels_cytosol': self.channels_cytosol,
                'channels_nucleus': self.channels_nucleus,
                'list_voxels': self.list_voxels,
                'cluster_radius_nm': self.cluster_radius_nm,
                'threshold_for_spot_detection': self.threshold_for_spot_detection,
                'yx_spot_size_in_px': self.yx_spot_size_in_px,
                'z_spot_size_in_px': self.z_spot_size_in_px,
                'use_trackpy': self.use_trackpy,
                'use_maximum_projection': self.use_maximum_projection,
                'use_fixed_size_for_intensity_calculation': self.use_fixed_size_for_intensity_calculation,
                'fast_gaussian_fit': self.fast_gaussian_fit,
                'snr_method': self.snr_method,
                'reference_threshold': reference_threshold,
                'verbose': self.verbose,
            }
            image_for_spot_tasks = (
                np.max(self.image, axis=1, keepdims=True)
                if self.use_maximum_projection and self.image.shape[1] > 1
                else self.image
            )
            spot_tasks = [
                (
                    i,
                    image_for_spot_tasks[i],
                    self.masks_tyx[i] if self.masks_tyx is not None else None,
                    self.masks_nuclei_tyx[i] if self.masks_nuclei_tyx is not None else None,
                    self.masks_cytosol_no_nuclei_tyx[i] if self.masks_cytosol_no_nuclei_tyx is not None else None,
                    spot_cfg,
                )
                for i in range(self.number_time_points)
            ]
            dataframes = _run_tracking_parallel(
                _track_spot_frame_worker, spot_tasks, self.NUMBER_OF_CORES
            )
            df_all = pd.concat(dataframes, ignore_index=True)
            df_all['time'] = df_all['frame'] * self.step_size_in_sec
            

            def particle_linking(df, search_range=None,
                    min_length_trajectory=10, memory=0, pos_columns=None):
                if df is None or df.empty:
                    return pd.DataFrame()
                if search_range is None:
                    search_range = np.linspace(0.5, 5, 5)
                if pos_columns is None:
                    pos_columns = ['x', 'y', 'z']
                list_df = []
                quality_metrics = []
                last_oversize = None
                metric_threshold = 3  # minimal threshold just to remove noise
                for search_distance in search_range:
                    try:
                        linked = tp.link(df, search_distance, pos_columns=pos_columns,
                                        memory=memory, neighbor_strategy=self.neighbor_strategy,
                                        adaptive_stop=0.5, adaptive_step=0.95)
                    except tp.SubnetOversizeException as exc:
                        last_oversize = exc
                        list_df.append(pd.DataFrame())
                        quality_metrics.append(0)
                        continue
                    list_df.append(linked.copy())
                    temp_filtered = tp.filter_stubs(linked, threshold=metric_threshold)
                    if 'particle' in temp_filtered.columns:
                        num_trajectories = len(temp_filtered['particle'].unique())
                        avg_length = (temp_filtered.groupby('particle').size().mean()
                                    if num_trajectories > 0 else 0)
                        metric = num_trajectories * avg_length
                    else:
                        metric = 0
                    quality_metrics.append(metric)
                if all(d.empty for d in list_df) and last_oversize is not None:
                    raise last_oversize
                best_linked = list_df[np.argmax(quality_metrics)]
                if best_linked.empty:
                    return best_linked
                return tp.filter_stubs(best_linked, threshold=min_length_trajectory)

            def linking_2D(df, search_distance=10, min_length_trajectory=10,
                        memory=0, pos_columns=None):
                if df is None or df.empty:
                    return pd.DataFrame()
                if pos_columns is None:
                    pos_columns = ['x', 'y']
                linked = tp.link(df, search_distance, pos_columns=pos_columns,
                                memory=memory, neighbor_strategy=self.neighbor_strategy,
                                adaptive_stop=0.5, adaptive_step=0.95)
                return tp.filter_stubs(linked, threshold=min_length_trajectory)

            list_dfs_traj = []
            counter = 0
            # Detect static masks once (broadcast_to produces stride=0 on time axis)
            mask_is_static = (
                mask_tyx_for_assign is None
                or (hasattr(mask_tyx_for_assign, 'strides') and mask_tyx_for_assign.strides[0] == 0)
            )
            reference_mask = mask_tyx_for_assign[0] if mask_tyx_for_assign is not None else mask_for_assign
            if mask_is_static:
                active_mask_labels = np.unique(reference_mask[reference_mask > 0])
            else:
                lbl_set = set()
                for t in range(self.number_time_points):
                    mt = mask_tyx_for_assign[t]
                    for v in np.unique(mt):
                        if v > 0:
                            lbl_set.add(int(v))
                active_mask_labels = np.array(sorted(lbl_set), dtype=int)
            number_masks = int(active_mask_labels[-1]) if len(active_mask_labels) > 0 else 0

            # Iterate over actual channel numbers (spot_type now stores actual channel, not index)
            for spot_type in self.channels_spots:
                df_spot = df_all[df_all['spot_type'] == spot_type]
                if number_masks > 0:
                    # --- Vectorized mask assignment (replaces per-frame per-mask loop) ---
                    edge_exclusion_px = 2
                    mask_dfs = []
                    if not df_spot.empty:
                        spot_frames = df_spot['frame'].values.astype(int)
                        spot_ys = np.round(df_spot['y'].values).astype(int)
                        spot_xs = np.round(df_spot['x'].values).astype(int)
                        mask_h, mask_w = reference_mask.shape[-2], reference_mask.shape[-1]

                        # Bounds check (equivalent to spots_in_mask validation)
                        in_bounds = ((spot_ys >= 0) & (spot_ys < mask_h) &
                                     (spot_xs >= 0) & (spot_xs < mask_w))
                        raw_cell_ids = np.zeros(len(df_spot), dtype=int)
                        if mask_tyx_for_assign is not None:
                            raw_cell_ids[in_bounds] = mask_tyx_for_assign[
                                spot_frames[in_bounds], spot_ys[in_bounds], spot_xs[in_bounds]
                            ].astype(int)
                        else:
                            raw_cell_ids[in_bounds] = mask_for_assign[
                                spot_ys[in_bounds], spot_xs[in_bounds]
                            ].astype(int)

                        # Distance transforms for edge exclusion (never retain full T*Y*X EDT caches)
                        unique_cids = np.unique(raw_cell_ids[raw_cell_ids > 0])
                        edge_valid = np.zeros(len(df_spot), dtype=bool)

                        for cid in unique_cids:
                            in_cell = raw_cell_ids == cid
                            if not np.any(in_cell):
                                continue
                            cell_ys = spot_ys[in_cell]
                            cell_xs = spot_xs[in_cell]
                            if mask_is_static:
                                # Static mask: single EDT, vectorized lookup
                                dist_map = distance_transform_edt(
                                    (reference_mask == cid).astype(np.uint8))
                                edge_valid[in_cell] = dist_map[cell_ys, cell_xs] > edge_exclusion_px
                            else:
                                # Time-varying: compute EDT one unique frame at a time and discard
                                cell_frames = spot_frames[in_cell]
                                dists = np.zeros(np.sum(in_cell), dtype=float)
                                for fidx in np.unique(cell_frames):
                                    mf = mask_tyx_for_assign[fidx] if mask_tyx_for_assign is not None else mask_for_assign
                                    dist_map = distance_transform_edt((mf == cid).astype(np.uint8))
                                    fsel = cell_frames == fidx
                                    dists[fsel] = dist_map[cell_ys[fsel], cell_xs[fsel]]
                                edge_valid[in_cell] = dists > edge_exclusion_px

                        # Assign results to DataFrame copy
                        df_spot = df_spot.copy()
                        df_spot['_cell_id'] = raw_cell_ids
                        df_spot['_edge_valid'] = edge_valid
                        df_valid = df_spot[(df_spot['_cell_id'] > 0) & df_spot['_edge_valid']]
                    else:
                        df_valid = pd.DataFrame()

                    for cell_idx, index_mask in enumerate(active_mask_labels):
                        if not df_valid.empty:
                            df_particles = df_valid[df_valid['_cell_id'] == index_mask].drop(
                                columns=['_cell_id', '_edge_valid']).reset_index(drop=True)
                        else:
                            df_particles = pd.DataFrame()
                        if self.link_particles:
                            if self.use_maximum_projection:
                                linked_df = linking_2D(
                                    df=df_particles,
                                    search_distance=self.maximum_range_search_pixels,
                                    min_length_trajectory=self.min_length_trajectory,
                                    memory=self.memory,
                                    pos_columns=['x', 'y']
                                )
                            else:
                                if self.link_using_3d_coordinates:
                                    z_scale = 1.0
                                    if (
                                        self.list_voxels is not None
                                        and len(self.list_voxels) >= 2
                                        and self.list_voxels[0] is not None
                                        and self.list_voxels[1] is not None
                                        and float(self.list_voxels[1]) > 0
                                    ):
                                        z_scale = float(self.list_voxels[0]) / float(self.list_voxels[1])
                                    if not df_particles.empty and 'z' in df_particles.columns:
                                        df_for_3d_link = df_particles.copy()
                                        df_for_3d_link['_orig_z'] = df_for_3d_link['z']
                                        df_for_3d_link['z'] = df_for_3d_link['z'].astype(float) * z_scale
                                        linked_df = particle_linking(
                                            df=df_for_3d_link,
                                            search_range=np.linspace(3, self.maximum_range_search_pixels, 3),
                                            min_length_trajectory=self.min_length_trajectory,
                                            memory=self.memory,
                                            pos_columns=['x', 'y', 'z']
                                        )
                                        if not linked_df.empty and '_orig_z' in linked_df.columns:
                                            linked_df = linked_df.copy()
                                            linked_df['z'] = linked_df['_orig_z']
                                            linked_df = linked_df.drop(columns=['_orig_z'])
                                    else:
                                        linked_df = pd.DataFrame()
                                else:
                                    linked_df = linking_2D(
                                        df=df_particles,
                                        search_distance=self.maximum_range_search_pixels,
                                        min_length_trajectory=self.min_length_trajectory,
                                        memory=self.memory,
                                        pos_columns=['x', 'y']
                                    )
                            if not linked_df.empty and 'particle' in linked_df.columns:
                                if self.maximum_spots_cluster is not None and 'cluster_size' in linked_df.columns:
                                    avg_cluster = linked_df.groupby('particle')['cluster_size'].mean()
                                    keep_particles = avg_cluster[avg_cluster < self.maximum_spots_cluster].index
                                    linked_df = linked_df[linked_df['particle'].isin(keep_particles)].copy()
                                if not linked_df.empty:
                                    linked_df['particle'] = pd.factorize(linked_df['particle'])[0]
                            else:
                                linked_df = pd.DataFrame()
                        else:
                            if not df_particles.empty:
                                linked_df = df_particles.copy()
                                if self.maximum_spots_cluster is not None and 'cluster_size' in linked_df.columns:
                                    linked_df = linked_df[linked_df['cluster_size'] < self.maximum_spots_cluster].copy()
                                if not linked_df.empty:
                                    num_p = linked_df.shape[0]
                                    linked_df['particle'] = range(counter, counter + num_p)
                                    counter += num_p
                            else:
                                linked_df = pd.DataFrame()
                        if not linked_df.empty:
                            linked_df['cell_id'] = cell_idx
                            if 'spot_type' in linked_df.columns:
                                spot_col = linked_df['spot_type'].astype(str)
                            else:
                                spot_col = str(int(self.channels_spots[0]) if self.channels_spots else 0)
                            linked_df['unique_particle'] = (
                                linked_df['cell_id'].astype(str) + '_' +
                                spot_col + '_' +
                                linked_df['particle'].astype(str)
                            )
                            if 'spot_id' in linked_df.columns:
                                linked_df = linked_df.drop(columns=['spot_id', 'In Mask'], errors='ignore')
                            mask_dfs.append(linked_df)
                    if mask_dfs:
                        df_traj = pd.concat(mask_dfs, ignore_index=True)
                    else:
                        df_traj = pd.DataFrame()
                    list_dfs_traj.append(df_traj)
                else:
                    list_dfs_traj.append(pd.DataFrame())
            return list_dfs_traj, None

# =============================================================================
# 6. PARTICLE MOTION & MEAN SQUARED DISPLACEMENT (MSD)
# =============================================================================

@dataclass
class MSDFitResult:
    """Analysis-only result for one MSD model fit.

    The object intentionally contains no plotting state.  Plotting code can
    evaluate the stored model parameters over whatever display grid it needs.
    """

    model: str
    success: bool
    dimensions: int
    dimension_factor: float
    n_fit_points: int
    fit_lag_start_s: float = np.nan
    fit_lag_end_s: float = np.nan
    parameter_values: dict = field(default_factory=dict)
    parameter_standard_errors: dict = field(default_factory=dict)
    parameter_ci95: dict = field(default_factory=dict)
    offset_um2: float = np.nan
    fit_times_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    observed_fit_msd_um2: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    predicted_fit_msd_um2: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    residuals_um2: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rss: float = np.nan
    rmse: float = np.nan
    r_squared: float = np.nan
    pseudo_r_squared: float = np.nan
    aicc: float = np.nan
    at_parameter_bound: bool = False
    weakly_identified: bool = False
    classification: str = "Indeterminate"
    status_message: str = ""
    warnings: list = field(default_factory=list)

    @property
    def fit_reliable(self):
        """Whether the converged result is suitable for scientific reporting."""
        return bool(
            self.success
            and not self.weakly_identified
            and not self.at_parameter_bound
        )


class ParticleMotion:
    """Calculate Mean Squared Displacement (MSD) and diffusion coefficients.
    
    Computes ensemble-averaged MSD curves from particle tracking data and
    fits to extract diffusion coefficients. Supports 2D and 3D tracking.
    
    Args:
        trackpy_dataframe: DataFrame with columns: particle, frame, x, y, (z optional).
        microns_per_pixel: XY pixel size in microns. Defaults to 1.
        step_size_in_sec: Time interval between frames in seconds. Defaults to 1.
        max_lagtime: Maximum lag time for MSD calculation. Defaults to 100.
        show_plot: Display MSD plot. Defaults to True.
        remove_drift: Remove ensemble drift before MSD. Defaults to False.
        spot_type: Channel number to filter by (if DataFrame has multiple). Defaults to 0.
        plot_name: Filename for saving plot. Defaults to None.
        max_fit_points: Initial lag points to use for the linear fit. Defaults to 5.
        is_3d: Use 3D MSD (D = slope/6) vs 2D (D = slope/4). Defaults to False.
        microns_per_pixel_z: Z pixel size in microns. Defaults to microns_per_pixel.
    
    Notes:
        Input coordinates are pixels and ``step_size_in_sec`` is seconds per
        frame. Trackpy therefore returns lag times in seconds and MSD in µm².
        The fitted slope has units µm²/s and is divided by 4 (2D) or 6 (3D).
    """

    def __init__(self, trackpy_dataframe, microns_per_pixel=1, step_size_in_sec=1, max_lagtime=100, show_plot=True, remove_drift=False, spot_type=0, plot_name=None, max_fit_points=5, is_3d=False, microns_per_pixel_z=None):
        # Ensure scalar conversion for all numeric parameters (handles numpy arrays with 1 element)
        def to_scalar(val):
            if val is None:
                return None
            if hasattr(val, 'item'):  # numpy array with 1 element
                return val.item()
            return val
        
        self.microns_per_pixel = float(to_scalar(microns_per_pixel))
        self.step_size_in_sec = float(to_scalar(step_size_in_sec))
        mpp_z = to_scalar(microns_per_pixel_z)
        self.microns_per_pixel_z = float(mpp_z) if mpp_z is not None else self.microns_per_pixel
        self.show_plot = show_plot 
        self.remove_drift = remove_drift
        self.plot_name = plot_name
        self.max_fit_points = int(to_scalar(max_fit_points)) if max_fit_points is not None else 5
        self.is_3d = is_3d  # If True, use 3D MSD calculation (D = slope/6), else 2D (D = slope/4)
        self._validate_calibration()
        self._validate_tracking_dataframe(trackpy_dataframe)
        self._validate_time_column(trackpy_dataframe)
        if 'spot_type' in trackpy_dataframe.columns:
            self.trackpy_dataframe = trackpy_dataframe[trackpy_dataframe['spot_type'] == spot_type]
            if self.trackpy_dataframe.empty:
                avail = sorted(trackpy_dataframe['spot_type'].dropna().unique().tolist())
                raise ValueError(
                    f"No tracking rows found for spot_type={spot_type!r}; available spot_type values: {avail}."
                )
        else:
            self.trackpy_dataframe = trackpy_dataframe
        # Select columns based on 2D or 3D tracking
        # If unique_particle exists, use it to avoid duplicate IDs across cells
        if 'unique_particle' in self.trackpy_dataframe.columns:
            # Create a copy with unique_particle renamed to particle
            if self.is_3d and 'z' in self.trackpy_dataframe.columns:
                self.trackpy_dataframe = self.trackpy_dataframe[['unique_particle', 'frame', 'x', 'y', 'z']].copy()
            else:
                self.trackpy_dataframe = self.trackpy_dataframe[['unique_particle', 'frame', 'x', 'y']].copy()
            self.trackpy_dataframe = self.trackpy_dataframe.rename(columns={'unique_particle': 'particle'})
        else:
            if self.is_3d and 'z' in self.trackpy_dataframe.columns:
                self.trackpy_dataframe = self.trackpy_dataframe[['particle', 'frame', 'x', 'y', 'z']].copy()
            else:
                self.trackpy_dataframe = self.trackpy_dataframe[['particle', 'frame', 'x', 'y']].copy()

        # For 3D mode, pre-scale Z coordinates to account for anisotropic voxel sizes.
        # trackpy's emsd() uses a single mpp value, so we scale Z by (mpp_z / mpp_xy) here
        # so that when emsd() applies mpp_xy uniformly, Z is correctly in physical units.
        if self.is_3d and 'z' in self.trackpy_dataframe.columns:
            z_scale_factor = self.microns_per_pixel_z / self.microns_per_pixel
            self.trackpy_dataframe['z'] = self.trackpy_dataframe['z'] * z_scale_factor

        # use self.max_lagtime = max_lagtime but test it is not longer than max_lagtime in the dataframe.
        if max_lagtime is None:
            self.max_lagtime = int(self.trackpy_dataframe['frame'].max() )
        else:
            self.max_lagtime = min(max_lagtime, int(self.trackpy_dataframe['frame'].max()))

    def _validate_calibration(self):
        """Reject calibration values that would make the physical units invalid."""
        calibrations = {
            "XY pixel size (µm/px)": self.microns_per_pixel,
            "frame interval (s/frame)": self.step_size_in_sec,
        }
        if self.is_3d:
            calibrations["Z pixel size (µm/px)"] = self.microns_per_pixel_z
        for label, value in calibrations.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a finite value greater than zero; got {value!r}.")

    def _validate_tracking_dataframe(self, dataframe):
        """Validate the pixel/frame inputs before handing them to Trackpy."""
        if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
            raise ValueError("Tracking data must be a non-empty pandas DataFrame.")

        particle_column = "unique_particle" if "unique_particle" in dataframe.columns else "particle"
        required = {particle_column, "frame", "x", "y"}
        if self.is_3d:
            required.add("z")
        missing = sorted(required.difference(dataframe.columns))
        if missing:
            raise ValueError(f"Tracking data is missing required columns: {', '.join(missing)}.")

        numeric_columns = ["frame", "x", "y"] + (["z"] if self.is_3d else [])
        numeric = dataframe[numeric_columns].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(
                "Tracking frame and coordinate columns must contain only finite numeric values."
            )
        frames = numeric["frame"].to_numpy(dtype=float)
        if not np.allclose(frames, np.round(frames), rtol=0.0, atol=1e-9):
            raise ValueError("Tracking frame values must be integer frame indices.")

    def _validate_time_column(self, dataframe):
        """Ensure an exported tracking time column agrees with the selected movie Δt."""
        if "time" not in dataframe.columns or len(dataframe) < 2:
            return

        frame_time = dataframe[["frame", "time"]].copy()
        frame_time["frame"] = pd.to_numeric(frame_time["frame"], errors="coerce")
        frame_time["time"] = pd.to_numeric(frame_time["time"], errors="coerce")
        frame_time = frame_time.replace([np.inf, -np.inf], np.nan).dropna()
        if frame_time.empty:
            raise ValueError("Tracking time values must be finite numeric seconds.")

        # Every detection in one movie frame should have the same acquisition
        # time. Median aggregation tolerates insignificant CSV round-off.
        per_frame = (
            frame_time.groupby("frame", as_index=False)["time"]
            .median()
            .sort_values("frame")
        )
        frame_delta = np.diff(per_frame["frame"].to_numpy(dtype=float))
        time_delta = np.diff(per_frame["time"].to_numpy(dtype=float))
        usable = frame_delta > 0
        if not np.any(usable):
            return
        observed_step = float(np.median(time_delta[usable] / frame_delta[usable]))
        tolerance = max(1e-9, abs(self.step_size_in_sec) * 1e-6)
        if not np.isclose(
            observed_step,
            self.step_size_in_sec,
            rtol=1e-6,
            atol=tolerance,
        ):
            raise ValueError(
                "Movie frame interval does not match the tracking table: "
                f"metadata gives {self.step_size_in_sec:g} s/frame, while the "
                f"tracking 'time' column gives {observed_step:g} s/frame. "
                "Reload/retrack the movie with the correct time calibration."
            )

    @staticmethod
    def _fit_metrics(observed, predicted, n_parameters):
        """Return raw-domain fit metrics shared by both MSD models."""
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        residuals = observed - predicted
        rss = float(np.sum(residuals ** 2))
        n_points = int(observed.size)
        rmse = float(np.sqrt(rss / n_points)) if n_points else np.nan
        centered = observed - float(np.mean(observed)) if n_points else observed
        total = float(np.sum(centered ** 2))
        r_squared = float(1.0 - rss / total) if total > 0 else np.nan
        aicc = np.nan
        if n_points > int(n_parameters) + 1:
            rss_safe = max(rss, np.finfo(float).tiny)
            aic = n_points * np.log(rss_safe / n_points) + 2.0 * n_parameters
            correction = (
                2.0 * n_parameters * (n_parameters + 1)
                / (n_points - n_parameters - 1)
            )
            aicc = float(aic + correction)
        return residuals, rss, rmse, r_squared, aicc

    @staticmethod
    def _confidence_interval(value, standard_error, degrees_of_freedom):
        """Return an approximate 95% interval for a fitted parameter."""
        if not np.isfinite(value) or not np.isfinite(standard_error):
            return (np.nan, np.nan)
        if degrees_of_freedom > 0:
            multiplier = float(student_t.ppf(0.975, degrees_of_freedom))
        else:
            multiplier = 1.96
        half_width = multiplier * float(standard_error)
        return (float(value - half_width), float(value + half_width))

    def _fit_normal_model(self, fit_times_s, fit_msd_um2):
        """Fit the existing linear normal-diffusion model."""
        regression = linregress(fit_times_s, fit_msd_um2)
        slope = float(regression.slope)
        intercept = float(regression.intercept)
        divisor = 6.0 if self.is_3d else 4.0
        diffusion = float(slope / divisor)
        predicted = slope * fit_times_s + intercept
        residuals, rss, rmse, r_squared, aicc = self._fit_metrics(
            fit_msd_um2, predicted, 2
        )
        dof = int(len(fit_times_s) - 2)
        if dof > 0:
            slope_stderr = float(regression.stderr)
            intercept_stderr = float(getattr(
                regression,
                "intercept_stderr",
                np.nan,
            ))
            diffusion_se = (
                float(slope_stderr / divisor)
                if np.isfinite(slope_stderr)
                else np.nan
            )
        else:
            # Two points determine a line exactly but leave no residual
            # degrees of freedom from which to estimate uncertainty.
            slope_stderr = np.nan
            intercept_stderr = np.nan
            diffusion_se = np.nan
        ci_d = self._confidence_interval(diffusion, diffusion_se, dof)
        ci_b = self._confidence_interval(intercept, intercept_stderr, dof)
        return MSDFitResult(
            model="normal",
            success=bool(np.isfinite(diffusion) and np.isfinite(intercept)),
            dimensions=3 if self.is_3d else 2,
            dimension_factor=divisor,
            n_fit_points=len(fit_times_s),
            fit_lag_start_s=float(fit_times_s[0]),
            fit_lag_end_s=float(fit_times_s[-1]),
            parameter_values={"D": diffusion, "offset": float(intercept)},
            parameter_standard_errors={
                "D": diffusion_se,
                "offset": intercept_stderr,
            },
            parameter_ci95={"D": ci_d, "offset": ci_b},
            offset_um2=float(intercept),
            fit_times_s=fit_times_s.copy(),
            observed_fit_msd_um2=fit_msd_um2.copy(),
            predicted_fit_msd_um2=predicted,
            residuals_um2=residuals,
            rss=rss,
            rmse=rmse,
            r_squared=r_squared,
            aicc=aicc,
            status_message="" if np.isfinite(diffusion) else "Normal fit is not finite.",
        )

    def _classify_anomalous_result(self, result):
        """Classify alpha conservatively using its approximate fit interval."""
        if (
            not result.success
            or result.weakly_identified
            or result.at_parameter_bound
        ):
            return "Indeterminate"
        alpha_ci = result.parameter_ci95.get("alpha", (np.nan, np.nan))
        alpha_low, alpha_high = alpha_ci
        if not np.isfinite(alpha_low) or not np.isfinite(alpha_high):
            return "Indeterminate"
        if alpha_high < 1.0:
            return "Subdiffusive over the fitted lag-time range"
        if alpha_low > 1.0:
            return "Superdiffusive over the fitted lag-time range"
        return "Compatible with normal diffusion over the fitted lag-time range"

    def _fit_anomalous_model(self, fit_times_s, fit_msd_um2, normal_fit):
        """Fit ``MSD = 2*d*K_alpha*t**alpha + offset`` in raw MSD units."""
        n_points = len(fit_times_s)
        dimensions = 3 if self.is_3d else 2
        dimension_factor = 6.0 if self.is_3d else 4.0
        unavailable = MSDFitResult(
            model="anomalous",
            success=False,
            dimensions=dimensions,
            dimension_factor=dimension_factor,
            n_fit_points=n_points,
            fit_lag_start_s=float(fit_times_s[0]) if n_points else np.nan,
            fit_lag_end_s=float(fit_times_s[-1]) if n_points else np.nan,
            fit_times_s=fit_times_s.copy(),
            observed_fit_msd_um2=fit_msd_um2.copy(),
            status_message="At least four lag points are required for alpha and K_alpha.",
            warnings=["At least four lag points are required for the anomalous fit."],
        )
        if n_points < 4:
            return unavailable

        msd_scale = max(float(np.max(np.abs(fit_msd_um2))), np.finfo(float).eps)
        time_scale = max(float(np.median(fit_times_s)), np.finfo(float).tiny)
        k_reference = max(
            msd_scale / (dimension_factor * time_scale),
            np.finfo(float).tiny,
        )
        log_k_reference = float(np.log(k_reference))
        log_k_span = float(np.log(1e12))
        lower_bounds = np.array(
            [log_k_reference - log_k_span, 0.05, -2.0 * msd_scale],
            dtype=float,
        )
        upper_bounds = np.array(
            [log_k_reference + log_k_span, 2.0, 2.0 * msd_scale],
            dtype=float,
        )

        def anomalous_model_logk(tau_s, log_k_alpha, alpha, offset_um2):
            return (
                dimension_factor
                * np.exp(log_k_alpha)
                * np.power(tau_s, alpha)
                + offset_um2
            )

        normal_offset = float(normal_fit.parameter_values.get("offset", 0.0))
        b0 = float(np.clip(normal_offset, lower_bounds[2], upper_bounds[2]))
        fit_solutions = []
        for alpha0 in (0.5, 1.0, 1.5):
            positive = (
                fit_msd_um2 - b0
            ) / (dimension_factor * np.power(fit_times_s, alpha0))
            positive = positive[np.isfinite(positive) & (positive > 0)]
            k0 = float(np.median(positive)) if positive.size else k_reference
            log_k0 = float(np.clip(
                np.log(max(k0, np.finfo(float).tiny)),
                lower_bounds[0],
                upper_bounds[0],
            ))
            p0 = np.array([log_k0, alpha0, b0], dtype=float)
            try:
                params, covariance = curve_fit(
                    anomalous_model_logk,
                    fit_times_s,
                    fit_msd_um2,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    maxfev=20_000,
                )
                predicted = anomalous_model_logk(fit_times_s, *params)
                if not np.all(np.isfinite(predicted)) or np.any(predicted <= 0):
                    continue
                metrics = self._fit_metrics(fit_msd_um2, predicted, 3)
                fit_solutions.append((metrics[1], params, covariance, predicted, metrics))
            except (RuntimeError, ValueError, FloatingPointError, OverflowError) as exc:
                logging.debug("Anomalous MSD fit start %s failed: %s", alpha0, exc)

        if not fit_solutions:
            unavailable.status_message = "Anomalous fit did not converge to a valid curve."
            unavailable.warnings = [unavailable.status_message]
            return unavailable

        _rss, params, covariance, predicted, metrics = min(
            fit_solutions, key=lambda item: item[0]
        )
        log_k_alpha, alpha, offset = [float(value) for value in params]
        k_alpha = float(np.exp(log_k_alpha))
        if (
            not np.isfinite(k_alpha)
            or k_alpha <= 0
            or not np.isfinite(alpha)
            or not np.isfinite(offset)
        ):
            unavailable.status_message = (
                "Anomalous fit returned non-finite or non-positive parameters."
            )
            unavailable.warnings = [unavailable.status_message]
            return unavailable
        residuals, rss, rmse, pseudo_r_squared, aicc = metrics
        dof = int(n_points - 3)
        covariance_valid = (
            np.shape(covariance) == (3, 3)
            and np.all(np.isfinite(covariance))
            and np.all(np.diag(covariance) >= 0)
        )
        warnings_list = []
        standard_errors = {"K_alpha": np.nan, "alpha": np.nan, "offset": np.nan}
        parameter_ci95 = {
            "K_alpha": (np.nan, np.nan),
            "alpha": (np.nan, np.nan),
            "offset": (np.nan, np.nan),
        }
        weakly_identified = False
        if covariance_valid:
            raw_se = np.sqrt(np.diag(covariance))
            standard_errors["K_alpha"] = float(k_alpha * raw_se[0])
            standard_errors["alpha"] = float(raw_se[1])
            standard_errors["offset"] = float(raw_se[2])
            parameter_ci95["K_alpha"] = self._confidence_interval(
                k_alpha, standard_errors["K_alpha"], dof
            )
            parameter_ci95["alpha"] = self._confidence_interval(
                alpha, standard_errors["alpha"], dof
            )
            parameter_ci95["offset"] = self._confidence_interval(
                offset, standard_errors["offset"], dof
            )
            try:
                covariance_condition = float(np.linalg.cond(covariance))
            except np.linalg.LinAlgError:
                covariance_condition = np.inf
            if not np.isfinite(covariance_condition) or covariance_condition > 1e12:
                weakly_identified = True
                warnings_list.append("Anomalous fit covariance is ill-conditioned.")
            covariance_scale = covariance[0, 0] * covariance[2, 2]
            if covariance[0, 2] != 0 and covariance_scale > 0:
                correlation = covariance[0, 2] / np.sqrt(covariance_scale)
                if np.isfinite(correlation) and abs(correlation) > 0.98:
                    weakly_identified = True
                    warnings_list.append(
                        "K_alpha and the MSD offset are strongly correlated."
                    )
        else:
            weakly_identified = True
            warnings_list.append("Approximate uncertainty is unavailable for the anomalous fit.")

        power_span = float(
            np.power(fit_times_s[-1] / fit_times_s[0], alpha)
        )
        if power_span < 1.10:
            weakly_identified = True
            warnings_list.append(
                "The fitted power-law term changes by less than 10% across the fit range."
            )

        offset_bound_tolerance = max(
            np.finfo(float).eps,
            0.01 * msd_scale,
        )
        at_bound = bool(
            np.isclose(alpha, lower_bounds[1], atol=0.01, rtol=0.0)
            or np.isclose(alpha, upper_bounds[1], atol=0.01, rtol=0.0)
            or np.isclose(log_k_alpha, lower_bounds[0], atol=1e-6, rtol=0.0)
            or np.isclose(log_k_alpha, upper_bounds[0], atol=1e-6, rtol=0.0)
            or np.isclose(
                offset,
                lower_bounds[2],
                atol=offset_bound_tolerance,
                rtol=0.0,
            )
            or np.isclose(
                offset,
                upper_bounds[2],
                atol=offset_bound_tolerance,
                rtol=0.0,
            )
        )
        if at_bound:
            warnings_list.append("Anomalous fit reached a parameter bound.")

        result = MSDFitResult(
            model="anomalous",
            success=True,
            dimensions=dimensions,
            dimension_factor=dimension_factor,
            n_fit_points=n_points,
            fit_lag_start_s=float(fit_times_s[0]),
            fit_lag_end_s=float(fit_times_s[-1]),
            parameter_values={
                "K_alpha": k_alpha,
                "alpha": alpha,
                "offset": offset,
            },
            parameter_standard_errors=standard_errors,
            parameter_ci95=parameter_ci95,
            offset_um2=offset,
            fit_times_s=fit_times_s.copy(),
            observed_fit_msd_um2=fit_msd_um2.copy(),
            predicted_fit_msd_um2=predicted,
            residuals_um2=residuals,
            rss=rss,
            rmse=rmse,
            pseudo_r_squared=pseudo_r_squared,
            aicc=aicc,
            at_parameter_bound=at_bound,
            weakly_identified=weakly_identified,
            warnings=warnings_list,
        )
        result.classification = self._classify_anomalous_result(result)
        return result

    def fit_msd_models(self, fit_times_s, fit_msd_um2):
        """Fit normal and anomalous models over one shared lag-time window."""
        fit_times_s = np.asarray(fit_times_s, dtype=float).reshape(-1)
        fit_msd_um2 = np.asarray(fit_msd_um2, dtype=float).reshape(-1)
        if fit_times_s.size != fit_msd_um2.size:
            raise ValueError("MSD fit times and values must have the same length.")
        valid = np.isfinite(fit_times_s) & np.isfinite(fit_msd_um2) & (fit_times_s > 0)
        fit_times_s = fit_times_s[valid]
        fit_msd_um2 = fit_msd_um2[valid]
        if fit_times_s.size:
            order = np.argsort(fit_times_s, kind="stable")
            fit_times_s = fit_times_s[order]
            fit_msd_um2 = fit_msd_um2[order]
        if len(fit_times_s) < 2:
            raise ValueError("At least two finite positive lag points are required for MSD fitting.")
        normal_fit = self._fit_normal_model(fit_times_s, fit_msd_um2)
        anomalous_fit = self._fit_anomalous_model(
            fit_times_s, fit_msd_um2, normal_fit
        )
        self.normal_fit = normal_fit
        self.anomalous_fit = anomalous_fit
        self.fit_results = {"normal": normal_fit, "anomalous": anomalous_fit}
        anomalous_values = anomalous_fit.parameter_values
        anomalous_errors = anomalous_fit.parameter_standard_errors
        anomalous_ci = anomalous_fit.parameter_ci95
        self.alpha = float(anomalous_values.get("alpha", np.nan))
        self.alpha_std_err = float(anomalous_errors.get("alpha", np.nan))
        self.alpha_ci95 = anomalous_ci.get("alpha", (np.nan, np.nan))
        self.K_alpha_um2_s_alpha = float(
            anomalous_values.get("K_alpha", np.nan)
        )
        self.K_alpha_std_err_um2_s_alpha = float(
            anomalous_errors.get("K_alpha", np.nan)
        )
        self.K_alpha_ci95_um2_s_alpha = anomalous_ci.get(
            "K_alpha", (np.nan, np.nan)
        )
        self.K_alpha_px2_s_alpha = float(
            self.K_alpha_um2_s_alpha / (self.microns_per_pixel ** 2)
        ) if np.isfinite(self.K_alpha_um2_s_alpha) else np.nan
        self.anomalous_fit_pseudo_r_squared = float(anomalous_fit.pseudo_r_squared)
        self.anomalous_fit_aicc = float(anomalous_fit.aicc)
        self.motion_classification = anomalous_fit.classification
        return normal_fit, anomalous_fit

    def calculate_msd(self):
        """Calculate ensemble MSD and fit for diffusion coefficient.
        
        Returns:
            tuple: ``(D_um2_s, D_px2_s, em_um2, em_px2, fit_times,
            fit_line_msd, trackpy_df)``.
        """
        # Optional drift removal
        if self.remove_drift:
            temp = self.trackpy_dataframe.copy()
            position_columns = ["x", "y", "z"] if self.is_3d else ["x", "y"]
            drift = tp.compute_drift(temp, pos_columns=position_columns)
            trackpy_df = tp.subtract_drift(temp, drift)
            if self.show_plot:
                drift.plot()
                plt.show()
        else:
            trackpy_df = self.trackpy_dataframe.copy()
        # --- Robust max_lagtime (frames) ---
        fmin = int(trackpy_df['frame'].min())
        fmax = int(trackpy_df['frame'].max())
        n_frames = max(0, fmax - fmin + 1)
        if n_frames < 2:
            raise ValueError("Not enough frames to compute MSD (need ≥ 2).")
        max_lags_allowed = n_frames - 1
        max_lagtime = max_lags_allowed if self.max_lagtime is None else min(int(self.max_lagtime), max_lags_allowed)
        # --- MSD ---
        # µm² (preferred for fitting/plotting)
        position_columns = ["x", "y", "z"] if self.is_3d else ["x", "y"]
        em_um2 = tp.emsd(
            trackpy_df,
            mpp=float(self.microns_per_pixel),
            fps=1.0 / float(self.step_size_in_sec),
            max_lagtime=max_lagtime,
            pos_columns=position_columns,
        )
        # px² (if you also want it)
        em_px2 = em_um2 / (self.microns_per_pixel ** 2)
        # Guard: need at least 2 lags to fit
        if len(em_um2) < 2:
            raise ValueError("MSD has fewer than 2 lag points; cannot fit.")
        # Fit only the initial linear regime
        if self.max_fit_points < 2:
            max_fit_points = min(2, len(em_um2))
        elif self.max_fit_points > len(em_um2):
            max_fit_points = len(em_um2)
        else:
            max_fit_points = self.max_fit_points
        fit_times = np.asarray(em_um2.index[:max_fit_points], dtype=float)   # seconds
        fit_msd   = np.asarray(em_um2.values[:max_fit_points], dtype=float)  # µm²

        normal_fit, anomalous_fit = self.fit_msd_models(fit_times, fit_msd)
        # Keep the returned fit provenance aligned with the finite, positive-
        # lag subset actually used by both models.
        fit_times = normal_fit.fit_times_s.copy()
        fit_msd = normal_fit.observed_fit_msd_um2.copy()
        slope = float(normal_fit.parameter_values["D"] * normal_fit.dimension_factor)
        intercept = float(normal_fit.offset_um2)
        std_err = float(normal_fit.parameter_standard_errors["D"] * normal_fit.dimension_factor)
        # Diffusion coefficient: MSD = 2*n*D*t where n=2 for 2D, n=3 for 3D
        D_um2_s = float(normal_fit.parameter_values["D"])
        D_px2_s = D_um2_s / (self.microns_per_pixel ** 2)
        # Retain fit provenance for GUI reporting without changing the public
        # return tuple used by notebooks.
        self.fit_slope_um2_s = float(slope)
        self.fit_intercept_um2 = float(intercept)
        self.fit_r_squared = float(normal_fit.r_squared)
        self.fit_slope_std_err_um2_s = float(std_err)
        self.D_std_err_um2_s = float(normal_fit.parameter_standard_errors["D"])
        self.D_std_err_px2_s = float(self.D_std_err_um2_s / (self.microns_per_pixel ** 2))
        # Fit line for viz
        fit_line_times = np.linspace(0.0, float(fit_times[-1]) * 1.2, 50)
        fit_line_msd = slope * fit_line_times + intercept
        # Plot
        if self.show_plot or self.plot_name is not None:
            plt.style.use(['default', 'fivethirtyeight'])
            fig, ax = plt.subplots(figsize=(6, 4))
            em_um2.plot(style='o', label=rf'D = {D_um2_s:.4f} µm²/s', ax=ax, alpha=0.6)
            ax.plot(fit_times, fit_msd, 'o', markersize=8, label='Fitted region')
            ax.plot(fit_line_times, fit_line_msd, '-', linewidth=2, label=f'Linear fit (R²={normal_fit.r_squared:.3f})')
            if anomalous_fit.success:
                anomalous_times = np.linspace(float(fit_times[0]), float(fit_times[-1]), 50)
                anomalous_values = (
                    anomalous_fit.dimension_factor
                    * anomalous_fit.parameter_values['K_alpha']
                    * np.power(anomalous_times, anomalous_fit.parameter_values['alpha'])
                    + anomalous_fit.offset_um2
                )
                ax.plot(
                    anomalous_times,
                    anomalous_values,
                    '--',
                    color='purple',
                    linewidth=2,
                    label=(f"Anomalous (α={anomalous_fit.parameter_values['alpha']:.3f}, "
                           f"Kα={anomalous_fit.parameter_values['K_alpha']:.3g})"),
                )
            ax.set(ylabel=r'$\langle \Delta r^2 \rangle$ [µm$^2$]', xlabel='Time lag (s)')
            ax.legend(loc='upper left', fontsize=10)
            ax.grid(True, alpha=0.3)
            if self.plot_name is not None:
                fig.savefig(self.plot_name, transparent=False, dpi=360, bbox_inches='tight', format='png')
            if self.show_plot:
                plt.show()
            else:
                plt.close(fig)

        return D_um2_s, D_px2_s, em_um2, em_px2, fit_times, fit_line_msd, trackpy_df

# =============================================================================
# 7. SPOT CROPS & COLOCALIZATION
# =============================================================================

class CropArray():
    def __init__(self, image, df_crops, crop_size, remove_outliers=True, max_percentile=99.5, selected_time_point=None, normalize_each_particle=False, return_croparray=True):
        """
        Create a croparray and mean_crop from the given image and dataframe of crops.
        Additionally, extract the first appearance of each spot.

        Parameters:
        - image (ndarray): The input image array. The shape should be (frames, z, y, x, channels). TZYXC.
        - df_crops (DataFrame): The dataframe containing information about the crops.
        - crop_size (int): The size of the crop.
        - remove_outliers (bool): Flag indicating whether to remove outliers from the croparray. Default is True.
        - max_percentile (float): The percentile value to clip the croparray and mean_crop. Default is 98.5.
        - selected_time_point (int): The selected time point to crop. Default is None.

        Returns:
        - croparray (ndarray): The croparray containing cropped images for each particle and frame.
        - mean_crop (ndarray): The mean crop for each particle and channel.
        - first_snapshots (ndarray): Array of first appearance snapshots for each particle.
        """
        if len(image.shape) != 5:
            raise ValueError('The image must have 5 dimensions [T, Z, Y, X, C]. If the image has only 4 dimensions, expand the image axis to the desired shape using np.expand_dims(image, axis=0) or as needed')
        
        self.crop_size = crop_size
        self.half_spot = crop_size // 2
        self.number_color_channels = image.shape[-1]
        self.remove_outliers = remove_outliers
        self.max_percentile = max_percentile
        if selected_time_point is not None:
            image = image[selected_time_point]
            image = np.expand_dims(image, axis=0)
            df_crops = df_crops[df_crops['frame'] == selected_time_point].copy()
            df_crops['frame'] = 0
        self.df_crops = df_crops
        self.image = image
        
        # Create unique_particle to handle multi-cell and multi-channel scenarios
        # (particles in different cells/channels can have the same ID)
        if 'unique_particle' in df_crops.columns:
            self.particle_col = 'unique_particle'
        elif 'cell_id' in df_crops.columns:
            self.df_crops = self.df_crops.copy()
            # Include spot_type if available to distinguish channels
            if 'spot_type' in self.df_crops.columns:
                self.df_crops['unique_particle'] = (
                    self.df_crops['cell_id'].astype(str) + '_' + 
                    self.df_crops['spot_type'].astype(str) + '_' +
                    self.df_crops['particle'].astype(str)
                )
            else:
                self.df_crops['unique_particle'] = (
                    self.df_crops['cell_id'].astype(str) + '_' + 
                    self.df_crops['particle'].astype(str)
                )
            self.particle_col = 'unique_particle'
        else:
            self.particle_col = 'particle'
        
        self.max_frame = int(self.df_crops['frame'].max()) if not self.df_crops.empty else -1
        self.number_particles = len(self.df_crops[self.particle_col].unique()) if not self.df_crops.empty else 0
        self.normalize_each_particle = normalize_each_particle
        self.return_croparray = bool(return_croparray)
    
    def run(self, return_croparray=None):
        want_croparray = self.return_croparray if return_croparray is None else bool(return_croparray)
        if self.number_particles == 0 or self.max_frame < 0:
            empty_ca = np.empty((0, 0, self.number_color_channels)) if want_croparray else None
            return (
                empty_ca,
                np.empty((0, self.crop_size, self.number_color_channels)),
                np.empty((0, self.crop_size, self.number_color_channels)),
                self.crop_size,
                [],
            )

        croparray = (
            np.full((self.number_particles * self.crop_size, (self.max_frame + 1) * self.crop_size, self.number_color_channels), np.nan)
            if want_croparray else None
        )
        mean_crop = np.full((self.crop_size * self.number_particles, self.crop_size, self.number_color_channels), np.nan)
        first_snapshots = np.full((self.crop_size * self.number_particles, self.crop_size, self.number_color_channels), np.nan)

        particle_ids = list(self.df_crops[self.particle_col].unique())
        # Pre-index first (x, y, z) per (particle_id, frame) in a single pass
        lookup = {}
        for pid, frame_val, x_val, y_val, z_val in zip(
            self.df_crops[self.particle_col],
            self.df_crops['frame'],
            self.df_crops['x'],
            self.df_crops['y'],
            self.df_crops['z'],
        ):
            key = (pid, int(frame_val))
            if key not in lookup:
                lookup[key] = (int(x_val), int(y_val), int(z_val))

        max_z_idx = self.image.shape[1] - 1
        img_h, img_w = self.image.shape[2], self.image.shape[3]

        for particle_idx, particle_id in enumerate(particle_ids):
            list_crops = [[] for _ in range(self.number_color_channels)]
            found_first_appearance = [False] * self.number_color_channels  # Track first appearance for each channel

            for i in range(self.max_frame + 1):
                coords = lookup.get((particle_id, i))
                if coords is None:
                    continue
                x_center, y_center, z_value = coords
                z_value = int(np.clip(z_value, 0, max_z_idx))
                y_raw_start = y_center - self.half_spot
                x_raw_start = x_center - self.half_spot
                y_raw_end = y_raw_start + self.crop_size
                x_raw_end = x_raw_start + self.crop_size
                x_start, y_start = max(0, x_raw_start), max(0, y_raw_start)
                x_end, y_end = min(img_w, x_raw_end), min(img_h, y_raw_end)
                if x_end > x_start and y_end > y_start:
                    dy0 = y_start - y_raw_start
                    dx0 = x_start - x_raw_start
                    h_slice = y_end - y_start
                    w_slice = x_end - x_start
                    y_croparray_start = particle_idx * self.crop_size
                    x_croparray_start = i * self.crop_size
                    for ch in range(self.number_color_channels):
                        raw_slice = self.image[i, z_value, y_start:y_end, x_start:x_end, ch]
                        if h_slice == self.crop_size and w_slice == self.crop_size:
                            crop = raw_slice
                        else:
                            crop = np.full((self.crop_size, self.crop_size), np.nan, dtype=np.float64)
                            crop[dy0:dy0 + h_slice, dx0:dx0 + w_slice] = raw_slice
                        if self.normalize_each_particle:
                            pct_val = np.nanpercentile(crop, self.max_percentile)
                            if pct_val > 0:
                                crop = crop / pct_val * 255
                        if croparray is not None:
                            croparray[y_croparray_start:y_croparray_start + self.crop_size, x_croparray_start:x_croparray_start + self.crop_size, ch] = crop
                        list_crops[ch].append(crop)

                        if not found_first_appearance[ch]:
                            first_snapshots[particle_idx * self.crop_size:(particle_idx + 1) * self.crop_size, :, ch] = crop.T
                            found_first_appearance[ch] = True

            for ch in range(self.number_color_channels):
                if len(list_crops[ch]) > 0:
                    stacked_arrays = np.stack(list_crops[ch], axis=0)
                    mean_array = np.nanmean(stacked_arrays, axis=0) # use the median to avoid artifacts caused by outliers.
                    mean_crop[particle_idx * self.crop_size:(particle_idx + 1) * self.crop_size, :, ch] = mean_array.T

        if self.remove_outliers:
            targets = (croparray, mean_crop, first_snapshots) if croparray is not None else (mean_crop, first_snapshots)
            for arr in targets:
                for ch in range(self.number_color_channels):
                    plane = arr[:, :, ch]
                    finite_mask = np.isfinite(plane)
                    if not np.any(finite_mask):
                        continue
                    finite_vals = plane[finite_mask]
                    lo_val = float(np.min(finite_vals))
                    hi_val = float(np.percentile(finite_vals, self.max_percentile))
                    if hi_val >= lo_val:
                        np.clip(plane, lo_val, hi_val, out=plane, where=finite_mask)

        return croparray, mean_crop, first_snapshots, self.crop_size, particle_ids


class ColocalizationDistance():
    '''
    This class is intended to calculate the Euclidean 2nd norm distance between the spots detected in two spot channels.
    
    Parameters
    
    dataframe : Pandas Dataframe 
        Pandas dataframe with the following columns. image_id, cell_id, spot_id, nuc_loc_y, nuc_loc_x, cyto_loc_y, cyto_loc_x, nuc_area_px, cyto_area_px, cell_area_px, z, y, x, is_nuc, is_cluster, cluster_size, spot_type, is_cell_fragmented. 
        The default must contain spots detected in two different color channels.
    list_spot_type_to_compare : list, optional
        List of two actual channel numbers to compare for colocalization.
        For example, [1, 3] compares spots detected in channel 1 vs channel 3.
        The default [0, 1] compares channels 0 and 1.
    time_point : int, optional.
        Integer indicating the time point at which the data was collected. This number is displayed as a column in the final dataframe. The default value is 0.
    threshold_intensity_0 : int, optional
        Integer indicating the intensity threshold used to collected the data for the first color channel. This number is displayed as a column in the final dataframe. The default value is 0.
    threshold_intensity_1 : int, optional
        Integer indicating the intensity threshold used to collected the data for the second color channel. This number is displayed as a column in the final dataframe. The default value is 0.
    threshold_distance : float, optional.
        This number indicates the threshold distance in pixels that is used to determine if two spots are co-located in two different color channels if they are located inside this threshold_distance. The default value is 2.
    show_plot : Bool, optional.
        If true, it shows a spots on the plane below and above the selected plane. The default is False.
    voxel_size_z, voxel_size_yx: float, optional.
        These values indicate the microscope voxel size. These parameters are optional and should be included only if a normalization to the z-axis is needed to calculate distance.
    psf_z, psf_yx: float, optional.
        These values indicate the microscope point spread function value. These parameters are optional and should be included only if a normalization to the z-axis is needed to calculate distance.
    report_codetected_spots_in_both_channels : bool, optional
        This option report the number of co-detected spots in channel both channels. Notice that this represents the total number of codetected spots in ch0 and ch1. The default is True.
    '''
    def __init__(self, df, list_spot_type_to_compare=None, time_point=0, threshold_intensity_0=0, threshold_intensity_1=0, threshold_distance=2, show_plot=False, voxel_size_z=None, psf_z=None, voxel_size_yx=None, psf_yx=None, report_codetected_spots_in_both_channels=False, use_3d=None):
        if list_spot_type_to_compare is None:
            list_spot_type_to_compare = [0, 1]
        self.df = df
        self.time_point = time_point
        self.threshold_intensity_0 = threshold_intensity_0
        self.threshold_intensity_1 = threshold_intensity_1
        self.threshold_distance = threshold_distance
        self.show_plot = show_plot
        self.list_spot_type_to_compare = list_spot_type_to_compare
        self.use_3d = (voxel_size_z is not None) if use_3d is None else bool(use_3d)
        if self.use_3d and voxel_size_z is None:
            raise ValueError(
                "When use_3d=True, voxel_size_z, psf_z, voxel_size_yx, and psf_yx "
                "must all be provided and > 0."
            )
        if voxel_size_z is not None:
            cal_vals = (voxel_size_z, psf_z, voxel_size_yx, psf_yx)
            if any(v is None or not np.isfinite(float(v)) or float(v) <= 0 for v in cal_vals):
                raise ValueError(
                    "When voxel_size_z is provided, voxel_size_z, psf_z, voxel_size_yx, and psf_yx "
                    f"must all be finite and > 0 (got {cal_vals!r})."
                )
            self.scale = np.array([
                float(voxel_size_z) / float(psf_z),
                float(voxel_size_yx) / float(psf_yx),
                float(voxel_size_yx) / float(psf_yx),
            ])
        else:
            self.scale = 1
        self.report_codetected_spots_in_both_channels = report_codetected_spots_in_both_channels
    
    def extract_spot_classification_from_df(self):
        '''
        This method calculates the distance between the spots detected in two color channnels.
        
        Returns
        
        dataframe : Pandas dataframe
            Pandas dataframe with the following columns: [time, ts_intensity_0, ts_intensity_1, ts_distance, image_id, cell_id, num_0_only, num_1_only, num_0_1, num_0, num_1, total]. 
                num_0_only = num_type_0_only
                num_1_only = num_type_1_only
                num_0_1 = num_type_0_1
                num_0 = num_type_0_only + num_type_0_1
                num_1 = num_type_1_only + num_type_0_1
                num_0_total = total number of spots detected on ch 0.
                num_1_total = total number of spots detected on ch 1.
                total = num_type_0_only + num_type_1_only + num_type_0_1
                
        '''
        # cdist is imported at module level (from scipy.spatial.distance import cdist)
        list_labels = ['time', 'ts_intensity_0', 'ts_intensity_1', 'ts_distance', 'image_id', 'cell_id',
                       'num_0_only', 'num_1_only', 'num_0_1', 'num_0', 'num_1', 'num_0_total', 'num_1_total', 'total']
        list_labels_coordinates = ['z', 'y', 'x', 'cell_id']
        new_dtypes = {'cell_id': int, 'z': float, 'y': float, 'x': float}

        if self.df is None or self.df.empty:
            empty_class = pd.DataFrame(columns=list_labels)
            empty_coords = pd.DataFrame(columns=list_labels_coordinates).astype(new_dtypes)
            return empty_class, empty_coords.copy(), empty_coords.copy(), empty_coords.copy(), empty_coords.copy(), empty_coords.copy()

        has_image_id = 'image_id' in self.df.columns
        if has_image_id:
            group_pairs = [
                (img_id, cid)
                for (img_id, cid), _ in self.df.dropna(subset=['cell_id']).groupby(['image_id', 'cell_id'], sort=True)
            ]
        else:
            group_pairs = [(0, cid) for cid in sorted(self.df['cell_id'].dropna().unique())]

        classification_records = []
        list_coordinates_colocalized_spots = []
        list_coordinates_spots_0_only = []
        list_coordinates_spots_1_only = []
        list_coordinates_spots_0_all = []
        list_coordinates_spots_1_all = []

        spot_type_0 = self.list_spot_type_to_compare[0]
        spot_type_1 = self.list_spot_type_to_compare[1]

        has_multi_frame = (
            'frame' in self.df.columns
            and self.df['frame'].dropna().nunique() > 1
        )

        for image_id, cell_id in group_pairs:
            if has_image_id:
                cell_data = self.df[(self.df['image_id'] == image_id) & (self.df['cell_id'] == cell_id)]
            else:
                cell_data = self.df[self.df['cell_id'] == cell_id]
            if cell_data.empty:
                classification_records.append({
                    'time': int(self.time_point),
                    'ts_intensity_0': float(self.threshold_intensity_0),
                    'ts_intensity_1': float(self.threshold_intensity_1),
                    'ts_distance': float(self.threshold_distance),
                    'image_id': int(image_id),
                    'cell_id': int(cell_id),
                    'num_0_only': 0, 'num_1_only': 0, 'num_0_1': 0,
                    'num_0': 0, 'num_1': 0, 'num_0_total': 0, 'num_1_total': 0, 'total': 0,
                })
                continue
            if has_multi_frame and cell_data['frame'].notna().any():
                sub_groups = [grp for _, grp in cell_data.groupby('frame', sort=True)]
                nan_grp = cell_data[cell_data['frame'].isna()]
                if not nan_grp.empty:
                    sub_groups.append(nan_grp)
            else:
                sub_groups = [cell_data]

            num_type_0_only = 0
            num_type_1_only = 0
            num_type_0_1 = 0
            total_spots0 = 0
            total_spots1 = 0
            total_spots = 0

            for grp in sub_groups:
                array_spots_0 = np.asarray(grp.loc[grp["spot_type"] == spot_type_0, ['z', 'y', 'x']])
                array_spots_1 = np.asarray(grp.loc[grp["spot_type"] == spot_type_1, ['z', 'y', 'x']])
                g0 = array_spots_0.shape[0]
                g1 = array_spots_1.shape[0]
                total_spots0 += g0
                total_spots1 += g1

                if g0 == 0 and g1 == 0:
                    continue
                elif g0 == 0:
                    num_type_1_only += g1
                    total_spots += g1
                    column_cell_id = np.full((g1, 1), cell_id)
                    list_coordinates_spots_1_only.append(np.hstack((array_spots_1, column_cell_id)))
                    list_coordinates_spots_1_all.append(np.hstack((array_spots_1, column_cell_id)))
                    continue
                elif g1 == 0:
                    num_type_0_only += g0
                    total_spots += g0
                    column_cell_id = np.full((g0, 1), cell_id)
                    list_coordinates_spots_0_only.append(np.hstack((array_spots_0, column_cell_id)))
                    list_coordinates_spots_0_all.append(np.hstack((array_spots_0, column_cell_id)))
                    continue

                # Both channels have spots - calculate pairwise distances efficiently
                if isinstance(self.scale, np.ndarray):
                    scaled_spots_0 = array_spots_0 * self.scale
                    scaled_spots_1 = array_spots_1 * self.scale
                else:
                    scaled_spots_0 = array_spots_0
                    scaled_spots_1 = array_spots_1

                if self.use_3d:
                    distance_matrix = cdist(scaled_spots_1, scaled_spots_0, metric='euclidean')
                else:
                    distance_matrix = cdist(scaled_spots_1[:, 1:3], scaled_spots_0[:, 1:3], metric='euclidean')
                within_threshold = distance_matrix <= self.threshold_distance
                is_colocalized_ch0 = np.any(within_threshold, axis=0)
                is_colocalized_ch1 = np.any(within_threshold, axis=1)
                is_0_only = ~is_colocalized_ch0
                is_1_only = ~is_colocalized_ch1

                coordinates_colocalized_ch0 = array_spots_0[is_colocalized_ch0]
                coordinates_0_only = array_spots_0[is_0_only]
                coordinates_1_only = array_spots_1[is_1_only]

                if coordinates_colocalized_ch0.shape[0] > 0:
                    list_coordinates_colocalized_spots.append(np.hstack((coordinates_colocalized_ch0, np.full((coordinates_colocalized_ch0.shape[0], 1), cell_id))))
                if coordinates_0_only.shape[0] > 0:
                    list_coordinates_spots_0_only.append(np.hstack((coordinates_0_only, np.full((coordinates_0_only.shape[0], 1), cell_id))))
                if coordinates_1_only.shape[0] > 0:
                    list_coordinates_spots_1_only.append(np.hstack((coordinates_1_only, np.full((coordinates_1_only.shape[0], 1), cell_id))))
                list_coordinates_spots_0_all.append(np.hstack((array_spots_0, np.full((g0, 1), cell_id))))
                list_coordinates_spots_1_all.append(np.hstack((array_spots_1, np.full((g1, 1), cell_id))))

                if self.show_plot:
                    print('Cell_Id: ', str(cell_id))
                    plt.imshow(within_threshold, cmap='Greys_r')
                    plt.title('Distance threshold mask')
                    plt.xlabel('Spots Ch 0')
                    plt.ylabel('Spots Ch 1')
                    plt.show()

                g_0_only = int(np.sum(is_0_only))
                g_1_only = int(np.sum(is_1_only))
                if self.report_codetected_spots_in_both_channels:
                    g_0_1 = int(np.sum(is_colocalized_ch0)) + int(np.sum(is_colocalized_ch1))
                else:
                    g_0_1 = int(np.sum(is_colocalized_ch0))

                num_type_0_only += g_0_only
                num_type_1_only += g_1_only
                num_type_0_1 += g_0_1
                total_spots += g_0_only + g_1_only + g_0_1

            classification_records.append({
                'time': int(self.time_point),
                'ts_intensity_0': float(self.threshold_intensity_0),
                'ts_intensity_1': float(self.threshold_intensity_1),
                'ts_distance': float(self.threshold_distance),
                'image_id': int(image_id),
                'cell_id': int(cell_id),
                'num_0_only': int(num_type_0_only),
                'num_1_only': int(num_type_1_only),
                'num_0_1': int(num_type_0_1),
                'num_0': int(num_type_0_only + num_type_0_1),
                'num_1': int(num_type_1_only + num_type_0_1),
                'num_0_total': int(total_spots0),
                'num_1_total': int(total_spots1),
                'total': int(total_spots),
            })
        
        # Create summary dataframe preserving float thresholds and int counts
        df_spots_classification = pd.DataFrame.from_records(classification_records, columns=list_labels)
        
        # Helper to safely concatenate coordinate lists
        def safe_concat(coord_list, labels, dtypes):
            if len(coord_list) > 0:
                all_coords = np.concatenate(coord_list)
                df = pd.DataFrame(data=all_coords, columns=labels)
                return df.astype(dtypes)
            else:
                return pd.DataFrame(columns=labels).astype(dtypes)
        
        df_coordinates_colocalized_spots = safe_concat(list_coordinates_colocalized_spots, list_labels_coordinates, new_dtypes)
        df_coordinates_0_only_spots = safe_concat(list_coordinates_spots_0_only, list_labels_coordinates, new_dtypes)
        df_coordinates_1_only_spots = safe_concat(list_coordinates_spots_1_only, list_labels_coordinates, new_dtypes)
        df_coordinates_0_all_spots = safe_concat(list_coordinates_spots_0_all, list_labels_coordinates, new_dtypes)
        df_coordinates_1_all_spots = safe_concat(list_coordinates_spots_1_all, list_labels_coordinates, new_dtypes)

        return df_spots_classification, df_coordinates_colocalized_spots, df_coordinates_0_only_spots, df_coordinates_1_only_spots, df_coordinates_0_all_spots, df_coordinates_1_all_spots

# =============================================================================
# 8. TEMPORAL CORRELATION (ACF & CCF)
# =============================================================================

class Correlation:
    """
    A class for calculating auto/cross-correlation with robust baseline correction and
    constant-denominator normalization.

    Key improvements (vs previous):
      • Constant denominator across τ (⟨a⟩·⟨b⟩), avoiding lag-dependent bias.
      • Robust 'auto_plateau' baseline estimation with weighted trimmed mean.
      • Same baseline workflow applied inside bootstrap iterations.
      • Works with incomplete / unequal-length / NaN-riddled data.
      • Multi-tau path returns weights to help plateau estimation.

    Attributes (new/updated):
        baseline_method (str): 'auto_plateau' (default), 'exp_tail', 'percentile', or 'none'.
        baseline_plateau_fraction (float): Fraction of the *positive-lag* range used as a fallback (default 0.25).
        baseline_percentile (float): Percentile used in percentile fallback (default 10.0).
        baseline_smooth_window (int): Odd window (points) for smoothing before derivative (default 7).
        baseline_min_points (int): Minimum points required in plateau window (default 5).
        baseline_weight_by_pairs (bool): Weight baseline by overlap counts if available (default True).
        use_global_mean (bool): If True, denominator uses global means; else per-trace means (still constant across τ).

    All other arguments preserved from your original signature for compatibility.
    """

    def __init__(
        self,
        primary_data,
        secondary_data=None,
        max_lag=None,
        nan_handling='zeros',
        return_full=True,
        use_bootstrap=True,
        shift_data=False,
        show_plot=False,
        save_plots=False,
        plot_name='temp_AC.png',
        time_interval_between_frames_in_seconds=1,
        index_max_lag_for_fit=None,
        color_channel=0,
        start_lag=0,
        line_color='blue',
        line_color_fit ='red',
        correct_baseline=False,
        baseline_offset=None,
        use_global_mean=False,
        plot_title=None,
        fit_type='linear',
        de_correlation_threshold=0.01,
        use_linear_projection_for_lag_0=True,
        normalize_plot_with_g0=False,
        remove_outliers=True,
        MAD_THRESHOLD_FACTOR=6.0,
        plot_individual_trajectories=False,
        y_axes_min_max_list_values=None,
        x_axes_min_max_list_values=None,
        multi_tau=False,
        multi_tau_raw_points: int = 20,
        multi_tau_bins_per_stage: int = 8,
        # --- New baseline parameters ---
        baseline_method: str = 'auto_plateau',     # 'auto_plateau' | 'exp_tail' | 'percentile' | 'none'
        baseline_plateau_fraction: float = 0.25,   # fallback: last fraction of positive lags
        baseline_percentile: float = 10.0,         # fallback percentile (for 'percentile' and last-tail guards)
        baseline_smooth_window: int = 7,           # odd number
        baseline_min_points: int = 5,
        baseline_weight_by_pairs: bool = True,
        figsize=(8, 6),
        detrend_photobleaching: bool = False,
    ):
        # Promote to float64, normalize 1D -> 2D, and convert ±Inf to NaN to prevent overflow/poisoning
        primary_data = np.asarray(primary_data, dtype=np.float64)
        if primary_data.ndim == 1:
            primary_data = primary_data[np.newaxis, :]
        if np.isinf(primary_data).any():
            primary_data = np.where(np.isinf(primary_data), np.nan, primary_data)
        if secondary_data is not None:
            secondary_data = np.asarray(secondary_data, dtype=np.float64)
            if secondary_data.ndim == 1:
                secondary_data = secondary_data[np.newaxis, :]
            if np.isinf(secondary_data).any():
                secondary_data = np.where(np.isinf(secondary_data), np.nan, secondary_data)
            if primary_data.ndim == 2 and secondary_data.ndim == 2:
                if primary_data.shape[0] != secondary_data.shape[0]:
                    raise ValueError(
                        f"Cross-correlation requires particle-aligned rows: primary_data has "
                        f"{primary_data.shape[0]} rows, secondary_data has {secondary_data.shape[0]} rows. "
                        "Use Utilities.df_fields_to_arrays_aligned to align trajectories by particle ID."
                    )
                if primary_data.shape[1] != secondary_data.shape[1]:
                    raise ValueError(
                        f"Cross-correlation requires equal frame lengths: primary_data has "
                        f"{primary_data.shape[1]} frames, secondary_data has {secondary_data.shape[1]} frames."
                    )

        # Optional shift to remove leading NaNs
        def shift_and_fill(data1, data2=None, min_nan_threshold=3, fill_with_nans=True):
            if data1.ndim != 1:
                raise ValueError("Both data1 and data2 must be 1D arrays.")
            nan_count = 0
            if data2 is not None:
                for v1, v2 in zip(data1, data2):
                    if np.isnan(v1) and np.isnan(v2):
                        nan_count += 1
                    else:
                        break
            else:
                for value in data1:
                    if np.isnan(value):
                        nan_count += 1
                    else:
                        break
            if nan_count >= min_nan_threshold:
                fill_value = np.nan if fill_with_nans else 0
                new_data1 = np.full_like(data1, fill_value)
                new_data1[: len(data1) - nan_count] = data1[nan_count:]
                if data2 is not None:
                    new_data2 = np.full_like(data2, fill_value)
                    new_data2[: len(data2) - nan_count] = data2[nan_count:]
                else:
                    new_data2 = None
                return new_data1, new_data2
            return data1, data2

        if shift_data:
            primary_data_shifted = np.zeros_like(primary_data)
            secondary_data_shifted = np.zeros_like(secondary_data) if secondary_data is not None else None
            for i in range(primary_data.shape[0]):
                if secondary_data is None:
                    primary_data_shifted[i, :], _ = shift_and_fill(primary_data[i, :], None, min_nan_threshold=2)
                else:
                    p, s = shift_and_fill(primary_data[i, :], secondary_data[i, :], min_nan_threshold=2)
                    primary_data_shifted[i, :], secondary_data_shifted[i, :] = p, s
            primary_data = primary_data_shifted
            if secondary_data is not None:
                secondary_data = secondary_data_shifted

        # Store attributes
        self.primary_data = primary_data
        self.secondary_data = secondary_data
        self.max_lag = max_lag
        self.nan_handling = nan_handling
        self.return_full = return_full
        self.use_bootstrap = use_bootstrap
        self.BOOTSTRAP_ITERATIONS = 1000
        if (
            time_interval_between_frames_in_seconds is None
            or not np.isfinite(float(time_interval_between_frames_in_seconds))
            or float(time_interval_between_frames_in_seconds) <= 0
        ):
            raise ValueError(
                "time_interval_between_frames_in_seconds must be finite and > 0, "
                f"got {time_interval_between_frames_in_seconds!r}."
            )
        self.time_interval_between_frames_in_seconds = float(time_interval_between_frames_in_seconds)
        self.index_max_lag_for_fit = index_max_lag_for_fit
        self.plot_name = plot_name
        self.save_plots = save_plots
        self.show_plot = show_plot
        self.color_channel = color_channel
        self.start_lag = start_lag
        self.line_color = line_color
        self.line_color_fit = line_color_fit
        self.plot_title = plot_title
        self.fit_type = fit_type
        self.de_correlation_threshold =  max(de_correlation_threshold, 0.0)
        self.use_linear_projection_for_lag_0 = use_linear_projection_for_lag_0
        self.normalize_plot_with_g0 = normalize_plot_with_g0
        self.correct_baseline = correct_baseline
        self.baseline_method = baseline_method
        self.baseline_plateau_fraction = float(baseline_plateau_fraction)
        self.baseline_percentile = float(baseline_percentile)
        self.baseline_smooth_window = int(baseline_smooth_window)
        if self.baseline_smooth_window % 2 == 0:
            self.baseline_smooth_window += 1
        self.baseline_min_points = int(baseline_min_points)
        self.baseline_weight_by_pairs = bool(baseline_weight_by_pairs)

        if baseline_offset is None:
            self.baseline_offset = int(primary_data.shape[1] // 2)
        else:
            self.baseline_offset = baseline_offset
        self.use_global_mean = use_global_mean
        self.remove_outliers = remove_outliers
        self.MAD_THRESHOLD_FACTOR = MAD_THRESHOLD_FACTOR
        self.plot_individual_trajectories = False if correct_baseline else plot_individual_trajectories
        self.y_axes_min_max_list_values = y_axes_min_max_list_values
        self.x_axes_min_max_list_values = x_axes_min_max_list_values
        self.multi_tau = multi_tau
        self.multi_tau_raw_points = multi_tau_raw_points
        self.multi_tau_bins_per_stage = multi_tau_bins_per_stage
        self.figsize = figsize
        self.detrend_photobleaching = detrend_photobleaching

    # ------------------------- helpers -------------------------

    @staticmethod
    def _trim_nans_from_edges(data):
        mask = ~np.isnan(data)
        if not np.any(mask):
            return np.array([])
        start_idx = np.argmax(mask)
        end_idx = len(mask) - np.argmax(mask[::-1])
        return data[start_idx:end_idx]

    @staticmethod
    def _trim_nans_from_edges_pair(data1, data2):
        n_common = min(len(data1), len(data2))
        d1 = data1[:n_common]
        d2 = data2[:n_common]
        mask = (~np.isnan(d1)) | (~np.isnan(d2))
        if not np.any(mask):
            return np.array([]), np.array([])
        start_idx = int(np.argmax(mask))
        end_idx = len(mask) - int(np.argmax(mask[::-1]))
        return d1[start_idx:end_idx], d2[start_idx:end_idx]

    @staticmethod
    def _forward_fill_func(data):
        not_nan = ~np.isnan(data)
        if not np.any(not_nan):
            return np.array([])
        first_valid_index = np.argmax(not_nan)
        last_valid_index = len(data) - np.argmax(not_nan[::-1]) - 1
        trimmed = data[first_valid_index:last_valid_index + 1]
        mask_ff = np.isnan(trimmed)
        idx = np.where(~mask_ff, np.arange(len(trimmed)), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = trimmed[idx]
        result = np.full_like(data, np.nan)
        result[first_valid_index:last_valid_index + 1] = filled
        return result

    @staticmethod
    def _running_median(x, w):
        if len(x) < w:
            return x.copy()
        y = np.copy(x)
        half = w // 2
        for i in range(len(x)):
            lo = max(0, i - half)
            hi = min(len(x), i + half + 1)
            y[i] = np.nanmedian(x[lo:hi])
        return y

    def _estimate_baseline(self, mean_corr, lags, weights=None, symmetric=False, lag_range=None):
        """
        Robust baseline estimator with optional lag range restriction.
            Strategy:
                1) Work on positive lags (exclude τ=0) to find plateau.
                2) Smooth with running median (baseline_smooth_window).
                3) Find earliest index after self.start_lag where |d/dτ| <= 2*MAD and the condition holds
                for at least baseline_min_points.
                4) If detection fails, use the last `baseline_plateau_fraction` of positive lags.
                5) Take a weighted trimmed mean (10–90% by default) over that window.

            Returns: scalar baseline B (float).
            if np.all(~np.isfinite(mean_corr)):
            return 0.0
        Parameters
        ----------
        lag_range : tuple or None
            If provided, (min_lag, max_lag) to restrict baseline estimation region.
            For example, (0, self.max_lag) to only use lags from 0 to max_lag.
        """
        if np.all(~np.isfinite(mean_corr)):
            return 0.0

        # Select positive-lag branch
        if symmetric:
            center = len(lags) // 2
            pos_corr = mean_corr[center + 1:]
            pos_lags = lags[center + 1:]
            pos_w = (weights[center + 1:] if weights is not None else None)
        else:
            pos_corr = mean_corr[1:] if len(mean_corr) > 1 else mean_corr.copy()
            pos_lags = lags[1:] if len(lags) > 1 else lags.copy()
            pos_w = (weights[1:] if (weights is not None and len(weights) > 1) else None)

        if lag_range is not None:
            min_lag, max_lag = lag_range
            mask = (pos_lags >= min_lag) & (pos_lags <= max_lag)
            pos_corr = pos_corr[mask]
            pos_lags = pos_lags[mask]
            if pos_w is not None:
                pos_w = pos_w[mask]

        if len(pos_corr) < max(self.baseline_min_points, 3):
            return np.nanpercentile(pos_corr[np.isfinite(pos_corr)], self.baseline_percentile) if np.any(np.isfinite(pos_corr)) else 0.0

        # Smooth and derivative
        y = self._running_median(pos_corr, self.baseline_smooth_window)
        dy = np.gradient(y, pos_lags) if len(pos_lags) > 1 else np.zeros_like(y)
        mad = np.nanmedian(np.abs(dy - np.nanmedian(dy))) if np.any(np.isfinite(dy)) else 0.0
        if mad == 0 or not np.isfinite(mad):
            mad = np.nanstd(dy) if np.isfinite(np.nanstd(dy)) and np.nanstd(dy) > 0 else 1.0

        # Start after requested start_lag
        start_idx = np.searchsorted(pos_lags, self.start_lag)

        # Find plateau candidates: |dy| <= 2*MAD for a consecutive run >= baseline_min_points
        good = np.isfinite(dy) & (np.abs(dy) <= 2.0 * mad)
        good[:start_idx] = False

        plateau_start = None
        run = 0
        for i in range(len(good)):
            if good[i]:
                run += 1
                if run >= self.baseline_min_points:
                    plateau_start = i - self.baseline_min_points + 1
                    break
            else:
                run = 0

        if plateau_start is None:
            # Fallback window: last fraction of positive lags
            frac = np.clip(self.baseline_plateau_fraction, 0.05, 0.8)
            n = len(pos_corr)
            win_start = int(n * (1.0 - frac))
            win = pos_corr[win_start:]
            ww = (pos_w[win_start:] if (self.baseline_weight_by_pairs and pos_w is not None) else None)
        else:
            win = pos_corr[plateau_start:]
            ww = (pos_w[plateau_start:] if (self.baseline_weight_by_pairs and pos_w is not None) else None)

        # Trim outliers (10–90%) and compute (weighted) mean
        if not np.any(np.isfinite(win)):
            return 0.0
        finite_mask = np.isfinite(win)
        win = win[finite_mask]
        ww = (ww[finite_mask] if ww is not None else None)

        lo = np.nanpercentile(win, self.baseline_percentile)
        hi = np.nanpercentile(win, 100.0 - self.baseline_percentile)
        keep = (win >= lo) & (win <= hi)
        win = win[keep]
        if ww is not None:
            ww = ww[keep]
            if np.any(ww > 0):
                return float(np.nansum(ww * win) / np.nansum(ww))
        return float(np.nanmean(win))

    # ------------------------- main -------------------------

    def run(self):
        """
        Execute the correlation calculations with optional bootstrap error estimation.
        Returns:
            (mean_correlation, error_correlation, lags, correlations_array, dwell_time)
        """

        if self.max_lag is None:
            self.max_lag = self.primary_data.shape[1] - 1
        else:
            if self.max_lag >= self.primary_data.shape[1]:
                raise ValueError("Max lag cannot be greater than the length of the time series.")

        n_samples = (
            min(self.primary_data.shape[0], self.secondary_data.shape[0])
            if self.secondary_data is not None
            else self.primary_data.shape[0]
        )
        if n_samples == 0:
            if not self.multi_tau:
                lags = np.arange(-self.max_lag, self.max_lag + 1) * self.time_interval_between_frames_in_seconds
            else:
                lags = np.arange(0, max(0, self.max_lag + 1)) * self.time_interval_between_frames_in_seconds
            empty_mean = np.full(len(lags), np.nan, dtype=np.float64)
            empty_err = np.full(len(lags), np.nan, dtype=np.float64)
            empty_arr = np.empty((0, len(lags)), dtype=np.float64)
            return empty_mean, empty_err, lags, empty_arr, None

        # Optional per-trajectory exponential detrend (e.g. photobleaching)
        if self.detrend_photobleaching:
            _util = Utilities()
            self.primary_data = _util.detrend_trajectories(
                self.primary_data, method='exponential'
            )
            if self.secondary_data is not None:
                self.secondary_data = _util.detrend_trajectories(
                    self.secondary_data, method='exponential'
                )

        # Prepare forward fill function if needed
        if self.nan_handling == "forward_fill":
            local_forward_fill = self._forward_fill_func
        else:
            local_forward_fill = lambda arr: arr

        # Global means for constant denominator if requested
        global_mean_data1 = np.nanmean(self.primary_data)
        if self.secondary_data is not None:
            global_mean_data2 = np.nanmean(self.secondary_data)
        else:
            global_mean_data2 = global_mean_data1

        # Helper shared by linear and multi-tau paths for edge-trimming, NaN handling, alignment & centering
        def _prepare_sample_pair(i):
            if self.secondary_data is not None:
                data1, data2 = self._trim_nans_from_edges_pair(
                    self.primary_data[i, :], self.secondary_data[i, :]
                )
            else:
                data1 = self._trim_nans_from_edges(self.primary_data[i, :])
                data2 = data1

            if self.nan_handling == "mean":
                m1 = np.nanmean(data1) if len(data1) > 0 else 0.0
                m2 = np.nanmean(data2) if len(data2) > 0 else 0.0
                data1 = np.nan_to_num(data1, nan=m1)
                data2 = np.nan_to_num(data2, nan=m2)
            elif self.nan_handling == "forward_fill":
                data1 = local_forward_fill(data1)
                data2 = local_forward_fill(data2)
            elif self.nan_handling == "ignore":
                if len(data1) != len(data2):
                    Nmin = min(len(data1), len(data2))
                    data1 = data1[:Nmin]
                    data2 = data2[:Nmin]
            elif self.nan_handling == "zeros":
                data1 = np.nan_to_num(data1)
                data2 = np.nan_to_num(data2)

            N0 = min(len(data1), len(data2))
            if N0 < 5:
                return None
            data1 = data1[:N0]
            data2 = data2[:N0]
            if self.use_global_mean:
                denom = abs(global_mean_data1 * global_mean_data2)
            else:
                denom = abs(np.nanmean(data1) * np.nanmean(data2))
            if not np.isfinite(denom) or denom == 0:
                return None
            c1 = data1 - (global_mean_data1 if self.use_global_mean else np.nanmean(data1))
            c2 = data2 - (global_mean_data2 if self.use_global_mean else np.nanmean(data2))
            use_masks = np.any(np.isnan(c1)) or np.any(np.isnan(c2))
            if use_masks:
                mask1 = (~np.isnan(c1)).astype(np.float64)
                mask2 = (~np.isnan(c2)).astype(np.float64)
                c1 = np.nan_to_num(c1, nan=0.0)
                c2 = np.nan_to_num(c2, nan=0.0)
            else:
                mask1 = None
                mask2 = None
            return c1, c2, mask1, mask2, denom, use_masks

        # -------- linear (uniform) lags path --------
        if not self.multi_tau:
            def process_sample_linear(i):
                try:
                    prepared = _prepare_sample_pair(i)
                    if prepared is None:
                        L = 2 * self.max_lag + 1
                        return np.full(L, np.nan), np.zeros(L)
                    c1, c2, mask1, mask2, denom, use_masks = prepared
                    N0 = len(c1)
                    # correlation on centered signals
                    raw = np.correlate(c2, c1, mode="full")  # swapped order so +j means data2 after data1
                    if use_masks:
                        overlap_counts = np.correlate(mask2, mask1, mode="full")
                    mid = N0 - 1
                    desired_len = 2 * self.max_lag + 1
                    out = np.full(desired_len, np.nan)
                    weights = np.zeros(desired_len, dtype=np.float64)
                    # per-lag average (divide by overlap), then normalize by constant denom
                    for j in range(-self.max_lag, self.max_lag + 1):
                        idx_raw = mid + j
                        if 0 <= idx_raw < len(raw):
                            overlap = overlap_counts[idx_raw] if use_masks else (N0 - abs(j))
                            if overlap >= max(5, int(0.05 * N0)):
                                val = (raw[idx_raw] / overlap) / denom
                                out[j + self.max_lag] = val
                                weights[j + self.max_lag] = overlap
                    return out, weights
                except Exception as e:
                    raise RuntimeError(f"Error in process_sample_linear for sample {i}: {e}") from e

            results = Parallel(n_jobs=-1, prefer="threads")(
                delayed(process_sample_linear)(i) for i in range(n_samples)
            )
            correlations_array = np.stack([r[0] for r in results], axis=0)
            pair_weights_array = np.stack([r[1] for r in results], axis=0)

        # -------- multi-tau path (positive lags) --------
        else:
            N0 = self.primary_data.shape[1]
            global_lags_idx = []
            current_length = N0
            dt_factor = 1
            stage = 0
            while True:
                if stage == 0:
                    start_i = 0
                    end_i = min(self.multi_tau_raw_points - 1, self.max_lag, current_length - 1)
                else:
                    start_i = self.multi_tau_bins_per_stage // 2
                    end_i = min(self.multi_tau_bins_per_stage + start_i - 1,
                                int(self.max_lag // dt_factor), current_length - 1)
                if start_i > end_i:
                    break
                for i_val in range(start_i, end_i + 1):
                    lag_val = i_val * dt_factor
                    if lag_val <= self.max_lag:
                        global_lags_idx.append(lag_val)
                new_length = current_length // 2
                if new_length < 2:
                    break
                current_length = new_length
                dt_factor *= 2
                stage += 1
            global_lags_idx = np.array(sorted(set(global_lags_idx)), dtype=int)
            idx_map = {lag: idx for idx, lag in enumerate(global_lags_idx)}

            def process_sample_multi_tau(i):
                try:
                    prepared = _prepare_sample_pair(i)
                    if prepared is None:
                        return np.full(len(global_lags_idx), np.nan), np.zeros(len(global_lags_idx))
                    c1_full, c2_full, mask1_full, mask2_full, denom, use_masks = prepared
                    out = np.full(len(global_lags_idx), np.nan, dtype=np.float64)
                    wv  = np.zeros(len(global_lags_idx), dtype=np.float64)
                    filled = np.zeros(len(global_lags_idx), dtype=bool)
                    MIN_OVERLAP = 5
                    stage = 0
                    current_c1 = c1_full.copy()
                    current_c2 = c2_full.copy()
                    if use_masks:
                        current_m1 = mask1_full.copy()
                        current_m2 = mask2_full.copy()
                    dt = 1
                    while True:
                        curN = len(current_c1)
                        if curN < MIN_OVERLAP:
                            break
                        if stage == 0:
                            start_i = 0
                            end_i = min(self.multi_tau_raw_points - 1, self.max_lag, curN - 1)
                        else:
                            start_i = self.multi_tau_bins_per_stage // 2
                            end_i = min(self.multi_tau_bins_per_stage + start_i - 1,
                                        int(self.max_lag // dt), curN - 1)
                        if start_i > end_i:
                            break
                        for j in range(start_i, end_i + 1):
                            if use_masks:
                                overlap = np.sum(current_m1[:curN - j] * current_m2[j:curN])
                            else:
                                overlap = curN - j
                            if overlap < MIN_OVERLAP:
                                continue
                            raw_sum = np.sum(current_c1[:curN - j] * current_c2[j:curN])
                            lag_index = j * dt
                            idx = idx_map.get(lag_index, None)
                            if idx is not None and not filled[idx]:
                                out[idx] = (raw_sum / overlap) / denom
                                wv[idx]  = overlap
                                filled[idx] = True
                        # prepare next stage (downsample by 2)
                        new_len = curN // 2
                        if new_len < 2:
                            break
                        if use_masks:
                            v1 = current_c1[:2 * new_len].reshape(new_len, 2)
                            v2 = current_c2[:2 * new_len].reshape(new_len, 2)
                            vm1 = current_m1[:2 * new_len].reshape(new_len, 2)
                            vm2 = current_m2[:2 * new_len].reshape(new_len, 2)
                            sum_m1 = np.sum(vm1, axis=1)
                            sum_m2 = np.sum(vm2, axis=1)
                            current_c1 = np.divide(
                                np.sum(v1 * vm1, axis=1), sum_m1,
                                out=np.zeros(new_len, dtype=np.float64),
                                where=sum_m1 > 0,
                            )
                            current_c2 = np.divide(
                                np.sum(v2 * vm2, axis=1), sum_m2,
                                out=np.zeros(new_len, dtype=np.float64),
                                where=sum_m2 > 0,
                            )
                            current_m1 = (sum_m1 > 0).astype(np.float64)
                            current_m2 = (sum_m2 > 0).astype(np.float64)
                        else:
                            current_c1 = 0.5 * (current_c1[:2*new_len:2] + current_c1[1:2*new_len:2])
                            current_c2 = 0.5 * (current_c2[:2*new_len:2] + current_c2[1:2*new_len:2])
                        dt *= 2
                        stage += 1
                    return out, wv
                except Exception as e:
                    raise RuntimeError(f"Error in process_sample_multi_tau for sample {i}: {e}") from e
            results = Parallel(n_jobs=-1, prefer="threads")(
                delayed(process_sample_multi_tau)(i) for i in range(n_samples)
            )
            correlations_array = np.stack([r[0] for r in results], axis=0)
            pair_weights_array = np.stack([r[1] for r in results], axis=0)
        # ----- Outlier trajectories removal (unchanged policy) -----
        self.keep_mask_ = np.ones(correlations_array.shape[0], dtype=bool)
        if self.remove_outliers and correlations_array.size > 0:
            traj_means = np.nanmean(correlations_array, axis=1)
            median_mean = np.nanmedian(traj_means)
            mad = np.nanmedian(np.abs(traj_means - median_mean))
            keep_mask = np.ones_like(traj_means, dtype=bool) if (mad == 0 or np.isnan(mad)) else (
                np.abs(traj_means - median_mean) < self.MAD_THRESHOLD_FACTOR * mad
            )
            self.keep_mask_ = keep_mask
            correlations_array = correlations_array[keep_mask, :]
            pair_weights_array = pair_weights_array[keep_mask, :]
        lag_weights_total = np.nansum(
            np.where(np.isfinite(correlations_array), pair_weights_array, 0.0),
            axis=0,
        )
        # ----- If nothing valid remains -----
        if correlations_array.shape[0] == 0:
            length = correlations_array.shape[1] if correlations_array.ndim > 1 else (
                (len(global_lags_idx) if self.multi_tau else (2 * self.max_lag + 1))
            )
            mean_correlation = np.full(length, np.nan)
            error_correlation = np.full_like(mean_correlation, np.nan)
            if not self.multi_tau:
                lags = np.arange(-self.max_lag, self.max_lag + 1) * self.time_interval_between_frames_in_seconds
            else:
                lags = global_lags_idx * self.time_interval_between_frames_in_seconds
            return mean_correlation, error_correlation, lags, correlations_array, None
        # ----- Mean & baseline correction -----
        mean_correlation = np.nanmean(correlations_array, axis=0)
        if not self.multi_tau:
            lags = np.arange(-self.max_lag, self.max_lag + 1) * self.time_interval_between_frames_in_seconds
            symmetric = True
        else:
            lags = global_lags_idx * self.time_interval_between_frames_in_seconds
            symmetric = False

        def apply_baseline(c, lag_weights):
            if not self.correct_baseline or self.baseline_method == 'none':
                return c, 0.0
            if self.baseline_method == 'exp_tail':
                # optional exponential tail fit A*exp(-t/tau) + B over positive lags (robust to NaNs)
                if symmetric:
                    pos_idx0 = len(c) // 2 + 1
                else:
                    pos_idx0 = 1
                tt = lags[pos_idx0:]
                yy = c[pos_idx0:]
                mask = np.isfinite(tt) & np.isfinite(yy)
                if np.sum(mask) < 3:
                    raise RuntimeError(
                        f"Correlation baseline_method='exp_tail' requires at least 3 finite positive lags; "
                        f"got {int(np.sum(mask))}."
                    )
                y_fit = yy[mask]
                t_fit = tt[mask]
                B_guess = np.nanpercentile(y_fit, 10)
                c_lag0 = c[len(c) // 2] if symmetric else c[0]
                A_guess = (c_lag0 if np.isfinite(c_lag0) else np.nanmax(y_fit)) - B_guess
                tau_guess = (t_fit[-1] - t_fit[0]) / 2.0 if len(t_fit) > 1 else 1.0
                try:
                    popt, _ = curve_fit(
                        lambda t, A, tau, B: A * np.exp(-t / tau) + B,
                        t_fit, y_fit, p0=[A_guess, tau_guess, B_guess],
                        maxfev=10000,
                    )
                    B = float(popt[2])
                except Exception as exc:
                    raise RuntimeError(
                        f"Correlation baseline_method='exp_tail' curve fit failed: {exc}"
                    ) from exc
                return c - B, B
            elif self.baseline_method == 'percentile':
                finite_c = c[np.isfinite(c)]
                B = float(np.nanpercentile(finite_c, self.baseline_percentile)) if finite_c.size else 0.0
                return c - B, B
            elif self.baseline_method == 'auto_plateau':
                w = (lag_weights if self.baseline_weight_by_pairs else None)
                B = self._estimate_baseline(c, lags, weights=w, symmetric=symmetric, lag_range=(0, self.max_lag * self.time_interval_between_frames_in_seconds))
                return c - B, B
            else:
                return c, 0.0
        def _project_lag0(c_arr):
            if not (self.use_linear_projection_for_lag_0 and not self.multi_tau):
                return c_arr, False
            center_idx = self.max_lag
            projected = False
            c_out = c_arr.copy()
            if self.secondary_data is None:
                if center_idx - 5 >= 0:
                    x = lags[center_idx - 5: center_idx]
                    y = c_out[center_idx - 5: center_idx]
                    if len(x) > 1 and np.all(np.isfinite(y)):
                        _, intercept, _, _, _ = linregress(x, y)
                        c_out[center_idx] = intercept
                        projected = True
            else:
                corr_before = None
                corr_after = None
                if center_idx - 5 >= 0:
                    x_bef = lags[center_idx - 5: center_idx]
                    y_bef = c_out[center_idx - 5: center_idx]
                    if len(x_bef) > 1 and np.all(np.isfinite(y_bef)):
                        corr_before = linregress(x_bef, y_bef).intercept
                if center_idx + 6 < len(c_out):
                    x_aft = lags[center_idx + 1: center_idx + 6]
                    y_aft = c_out[center_idx + 1: center_idx + 6]
                    if len(x_aft) > 1 and np.all(np.isfinite(y_aft)):
                        corr_after = linregress(x_aft, y_aft).intercept
                candidates = [v for v in (corr_before, corr_after) if v is not None and np.isfinite(v)]
                if candidates:
                    c_out[center_idx] = max(candidates)
                    projected = True
            return c_out, projected

        mean_correlation, _ = apply_baseline(mean_correlation, lag_weights_total)
        mean_correlation, lag0_projected = _project_lag0(mean_correlation)
        # ----- Bootstrap error -----
        num_kept = correlations_array.shape[0]
        if self.use_bootstrap and num_kept > 1:
            def single_bootstrap_iteration(_):
                rng = np.random.default_rng()
                idx = rng.choice(num_kept, size=num_kept, replace=True)
                sample = correlations_array[idx, :]
                m = np.nanmean(sample, axis=0)
                m, _ = apply_baseline(m, lag_weights_total)
                if lag0_projected:
                    m, _ = _project_lag0(m)
                return m
            all_means = np.array(
                Parallel(n_jobs=-1, prefer="threads")(
                    delayed(single_bootstrap_iteration)(_) for _ in range(self.BOOTSTRAP_ITERATIONS)
                ),
                dtype=np.float64
            )
            error_correlation = np.nanstd(all_means, axis=0)
        else:
            error_correlation = np.nanstd(correlations_array, axis=0) / np.sqrt(num_kept)
            if lag0_projected and self.max_lag < len(error_correlation):
                error_correlation[self.max_lag] = np.nan

        # ----- Return only positive lags if requested (uniform-lag path) -----
        if not self.multi_tau and not self.return_full:
            center_idx = self.max_lag
            mean_correlation = mean_correlation[center_idx:]
            error_correlation = error_correlation[center_idx:]
            correlations_array = correlations_array[:, center_idx:]
            lags = lags[center_idx:]
        # ----- Plot (unchanged) -----
        dwell_time = None
        if self.show_plot or (self.save_plots and self.plot_name is not None):
            if self.secondary_data is None:
                dwell_time = Plots().plot_autocorrelation(
                    mean_correlation=mean_correlation,
                    error_correlation=error_correlation,
                    lags=lags,
                    correlations_array=correlations_array,
                    time_interval_between_frames_in_seconds=self.time_interval_between_frames_in_seconds,
                    index_max_lag_for_fit=self.index_max_lag_for_fit,
                    start_lag=self.start_lag,
                    plot_name=self.plot_name,
                    save_plots=self.save_plots,
                    line_color=self.line_color,
                    line_color_fit=self.line_color_fit,
                    plot_title=self.plot_title,
                    fit_type=self.fit_type,
                    de_correlation_threshold=self.de_correlation_threshold,
                    normalize_plot_with_g0=self.normalize_plot_with_g0,
                    plot_individual_trajectories=self.plot_individual_trajectories,
                    y_axes_min_max_list_values=self.y_axes_min_max_list_values,
                    x_axes_min_max_list_values=self.x_axes_min_max_list_values,
                    figsize=self.figsize,
                    show_plot=self.show_plot,
                )
            else:
                dwell_time = Plots().plot_crosscorrelation(
                    intensity_array_ch0=self.primary_data,
                    intensity_array_ch1=self.secondary_data,
                    mean_correlation=mean_correlation,
                    error_correlation=error_correlation,
                    lags=lags,
                    time_interval_between_frames_in_seconds=self.time_interval_between_frames_in_seconds,
                    plot_name=self.plot_name,
                    save_plots=self.save_plots,
                    line_color=self.line_color,
                    plot_title=self.plot_title,
                    normalize_plot_with_g0=self.normalize_plot_with_g0,
                    y_axes_min_max_list_values=self.y_axes_min_max_list_values,
                    x_axes_min_max_list_values=self.x_axes_min_max_list_values,
                    show_plot=self.show_plot,
                )

        return mean_correlation, error_correlation, lags, correlations_array, dwell_time

# =============================================================================
# 9. SHARED UTILITIES
# =============================================================================

class Utilities():
    """Collection of utility methods for image processing and data manipulation.

    Static and instance helpers for trajectory arrays, image/spot processing,
    mask operations, and file/metadata handling used across MicroLive classes.
    """

    def __init__(self):
        pass

    # -------------------------------------------------------------------------
    # Array & Trajectory Manipulation
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_unique_particle_series(df):
        """Build a stable composite particle ID string from available identifier columns."""
        id_cols = [c for c in ('image_id', 'cell_id', 'spot_type') if c in df.columns]
        series = df[id_cols[0]].astype(str) if id_cols else None
        for col in id_cols[1:]:
            series = series + '_' + df[col].astype(str)
        particle_str = df['particle'].astype(str)
        return (series + '_' + particle_str) if series is not None else particle_str

    def detrend_trajectories(self, intensity_array, method='exponential'):
        """
        Remove per-trajectory slow decay (e.g. photobleaching) while
        preserving the mean intensity so that G(0) = Var(I)/⟨I⟩² is unchanged.

        Parameters
        ----------
        intensity_array : ndarray, shape (n_trajectories, n_timepoints)
            May contain NaNs. Trajectories should already be left-aligned.
        method : str
            'exponential' — fit I(t) = A·exp(-t/τ) + B (A ≥ 0), divide out
                            the decay curve, rescale to original mean.
                            Only corrects decaying traces; increasing or
                            flat traces are left unchanged.
            'linear'      — subtract a linear trend, restore mean (legacy).

        Returns
        -------
        detrended : ndarray, same shape
            Each trajectory detrended with mean restored.
        """
        detrended = np.array(intensity_array, dtype=float)
        for i in range(len(detrended)):
            row = detrended[i]
            valid = np.isfinite(row)
            n_valid = valid.sum()
            if n_valid < 10:
                continue  # too few points for a robust fit
            t = np.where(valid)[0].astype(float)
            y = row[valid]
            mean_y = np.nanmean(y)

            if method == 'exponential':
                try:
                    A0 = max(float(y[0] - y[-1]), 1e-6)
                    B0 = float(y[-1])
                    tau0 = max(float(t[-1]) / 3.0, 1.0)
                    popt, _ = curve_fit(
                        lambda t, A, tau, B: A * np.exp(-t / tau) + B,
                        t, y,
                        p0=[A0, tau0, B0],
                        bounds=([0, 1, -np.inf], [np.inf, np.inf, np.inf]),
                        maxfev=20000,
                    )
                    A, tau, B = popt
                    fit_vals = A * np.exp(-t / tau) + B
                    # Guard: skip if the fit is essentially flat
                    if np.ptp(fit_vals) / (abs(mean_y) + 1e-12) < 0.01:
                        continue
                    # Guard: skip if fit values contain zeros/negatives
                    if np.any(fit_vals <= 0):
                        continue
                    # Divide out the decay, rescale to original mean
                    detrended[i, valid] = y / fit_vals * mean_y
                except Exception:
                    continue  # fit failed — leave trace unchanged

            elif method == 'linear':
                m, b = np.polyfit(t, y, 1)
                if np.abs(m) < 1e-12:
                    continue  # flat — no trend to remove
                detrended[i, valid] = y - (m * t + b) + mean_y

        return detrended

    def simulate_missing_data(self, matrix1, matrix2=None, percentage_to_remove_data=0, replace_with='nan'):
        if percentage_to_remove_data ==0: 
            return matrix1, matrix2
        if matrix2 is not None:
            if matrix1.shape != matrix2.shape:
                raise ValueError("Both matrices must have the same shape.")
        num_rows, num_cols = matrix1.shape
        new_matrix1 = matrix1.copy()
        if matrix2 is not None:
            new_matrix2 = matrix2.copy()
        if replace_with == 'zeros':
            replacement_value = 0
        elif replace_with == 'nan':
            replacement_value = np.nan
        else:
            raise ValueError("Invalid replace_with argument. Use 'zeros' or 'nan'.")
        for i in range(num_rows):
            rand_percentage_to_remove_data = np.random.randint(int(0.5*percentage_to_remove_data), int(1.5*percentage_to_remove_data))
            total_cols_to_remove = int(num_cols * (rand_percentage_to_remove_data / 100))
            total_cols_to_remove = min(total_cols_to_remove, num_cols)  # Ensure not removing more columns than available
            left_cols_to_remove = np.random.randint(0, total_cols_to_remove + 1)
            right_cols_to_remove = total_cols_to_remove - left_cols_to_remove
            if left_cols_to_remove > 0:
                new_matrix1[i, :left_cols_to_remove] = replacement_value
                if matrix2 is not None:
                    new_matrix2[i, :left_cols_to_remove] = replacement_value
            if right_cols_to_remove > 0:
                new_matrix1[i, num_cols - right_cols_to_remove:] = replacement_value
                if matrix2 is not None:
                    new_matrix2[i, num_cols - right_cols_to_remove:] = replacement_value
        if matrix2 is None:
            return new_matrix1, None # Return only the first matrix if the second one is None
        else:   
            return new_matrix1, new_matrix2

    def find_last_valid_column(self,data):
        last_valid_indices = np.zeros(data.shape[0], dtype=int)
        for idx, row in enumerate(data):
            reversed_row = np.flip(row)
            valid_index = np.argmax(~np.isnan(reversed_row))
            if np.isnan(reversed_row[valid_index]):
                last_valid_indices[idx] = -1
            else:
                last_valid_indices[idx] = len(row) - 1 - valid_index
        return np.max(last_valid_indices)

    def shift_initial_nans(self,data):
        new_data = np.full(data.shape, np.nan)
        for idx, row in enumerate(data):
            first_non_nan_index = np.argmax(~np.isnan(row))
            if not np.isnan(row[first_non_nan_index]):
                elements_to_shift = len(row) - first_non_nan_index
                new_data[idx, :elements_to_shift] = row[first_non_nan_index:]
        return new_data

    def shift_trajectories(
        self,
        array_ch0: np.ndarray,
        array_ch1: np.ndarray = None,
        cut_off_index: int = None,
        min_percentage_data_in_trajectory: float = 0.1,
        max_missing_frames: int = None,
        ):
        """
        Align trajectories by (i) filtering rows with too many NaNs,
        (ii) shifting away leading NaNs, (iii) trimming trailing NaNs to
        a common length. If array_ch1 is provided, both arrays are filtered
        and trimmed with the **same** mask and cut length.
        """
        array_ch0 = np.asarray(array_ch0, dtype=float)
        if array_ch0.ndim != 2:
            raise ValueError("array_ch0 must be 2D (trajectories x time)")

        if array_ch1 is not None:
            array_ch1 = np.asarray(array_ch1, dtype=float)
            if array_ch1.ndim != 2:
                raise ValueError("array_ch1 must be 2D (trajectories x time)")
            if array_ch1.shape[1] != array_ch0.shape[1]:
                raise ValueError(
                    f"Time columns mismatch: array_ch0 has {array_ch0.shape[1]} cols, "
                    f"array_ch1 has {array_ch1.shape[1]} cols."
                )
            if array_ch1.shape[0] != array_ch0.shape[0]:
                raise ValueError(
                    "Row-count mismatch before alignment: "
                    f"array_ch0 has {array_ch0.shape[0]} rows but array_ch1 has {array_ch1.shape[0]} rows. "
                    "Build both arrays from the same particle set/order (see "
                    "Utilities.df_fields_to_arrays_aligned)."
                )

        if cut_off_index is not None and cut_off_index > array_ch0.shape[1]:
            raise ValueError("cut_off_index exceeds number of frames.")

        n_time = array_ch0.shape[1]
        if not (0.0 <= min_percentage_data_in_trajectory <= 1.0):
            raise ValueError("min_percentage_data_in_trajectory must be between 0 and 1.")

        # Relative criterion: allow at most this many NaNs per row
        max_nans_allowed = int(round(n_time * (1 - min_percentage_data_in_trajectory)))
        row_nan_counts = np.isnan(array_ch0).sum(axis=1)
        mask_relative = row_nan_counts <= max_nans_allowed

        # Absolute internal-NaN criterion (between first & last valid)
        if max_missing_frames is not None:
            def count_internal_nans(row):
                """Count NaN gaps strictly between the first and last valid frame.
                Trailing/leading NaN padding (from stacking unequal-length traces
                into a rectangular array) is intentionally excluded — only true
                within-trajectory gaps are penalised."""
                valid = np.where(~np.isnan(row))[0]
                if valid.size == 0:
                    return np.inf  # removes fully-NaN rows
                first, last = valid[0], valid[-1]
                return int(np.isnan(row[first:last+1]).sum())

            mask_absolute = np.array(
                [count_internal_nans(r) <= max_missing_frames for r in array_ch0],
                dtype=bool,
            )
            # In cross-correlation mode also enforce the threshold on ch1:
            # a trace could have clean ch0 but gappy ch1 and would otherwise
            # slip through.
            if array_ch1 is not None:
                mask_absolute_ch1 = np.array(
                    [count_internal_nans(r) <= max_missing_frames for r in array_ch1],
                    dtype=bool,
                )
                mask_absolute = mask_absolute & mask_absolute_ch1

            mask = mask_relative & mask_absolute
        else:
            mask = mask_relative

        if mask.ndim != 1 or mask.shape[0] != array_ch0.shape[0]:
            raise RuntimeError(f"Internal error: mask shape {mask.shape} does not match rows {array_ch0.shape[0]}.")

        array_ch0 = array_ch0[mask]
        if array_ch1 is not None:
            array_ch1 = array_ch1[mask]

        if array_ch0.shape[0] == 0:
            raise ValueError("All trajectories were filtered out by NaN/quality thresholds.")

        # Shift away leading NaNs (left-align jointly for paired CCF channels)
        if array_ch1 is not None:
            shifted_ch0 = np.full_like(array_ch0, np.nan, dtype=float)
            shifted_ch1 = np.full_like(array_ch1, np.nan, dtype=float)
            n_cols = min(array_ch0.shape[1], array_ch1.shape[1])
            for r in range(array_ch0.shape[0]):
                valid_any = (~np.isnan(array_ch0[r, :n_cols])) | (~np.isnan(array_ch1[r, :n_cols]))
                if np.any(valid_any):
                    first_idx = int(np.argmax(valid_any))
                    span = n_cols - first_idx
                    shifted_ch0[r, :span] = array_ch0[r, first_idx:n_cols]
                    shifted_ch1[r, :span] = array_ch1[r, first_idx:n_cols]
            array_ch0 = shifted_ch0
            array_ch1 = shifted_ch1
            last_valid_col = max(
                self.find_last_valid_column(array_ch0),
                self.find_last_valid_column(array_ch1),
            )
        else:
            array_ch0 = self.shift_initial_nans(array_ch0)
            last_valid_col = self.find_last_valid_column(array_ch0)
        if last_valid_col < 0:
            raise ValueError("No valid data after shifting.")

        if cut_off_index is None:
            cut = last_valid_col + 1
        else:
            cut = min(cut_off_index, last_valid_col + 1)

        array_ch0 = array_ch0[:, :cut]
        if array_ch1 is not None:
            array_ch1 = array_ch1[:, :cut]

        return (array_ch0, array_ch1) if array_ch1 is not None else array_ch0

    def df_fields_to_arrays_aligned(
            self,
            dataframe,
            selected_field_a: str,
            selected_field_b: str,
            *,
            fill_value=np.nan,
            total_frames=None,
            require_both_non_nan: bool = True,
        ):
        """
        Build two (trajectories x time) arrays for two fields using the SAME
        particle intersection and row order, so they can be filtered/masked together.

        Returns
        -------
        array_a, array_b, particles : (np.ndarray, np.ndarray, List[str])
        """
        df = dataframe.copy()
        df['unique_particle'] = self._build_unique_particle_series(df)

        if total_frames is None:
            total_frames = int(df['frame'].max()) + 1

        # Particles that have at least one non-NaN value for each field
        def particles_with_data(field):
            if field not in df.columns:
                return set()
            g = (df[['unique_particle', field]]
                .groupby('unique_particle')[field]
                .apply(lambda s: np.any(~pd.isna(s.values))))
            return set(g[g].index.tolist())

        pa = particles_with_data(selected_field_a)
        pb = particles_with_data(selected_field_b)

        particles = sorted((pa & pb) if require_both_non_nan else (pa | pb))
        n = len(particles)

        arr_a = np.full((n, total_frames), fill_value, float)
        arr_b = np.full((n, total_frames), fill_value, float)
        p2i  = {p: i for i, p in enumerate(particles)}

        # Fill arrays in the SAME row order
        for p, sub in df[df['unique_particle'].isin(particles)].groupby('unique_particle'):
            i = p2i[p]
            frames = sub['frame'].to_numpy(dtype=int)
            keep = (frames >= 0) & (frames < total_frames)
            frames = frames[keep]

            if selected_field_a in sub.columns:
                vals = sub[selected_field_a].to_numpy()
                arr_a[i, frames] = vals[keep]

            if selected_field_b in sub.columns:
                vals = sub[selected_field_b].to_numpy()
                arr_b[i, frames] = vals[keep]

        return arr_a, arr_b, particles

    def df_trajectories_to_array(
        self, 
        dataframe, 
        selected_field, 
        fill_value='nans', 
        total_frames=None
    ):
        """
        Extracts the selected_field (column) for each particle across frames.

        Parameters:
            dataframe (pandas.DataFrame): Dataframe containing particle tracking data.
            selected_field (str): The field to extract from the dataframe.
            fill_value (str): 'zeros' to fill missing data with 0, 
                            'nans' to fill with np.nan. Default is 'nans'.
            total_frames (int, optional): Force the returned array to have 
                                        'total_frames' columns (i.e. frames).
                                        If None, this defaults to (max_frame + 1).

        Returns:
            data_array (np.ndarray): Array with shape (n_particles, total_frames)
                                    containing the selected field values.
        """
        if dataframe is None or dataframe.empty:
            return np.empty((0, 0 if total_frames is None else int(total_frames)), dtype=float)

        unique_particles = self._build_unique_particle_series(dataframe)
        row_codes, particles = pd.factorize(unique_particles, sort=False)
        n_particles = len(particles)

        frame_vals = dataframe['frame'].to_numpy()
        valid = ~pd.isna(frame_vals)
        if not np.any(valid):
            cols = 0 if total_frames is None else int(total_frames)
            return np.zeros((n_particles, cols), dtype=float) if fill_value == 'zeros' else np.full((n_particles, cols), np.nan, dtype=float)

        frames_int = frame_vals[valid].astype(int)
        if total_frames is None:
            total_frames = int(frames_int.max()) + 1

        if fill_value == 'zeros':
            data_array = np.zeros((n_particles, total_frames), dtype=float)
        else:
            data_array = np.full((n_particles, total_frames), np.nan, dtype=float)

        in_range = (frames_int >= 0) & (frames_int < total_frames)
        if np.any(in_range):
            valid_rows = row_codes[valid][in_range]
            valid_frames = frames_int[in_range]
            valid_values = dataframe[selected_field].to_numpy()[valid][in_range]
            data_array[valid_rows, valid_frames] = valid_values
        return data_array

    def parse_bool_or_int(self, value):
        try:
            int_value = int(value)
            if int_value in [0, 1]:
                return bool(int_value)
        except ValueError:
            if value.lower() in ['true', 'false']:
                return value.lower() == 'true'
            else:
                raise ValueError("The provided value must be either 'true', 'false', '0', or '1'.")
        raise ValueError("The provided value must be either 'true', 'false', '0', or '1'.")


    # -------------------------------------------------------------------------
    # Image, Spot & Auto-Threshold Processing
    # -------------------------------------------------------------------------

    def calculate_threshold_for_spot_detection(self, image_TZYXC, list_spot_size_px, list_voxels, channels_spots,
                                            max_spots_for_threshold=2000, show_plot=True, plot_name=None):
        """Determine per-channel spot detection thresholds via Big-FISH elbow curves.

        Samples up to 7 evenly spaced frames deterministically across the time axis,
        averages their smoothed elbow first-derivative curves, and selects the first
        valley yielding fewer than ``max_spots_for_threshold`` spots.

        Note:
            This method complements ``AutoThreshold`` (foreground-masked LoG 2-pass
            clipped upper-MAD SNR estimator used by ``SpotDetection``,
            ``ParticleTracking``, and interactive GUI detection) and is primarily
            used by batch pipelines (including ``pipeline_FISH`` ``'elbow'`` mode).
        """
        thresholds_per_channel = []
        n_total_frames = image_TZYXC.shape[0]
        n_sample_frames = min(7, n_total_frames)
        sample_time_indices = np.linspace(0, n_total_frames - 1, num=n_sample_frames, dtype=int)
        sigma_smoothing_vectors = 7
        voxel_size_z = list_voxels[0]
        voxel_size_yx = list_voxels[1]
        z_spot_size_in_px = list_spot_size_px[0]
        yx_spot_size_in_px = list_spot_size_px[1]
        # Ensure channels_spots is a list
        if not isinstance(channels_spots, list):
            channels_spots = [channels_spots]
        for idx_channel, channel in enumerate(channels_spots):
            # Initialize lists to store data for averaging
            counts_spots_list = []
            first_derivative_list = []
            thresholds_list = []
            min_thresholds = []
            max_thresholds = []
            for selected_time in sample_time_indices:
                image_single_channel = np.asarray(image_TZYXC[selected_time, :, :, :, channel])
                if image_single_channel.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
                    image_single_channel = image_single_channel.astype(np.float32)
                if np.issubdtype(image_single_channel.dtype, np.floating) and not np.all(np.isfinite(image_single_channel)):
                    fv = image_single_channel[np.isfinite(image_single_channel)]
                    fill = float(np.median(fv)) if fv.size > 0 else 0.0
                    image_single_channel = np.where(np.isfinite(image_single_channel), image_single_channel, fill)
                if image_single_channel.size == 0:
                    continue
                min_v = float(np.min(image_single_channel))
                max_v = float(np.max(image_single_channel))
                if not np.isfinite(min_v) or not np.isfinite(max_v) or max_v <= min_v:
                    continue
                scale_factor = 1.0
                work_image = image_single_channel
                if np.issubdtype(image_single_channel.dtype, np.floating):
                    span = max_v - min_v
                    if span < 1000.0:
                        scale_factor = 1000.0 / span
                        work_image = ((image_single_channel - min_v) * scale_factor).astype(np.float32, copy=False)
                # Calculate spot radius
                spot_radius_px = detection.get_object_radius_pixel(
                    voxel_size_nm=(voxel_size_z, voxel_size_yx, voxel_size_yx),
                    object_radius_nm=(voxel_size_z*(z_spot_size_in_px//2), voxel_size_yx*(yx_spot_size_in_px//2) , voxel_size_yx*(yx_spot_size_in_px//2)), ndim=3) 
                spot_radius_nm = detection.get_object_radius_nm(
                    voxel_size_nm=(voxel_size_z, voxel_size_yx, voxel_size_yx),
                    object_radius_px=spot_radius_px, ndim=3)
                # Get thresholds and counts
                thresholds, count_spots, _ = detection.get_elbow_values(
                    work_image, voxel_size=(voxel_size_z, voxel_size_yx, voxel_size_yx),
                    spot_radius=spot_radius_nm)
                if scale_factor != 1.0:
                    thresholds = np.asarray(thresholds, dtype=np.float64) / scale_factor
                if len(thresholds) < 2 or len(count_spots) < 2 or float(thresholds[-1]) <= float(thresholds[0]):
                    continue
                # Smooth the curve
                smoothed_counts = gaussian_filter(count_spots, sigma=sigma_smoothing_vectors)
                first_derivative = np.gradient(smoothed_counts, thresholds)
                first_derivative = gaussian_filter(first_derivative, sigma=sigma_smoothing_vectors)
                # Normalize the first derivative to be between 0 and 1
                if first_derivative.max() != first_derivative.min():
                    first_derivative_norm = (first_derivative - first_derivative.min()) / (
                        first_derivative.max() - first_derivative.min())
                else:
                    first_derivative_norm = np.zeros_like(first_derivative)
                # Store data for averaging
                counts_spots_list.append(count_spots)
                first_derivative_list.append(first_derivative_norm)
                thresholds_list.append(thresholds)
                min_thresholds.append(thresholds[0])
                max_thresholds.append(thresholds[-1])
            if not thresholds_list:
                raise ValueError(
                    f"calculate_threshold_for_spot_detection: channel {channel} has no sampled frame "
                    f"with a usable Big-FISH elbow curve (sampled frames {sample_time_indices.tolist()}); "
                    "supply an explicit threshold."
                )
            # Define common thresholds for interpolation
            min_threshold = max(min_thresholds)
            max_threshold = min(max_thresholds)
            thresholds_common = np.linspace(min_threshold, max_threshold, num=100)
            # Interpolate and average the data
            counts_spots_interp = []
            first_derivative_interp = []
            for counts_spots, first_derivative_norm, thresholds in zip(counts_spots_list, first_derivative_list, thresholds_list):
                counts_interp = np.interp(thresholds_common, thresholds, counts_spots)
                derivative_interp = np.interp(thresholds_common, thresholds, first_derivative_norm)
                counts_spots_interp.append(counts_interp)
                first_derivative_interp.append(derivative_interp)
            average_counts_spots = np.mean(counts_spots_interp, axis=0)            
            average_first_derivative = np.mean(first_derivative_interp, axis=0)
            average_first_derivative = gaussian_filter(average_first_derivative, sigma=5)
            peaks, _ = find_peaks(-average_first_derivative, distance=10, prominence=0.05)
            threshold = None
            for index in peaks:
                spots_detected = np.exp(average_counts_spots[index])
                if spots_detected < max_spots_for_threshold:
                    threshold = thresholds_common[index]
                    break  # Select the first suitable threshold
            if threshold is None:
                threshold = thresholds_common[len(thresholds_common) // 2]
            thresholds_per_channel.append(threshold)

            # Plotting the average data
            if show_plot or (plot_name is not None):
                fig, ax = plt.subplots(1, 2, figsize=(8, 3))
                ax[0].plot(thresholds_common, average_counts_spots, color='gray', linewidth=3)
                ax[0].set_title(f'Number Spots - Channel {channel}')
                # Plot the selected threshold
                idx = np.argmin(np.abs(thresholds_common - threshold))
                ax[0].plot(thresholds_common[idx], average_counts_spots[idx],
                        'o', color='g', label='Threshold', markersize=10)
                ax[0].legend()
                ax[1].plot(thresholds_common, average_first_derivative, color='dodgerblue', linewidth=3)
                ax[1].plot(thresholds_common[peaks], average_first_derivative[peaks], 'x', markersize=10)
                ax[1].plot(thresholds_common[idx], average_first_derivative[idx],
                        'o', color='g', label='Threshold', markersize=10)
                ax[1].set_title(f' d(Number Spots) - Channel {channel}')
                ax[1].legend()
                plt.tight_layout()
                if plot_name is not None:
                    p = Path(plot_name)
                    plot_name_channel = (
                        p.with_name(f"{p.stem}_channel_{channel}{p.suffix}")
                        if p.suffix
                        else Path(f"{plot_name}_channel_{channel}.png")
                    )
                    fig.savefig(plot_name_channel)
                if show_plot:
                    plt.show()
                else:
                    plt.close(fig)
        return thresholds_per_channel

    def gaussian_laplace_filter_image(self,image_TZYXC,list_spot_size_px,list_voxels):
        spot_radius_px = detection.get_object_radius_pixel(
                voxel_size_nm=(list_voxels[0], list_voxels[1], list_voxels[1]),
                object_radius_nm=(list_voxels[0]*(list_spot_size_px[0]//2), list_voxels[1]*(list_spot_size_px[1]//2), list_voxels[1]*(list_spot_size_px[1]//2)), ndim=3)
        arr = np.asarray(image_TZYXC)
        if arr.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
            arr = arr.astype(np.float32)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            fv = arr[np.isfinite(arr)]
            fill = float(np.median(fv)) if fv.size > 0 else 0.0
            arr = np.where(np.isfinite(arr), arr, fill)
        image_TZYXC_filtered = np.zeros_like(arr)
        for t in range(arr.shape[0]):
            for ch in range(arr.shape[-1]):
                image_TZYXC_filtered[t,:,:,:,ch] = stack.log_filter(arr[t,:,:,:,ch], sigma=spot_radius_px)
        return image_TZYXC_filtered

    def convert_to_int8(self, image, rescale=True, min_percentile=1, max_percentile=98, padding_zeros=True):
        '''
        This method converts images from int16 (or any other type) to uint8. Optionally, the image can be rescaled and stretched.

        Parameters
        ----------
        image : NumPy array
            NumPy array with dimensions [Y, X] or [Y, X, C]. The code expects 3 channels (RGB) for color images. If less than 3 channels are passed, the array can be padded with zeros.
            If a 2D image is passed, the function will return a 2D uint8 image, unless padding_zeros is True.
        rescale : bool, optional
            If True, it rescales the image to stretch intensity values between `min_percentile` and `max_percentile`, and then rescales the min and max intensity to 0 and 255. The default is True.
        min_percentile : float, optional
            The lower percentile to use for intensity scaling. Default is 1.
        max_percentile : float, optional
            The upper percentile to use for intensity scaling. Default is 98.
        padding_zeros : bool, optional
            If True, pads the channel dimension with zeros to reach 3 channels. This applies to both 2D and 3D images. For 2D images, it will create a 3D image with shape [Y, X, 3].
            The default is True.
        '''

        def _to_u8_plane(plane):
            p = np.asarray(plane, dtype=np.float64)
            finite = np.isfinite(p)
            if not np.any(finite):
                return np.zeros(p.shape, dtype=np.uint8)
            fv = p[finite]
            pmin, pmax = float(fv.min()), float(fv.max())
            if pmax <= pmin:
                return np.zeros(p.shape, dtype=np.uint8)
            if rescale:
                p = RemoveExtrema(p, min_percentile=min_percentile, max_percentile=max_percentile).remove_outliers()
                pmin, pmax = float(np.nanmin(p)), float(np.nanmax(p))
                if pmax <= pmin:
                    return np.zeros(p.shape, dtype=np.uint8)
            p = np.where(np.isfinite(p), p, pmin)
            return np.clip(((p - pmin) / (pmax - pmin)) * 255.0, 0, 255).astype(np.uint8)

        if image.ndim == 2:
            image_new = _to_u8_plane(image)
            if padding_zeros:
                image_new = np.expand_dims(image_new, axis=2)
                while image_new.shape[2] < 3:
                    zeros_plane = np.zeros_like(image_new[:, :, 0])
                    image_new = np.concatenate((image_new, zeros_plane[:, :, np.newaxis]), axis=2)
            return image_new
        elif image.ndim == 3:
            image_new = np.zeros(image.shape, dtype=np.uint8)
            for i in range(image.shape[2]):
                image_new[:, :, i] = _to_u8_plane(image[:, :, i])
            if padding_zeros:
                while image_new.shape[2] < 3:
                    zeros_plane = np.zeros_like(image_new[:, :, 0])
                    image_new = np.concatenate((image_new, zeros_plane[:, :, np.newaxis]), axis=2)
            return image_new
        else:
            raise ValueError("Image must be either 2D or 3D with channels.")

    def normalize_crop_return_list(self,array_crops_YXC,crop_size,selected_color_channel=0, normalize_to_255 = False):
        list_crops = []
        number_crops = array_crops_YXC.shape[0] // crop_size
        for crop_id in range(number_crops):
            raw = np.asarray(
                array_crops_YXC[crop_id * crop_size:(crop_id + 1) * crop_size, :, selected_color_channel],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(raw)):
                fv = raw[np.isfinite(raw)]
                if fv.size == 0:
                    crop = np.zeros_like(raw, dtype=np.float32)
                else:
                    crop = raw.copy()
                    crop[np.isnan(crop)] = float(np.median(fv))
                    crop[np.isposinf(crop)] = float(np.max(fv))
                    crop[np.isneginf(crop)] = float(np.min(fv))
            else:
                crop = raw
            cmin, cmax = float(np.min(crop)), float(np.max(crop))
            crop = (crop - cmin) / (cmax - cmin) if cmax > cmin else np.zeros_like(crop, dtype=np.float32)
            if normalize_to_255:
                crop = (crop * 255).astype(np.uint8)
            list_crops.append(crop)
        return list_crops

    def is_spot_in_crop(self, selected_crop_id, crop_size, selected_color_channel,
                        array_crops_YXC, show_plot=False, snr_threshold=1.0):
        """
        Improved method to determine if a spot is present in a crop using blob detection.
        
        Parameters:
            selected_crop_id (int): The index of the crop to analyze.
            crop_size (int): The size of the crop.
            selected_color_channel (int): The channel index to analyze.
            array_crops_YXC (numpy.ndarray): Array containing image crops (shape: [N*crop_size, X, Channels]).
            show_plot (bool, optional): If True, display the crop with detected blobs.
            snr_threshold (float, optional): The SNR threshold a blob must exceed.
        
        Returns:
            tuple: (detected_spot (bool), max_snr (float))
        """
        # Extract the crop for analysis and impute non-finite values using finite crop stats
        raw_crop = np.asarray(
            array_crops_YXC[selected_crop_id * crop_size : (selected_crop_id + 1) * crop_size, :, selected_color_channel],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(raw_crop)):
            fv = raw_crop[np.isfinite(raw_crop)]
            if fv.size == 0:
                return False, 0.0
            crop = raw_crop.copy()
            crop[np.isnan(crop)] = float(np.median(fv))
            crop[np.isposinf(crop)] = float(np.max(fv))
            crop[np.isneginf(crop)] = float(np.min(fv))
        else:
            crop = raw_crop
        cmin, cmax = float(np.min(crop)), float(np.max(crop))
        if cmax <= cmin:
            return False, 0.0
        # Scale-invariant [0, 1] normalization for blob detection; SNR uses imputed crop values
        crop_norm = (crop - cmin) / (cmax - cmin)
        crop_smooth = gaussian(crop_norm, sigma=1)
        blobs = blob_log(crop_smooth, min_sigma=1, max_sigma=crop_size/4, num_sigma=10, threshold=0.08)
        # blob_log returns an array with each row: [y, x, sigma].
        detected_spot = False
        max_snr = 0.0
        detected_blobs = []
        for blob in blobs:
            y, x, sigma = blob
            # Define the spot (inner circle) with radius ~ sigma*sqrt(2)
            radius_blob = sigma * np.sqrt(2)
            # Define an annular region for background: for example, an outer radius of 1.5 times the blob radius
            radius_outer = 1.5 * radius_blob
            # Create coordinate grids
            y_grid, x_grid = np.ogrid[:crop.shape[0], :crop.shape[1]]
            mask_blob = (x_grid - x)**2 + (y_grid - y)**2 <= radius_blob**2
            mask_outer = (x_grid - x)**2 + (y_grid - y)**2 <= radius_outer**2
            mask_annulus = mask_outer & (~mask_blob)
            if np.sum(mask_blob) == 0 or np.sum(mask_annulus) == 0:
                continue
            mean_blob = np.mean(crop[mask_blob])
            mean_bg = np.mean(crop[mask_annulus])
            std_bg = np.std(crop[mask_annulus])
            snr = (mean_blob - mean_bg) / std_bg if std_bg > 0 else 0.0
            max_snr = max(max_snr, float(snr))
            if snr >= snr_threshold:
                detected_spot = True
                detected_blobs.append((x, y, sigma, snr))
        if show_plot:
            fig, ax = plt.subplots()
            ax.imshow(crop, cmap='gray')
            for x, y, sigma, snr in detected_blobs:
                c = plt.Circle((x, y), sigma*np.sqrt(2), color='red', linewidth=2, fill=False)
                ax.add_patch(c)
                ax.text(x, y, f"{snr:.2f}", color='yellow', fontsize=8)
            plt.title("Detected Blobs")
            plt.show()
            plt.close(fig)
        
        return detected_spot, max_snr


    # -------------------------------------------------------------------------
    # Mask Operations
    # -------------------------------------------------------------------------

    def masks_to_contours(self, masks, downsample_factor=1):
        if masks is None or np.asarray(masks).size == 0:
            return []
        number_masks = int(np.max(masks))
        step = max(1, int(downsample_factor))
        list_contours = []
        for index_mask in range(1, number_masks + 1):
            binary_mask = np.where(masks == index_mask, 1, 0)
            contours = find_contours(binary_mask, 0.5)
            if not contours:
                continue
            largest_contour = max(contours, key=len)
            downsampled_contour = largest_contour[::step]
            list_contours.append(downsampled_contour)
        return list_contours

    def erode_mask(self,img,px_to_remove = 1):
        img = np.array(img, copy=True)
        if px_to_remove > 0:
            img[:px_to_remove, :] = 0
            img[:, :px_to_remove] = 0
            img[-px_to_remove:, :] = 0
            img[:, -px_to_remove:] = 0
        return erosion(img)

    def separate_masks(self, masks):
        """Separate a 2D binary or labeled mask [Y, X] into a list of per-cell 0/1 uint8 masks."""
        if masks is None:
            return [None]
        masks_arr = np.asarray(masks)
        nz = np.unique(masks_arr[masks_arr > 0])
        if len(nz) == 0:
            return [np.zeros_like(masks_arr, dtype=np.uint8)]
        if len(nz) == 1:
            return [(masks_arr > 0).astype(np.uint8)]
        return [(masks_arr == label_val).astype(np.uint8) for label_val in nz]

    def spots_in_mask(self, df, mask, edge_exclusion_px=2, border_zero_px=0):
        """Check which spots fall inside `mask` (2D [Y,X] or 3D [Z,Y,X]) and > edge_exclusion_px from edges."""
        df = df.copy()
        if len(df) == 0:
            df['In Mask'] = pd.Series(dtype=bool)
            return df
        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 2:
            m2 = (mask_arr > 0).astype(np.uint8)
            if border_zero_px > 0:
                m2 = m2.copy()
                m2[:border_zero_px, :] = 0
                m2[-border_zero_px:, :] = 0
                m2[:, :border_zero_px] = 0
                m2[:, -border_zero_px:] = 0
            dist2 = distance_transform_edt(m2) if edge_exclusion_px > 0 else None
            ys = np.round(df['y'].values).astype(int)
            xs = np.round(df['x'].values).astype(int)
            h, w = m2.shape
            in_bounds = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
            in_mask = np.zeros(len(df), dtype=bool)
            if np.any(in_bounds):
                yb, xb = ys[in_bounds], xs[in_bounds]
                inside = m2[yb, xb] > 0
                if edge_exclusion_px > 0:
                    inside = inside & (dist2[yb, xb] > edge_exclusion_px)
                in_mask[in_bounds] = inside
            df['In Mask'] = in_mask
            return df

        # 3D mask [Z, Y, X]
        m3 = (mask_arr > 0).astype(np.uint8)
        if border_zero_px > 0:
            m3 = m3.copy()
            m3[:, :border_zero_px, :] = 0
            m3[:, -border_zero_px:, :] = 0
            m3[:, :, :border_zero_px] = 0
            m3[:, :, -border_zero_px:] = 0
        if 'z' not in df.columns:
            df['z'] = 0
        dist3 = np.zeros_like(m3, dtype=float) if edge_exclusion_px > 0 else None
        if edge_exclusion_px > 0:
            for z_idx in range(m3.shape[0]):
                dist3[z_idx] = distance_transform_edt(m3[z_idx])
        zs = np.round(df['z'].values).astype(int)
        ys = np.round(df['y'].values).astype(int)
        xs = np.round(df['x'].values).astype(int)
        in_bounds = (
            (zs >= 0) & (zs < m3.shape[0])
            & (ys >= 0) & (ys < m3.shape[1])
            & (xs >= 0) & (xs < m3.shape[2])
        )
        in_mask = np.zeros(len(df), dtype=bool)
        if np.any(in_bounds):
            zb, yb, xb = zs[in_bounds], ys[in_bounds], xs[in_bounds]
            inside = m3[zb, yb, xb] > 0
            if edge_exclusion_px > 0:
                inside = inside & (dist3[zb, yb, xb] > edge_exclusion_px)
            in_mask[in_bounds] = inside
        df['In Mask'] = in_mask
        return df

    def reorder_mask_image(self, mask_image_tested):
        arr = np.asarray(mask_image_tested)
        reordered_mask = np.zeros_like(arr)
        unique_ids = np.unique(arr)
        for counter, index_mask in enumerate(unique_ids[unique_ids > 0], start=1):
            reordered_mask[arr == index_mask] = counter
        return reordered_mask  

    def remove_artifacts_from_mask_image(self,mask_image_tested, minimal_mask_area_size = 2000):
        number_masks = np.max(mask_image_tested)
        if number_masks>0:
            for index_mask in range(1,number_masks+1):
                mask_size = np.sum(mask_image_tested == index_mask)
                if mask_size <= minimal_mask_area_size:
                    #mask_image_tested = np.where(mask_image_tested == index_mask, mask_image_tested, 0)
                    mask_image_tested = np.where(mask_image_tested == index_mask,0,mask_image_tested )
            reordered_mask = self.reorder_mask_image(mask_image_tested)
        else:
            reordered_mask=mask_image_tested
        return reordered_mask  

    def metric_max_cells_and_area(self,masks, mode='max_cells_and_area'):
            """
            Calculates a metric based on the masks to optimize cell segmentation.

            Parameters:
            - masks: numpy array containing the segmented masks.
            - mode: str, optional
                - 'max_cells': Maximizes the number of cells detected.
                - 'max_area': Maximizes the area of the largest cell.
                - 'max_cells_and_area': Maximizes both the number of cells and their average area.

            Returns:
            - metric: int or float representing the calculated metric.
            """
            n_masks = np.max(masks)
            if n_masks >= 1:
                size_masks = []
                for nm in range(1, n_masks + 1):
                    # Calculate the area of each mask
                    area = np.sum(masks == nm)
                    size_masks.append(area)
                size_masks_array = np.array(size_masks)
                mean_area = np.mean(size_masks_array)
                max_area = np.max(size_masks_array)
                if mode == 'max_cells':
                    metric = n_masks
                elif mode == 'max_area':
                    metric = max_area
                elif mode == 'max_cells_and_area':
                    metric = n_masks * mean_area
                else:
                    raise ValueError("Invalid mode. Choose 'max_cells', 'max_area', or 'max_cells_and_area'.")
            else:
                metric = 0
            return metric


    # -------------------------------------------------------------------------
    # File, Folder & Metadata Utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def get_one_drive_dir():
        if sys.platform.startswith('win'):
            od = (
                os.environ.get("OneDrive")
                or os.environ.get("OneDriveCommercial")
                or os.environ.get("OneDriveConsumer")
            )
            return Path(od) if od else None
        base = Path.home() / "Library" / "CloudStorage"
        if base.is_dir():
            for folder in base.iterdir():
                if folder.is_dir() and "OneDrive" in folder.name:
                    return folder
        return None

    @staticmethod
    def convert_str_to_path(file_path):
        if isinstance(file_path, Path):
            return file_path.expanduser()
        return Path(file_path).expanduser()

    def clear_folder_except_substring(self, directory, substring):
        """
        Check if a folder exists and remove all contents except files containing a specific substring.

        Parameters:
        - directory (str): The path to the directory to check and clear.
        - substring (str): The substring that must be included in the filenames to keep.
        """
        dir_path = Path(directory)
        if dir_path.exists():
            for entry in dir_path.iterdir():
                if substring in entry.name:
                    continue
                if entry.is_file() or entry.is_symlink():
                    entry.unlink()
                elif entry.is_dir():
                    shutil.rmtree(entry)
        return None

    def combine_images_vertically(self,image_paths, save_path, delete_originals=False,show_image=False):
        images = []
        resized_images = []
        combined_image = None
        try:
            images = [Image.open(path) for path in image_paths]
            max_width = max(img.width for img in images)
            resized_images = [img.resize((max_width, int(img.height * max_width / img.width)), Image.Resampling.LANCZOS) for img in images]
            total_height = sum(img.height for img in resized_images)
            combined_image = Image.new("RGB", (max_width, total_height))
            y_offset = 0
            for img in resized_images:
                combined_image.paste(img, (0, y_offset))
                y_offset += img.height
            combined_image.save(save_path)
            if show_image:
                combined_image.show()
        finally:
            # Ensure all opened and temporary PIL images are closed
            for img in resized_images:
                img.close()
            if combined_image is not None:
                combined_image.close()
            for img in images:
                img.close()
        if delete_originals:
            for path in image_paths:
                path_obj = Path(path)
                # Ensure the path is not a directory and exists before deleting
                if path_obj.is_file():
                    path_obj.unlink()
                else:
                    print(f"Skipped deleting {path} as it is not a file.")
        return None

    @staticmethod
    def metadata_decorator(metadata_folder_func=None, metadata_filename=None, exclude_args=None):
        """
        A decorator to manage metadata operations, including logging function arguments and execution status.

        Args:
            metadata_folder_func (function, optional): Function to get the metadata folder path.
            metadata_filename (str, optional): Filename for metadata storage.
            exclude_args (list, optional): List of argument names to exclude from metadata.
        """
        if exclude_args is None:
            exclude_args = []

        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                sig = inspect.signature(func)
                bound_args = sig.bind(*args, **kwargs)
                bound_args.apply_defaults()
                metadata = {}
                metadata["Date and Time"] = pd.Timestamp.now().round('min')
                try:
                    metadata["computer_user_name"] = getpass.getuser()
                except (KeyError, OSError):
                    metadata["computer_user_name"] = "unknown"
                for name, value in bound_args.arguments.items():
                    if name not in exclude_args:
                        metadata[name] = value
                try:
                    result = func(*args, **kwargs)
                    metadata["Execution Status"] = "Success"
                except Exception as e:
                    metadata["Exception"] = str(e)
                    metadata["Traceback"] = traceback.format_exc()
                    metadata["Execution Status"] = "Failed"
                    raise  # Re-raise the exception after logging
                finally:
                    if metadata_folder_func is not None:
                        metadata_folder = metadata_folder_func(*args, **kwargs)
                    else:
                        metadata_folder = 'temp_metadata_folder'  # default folder
                    metadata_folder_path = Path(metadata_folder)
                    metadata_folder_path.mkdir(parents=True, exist_ok=True)
                    if metadata_filename:
                        metadata_file = f"{metadata_filename}.txt"
                    else:
                        metadata_file = f"{func.__name__}_metadata.txt"
                    metadata_file_path = metadata_folder_path / metadata_file
                    with open(metadata_file_path, 'w', encoding='utf-8') as f:
                        for key, value in metadata.items():
                            f.write(f"{key}: {value}\n")
                return result
            return wrapper
        return decorator

    @staticmethod
    def get_metadata_folder(*args, **kwargs):
        """Return the metadata output folder path, honoring ``results_folder_path``."""
        data_folder_path = kwargs.get('data_folder_path', args[0] if len(args) >= 1 else None)
        selected_image = kwargs.get('selected_image', args[1] if len(args) >= 2 else None)
        if data_folder_path is None or selected_image is None:
            raise ValueError("Missing required arguments: 'data_folder_path' and 'selected_image'")
        results_name = f"results_{Path(data_folder_path).expanduser().stem}_cell_id_{selected_image}"
        results_folder_path = kwargs.get('results_folder_path')
        if results_folder_path is not None:
            return Path(results_folder_path).expanduser() / results_name
        return Path().absolute() / 'results_live_cell' / results_name

# =============================================================================
# 10. STANDALONE PLOTTING UTILITIES
# =============================================================================

class Plots:
    """This class contains miscellaneous methods to generate standalone plots.

    No parameters are needed to initialize it. Intended for notebooks and batch
    pipelines (note: calls ``plt.rcdefaults()`` / ``plt.show()``; the desktop
    GUI uses its own embedded Qt plotting class in ``microlive/gui/app.py``).
    """

    def __init__(self):
        pass

    # -------------------------------------------------------------------------
    # Image, Cell & Mask Views
    # -------------------------------------------------------------------------

    def plot_images(self, image, df=None, masks=None, figsize=(8.5, 5), selected_time=None, 
                suptitle=None, show_trajectories=False, save_plots=False, plot_name='temp', 
                show_plot=True, use_maximum_projection=False, use_gaussian_filter=False, gaussian_sigma=1,microns_per_pixel=None,
                cmap='Spectral', min_max_percentile=None, show_gird=False, vmax=None):
        '''
        This method is intended to plot all the channels from an image.
        
        It accepts images in either of these formats:
        - [Z, Y, X, C]  (4D)
        - [T, Z, Y, X, C]  (5D, with a time dimension)
        
        If the image has a time dimension (5D), the `selected_time` parameter is used to select a
        specific time slice in [Z, Y, X, C] order.
        '''
        # Determine if the image is 4D or 5D
        if image.ndim == 4:
            # Format: [Z, Y, X, C]
            image_ZYXC = image
        elif image.ndim == 5:
            # Format: [T, Z, Y, X, C]
            if selected_time is None:
                selected_time = 0
            image_ZYXC = image[selected_time, ...]
        else:
            raise ValueError("Image must be either 4D ([Z, Y, X, C]) or 5D ([T, Z, Y, X, C]).")
        
        if min_max_percentile is None:
            min_max_percentile = [0.5, 99.5]
        number_channels = image_ZYXC.shape[3]
        number_z_slices = image_ZYXC.shape[0]
        if number_z_slices == 1:
            center_slice = 0
        else:
            center_slice = image_ZYXC.shape[0] // 2
        
        # Create subplots: one subplot per channel
        fig, axes = plt.subplots(nrows=1, ncols=number_channels, figsize=figsize)
        if number_channels == 1:
            axes = [axes]
        
        for i in range(number_channels):
            if number_z_slices > 1:
                if use_maximum_projection:
                    # Compute maximum projection across all Z-slices for the i-th channel
                    temp_max = np.max(image_ZYXC[:, :, :, i], axis=0)
                    rescaled_image = RemoveExtrema(temp_max, min_percentile=min_max_percentile[0],
                                                    max_percentile=min_max_percentile[1]).remove_outliers()
                else:
                    rescaled_image = RemoveExtrema(image_ZYXC[center_slice, :, :, i],
                                                min_percentile=min_max_percentile[0],
                                                max_percentile=min_max_percentile[1]).remove_outliers()
            else:
                rescaled_image = RemoveExtrema(image_ZYXC[center_slice, :, :, i],
                                            min_percentile=min_max_percentile[0],
                                            max_percentile=min_max_percentile[1]).remove_outliers()
            if use_gaussian_filter:
                rescaled_image = gaussian_filter(rescaled_image, sigma=gaussian_sigma)
            axis_index = axes[i]
            if vmax is not None:
                axis_index.imshow(rescaled_image, cmap=cmap, vmax=vmax)
            else:
                axis_index.imshow(rescaled_image, cmap=cmap)
            #axis_index.set_title('Channel_' + str(i), fontsize=8)
            if show_gird:
                axis_index.grid(color='k', ls='-.', lw=0.5)
            else:
                axis_index.grid(False)
            if show_trajectories and df is not None:
                for particle, group in df.groupby('particle'):
                    axis_index.plot(group['x'], group['y'], linewidth=0.5, color='r')
            if df is not None:
                if selected_time is not None:
                    df_time = df[df['frame'] == selected_time]
                else:
                    df_time = df
                for particle, group in df_time.groupby('particle'):
                    axis_index.scatter(group['x'], group['y'], s=20, marker='o',
                                    linewidth=0.5, edgecolors='r', facecolors='none')
            if masks is not None and np.any(masks):
                border_width = 3  # Padding to avoid the mask outline appearing at the image edge.
                masks_work = np.array(masks, copy=True)
                masks_work[:border_width, :] = 0
                masks_work[-border_width:, :] = 0
                masks_work[:, :border_width] = 0
                masks_work[:, -border_width:] = 0
                list_contours = Utilities().masks_to_contours(masks_work)
                for contour in list_contours:
                    axis_index.plot(contour[:, 1], contour[:, 0], color='r', linewidth=1, linestyle='-')
        
        # Add super title if provided
        if suptitle is not None:
            if '[LOW QUALITY IMAGE]' in suptitle:
                plt.suptitle(suptitle, fontsize=10, verticalalignment='top', color='red')
            else:
                plt.suptitle(suptitle, fontsize=10, verticalalignment='top')
            plt.subplots_adjust(top=0.85)

        font_props = {'size': 10, }
        if microns_per_pixel is not None:
            scalebar = ScaleBar(dx=microns_per_pixel, units='um', length_fraction=0.25,
                                location='lower right', box_color='k', color='w',
                                font_properties=font_props, label='')
            axis_index.add_artist(scalebar)

        # remove axis labels and ticks
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('')
            ax.set_ylabel('')

        
        if save_plots:
            plt.savefig(plot_name, bbox_inches='tight', dpi=96)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return None

    def plot_cell_zoom_with_timecourse(
        self,
        image_TZYXC,
        df,
        selected_spot=None,
        time_point=0,
        figsize=(18, 6),
        show_spots=True,
        use_gaussian_filter=True,
        show_spots_ids=True,
        spot_color='w',
        spot_mark_size=4,
        title=None,
        image_name=None,
        microns_per_pixel=None,
        list_channel_order_to_plot=None,
        min_percentile=0.01,
        list_max_percentile=None,
        save_image=False,
        zoom_coords=None,
        zoom_size=11,
        plot_title=None,
        show_plot=True,
        use_standard_color_map=False,
        use_max_projection=False,
        facecolor='black',
        show_legend=True,
        width_ratios=None,
        frame_rate_sec=1,
        frame_units='s',
        show_histogram=False,  # Show intensity distribution histogram (rightmost panel)
    ):
        if list_channel_order_to_plot is None:
            list_channel_order_to_plot = [0, 1, 2]
        if list_max_percentile is None:
            list_max_percentile = [99.9]
        if width_ratios is None:
            width_ratios = [1, 3]

        font_props = {'size': 20}
        n_ch = image_TZYXC.shape[-1]
        # — Dynamically detect all spot intensity columns —
        spot_int_columns = sorted([col for col in df.columns if col.startswith('spot_int_ch_')])
        spot_int_values = {col: [] for col in spot_int_columns}
        
        # — Build intensity vectors for the selected spot —
        if selected_spot is not None:
            frames = sorted(df['frame'].unique())
            for f in frames:
                row = df[(df['frame'] == f) & (df['particle'] == selected_spot)]
                for col in spot_int_columns:
                    if col in row.columns and not row.empty:
                        spot_int_values[col].append(row[col].iloc[0])
                    else:
                        spot_int_values[col].append(np.nan)

        # — Ensure per-channel percentiles —
        if len(list_max_percentile) == 1:
            list_max_percentile = list_max_percentile * n_ch

        # — Pick the frame to show —
        if time_point is None or time_point >= image_TZYXC.shape[0]:
            img = image_TZYXC[0, ...]
            df_t = df
        else:
            img = image_TZYXC[time_point, ...]
            df_t = df[df['frame'] == time_point]

        # — Max-project + optional Gaussian (do not blur across channel axis C) —
        if use_gaussian_filter:
            sigma = (1, 1, 1, 0) if img.ndim == 4 else (1, 1, 1)
            filtered = gaussian_filter(img, sigma=sigma)
            max_proj = np.max(filtered, axis=0)
        else:
            max_proj = np.max(img, axis=0)

        H, W = max_proj.shape[:2]
        combined = np.zeros((H, W, 3), dtype=float)
        cmap_list = [green_colormap, magenta_colormap, yellow_colormap, red_colormap]
        standard_rgb_colors = ['green', 'magenta', 'yellow', 'red', 'cyan', 'blue', 'orange', 'white']
        for idx, ch in enumerate(list_channel_order_to_plot):
            if ch >= n_ch:
                continue
            ch_img = max_proj[..., ch]
            vmin = np.percentile(ch_img, min_percentile)
            vmax = np.percentile(ch_img, list_max_percentile[ch % len(list_max_percentile)])
            norm = np.clip((ch_img - vmin) / (vmax - vmin + 1e-8), 0, 1)
            if not use_standard_color_map:
                rgb = cmap_list[ch % len(cmap_list)](norm)[:, :, :3]
            else:
                rgb_color = np.array(mpl.colors.to_rgb(standard_rgb_colors[idx % len(standard_rgb_colors)]))
                rgb = norm[..., None] * rgb_color
            combined += rgb
        # Normalize combined image to prevent saturation from channel overlap
        if combined.max() > 1.0:
            combined = combined / combined.max()
        combined = np.clip(combined, 0, 1)

        # — Create layout: Image | Time-course | (optional) Histogram —
        fig = plt.figure(figsize=figsize, facecolor=facecolor)
        if show_histogram:
            gs = fig.add_gridspec(1, 3, width_ratios=[width_ratios[0], width_ratios[1], 1])
            ax      = fig.add_subplot(gs[0, 0])
            ax_tc   = fig.add_subplot(gs[0, 1], facecolor=facecolor)
            ax_hist = fig.add_subplot(gs[0, 2], facecolor=facecolor)
        else:
            gs = fig.add_gridspec(1, 2, width_ratios=width_ratios)
            ax      = fig.add_subplot(gs[0, 0])
            ax_tc   = fig.add_subplot(gs[0, 1], facecolor=facecolor)
            ax_hist = None

        # — Display combined image —
        ax.set_facecolor('black')
        ax.imshow(combined)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)

        # — Scalebar if desired —
        if microns_per_pixel:
            sb = ScaleBar(dx=microns_per_pixel, units='um', length_fraction=0.2,
                        location='lower right', box_color='black',
                        color='white', font_properties=font_props)
            ax.add_artist(sb)
        # — Define xs/ys always so we can highlight later —
        if not df_t.empty and 'x' in df_t.columns and 'y' in df_t.columns:
            xs = df_t['x'].values
            ys = df_t['y'].values
        else:
            xs = np.array([])
            ys = np.array([])
        if show_spots and xs.size:
            for x, y in zip(xs, ys):
                circ = plt.Circle((x, y), spot_mark_size,
                                edgecolor=spot_color, facecolor='none', lw=1.5)
                ax.add_patch(circ)
            if show_spots_ids:
                for i, pid in enumerate(df_t['particle'].values):
                    ax.annotate(pid, (xs[i]+4, ys[i]+4), color='white', fontsize=8)
        if selected_spot is not None and selected_spot in df_t['particle'].values:
            idx0 = list(df_t['particle']).index(selected_spot)
            x0, y0 = xs[idx0], ys[idx0]
            rect = plt.Rectangle((x0-spot_mark_size*3, y0-spot_mark_size*3),
                                spot_mark_size*6, spot_mark_size*6,
                                linewidth=3, edgecolor='w', facecolor='none')
            ax.add_patch(rect)
        if title:
            ax.set_title(title, fontsize=16, color='white')
        if plot_title:
            ax.set_title(plot_title, fontsize=16, color='white')
        if selected_spot is not None:
            ax_tc.set_facecolor(facecolor)
            if frame_units == 's':
                xvals = [f * frame_rate_sec for f in frames]
                ax_tc.set_xlabel('Time (s)', fontsize=26, color = 'black')
            elif frame_units == 'min':
                xvals = [(f * frame_rate_sec) / 60 for f in frames]
                ax_tc.set_xlabel('Time (min)', fontsize=26, color = 'black')
            else:
                xvals = frames
                ax_tc.set_xlabel('Frame', fontsize=26, color = 'black')
            # Plot all detected channels dynamically
            cmap_list_plot = [green_colormap, magenta_colormap, yellow_colormap, red_colormap]
            standard_colors = ['green', 'k', 'blue', 'red', 'cyan', 'magenta', 'orange']
            for ch_idx, col in enumerate(spot_int_columns):
                ch_label = col.replace('spot_int_ch_', 'Ch')
                if not use_standard_color_map:
                    color = cmap_list_plot[ch_idx % len(cmap_list_plot)](1.0)
                else:
                    color = standard_colors[ch_idx % len(standard_colors)]
                ax_tc.plot(xvals, spot_int_values[col], label=ch_label,
                        color=color, linewidth=2)
            ax_tc.set_ylabel('Intensity (a.u.)', fontsize=26, color = 'black')
            ax_tc.tick_params(axis='both', which='major', labelsize=24, color = 'black') # font color black for tick_params
            ax_tc.xaxis.label.set_color('black')
            for sp in ax_tc.spines.values():
                sp.set_visible(True); sp.set_linewidth(3); sp.set_color('black')
            if show_legend:
                leg = ax_tc.legend(loc='upper right', fontsize=20)
                leg.get_frame().set_edgecolor('black')
                leg.get_frame().set_linewidth(1.5)
                for txt in leg.get_texts():
                    txt.set_color('black')
            if time_point in frames:
                ax_tc.axvline(xvals[frames.index(time_point)],
                            color='yellow', linestyle='--', lw=1)
            # Auto-scale x-axis to data (removed hardcoded xlim)
            # Histogram for first channel (if enabled)
            if show_histogram and ax_hist is not None:
                first_col = spot_int_columns[0] if spot_int_columns else None
                if first_col:
                    ax_hist.hist(spot_int_values[first_col], bins=100, orientation='horizontal',
                                color='green', alpha=0.9)
                ax_hist.set_xlabel('Counts', fontsize=26, color = 'black')
                ax_hist.set_ylabel('Intensity (a.u.)', fontsize=26, color = 'black')
                ax_hist.set_ylim(ax_tc.get_ylim())
                ax_hist.tick_params(axis='both', which='major', labelsize=24, color = 'black')
                ax_hist.xaxis.label.set_color('black')
                for sp in ax_hist.spines.values():
                    sp.set_visible(True); sp.set_linewidth(3); sp.set_color('black')
                ax_hist.grid(False)
        plt.tight_layout()
        if save_image and image_name:
            plt.savefig(image_name, dpi=360, bbox_inches='tight',
                        facecolor=facecolor, format='pdf')
        if show_plot:
            plt.show()

        return fig, (ax, ax_tc, ax_hist)

    def plotting_masks_and_original_image(self,image, masks_complete_cells=None, masks_nuclei=None, channels_cytosol=None, channels_nucleus=None,image_name='temp',figsize = (15, 10),show_plot=True,df_labels=None,text_color='k',fontsize=12):
        # This functions makes zeros the border of the mask, it is used only for plotting.
        plt.rcdefaults()
        NUM_POINTS_MASK_EDGE_LINE = 50
        # This section converst the image into a 2d maximum projection.
        if len(image.shape) > 3:  # [ZYXC]
            if image.shape[0] ==1:
                max_image = image[0,:,:,:]
            else:
                max_image = np.max(image[:,:,:,:],axis=0)    # taking the mean value
        else:
            max_image = image # [YXC] 
        # give an error if the masks are not provided
        if (masks_nuclei is None) and (masks_complete_cells is None):
            raise ValueError('At least one of the masks should be provided.')
        if (masks_complete_cells is None):
            masks_complete_cells = masks_nuclei
            print('masks_complete_cells is None, using masks_nuclei.')
        # Plotting
        n_channels = np.min([3, max_image.shape[2]])
        im = Utilities().convert_to_int8(max_image[ :, :, 0:n_channels], rescale=True, min_percentile=1, max_percentile=95)
        fig = None
        if np.max(masks_complete_cells) != 0 and not(channels_cytosol in (None,[None])) and not(channels_nucleus in (None,[None])):
            fig, axes = plt.subplots(nrows = 1, ncols = 4, figsize = figsize)
            masks_plot_cyto= masks_complete_cells 
            masks_plot_nuc = masks_nuclei              
            axes[0].imshow(im)
            axes[0].set(title = 'All channels')
            axes[1].imshow(masks_plot_cyto)
            axes[1].set(title = 'Cytosol mask')
            if not (df_labels is None):
                cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                for _, label in enumerate(cell_ids_labels):
                    cell_idx_string = str(label)
                    Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                    X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                    axes[1].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
            axes[2].imshow(masks_plot_nuc)
            axes[2].set(title = 'Nuclei mask')
            if not (df_labels is None):
                cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                for _, label in enumerate(cell_ids_labels):
                    cell_idx_string = str(label)
                    Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                    X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                    axes[2].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
            axes[3].imshow(im)
            n_masks =np.max(masks_complete_cells)                 
            for i in range(1, n_masks+1 ):
                # Removing the borders just for plotting
                tested_mask_cyto = np.where(masks_complete_cells == i, 1, 0).astype(bool)
                tested_mask_nuc = np.where(masks_nuclei == i, 1, 0).astype(bool)
                # Remove border for plotting
                temp_nucleus_mask= Utilities().erode_mask(tested_mask_nuc)
                temp_complete_mask = Utilities().erode_mask(tested_mask_cyto)
                temp_nucleus_mask[0, :] = 0; temp_nucleus_mask[-1, :] = 0; temp_nucleus_mask[:, 0] = 0; temp_nucleus_mask[:, -1] = 0
                temp_complete_mask[0, :] = 0; temp_complete_mask[-1, :] = 0; temp_complete_mask[:, 0] = 0; temp_complete_mask[:, -1] = 0
                temp_contour_n = find_contours(temp_nucleus_mask, 0.1, fully_connected='high',positive_orientation='high')
                temp_contour_c = find_contours(temp_complete_mask, 0.1, fully_connected='high',positive_orientation='high')
                if not temp_contour_n or not temp_contour_c:
                    continue
                contours_connected_n = np.vstack((temp_contour_n))
                contour_n = np.vstack((contours_connected_n[-1,:],contours_connected_n))
                if contour_n.shape[0] > NUM_POINTS_MASK_EDGE_LINE :
                    contour_n = signal.resample(contour_n, num = NUM_POINTS_MASK_EDGE_LINE)
                contours_connected_c = np.vstack((temp_contour_c))
                contour_c = np.vstack((contours_connected_c[-1,:],contours_connected_c))
                if contour_c.shape[0] > NUM_POINTS_MASK_EDGE_LINE :
                    contour_c = signal.resample(contour_c, num = NUM_POINTS_MASK_EDGE_LINE)
                axes[3].fill(contour_n[:, 1], contour_n[:, 0], facecolor = 'none', edgecolor = 'red', linewidth=2) # mask nucleus
                axes[3].fill(contour_c[:, 1], contour_c[:, 0], facecolor = 'none', edgecolor = 'red', linewidth=2) # mask cytosol
                axes[3].set(title = 'Paired masks')
            if not (df_labels is None):
                cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                for _, label in enumerate(cell_ids_labels):
                    cell_idx_string = str(label)
                    Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                    X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                    axes[3].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
        else:
            if not(channels_cytosol in (None,[None])) and (channels_nucleus in (None,[None])):
                masks_plot_cyto= masks_complete_cells 
                n_channels = np.min([3, max_image.shape[2]])
                fig, axes = plt.subplots(nrows = 1, ncols = 3, figsize = (20, 10))
                axes[0].imshow(im)
                axes[0].set(title = 'All channels')
                axes[1].imshow(masks_plot_cyto)
                axes[1].set(title = 'Cytosol mask')
                if not (df_labels is None):
                    cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                    for _, label in enumerate(cell_ids_labels):
                        cell_idx_string = str(label)
                        Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                        X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                        axes[1].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
                axes[2].imshow(im)
                n_masks =np.max(masks_complete_cells)                 
                for i in range(1, n_masks+1 ):
                    # Removing the borders just for plotting
                    tested_mask_cyto = np.where(masks_complete_cells == i, 1, 0).astype(bool)
                    # Remove border for plotting
                    temp_complete_mask = Utilities().erode_mask(tested_mask_cyto)
                    temp_complete_mask[0, :] = 0; temp_complete_mask[-1, :] = 0; temp_complete_mask[:, 0] = 0; temp_complete_mask[:, -1] = 0
                    temp_contour_c = find_contours(temp_complete_mask, 0.1, fully_connected='high',positive_orientation='high')
                    try:
                        contours_connected_c = np.vstack((temp_contour_c))
                        contour_c = np.vstack((contours_connected_c[-1,:],contours_connected_c))
                        if contour_c.shape[0] > NUM_POINTS_MASK_EDGE_LINE :
                            contour_c = signal.resample(contour_c, num = NUM_POINTS_MASK_EDGE_LINE)
                            axes[2].fill(contour_c[:, 1], contour_c[:, 0], facecolor = 'none', edgecolor = 'red', linewidth=2) # mask cytosol
                    except Exception:
                        contour_c = 0
                    axes[2].set(title = 'Original + Masks')
                if not (df_labels is None):
                    cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                    for _, label in enumerate(cell_ids_labels):
                        cell_idx_string = str(label)
                        Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'cyto_loc_y'].item()
                        X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'cyto_loc_x'].item()
                        axes[2].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
            if (channels_cytosol in (None,[None])) and not(channels_nucleus in (None,[None])):
                masks_plot_nuc = masks_nuclei    
                fig, axes = plt.subplots(nrows = 1, ncols = 3, figsize = (20, 10))
                axes[0].imshow(im)
                axes[0].set(title = 'All channels')
                axes[1].imshow(masks_plot_nuc)
                if not (df_labels is None):
                    cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                    for _, label in enumerate(cell_ids_labels):
                        cell_idx_string = str(label)
                        Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                        X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                        axes[1].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=fontsize, color=text_color, fontweight='bold')
                axes[1].set(title = 'Nuclei mask')
                axes[2].imshow(im)
                n_masks =np.max(masks_nuclei)                 
                for i in range(1, n_masks+1 ):
                    # Removing the borders just for plotting
                    tested_mask_nuc = np.where(masks_nuclei == i, 1, 0).astype(bool)
                    # Remove border for plotting
                    temp_nucleus_mask= Utilities().erode_mask(tested_mask_nuc)
                    temp_nucleus_mask[0, :] = 0; temp_nucleus_mask[-1, :] = 0; temp_nucleus_mask[:, 0] = 0; temp_nucleus_mask[:, -1] = 0
                    temp_contour_n = find_contours(temp_nucleus_mask, 0.1, fully_connected='high',positive_orientation='high')
                    if not temp_contour_n:
                        continue
                    contours_connected_n = np.vstack((temp_contour_n))
                    contour_n = np.vstack((contours_connected_n[-1,:],contours_connected_n))
                    if contour_n.shape[0] > NUM_POINTS_MASK_EDGE_LINE :
                        contour_n = signal.resample(contour_n, num = NUM_POINTS_MASK_EDGE_LINE)
                    axes[2].fill(contour_n[:, 1], contour_n[:, 0], facecolor = 'none', edgecolor = 'red', linewidth=2) # mask nucleus
                    axes[2].set(title = 'Original + Masks')
                if not (df_labels is None):
                    cell_ids_labels = df_labels.loc[ :,'cell_id'].values
                    for _, label in enumerate(cell_ids_labels):
                        cell_idx_string = str(label)
                        Y_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_y'].item()
                        X_cell_location = df_labels.loc[df_labels['cell_id'] == label, 'nuc_loc_x'].item()
                        axes[2].text(x=X_cell_location, y=Y_cell_location, s=cell_idx_string, fontsize=12, color='black')
        if not(image_name is None):
            plt.savefig(image_name,bbox_inches='tight',dpi=180)
        if show_plot == 1:
            plt.show()
        elif fig is not None:
            plt.close(fig)
        return None


    # -------------------------------------------------------------------------
    # Spot & Trajectory Views
    # -------------------------------------------------------------------------

    def plot_trajectories_and_mask(self, df, masks=None, filtered_image=None, plot_type='both', figsize=(20, 6),x_range=None,y_range=None, z_range=None,show_legend=True,z_view=None,time_point=None,voxel_xy_um=None,max_percentile=99.7,save_plots=False,plot_name='temp_trajectories.png', show_plot=True):
        plt.rcdefaults()
        if 'cell_id' in df.columns:
            elements_to_group = ['cell_id', 'particle']
        elif 'Cell_ID' in df.columns:
            elements_to_group = ['Cell_ID', 'particle']
        else:
            elements_to_group = 'particle'
        ###################################
        ########     For 3D plots    ######
        ###################################
        if masks is not None:
            list_contours = Utilities().masks_to_contours(masks)
            number_masks = len(list_contours)
        else:
            number_masks = 0
        max_z_val = df['z'].max()
        max_z = int(max_z_val) if not pd.isna(max_z_val) else 0
        
        # function to plot the trajectories
        if plot_type == '3d' or plot_type == 'both':
            fig = plt.figure(figsize=figsize)
            if plot_type == 'both':
                ax3d = fig.add_subplot(131, projection='3d')
            else:
                ax3d = fig.add_subplot(111, projection='3d')
            if number_masks > 0:
                for index_mask in range(0, number_masks):
                    downsampled_contour = list_contours[index_mask].copy()
                    # Swap columns to rows
                    downsampled_contour[:, [0, 1]] = downsampled_contour[:, [1, 0]]
                    # Repeat the 2D polygon in the z-direction
                    num_z_layers = max_z
                    z_values = np.linspace(0, num_z_layers, num_z_layers)  # Adjust as needed for the z-spacing
                    vertices_3d = np.zeros((len(downsampled_contour) * num_z_layers, 3))
                    for i, z in enumerate(z_values):
                        vertices_3d[i * len(downsampled_contour):(i + 1) * len(downsampled_contour), :2] = downsampled_contour
                        vertices_3d[i * len(downsampled_contour):(i + 1) * len(downsampled_contour), 2] = z
                    # Plot XY connections with one color
                    for i in range(num_z_layers):
                        for j in range(len(downsampled_contour) - 1):
                            x = vertices_3d[i * len(downsampled_contour) + j:i * len(downsampled_contour) + j + 2, 0]
                            y = vertices_3d[i * len(downsampled_contour) + j:i * len(downsampled_contour) + j + 2, 1]
                            z = vertices_3d[i * len(downsampled_contour) + j:i * len(downsampled_contour) + j + 2, 2]
                            ax3d.plot(x, y, z, color='b', linewidth=0.5, linestyle='--')
                    # Plot Z connections with another color
                    for i in range(num_z_layers - 1):
                        for j in range(len(downsampled_contour)):
                            x = vertices_3d[i * len(downsampled_contour) + j, 0], vertices_3d[(i + 1) * len(downsampled_contour) + j, 0]
                            y = vertices_3d[i * len(downsampled_contour) + j, 1], vertices_3d[(i + 1) * len(downsampled_contour) + j, 1]
                            z = vertices_3d[i * len(downsampled_contour) + j, 2], vertices_3d[(i + 1) * len(downsampled_contour) + j, 2]
                            ax3d.plot(x, y, z, color='k', linewidth=0.2, linestyle='--')
            if not z_view is None:
                ax3d.view_init(elev=z_view[0], azim=z_view[1])
            else:
                ax3d.view_init(elev=40, azim=80) # Adjust the elevation and azimuth angles as needed
            # Plotting trajectories of particles in 3D
            for particle, group in df.groupby(elements_to_group):
                ax3d.plot(group['x'], group['y'], group['z'], label=f'Particle {particle}', linewidth=1, linestyle='-')
                ax3d.scatter(group['x'].iloc[0], group['y'].iloc[0], group['z'].iloc[0], color='b', marker='s', s=10,alpha=0.5)  # Square marker at the start
            ax3d.set_xlabel('X')
            ax3d.set_ylabel('Y')
            ax3d.set_zlabel('Z')
            ax3d.set_title('Trajectories of Particles (3D)')
            if not x_range is None:
                ax3d.set_xlim(x_range)
            if not y_range is None:
                ax3d.set_ylim(y_range)
            if not z_range is None:
                ax3d.set_zlim(z_range)    
            if show_legend:
                ax3d.legend()
            ax3d.invert_xaxis()
        
        ###################################
        ########    For 2D plots    ######
        ###################################
        
        # Plotting trajectories of particles in 2D
        if plot_type == '2d' or plot_type == 'both':
            if plot_type == 'both':
                ax2d = fig.add_subplot(132)
            else:
                fig = plt.figure(figsize=figsize)
                ax2d = fig.add_subplot(111)
            if number_masks > 0:
                for index_mask in range(0, number_masks ):
                    downsampled_contour = list_contours[index_mask]
                    # swaping columns to rows
                    ax2d.plot(downsampled_contour[:, 1], downsampled_contour[:, 0], color='r', linewidth=2, linestyle='-')
            # Plotting particles
            for particle, group in df.groupby(elements_to_group):
                ax2d.plot(group['x'], group['y'], label=f'Particle {particle}')
                ax2d.scatter(group['x'].iloc[0], group['y'].iloc[0], color='b', marker='s', s=10,alpha=0.5)  # Square marker at the start
            ax2d.set_xlabel('X')
            ax2d.set_ylabel('Y')
            ax2d.set_title('Trajectories of Particles (2D)')
            if not x_range is None:
                ax2d.set_xlim(x_range)
            if not y_range is None:
                ax2d.set_ylim(y_range)
            if show_legend:
                ax2d.legend()
            ax2d.invert_yaxis()
            ax2d.set_aspect('equal')
        
        ###################################
        ########  Filtered image     ######
        ###################################

        # Ploting the original image
        if plot_type == 'both':
            if filtered_image is None:
                raise ValueError("filtered_image must be provided when plot_type='both'.")
            ax_img = fig.add_subplot(133)
            t_idx = 0 if time_point is None else time_point
            max_filtered_image = np.max(filtered_image[t_idx], axis=0)
            if max_filtered_image.ndim == 3:
                ch_sel = (
                    int(df['spot_type'].iloc[0])
                    if ('spot_type' in df.columns and not df.empty and pd.notna(df['spot_type'].iloc[0]))
                    else 0
                )
                ch_sel = min(max(ch_sel, 0), max_filtered_image.shape[-1] - 1)
                max_filtered_image = max_filtered_image[:, :, ch_sel]
            filtered_images_remove_extrema_first = RemoveExtrema(
                max_filtered_image, min_percentile=0.01, max_percentile=max_percentile
            ).remove_outliers()
            ax_img.imshow(filtered_images_remove_extrema_first, cmap='binary_r')

            ax_img.set_title('Filtered Image')
            # Plotting all spots detected as circles, filtered by the given time point if specified
            if time_point is not None:
                filtered_df = df[df['frame'] == time_point]
            else:
                filtered_df = df
            for particle, group in filtered_df.groupby(elements_to_group):
                ax_img.scatter(group['x'], group['y'], label=f'Particle {particle}', s=30, marker='o', linewidths=1, edgecolors='r', facecolors='none')
            if not x_range is None:
                ax_img.set_xlim(x_range)
            if not y_range is None:
                ax_img.set_ylim(y_range)
            if number_masks > 0:
                for index_mask in range(0, number_masks ):
                    downsampled_contour = list_contours[index_mask]
                    ax_img.plot(downsampled_contour[:, 1], downsampled_contour[:, 0], color='r', linewidth=2, linestyle='-')
            ax_img.invert_yaxis()
            ax_img.set_aspect('equal')
            # remove grid
            ax_img.grid(False)
            if voxel_xy_um is not None:
                scalebar = ScaleBar(dx = voxel_xy_um, units= 'um', length_fraction=0.25,location='lower right',box_color='k',color='w')
                ax_img.add_artist(scalebar) 
        plt.tight_layout()
        if save_plots == True:
            plt.savefig(plot_name, dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return None

    def plot_croparray(self, croparray, crop_size, plot_name=None, suptitle=None, save_plots=False,
                   show_particle_labels=True, cmap='binary_r', max_percentile=99.5,
                   flag_vector=None, selected_channel=None, axes=None, show_plot=True):
        # 1) eliminate NaNs
        croparray = np.nan_to_num(croparray, nan=0.0)

        # 2) cap #particles to avoid huge canvases
        n_particles = croparray.shape[0] // crop_size
        if n_particles > 200:
            n_particles = 200
            croparray = croparray[: n_particles * crop_size, :, :]
        h, w, chans = croparray.shape
        if w > h:
            pad = np.zeros((w - h, w, chans), dtype=croparray.dtype)
            croparray = np.vstack((croparray, pad))
            h = w
        elif h > w:
            pad = np.zeros((h, h - w, chans), dtype=croparray.dtype)
            croparray = np.hstack((croparray, pad))
            w = h
        created_fig = axes is None
        if created_fig:
            n_axes = 1 if selected_channel is not None else chans + 1
            fig, axes = plt.subplots(1, n_axes, figsize=(5 * n_axes, 5), dpi=150)
            if n_axes == 1:
                axes = [axes]
        else:
            if not isinstance(axes, (list, np.ndarray)):
                axes = [axes]
        def _safe_vmax(arr):
            p = np.percentile(arr, max_percentile)
            if p <= 0:
                m = arr.max()
                return m if m > 0 else 1.0
            return p
        if selected_channel is None:
            for c in range(chans):
                vmax = _safe_vmax(croparray[:, :, c])
                axes[c].imshow(
                    croparray[:, :, c],
                    cmap=cmap,
                    vmax=vmax,
                    interpolation='none',  # no smoothing
                    aspect='equal'
                )
                axes[c].set_title(f'Ch {c}')
                axes[c].axis('off')
            # merged RGB
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            for c in range(min(3, chans)):
                m = croparray[:, :, c].max()
                if m > 0:
                    rgb[:, :, c] = (croparray[:, :, c] / m * 255).astype('uint8')
            vmax = _safe_vmax(rgb)
            axes[chans].imshow(
                rgb,
                vmax=vmax,
                interpolation='none',
                aspect='equal'
            )
            axes[chans].set_title('Merged')
            axes[chans].axis('off')
        else:
            c = selected_channel
            vmax = _safe_vmax(croparray[:, :, c])
            axes[0].imshow(
                croparray[:, :, c],
                cmap=cmap,
                vmax=vmax,
                interpolation='none',
                aspect='equal'
            )
            axes[0].axis('off')
        if show_particle_labels:
            for i in range(n_particles):
                y = i * crop_size + crop_size / 2
                color = 'r' if (flag_vector is not None and i < len(flag_vector) and flag_vector[i]) else 'k'
                for ax in axes:
                    ax.text(-5, y, str(i), color=color, fontsize=5, va='center', ha='right')
        if save_plots and plot_name:
            axes[0].figure.savefig(plot_name, dpi=300, bbox_inches='tight')
        if created_fig:
            if show_plot:
                plt.show()
            else:
                plt.close(fig)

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
            Filename for saving the plot (if save_plots=True).
        save_plots : bool, default=False
            Whether to save the plot to a file.
        plot_title : str, optional
            Title for the plot (not currently displayed).
        max_crops_to_display : int, optional
            Maximum number of crops to display. If None, displays all available crops.
        flag_vector : array-like, optional
            Boolean array indicating which crops to flag with colored borders.
            Must have same length as number of crops.
        selected_channels : tuple, default=(0, 1)
            Tuple of two channel indices to display side by side.
        number_columns : int, default=20
            Number of columns in the grid layout. Higher = wider image.
        spacer_size : int, default=2
            Width of the white spacer between the two channels in each crop pair.
        figure : matplotlib.figure.Figure, optional
            Existing figure to use for plotting. If None, creates a new Figure.
        show_text_ds : bool, default=False
            Whether to show text (not currently used).
        crop_spacing : int, default=5
            Spacing between crops in the grid layout.
        flag_color : str, default="red"
            Color for flagging crops.
        
        Returns
        -------
        None
            Modifies the provided figure or creates a new one with the crop visualization.
        """
        def resize_image_to_target(image, target_size):
            with Image.fromarray(image) as image_pil:
                resized = image_pil.resize(target_size, Image.LANCZOS)
                try:
                    return np.array(resized)
                finally:
                    resized.close()

        number_color_channels = mean_crop.shape[-1]
        num_particles = mean_crop.shape[0] // crop_size
        if max_crops_to_display is None:
            max_crops_to_display = num_particles
        num_crops = min(num_particles, max_crops_to_display)
        if num_crops <= 0:
            if figure is None:
                fig = Figure()
            else:
                fig = figure
                fig.clear()
            ax = fig.add_subplot(111)
            ax.imshow(np.zeros((crop_size, crop_size, 3), dtype=np.uint8))
            ax.axis('off')
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
            fig.patch.set_facecolor('black')
            if save_plots and plot_name:
                fig.savefig(plot_name, bbox_inches='tight', dpi=300)
            if figure is None:
                fig.clear()
            return
        num_rows = int(np.ceil(num_crops / number_columns))
        n_sel = max(1, len(selected_channels))
        single_crop_width = crop_size * n_sel + spacer_size * (n_sel - 1)
        single_crop_height = crop_size
        total_crop_width = single_crop_width + crop_spacing * 2
        total_crop_height = single_crop_height + crop_spacing * 2
        canvas_width = number_columns * total_crop_width
        canvas_height = num_rows * total_crop_height
        background_color = 0
        big_image = np.full((canvas_height, canvas_width, 3), background_color, dtype=np.uint8)
        spacer = np.full((crop_size, spacer_size), 255, dtype=np.uint8)
        target_size = (single_crop_width, single_crop_height)
        flag_rgb = tuple(int(round(v * 255)) for v in mpl.colors.to_rgb(flag_color)) if flag_vector is not None else None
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
                        combined_img_rgb[0:2, :, 0] = flag_rgb[0]
                        combined_img_rgb[0:2, :, 1] = flag_rgb[1]
                        combined_img_rgb[0:2, :, 2] = flag_rgb[2]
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

        if save_plots and plot_name:
            fig.savefig(plot_name, bbox_inches='tight', dpi=300)
        if figure is None:
            fig.clear()

    def plot_crops_properties(self,list_particles_arrays,figsize=(15, 4), plot_name='temp_spot_intensity.png', save_plots=False,selection_threshold=None,label='Mean Intensity',log_scale=False,list_colors=None, show_plot=True):
        """
        Plot mean intensities of spots across multiple channels.

        Args:
        list_particle_arrays (list of np.ndarray): List containing arrays of intensities, snr, psf, etc for each channel.
        plot_name (str): Name of the file to save the plot.
        save_plots (bool): Whether to save the plot to disk.

        Returns:
        None
        """
        if list_colors is None:
            list_colors = ['r', 'g', 'b', 'm', 'c']
        plt.rcdefaults()
        fig, ax = plt.subplots(figsize=figsize)
        mean_value = np.array([])
        for idx, intensity_array in enumerate(list_particles_arrays):
            # Compute statistics using finite sample count per row
            mean_value = np.nanmean(intensity_array, axis=1)
            std_value = np.nanstd(intensity_array, axis=1)
            n_valid = np.maximum(np.sum(np.isfinite(intensity_array), axis=1), 1)
            sem_value = std_value / np.sqrt(n_valid)
            ax.errorbar(range(len(mean_value)), mean_value, yerr=sem_value,
                        fmt='o', color=list_colors[idx % len(list_colors)], linewidth=1,
                        label=f'Channel {idx}',alpha=0.5)
            for i, mean_val in enumerate(mean_value):
                ax.text(i + 0.1, mean_val + 0.1, str(i), fontsize=6, color=list_colors[idx % len(list_colors)])
        if selection_threshold is not None:
            ax.axhline(y=selection_threshold, color='k', linestyle='--', linewidth=1, label='Threshold '+str(selection_threshold))
        ax.set_xlabel('Particle')
        ax.set_ylabel( label)
        ax.legend(loc = 'upper right')
        if len(mean_value) > 0:
            ax.set_xlim(-0.5, len(mean_value) - 0.5)  # Assumes all channels have the same number of spots
        if log_scale:
            ax.set_yscale('log')
        plt.tight_layout()        
        if save_plots:
            plt.savefig(plot_name, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return None


    # -------------------------------------------------------------------------
    # Correlation & Distribution Views
    # -------------------------------------------------------------------------

    def plot_autocorrelation(self, mean_correlation, 
                            error_correlation, 
                            lags, 
                            correlations_array = None,
                            time_interval_between_frames_in_seconds=1, 
                            channel_label=0, 
                            index_max_lag_for_fit=None, 
                            start_lag=0,
                            line_color='blue',
                            line_color_fit='red',
                            plot_title=None, 
                            fit_type='linear', 
                            de_correlation_threshold=0.05, 
                            normalize_plot_with_g0=False, 
                            save_plots=True,
                            plot_name=None,
                            max_lag_index=None,
                            plot_individual_trajectories=False,
                            y_axes_min_max_list_values = None,
                            x_axes_min_max_list_values = None,
                            figsize=(8,4),
                            verbose=False,
                            show_plot=True,
                            ):
        # restore default matplotlib parameters
        plt.rcdefaults()
        def single_exponential_decay(tau, A, tau_c, C):
            return A * np.exp(-tau / tau_c) + C
        start_lag = int(start_lag)
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        if plot_title:
            ax.set_title(plot_title)
        # Normalize correlation if requested (scale errors by |G(start_lag)|)
        norm_val = mean_correlation[start_lag] if len(mean_correlation) > start_lag else np.nan
        if normalize_plot_with_g0 and np.isfinite(norm_val) and norm_val != 0:
            normalized_correlation = mean_correlation / norm_val
            err_to_plot = error_correlation / abs(norm_val)
        else:
            normalized_correlation = mean_correlation
            err_to_plot = error_correlation
        # Plot correlation with error bands
        ax.plot(lags[start_lag:], normalized_correlation[start_lag:], 'o-', 
                color=line_color, linewidth=2, label='Mean', alpha=0.5, markersize=10)
        ax.fill_between(lags[start_lag:], 
                        normalized_correlation[start_lag:] - err_to_plot[start_lag:], 
                        normalized_correlation[start_lag:] + err_to_plot[start_lag:], 
                        color=line_color, alpha=0.1)
        dwell_time = 0
        fit_params_ = None  # will be set to {'A','tau_c','C','taus'} on successful exponential fit
        
        # Ensure that the index_max_lag_for_fit is always equal or less than max_lag_index 
        if max_lag_index is not None:
            if index_max_lag_for_fit is not None:
                index_max_lag_for_fit = int(min(index_max_lag_for_fit, max_lag_index))
            else:
                index_max_lag_for_fit = int(min(max_lag_index, normalized_correlation.shape[0] - 1))            

        
        if fit_type == 'linear':
            decorrelation_successful = False
            if index_max_lag_for_fit is None:
                index_max_lag_for_fit = normalized_correlation.shape[0]
            else: 
                index_max_lag_for_fit = int(index_max_lag_for_fit)
            if start_lag < len(normalized_correlation):
                decorrelation_successful = True
                de_correlation_threshold_value = normalized_correlation[start_lag] * de_correlation_threshold
            else:
                logging.debug('Could not find the decorrelation point automatically. Please provide the index_max_lag_for_fit')
                index_max_lag_for_fit = normalized_correlation.shape[0]
                decorrelation_successful = False
            if decorrelation_successful:
                lags_arr = np.asarray(lags, dtype=float)
                autocorrelations = np.asarray(normalized_correlation[start_lag:], dtype=float)
                start_lag_time = float(lags_arr[start_lag])
                # Fit only up to the found index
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
                            candidate_dwell = float(-intercept / slope)
                            first_fit_lag = float(selected_lags[0])
                            if np.isfinite(candidate_dwell) and candidate_dwell > first_fit_lag:
                                dwell_time = candidate_dwell
                                proj_lags = np.array([start_lag_time, dwell_time], dtype=float)
                                proj_vals = np.array(
                                    [slope * start_lag_time + intercept, 0.0],
                                    dtype=float,
                                )
                                ax.plot(proj_lags, proj_vals, '-', color=line_color_fit, label='Linear Fit')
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
                                    text_str = f"Dwell Time: {dwell_time:.1f}"
                                    props = dict(boxstyle='round', facecolor='white', alpha=0.9)
                                    ax.text(text_x, max_value, s=text_str, color='black', bbox=props, fontsize=10)
                    except (ValueError, RuntimeError) as exc:
                        logging.debug("Autocorrelation linear fit failed: %s", exc)
                ax.axvline(x=start_lag_time, color='r', linestyle='--', linewidth=1)
                if np.isfinite(de_correlation_threshold_value):
                    ax.axhline(y=de_correlation_threshold_value, color='r', linestyle='--', linewidth=1, label='Decor. Threshold')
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
                logging.debug("Not enough finite data points for exponential fitting.")
            else:
                tail_length = max(1, len(G_tau)//10)
                C_guess = np.mean(G_tau[-tail_length:])
                G0 = G_tau[0]
                A_guess = G0 - C_guess

                # Ensure A_guess is reasonable
                if A_guess == 0:
                    A_guess = (np.max(G_tau) - np.min(G_tau)) / 2.0

                A_guess = max(A_guess, 1e-6)  # Ensure A_guess is not zero

                target_value = C_guess + A_guess / np.e
                idx_tau_c = np.argmin(np.abs(G_tau - target_value))
                if idx_tau_c == 0:
                    tau_c_guess = (taus[-1] / 2) if len(taus) > 1 else 1.0
                else:
                    tau_c_guess = taus[idx_tau_c]
                tau_c_guess = max(tau_c_guess, 1e-6)
                initial_guess = [A_guess, tau_c_guess, C_guess]
                # Try curve_fit with some bounds or increased maxfev
                try:
                    params, _ = curve_fit(single_exponential_decay, taus, G_tau, p0=initial_guess,
                                        maxfev=100000,  # Increase maxfev
                                        bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf])) 
                    # Adjust bounds as needed
                    A_fitted, tau_c_fitted, C_fitted = params
                    G_fitted = single_exponential_decay(taus, *params)
                    G0_fitted = single_exponential_decay(0, A_fitted, tau_c_fitted, C_fitted)
                    if verbose:
                        logging.info("Fitted G(0): %s", G0_fitted)
                    threshold_value = de_correlation_threshold
                    below_threshold = np.where(G_fitted < threshold_value)[0]

                    if len(below_threshold) > 0:
                        dw_index = below_threshold[0]
                        dwell_time = taus[dw_index]
                        fit_params_ = {'A': float(A_fitted), 'tau_c': float(tau_c_fitted),
                                       'C': float(C_fitted), 'taus': taus}  # store for callers
                        ax.plot(taus, G_fitted, color=line_color_fit, linestyle='-', 
                                label=f'Fit: tau_c={tau_c_fitted:.1f}, Decorr={dwell_time:.1f}', linewidth=3)
                        ax.plot(dwell_time, G_fitted[dw_index], 'o', color=line_color_fit, markersize=10, linewidth=3)
                        ax.axhline(y=G_fitted[dw_index], color='dimgray', linestyle='--', linewidth=1)
                    elif verbose:
                        logging.warning("Could not find a time where G(τ) falls below threshold.")
                except RuntimeError as e:
                    if verbose:
                        logging.warning("Exponential fit failed: %s", e)
        # plotting individual trajectories.
        if plot_individual_trajectories and correlations_array is not None:
            ind_scale = norm_val if (normalize_plot_with_g0 and np.isfinite(norm_val) and norm_val != 0) else 1.0
            for i in range(correlations_array.shape[0]):
                ax.plot(lags[start_lag:], correlations_array[i][start_lag:] / ind_scale, '-', color='cyan', linewidth=0.1, alpha=0.5)
        ax.set_xlabel(r"$\tau$ (s)")
        if normalize_plot_with_g0:
            ax.set_ylabel(r"$G(\tau)/G(0)$")
        else:
            ax.set_ylabel(r"$G(\tau)$")
        ax.grid(False)
        if max_lag_index is not None:
            max_lag_index = int(max_lag_index)
            if max_lag_index >= len(lags):
                max_lag_index = len(lags) - 1
                if verbose:
                    print('Warning: max_lag_index is out of range. Setting it to the last index')
            ax.set_xlim(lags[start_lag]-1, lags[max_lag_index])
        # axis text size
        ax.tick_params(axis='both', which='major', labelsize=16)
        # axis labels size
        ax.xaxis.label.set_size(18)
        ax.yaxis.label.set_size(18)
        # y axis limits
        if y_axes_min_max_list_values is not None:
            ax.set_ylim(y_axes_min_max_list_values[0], y_axes_min_max_list_values[1])
        else:
            # calculate the min and max of the y axis based on the data assuming the range given by the mask of start_lag to max_lag_index
            y_slice = (
                normalized_correlation[start_lag:max_lag_index]
                if max_lag_index is not None
                else normalized_correlation[start_lag:]
            )
            finite_y = y_slice[np.isfinite(y_slice)]
            if finite_y.size > 0:
                y_min = float(np.min(finite_y))
                y_max = float(np.max(finite_y))
                y_range = y_max - y_min
                if y_range > 0:
                    ax.set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)
                else:
                    pad = max(0.05 * abs(y_max), 0.1)
                    ax.set_ylim(y_min - pad, y_max + pad)

        # x axis limits
        if x_axes_min_max_list_values is not None:
            ax.set_xlim(x_axes_min_max_list_values[0], x_axes_min_max_list_values[1])
        fig.tight_layout()
        if save_plots and plot_name is not None:
            plt.savefig(plot_name, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        self._last_fit_params = fit_params_  # accessible via instance; return value stays backward-compatible
        return dwell_time

    def plot_crosscorrelation(self,intensity_array_ch0,intensity_array_ch1,mean_correlation,error_correlation,lags,
                            time_interval_between_frames_in_seconds=1,plot_name='temp_CC.png', 
                            save_plots=False,line_color='blue',plot_title=None,normalize_plot_with_g0=True,
                            #plot_individual_trajectories=False,
                            y_axes_min_max_list_values = None,
                            x_axes_min_max_list_values = None,
                            show_plot=True,
                              ):

        fig, axes = plt.subplots(1, 3, figsize=(14, 3))
        font_size = 10
        # plot the intensity of the spots in the trajectories using df_trajectories for each particle
        lags_ch0 = np.arange(intensity_array_ch0.shape[1])* time_interval_between_frames_in_seconds
        axes[0].plot(lags_ch0, intensity_array_ch0.T, c='k', linewidth=0.1, alpha=0.1)
        axes[0].set_xlabel(r"$\tau$ (s)")
        axes[0].set_ylabel('Intensity(au)')
        axes[0].set_title('Intensity of Spots (Signal 0)', fontsize=font_size)
        # adding the mean and standard deviation of the intensity
        #time_points_ch0 = np.arange(intensity_array_ch0.shape[1])* time_interval_between_frames_in_seconds
        mean_time_intensity_ch0 = np.nanmean(intensity_array_ch0, axis=0)
        std_time_intensity_values_ch0  = np.nanstd(intensity_array_ch0, axis=0)
        axes[0].plot(lags_ch0, mean_time_intensity_ch0, 'o-', color=line_color,linewidth=2, label='Mean', alpha=0.5)
        axes[0].fill_between(lags_ch0, mean_time_intensity_ch0 - std_time_intensity_values_ch0 , mean_time_intensity_ch0 + std_time_intensity_values_ch0 , color=line_color, alpha=0.1)
        # plot the intensity of the spots in the trajectories using df_trajectories for each particle
        lags_ch1 = np.arange(intensity_array_ch1.shape[1])* time_interval_between_frames_in_seconds
        axes[1].plot(lags_ch1, intensity_array_ch1.T, c='k', linewidth=0.1, alpha=0.1)
        axes[1].set_xlabel(r"$\tau$ (s)")
        axes[1].set_ylabel('Intensity (au)')
        axes[1].set_title('Intensity of Spots (Signal 1)', fontsize=font_size)
        mean_time_intensity_ch1 = np.nanmean(intensity_array_ch1, axis=0)
        std_time_intensity_values_ch1 = np.nanstd(intensity_array_ch1, axis=0)
        axes[1].plot(lags_ch1, mean_time_intensity_ch1, 'o-', color=line_color,linewidth=2, label='Mean', alpha=0.5)
        axes[1].fill_between(lags_ch1, mean_time_intensity_ch1 - std_time_intensity_values_ch1, mean_time_intensity_ch1 + std_time_intensity_values_ch1, color=line_color, alpha=0.1) 
        # plot the crosscorrelation function
        
        axes[2].axvline(x=0, color='k', linestyle='-', linewidth=1)
        axes[2].axhline(y=0, color='k', linestyle='-', linewidth=1)
        zero_hits = np.where(lags == 0)[0]
        start_lag = int(zero_hits[0]) if zero_hits.size > 0 else 0
        norm_val_cc = mean_correlation[start_lag] if len(mean_correlation) > start_lag else np.nan
        if normalize_plot_with_g0 and np.isfinite(norm_val_cc) and norm_val_cc != 0:
            normalized_correlation = mean_correlation / norm_val_cc
            err_to_plot_cc = error_correlation / abs(norm_val_cc)
        else:
            normalized_correlation = mean_correlation
            err_to_plot_cc = error_correlation
        axes[2].plot(lags, normalized_correlation, 'o-', color=line_color,linewidth=2, label='Mean', alpha=0.5)
        axes[2].fill_between(lags, normalized_correlation - err_to_plot_cc, normalized_correlation + err_to_plot_cc, color='b', alpha=0.1)
        axes[2].set_xlabel(r"$\tau$ (s)")
        if normalize_plot_with_g0 and np.isfinite(norm_val_cc) and norm_val_cc != 0:
            axes[2].set_ylabel(r"$G(\tau)/G(0)$")
        else:
            axes[2].set_ylabel(r"$G(\tau)$")

        # smooth the crosscorrelation function using a moving average of up to n points
        number_points_to_smooth = 5
        k_smooth = min(number_points_to_smooth, len(normalized_correlation))
        if k_smooth > 0:
            mean_correlation_smoothed = np.convolve(normalized_correlation, np.ones(k_smooth)/k_smooth, mode='same')
            axes[2].plot(lags, mean_correlation_smoothed, color=line_color, label='Smoothed', alpha=0.5)
        else:
            mean_correlation_smoothed = np.array([])
        if plot_title is None:
            axes[2].set_title('Cross-correlation', fontsize=font_size)
        else:
            axes[2].set_title(plot_title, fontsize=font_size)
        # plot a vertical line in the x value that is the maximum of the crosscorrelation function
        if np.any(np.isfinite(mean_correlation_smoothed)):
            max_idx = int(np.nanargmax(mean_correlation_smoothed))
            max_lag = lags[max_idx]
            axes[2].axvline(x=max_lag, color='r', linestyle='--', linewidth=2)
        else:
            max_lag = np.nan
        
        fig.tight_layout()
        # y_axes_min_max_list_values
        if y_axes_min_max_list_values is not None:
            axes[2].set_ylim(y_axes_min_max_list_values[0], y_axes_min_max_list_values[1])
        # x_axes_min_max_list_values
        if x_axes_min_max_list_values is not None:
            axes[2].set_xlim(x_axes_min_max_list_values[0], x_axes_min_max_list_values[1])

        # display in a text box the lag value of the maximum of the crosscorrelation function
        #text = r'$\tau_{max}$ = ' + str(max_lag) + ' au'
        logging.debug("maximum lag: %s", max_lag)
        #props = dict(boxstyle='round', facecolor='white', alpha=0.9)
        #axes[2].text(x_axes_min_max_list_values[0], max_value, s=text, color='black', bbox=props, fontsize=10)
        # place the text box in the upper right corner of the plot
        #axes[2].text(0.95, 0.9, s=text, color='black', bbox=props, fontsize=10,
        #             ha='right', va='center')  
        #axes[2].grid(False)
        if save_plots and plot_name is not None:
            fig.savefig(plot_name, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return max_lag

    def plot_histograms_from_df(
        self,
        df_tracking,
        selected_field,
        axes=None,
        figsize=(7, 4),
        plot_name='temp.png',
        save_plot=False,
        bin_count=100,
        list_colors=None,
        remove_outliers=False,
        show_plot=True,
        ):
        if list_colors is None:
            list_colors = ['r', 'g', 'b', 'm', 'c']
        plt.rcdefaults()
        pattern = re.compile(r'{}_ch_(\d+)'.format(selected_field))
        channel_indices = sorted(set(
            int(match.group(1)) for column in df_tracking.columns
            if (match := pattern.search(column)) is not None
        ))
        array_list = []
        titles = []
        x_labels = []
        y_labels = []
        list_mean_values = []
        for ch in channel_indices:
            field_name = f'{selected_field}_ch_{ch}'
            if field_name in df_tracking.columns:
                data_array = Utilities().df_trajectories_to_array(df_tracking, selected_field=field_name, fill_value='nans')
                # remove nans from the array
                array_list.append(data_array)
                titles.append(f'Channel {ch}')
                x_labels.append(selected_field)
                y_labels.append('Frequency')
        if not array_list:
            print("No valid channels found.")
            return []
        number_of_channels = len(array_list)
        created_fig = axes is None
        if created_fig:
            fig, axes = plt.subplots(1, number_of_channels, figsize=figsize)
            if number_of_channels == 1:
                axes = [axes]  # Make it iterable if there's only one plot.
        else:
            # Ensure axes is always an iterable
            if not isinstance(axes, (list, tuple, np.ndarray)):
                axes = [axes]
        for i, data in enumerate(array_list):
            # Process data
            flat_data = data[np.isfinite(data)]
            if flat_data.size == 0:
                list_mean_values.append(np.nan)
                axes[i].set_title(titles[i], fontsize=12)
                axes[i].set_xlabel(x_labels[i], fontsize=12)
                axes[i].set_ylabel(y_labels[i], fontsize=12)
                continue
            if remove_outliers:
                hi_p = np.percentile(flat_data, 99.9)
                lo_p = np.percentile(flat_data, 0.1)
                flat_data = flat_data[(flat_data >= lo_p) & (flat_data <= hi_p)]
            sorted_data = np.sort(flat_data)
            # Plotting
            axes[i].hist(sorted_data, bins=bin_count, color=list_colors[i % len(list_colors)], alpha=0.7, rwidth=0.85)
            axes[i].set_title(titles[i], fontsize=12)
            axes[i].set_xlabel(x_labels[i], fontsize=12)
            axes[i].set_ylabel(y_labels[i], fontsize=12)
            # Plotting the mean value as a vertical line
            mean_value = np.nanmean(flat_data)
            list_mean_values.append(mean_value)
            axes[i].axvline(mean_value, color='k', linestyle='dashed', linewidth=1.5)
            # Adding the mean value as label
            axes[i].text(0.95, 0.9, f'Mean: {mean_value:.2f}', color='k', fontsize=6,
                        ha='right', va='center', transform=axes[i].transAxes)
            # Adding the standard deviation as label
            std_value = np.nanstd(flat_data)
            axes[i].text(0.95, 0.8, f'Std: {std_value:.2f}', color='k', fontsize=6,
                        ha='right', va='center', transform=axes[i].transAxes)
            del sorted_data, flat_data
        plt.tight_layout()
        if save_plot:
            axes[0].figure.savefig(plot_name, dpi=96)
        if created_fig:
            if show_plot:
                plt.show()
            else:
                plt.close(fig)
        return list_mean_values

    def plot_image_pixel_intensity_distribution(self, image, figsize=(8, 4),bins=50,remove_outliers=True,remove_zeros=False, single_color=None,maximum_percentile=99.95,save_plots=False,show_plot=True,plot_name='temp.pdf',list_colors=None,tracking_channel = None,threshold_tracking=None):
        '''
        Plot the pixel intensity distribution of an image. The accepted formats are YX, YXC, ZYX, ZYXC and TZYXC.
        '''
        if list_colors is None:
            list_colors = ['r', 'g', 'b', 'm', 'c', 'k']
        plt.rcdefaults()
        if len(image.shape) >2 :
            number_color_channels = image.shape[-1]      
        else:
            number_color_channels = 1
            image = np.expand_dims(image, axis=-1)
        # Create subplots if more than one color channel
        if number_color_channels > 1:
            fig, ax = plt.subplots(1, number_color_channels, figsize=figsize)
        else:
            fig, ax = plt.subplots(figsize=figsize)
            ax = [ax]  # Make ax iterable for consistency
        list_median_intensity = []
        for c in range(number_color_channels):
            pixels_intensity = image[..., c].ravel()
            # remove nan values
            pixels_intensity = pixels_intensity[~np.isnan(pixels_intensity)]
            # remove zeros
            if remove_zeros == True:
                pixels_intensity = pixels_intensity[pixels_intensity != 0]
            if pixels_intensity.size == 0:
                list_median_intensity.append(np.nan)
                ax[c].set_facecolor('#f0f0f0')
                ax[c].set_title(f"Channel {c}", fontsize=8)
                ax[c].set_xlabel(r'Intensity > 0' if remove_zeros else 'Intensity', fontsize=8)
                ax[c].set_ylabel('Frequency', fontsize=8)
                continue
            # remove extrema the 99th percentile using numpy function
            if remove_outliers ==True:
                pixels_intensity = np.clip(pixels_intensity, 0, np.percentile(pixels_intensity, maximum_percentile))
            list_median_intensity.append(np.median(pixels_intensity))
            sns_mod = _get_seaborn()
            if single_color is not None:
                sns_mod.histplot(pixels_intensity.ravel(), bins=bins, ax=ax[c], color=single_color)
            else:
                sns_mod.histplot(pixels_intensity.ravel(), bins=bins, ax=ax[c], color=list_colors[c % len(list_colors)])
            ax[c].set_facecolor('#f0f0f0')  # Light grey background
            ax[c].set_title(f"Channel {c}", fontsize=8)
            if remove_zeros ==True:
                ax[c].set_xlabel(r'Intensity > 0', fontsize=8)
            else:
                ax[c].set_xlabel('Intensity',  fontsize=8)
            ax[c].set_ylabel('Frequency', fontsize=8)
            if tracking_channel is not None and c == tracking_channel and threshold_tracking is not None:
                ax[c].axvline(x=threshold_tracking, color='blue', label=f'Threshold: {threshold_tracking}', linewidth=1)
                ax[c].text(0.95, 0.95, f"Tracking ts: {threshold_tracking:.2f}", fontsize=10, ha='right', va='top', transform=ax[c].transAxes)
                # calculate the percentil of the pixel intensity that is above the threshold
                percentil_above_threshold = 1 - (np.sum(pixels_intensity > threshold_tracking)/len(pixels_intensity))
                ax[c].text(0.95, 0.85, f"Percentile ts: {percentil_above_threshold:.2f}", fontsize=10, ha='right', va='top', transform=ax[c].transAxes)
        plt.tight_layout()
        if save_plots == True:
            plt.savefig(plot_name, transparent=False,dpi=96, bbox_inches = 'tight')
        if show_plot ==True:
            plt.show()
        else:
            plt.close(fig)
        return list_median_intensity

    def plot_matrix_sample_time(self, array1, array2=None, plot_name=None, cmap='hot', show_plot=True):
        """
        Plots one or two matrices. If the second matrix is None, only the first matrix is plotted.
        
        Args:
        array1 (np.ndarray): First matrix to plot.
        array2 (np.ndarray, optional): Second matrix to plot. Defaults to None.
        """
        # Determine the number of subplots
        if array2 is None:
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.matshow(array1, aspect='auto', cmap=cmap)
            ax.set_title('First Signal',fontsize=10)
            ax.grid(False)
        else:
            fig, axs = plt.subplots(2, 1, figsize=(10, 4))
            # Plot the first array
            axs[0].matshow(array1, aspect='auto', cmap=cmap)
            axs[0].set_title('First Signal',fontsize=10)
            axs[0].grid(False)
            # Plot the second array
            axs[1].matshow(array2, aspect='auto', cmap=cmap)
            axs[1].set_title('Second Signal',fontsize=10)
            axs[1].grid(False)
        plt.tight_layout()  # Adjust layout to prevent overlap
        if plot_name is not None:
            plt.savefig(plot_name, transparent=False, dpi=360, bbox_inches='tight', format='png')
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
