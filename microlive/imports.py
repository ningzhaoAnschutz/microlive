"""Shared import hub for MicroLive GUI, pipelines, and notebooks.

Note:
    Heavy research-only dependencies (numba, Biopython, dna_features_viewer,
    snapgene_reader, statsmodels, openpyxl) are intentionally excluded here;
    import them directly in the scripts/notebooks that need them.
"""

# =============================================================================
# Standard library
# =============================================================================
import contextlib
import datetime
import getpass
import inspect
import io
import json
import logging
import math
import os
import pathlib
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from functools import partial
from itertools import compress
from pathlib import Path
from typing import List

# Optional PDF generation support
try:
    from fpdf import FPDF
except ImportError:
    FPDF = None

# =============================================================================
# Third-party scientific, imaging, and plotting libraries
# =============================================================================
import bigfish.stack as stack
import cv2
import imageio
try:
    import ipywidgets as widgets
except ImportError:
    widgets = None
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tifffile
import trackpy as tp
try:
    from IPython.display import Image as IPImage, display
except ImportError:
    IPImage = None
    display = None
from joblib import Parallel, delayed
from matplotlib import gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from PIL import Image
from scipy.ndimage import (
    binary_closing as binary_closing_ndi,
    binary_dilation,
    binary_opening as binary_opening_ndi,
    gaussian_filter,
    gaussian_filter1d,
    label as ndi_label,
)
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.stats import linregress, mannwhitneyu
from skimage import exposure
from skimage.filters import threshold_otsu
from skimage.io import imread
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, binary_opening, disk
from skimage.transform import hough_circle, hough_circle_peaks

tp.quiet(suppress=True)

_f = io.StringIO()
with contextlib.redirect_stdout(_f), contextlib.redirect_stderr(_f):
    from cellpose import denoise, models

# Suppress Cellpose verbose logging (only show warnings and errors)
logging.getLogger("cellpose").setLevel(logging.WARNING)
logging.getLogger("cellpose.core").setLevel(logging.WARNING)
logging.getLogger("cellpose.models").setLevel(logging.WARNING)

# =============================================================================
# MicroLive exports (direct module imports to avoid circular imports)
# =============================================================================
from microlive.microscopy import *
import microlive.microscopy as mi
import microlive.ml_spot_detection as ML
from microlive.utils.resources import get_icon_path, get_model_path

try:
    computer_user_name = getpass.getuser()
except (KeyError, ImportError, OSError):
    computer_user_name = "unknown"


# =============================================================================
# Lazy ML spot-detection model loader
# =============================================================================
class _LazyParticleDetectionModel:
    """Lazily instantiates and loads ParticleDetectionCNN weights on first use."""

    def __init__(self, path: Path):
        self._path = path
        self._model = None

    def _load(self):
        if self._model is None:
            model = ML.ParticleDetectionCNN()
            ML.load_model(model, self._path)
            self._model = model
        return self._model

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._load(), name)


_ml_model_path = get_model_path()
if _ml_model_path is not None and _ml_model_path.exists():
    model_ML = _LazyParticleDetectionModel(_ml_model_path)
else:
    model_ML = None
