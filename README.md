# MicroLive <img src="https://raw.githubusercontent.com/ningzhaoAnschutz/microlive/main/docs/icons/icon_micro.png" alt="Micro Logo" width="150" align="right" />

**Authors:** Luis U. Aguilera, William S. Raymond, Rhiannon M. Sears, Nathan L. Nowling, Brian Munsky, Ning Zhao

[![CI](https://github.com/ningzhaoAnschutz/microlive/actions/workflows/verify.yml/badge.svg)](https://github.com/ningzhaoAnschutz/microlive/actions/workflows/verify.yml) [![PyPI version](https://img.shields.io/pypi/v/microlive.svg)](https://pypi.org/project/microlive/) [![GitHub Release](https://img.shields.io/github/v/release/ningzhaoAnschutz/microlive)](https://github.com/ningzhaoAnschutz/microlive/releases) [![Documentation](https://img.shields.io/badge/docs-available-brightgreen.svg)](docs/user_guide.md) [![Tutorial](https://img.shields.io/badge/tutorial-step--by--step-orange.svg)](docs/tutorial.md) [![API Reference](https://img.shields.io/badge/API-reference-blue.svg)](docs/api_reference.md) [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) [![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/) [![PyQt5](https://img.shields.io/badge/GUI-PyQt5-green.svg)](https://pypi.org/project/PyQt5/)

## About

**MicroLive** is a Python-based GUI application for live-cell microscopy image analysis and single-molecule measurements. It provides an end-to-end workflow from image loading through particle tracking, colocalization analysis, and statistical analysis.

[![MicroLive Demo Video](https://img.youtube.com/vi/GU1ct5go-AU/maxresdefault.jpg)](https://youtu.be/GU1ct5go-AU?si=wEJWUaSYgNGj-Pi3)

*Click the image above to watch the demo video on YouTube*

---

## Features

- **Image I/O**: Load `.lif`, `.czi`, `.tif`, and `.ome.tif` with metadata extraction and dimension mapping
- **Registration**: Drift correction via phase correlation
- **Segmentation**: Multi-cell and multi-compartment (`cytosol` + `nucleus`) segmentation via Cellpose v3 (GPU), watershed, manual ROI editor, or external static (`YX`) / dynamic (`TYX`) mask import with reversible filters and preserved Fiji label mapping
- **Photobleaching correction**: Deterministic global exponential decay modeling from raw image intensities
- **Particle tracking**: 2D (TrackPy) and 3D (Big-FISH) detection with multi-channel support, frame-aware overlays, and movie-wide random-control cell identity mapping
- **Automated threshold detection**: Foreground-masked 2-pass clipped upper-MAD (`AutoThreshold`) in LoG space with fixed-threshold mode for inhibitor experiments
- **Trajectory linking**: Nearest-neighbor linking with memory, cluster analysis, and minimum-lifetime filtering
- **Intensity quantification**: Background subtraction, PSF fitting, SNR calculation, and missing-observation-safe smoothing
- **Colocalization**: CNN-based, distance-based, and non-destructive manual Visual/Distance verification (`is_colocalized_distance_manual` alongside untouched automated frame-level results) with pooled and per-cell multi-cell summaries
- **MSD & Correlation**: Per-cell diffusion coefficient calculation, auto-/cross-correlation with exponential/linear fitting, and distinct multi-cell color plotting
- **Tracking visualization**: 2D/3D PSF visualization with toggleable `Show 3D Profile` and frame-aware background removal
- **Cross-platform Aurora GUI**: High-DPI Dark/Light theme desktop interface with equal-aspect spot-ring rendering on macOS Retina and Windows 10/11
- **Export & Diagnostics**: PNG, TIFF, CSV, MP4/GIF with atomic metadata logging, filtered LIF export (renamed OME-TIFF/AVI + manifest), and CLI checks (`microlive --version`, `microlive --verify-runtime`, `microlive --verify-ui`)

---

## Documentation

- **[User Guide](docs/user_guide.md)** — Complete guide to using MicroLive
- **[Tutorial](docs/tutorial.md)** — Step-by-step tutorials for all workflows
- **[API Reference](docs/api_reference.md)** — Technical documentation for developers
- **[Desktop Packaging & Release Guide](software_distribution/README.md)** — Building, auditing, signing, and releasing installers

---

## Installation

### Option 1: Standalone Desktop Installers (Recommended for GUI Users)

Prebuilt, self-contained installers are published on [GitHub Releases](https://github.com/ningzhaoAnschutz/microlive/releases) — no Python or Conda setup required:

| Platform | Download Asset | GPU Support |
| --- | --- | --- |
| **macOS Apple Silicon (`arm64`)** | `MicroLive-<version>-macOS-arm64.dmg` | Built-in Apple Silicon **MPS** GPU |
| **Windows 10/11 (`x64`)** | `MicroLive-<version>-Windows-x64-Setup.exe` | **CPU** (for NVIDIA CUDA, see Option 3) |

Verify downloads against the matching `*-SHA256SUMS.txt` file:

```bash
# macOS
shasum -a 256 -c MicroLive-<version>-macOS-arm64-SHA256SUMS.txt
```

```powershell
# Windows (PowerShell)
Get-FileHash .\MicroLive-<version>-Windows-x64-Setup.exe -Algorithm SHA256
```

### Option 2: Python / Conda (`pip install microlive`)

Recommended for scripting, Jupyter notebooks, Linux, or Intel macOS:

```bash
# Create and activate conda environment
conda create -n microlive python=3.10 -y
conda activate microlive

# Install MicroLive
pip install microlive

# Launch the GUI
microlive
```

- **macOS (Apple Silicon)**: MPS GPU acceleration works automatically.
- **Linux/Windows (CPU)**: Works out of the box.

---

### Option 3: GPU Acceleration for NVIDIA (Windows/Linux)

For NVIDIA GPU acceleration, install PyTorch with CUDA support **before** installing MicroLive:

```bash
# Create environment
conda create -n microlive python=3.10 -y
conda activate microlive

# Install PyTorch with CUDA 12.4 (adjust version as needed)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Then install MicroLive
pip install microlive

# Launch
microlive
```

### Using Conda Environment Files

Pre-configured environment files are available:

```bash
# macOS / CPU
conda env create -f installation/microlive.yml
conda activate microlive

# Windows/Linux with NVIDIA GPU
conda env create -f installation/microlive_cuda.yml
conda activate microlive
```

### Verify GPU Support

```python
from microlive.utils.device import check_gpu_status
check_gpu_status()
```

Expected output:

```
PyTorch version: 2.x.x
✅ CUDA available: NVIDIA GeForce RTX ...
   Memory: 8.0 GB
```

Or for Apple Silicon:

```
PyTorch version: 2.x.x
✅ MPS available: Apple Silicon GPU (MPS)
```

---

### Development Installation

For developers who want to modify the source code:

```bash
# Clone the repository
git clone --depth 1 https://github.com/ningzhaoAnschutz/microlive.git
cd microlive

# Create environment
conda create -n microlive python=3.10 -y
conda activate microlive

# Install in editable mode
pip install -e .

# Launch
microlive
```

#### Running Tests

```bash
# Fast unit & GUI regression suite
QT_QPA_PLATFORM=offscreen pytest -q

# Synthetic simulation validation suite (9 checks)
python simulations/tests/run_test.py
```

---

### Troubleshooting Installation

If you encounter errors during installation (especially on Python 3.12):

```bash
# Option 1: Upgrade pip and pre-install numpy
pip install --upgrade pip setuptools wheel
pip install numpy
pip install microlive

# Option 2: Use Python 3.10 (most compatible)
conda create -n microlive python=3.10 -y
conda activate microlive
pip install microlive
```

**Common error**: `ModuleNotFoundError: No module named 'numpy'` during `pystackreg` build

- This occurs when pip tries to build older package versions from source
- Solution: Pre-install NumPy before installing MicroLive

---

## Usage

### GUI Application & Diagnostics

```bash
conda activate microlive
microlive

# Optional runtime diagnostics
microlive --version
microlive --verify-runtime
microlive --verify-ui ./ui_checks ./ui_checks/report.json
```

### Programmatic API

```python
import microlive.microscopy as mi

# Load images from a Leica .lif file
reader = mi.ReadLif("experiment.lif")
(list_images, list_names, pixel_XY, pixel_Z,
 channel_names, num_channels, *_) = reader.read()

# Access image data
image = list_images[0]
print(f"Image shape: {image.shape}")  # (T, Z, Y, X, C)

# Run Cellpose segmentation
cellpose = mi.Cellpose(image=image[0, 0, :, :, 0])
masks = cellpose.calculate_masks()

# Spot detection
spots = mi.SpotDetection(
    image=image[0],  # Single time point [Z, Y, X, C]
    channels_spots=[0],
    channels_cytosol=[],
    channels_nucleus=[],
    masks_complete_cells=masks,
    yx_spot_size_in_px=5,
    threshold_for_spot_detection=100
)
df_spots, _, _ = spots.get_dataframe()
```

---

## Project Structure

The repository separates the **distributed package** (shipped on PyPI and inside desktop installers) from **repository-only** resources (research notebooks, tests, CI, and packaging scripts).

```text
microlive/
├── microlive/                    # [DISTRIBUTED] Core package (PyPI & desktop installers)
│   ├── microscopy.py             # Main analysis engine
│   ├── imports.py                # Central import management
│   ├── ml_spot_detection.py      # ML-based spot detection
│   ├── gui/                      # Aurora PyQt5 GUI application
│   │   ├── app.py                # Main GUI window
│   │   ├── plots.py              # Correlation & colocalization plotting helpers
│   │   ├── metadata.py           # Atomic Metadata report writer
│   │   ├── styles.py             # Aurora palette, QSS stylesheet & icon cache
│   │   ├── ui_smoke.py           # Automated 12-tab offscreen UI smoke verifier
│   │   └── main.py               # CLI entry point (--version, --verify-runtime, --verify-ui)
│   ├── utils/                    # Utility modules
│   │   ├── device.py             # GPU detection (CUDA/MPS/CPU)
│   │   ├── frame_range.py        # Frame-range slicing helpers
│   │   ├── model_downloader.py   # Verified HTTPS ML model provisioning (truststore/certifi)
│   │   ├── resources.py          # Frozen-safe icon & model resource paths
│   │   └── runtime.py            # Bundle detection, Qt plugins & safe stdio helpers
│   ├── data/                     # Bundled CNN weights (508 KB) and app icons
│   └── pipelines/                # Analysis pipeline modules
├── .github/workflows/            # [REPO ONLY] CI verification & OIDC PyPI publishing
├── software_distribution/        # [REPO ONLY] PyInstaller specs, signing & Inno Setup scripts
├── tests/                        # [REPO ONLY] Automated pytest suite
├── simulations/                  # [REPO ONLY] Spot simulation & 9-check validation suite
├── docs/                         # [REPO ONLY] User guide, tutorial & API reference
├── modeling/                     # [REPO ONLY] TASEP, ML training & Cellpose FRAP model weights
├── notebooks/                    # [REPO ONLY] Example Jupyter notebooks & scripts
├── installation/                 # [REPO ONLY] Conda environment files (CPU & CUDA)
├── CITATION.cff                  # [REPO ONLY] Machine-readable citation metadata
├── pyproject.toml                # Package & build configuration
└── LICENSE                       # GPL v3 License
```

Local signing certificates, keys, `software_distribution/local_signing.env`, built installers (`*.dmg`, `*.exe`), checksums, build outputs, and experimental datasets are gitignored and never committed or bundled into PyPI packages.

---

## License

This project is licensed under the GNU General Public License v3 (GPLv3). See [LICENSE](LICENSE) for details.

---

## Citation

If you use MicroLive in your research, please cite:

> **Aguilera LU, Raymond WS, Sears RM, Nowling NL, Munsky B, Zhao N.** *MicroLive: An Image Processing Toolkit for Quantifying Live-cell Single-Molecule Microscopy.* Bioinformatics Advances, 2026; vbag095.
> DOI: [10.1093/bioadv/vbag095](https://doi.org/10.1093/bioadv/vbag095)

```bibtex
@article{aguilera2026microlive,
  title={MicroLive: An Image Processing Toolkit for Quantifying Live-cell Single-Molecule Microscopy},
  author={Aguilera, Luis U and Raymond, William S and Sears, Rhiannon M and Nowling, Nathan L and Munsky, Brian and Zhao, Ning},
  journal={Bioinformatics Advances},
  pages={vbag095},
  year={2026},
  doi={10.1093/bioadv/vbag095}
}
```

---

## Support

- **Documentation**: [User Guide](docs/user_guide.md) | [Tutorial](docs/tutorial.md) | [API Reference](docs/api_reference.md)
- **Issues & Contributions**: [GitHub](https://github.com/ningzhaoAnschutz/microlive/issues)
