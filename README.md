# MicroLive <img src="https://raw.githubusercontent.com/ningzhaoAnschutz/microlive/main/docs/icons/icon_micro.png" alt="Micro Logo" width="140" align="right" />

**Authors:** Luis U. Aguilera, William S. Raymond, Rhiannon M. Sears, Nathan L. Nowling, Brian Munsky, Ning Zhao

[![CI](https://github.com/ningzhaoAnschutz/microlive/actions/workflows/verify.yml/badge.svg)](https://github.com/ningzhaoAnschutz/microlive/actions/workflows/verify.yml) [![PyPI version](https://img.shields.io/pypi/v/microlive.svg)](https://pypi.org/project/microlive/) [![GitHub Release](https://img.shields.io/github/v/release/ningzhaoAnschutz/microlive)](https://github.com/ningzhaoAnschutz/microlive/releases) [![Documentation](https://img.shields.io/badge/docs-available-brightgreen.svg)](docs/user_guide.md) [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) [![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/)

## About

**MicroLive** is an end-to-end desktop and Python toolkit for live-cell microscopy image analysis and single-molecule quantification — from raw movie import through segmentation, tracking, colocalization, MSD, correlation, and export.

## Download

[![Download for macOS (Apple Silicon .dmg)](https://img.shields.io/badge/Download_for_macOS-Apple_Silicon_(.dmg)-000000?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ningzhaoAnschutz/microlive/releases/download/v1.1.0/MicroLive-1.1.0-macOS-arm64.dmg)
[![Download for Windows (64-bit .exe)](https://img.shields.io/badge/Download_for_Windows-64--bit_(.exe)-0078D4?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0wIDMuNDQ5TDkuNzUgMi4xdjkuNDUxSDBtMTAuOTQ5LTkuNjAyTDI0IDB2MTEuNEgxMC45NDlNMCAxMi42aDkuNzV2OS40NTFMMCAyMC42OTlNMTAuOTQ5IDEyLjZIMjRWMjRsLTEyLjktMS44MDEiLz48L3N2Zz4=)](https://github.com/ningzhaoAnschutz/microlive/releases/download/v1.1.0/MicroLive-1.1.0-Windows-x64-Setup.exe)
[![Install via PyPI](https://img.shields.io/badge/PyPI-pip_install_microlive-3775A9?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/microlive/)

*No Python or Conda required for desktop installers.* **macOS** (`arm64`) is Developer ID signed, Apple notarized, and includes built-in **MPS** GPU support. **Windows** (`x64`) uses **CPU** (for NVIDIA CUDA, see [Python / Conda](#python--conda-installation) below) and is currently unsigned. Browse [All Releases & SHA-256 Checksums](https://github.com/ningzhaoAnschutz/microlive/releases/latest).

<details>
<summary>Verify download checksums (SHA-256)</summary>

```bash
# macOS
shasum -a 256 -c MicroLive-1.1.0-macOS-arm64-SHA256SUMS.txt
```

```powershell
# Windows (PowerShell)
Get-FileHash .\MicroLive-1.1.0-Windows-x64-Setup.exe -Algorithm SHA256
```

</details>

[![MicroLive Demo Video](https://img.youtube.com/vi/GU1ct5go-AU/maxresdefault.jpg)](https://youtu.be/GU1ct5go-AU?si=wEJWUaSYgNGj-Pi3)

*Click the image above to watch the demo video on YouTube.*

---

## Features

- **Multi-format Image I/O:** Load `.lif`, `.czi`, `.tif`, and `.ome.tif` with metadata extraction and axis mapping.
- **Registration & Photobleaching:** Phase-correlation drift correction and global exponential decay correction from raw intensities.
- **Multi-cell Segmentation:** Cytosol and nucleus segmentation via Cellpose v3, watershed, manual ROI editor, or static (`YX`) / dynamic (`TYX`) mask import with reversible filters.
- **2D/3D Particle Tracking:** TrackPy (2D) and Big-FISH (3D) detection, automated upper-MAD thresholding (or fixed thresholds), cluster analysis, and movie-wide random controls.
- **Colocalization & Manual Verification:** CNN-based, distance-based, and non-destructive Visual/Distance verification with pooled and per-cell summaries.
- **MSD & Correlation:** Per-cell diffusion fitting, auto-/cross-correlation with curve fitting, and multi-cell plotting.
- **Visualization & Exports:** 2D/3D PSF viewer and PNG, TIFF, CSV, MP4/GIF exports with atomic metadata logging.
- **Cross-platform Aurora GUI:** High-DPI Dark/Light desktop interface for macOS and Windows 10/11, plus CLI checks (`--version`, `--verify-runtime`, `--verify-ui`).

---

## Documentation

**[User Guide](docs/user_guide.md)** · **[Tutorial](docs/tutorial.md)** · **[API Reference](docs/api_reference.md)** · **[Packaging & Release Guide](software_distribution/README.md)**

---

## Python / Conda Installation

Use `pip` for scripting, Jupyter notebooks, Linux, Intel macOS, or NVIDIA CUDA workstations:

```bash
conda create -n microlive python=3.10 -y
conda activate microlive
pip install microlive
microlive
```

**NVIDIA GPU (Windows / Linux):** install CUDA PyTorch before MicroLive, or use the provided Conda files:

```bash
conda create -n microlive python=3.10 -y && conda activate microlive
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install microlive
```

Pre-configured Conda files: `installation/microlive.yml` (macOS/CPU) and `installation/microlive_cuda.yml` (CUDA). Check GPU detection with:

```python
from microlive.utils.device import check_gpu_status
check_gpu_status()
```

<details>
<summary>Development & Testing</summary>

```bash
git clone --depth 1 https://github.com/ningzhaoAnschutz/microlive.git
cd microlive
conda create -n microlive python=3.10 -y && conda activate microlive
pip install -e ".[dev]"

QT_QPA_PLATFORM=offscreen pytest -q
python simulations/tests/run_test.py
```

</details>

<details>
<summary>Troubleshooting</summary>

If `pystackreg` fails to build (commonly on Python 3.12 with `ModuleNotFoundError: No module named 'numpy'`), pre-install NumPy or use Python 3.10:

```bash
pip install --upgrade pip setuptools wheel numpy
pip install microlive
```

</details>

---

## Quick Python API Example

```python
import microlive.microscopy as mi

reader = mi.ReadLif("experiment.lif")
list_images, list_names, *_ = reader.read()
image = list_images[0]  # (T, Z, Y, X, C)

masks = mi.Cellpose(image=image[0, 0, :, :, 0]).calculate_masks()
df_spots, _, _ = mi.SpotDetection(
    image=image[0],
    channels_spots=[0],
    channels_cytosol=[],
    channels_nucleus=[],
    masks_complete_cells=masks,
    yx_spot_size_in_px=5,
    threshold_for_spot_detection=100,
).get_dataframe()
```

---

## Project Structure

- **Distributed (`microlive/`):** core engine (`microscopy.py`), Aurora PyQt5 GUI (`gui/`), utilities (`utils/`), pipelines (`pipelines/`), and bundled CNN weights & icons (`data/`).
- **Repository-only:** `docs/`, `notebooks/`, `tests/`, `simulations/`, `modeling/`, `installation/`, `.github/workflows/`, `software_distribution/`, and `CITATION.cff`.

---

## Citation & License

Licensed under **GPLv3** — see [LICENSE](LICENSE). If you use MicroLive in your research, please cite:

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

**Support:** [User Guide](docs/user_guide.md) · [Tutorial](docs/tutorial.md) · [API Reference](docs/api_reference.md) · [GitHub Issues](https://github.com/ningzhaoAnschutz/microlive/issues)
