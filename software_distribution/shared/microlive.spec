# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller --onedir spec for MicroLive desktop installers."""

import os
from pathlib import Path
import re
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)


SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parents[1]
ENTRY_SCRIPT = str(REPO_ROOT / "microlive" / "gui" / "main.py")

init_text = (REPO_ROOT / "microlive" / "__init__.py").read_text(encoding="utf-8")
ver_match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
if not ver_match:
    raise RuntimeError("Could not read __version__ from microlive/__init__.py")
APP_VERSION = ver_match.group(1)
num_parts = [int(p) for p in re.findall(r"\d+", APP_VERSION)[:3]]
while len(num_parts) < 3:
    num_parts.append(0)
NUMERIC_VERSION = ".".join(str(p) for p in num_parts)

MACOS_MIN_VERSION = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0")

# Bundled runtime data files (CNN weights, all 5 icons, GPLv3 LICENSE)
datas = [
    (
        str(REPO_ROOT / "microlive" / "data" / "models" / "spot_detection_cnn.pth"),
        "microlive/data/models",
    ),
    (
        str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_aurora_app.icns"),
        "microlive/data/icons",
    ),
    (
        str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_aurora_app.ico"),
        "microlive/data/icons",
    ),
    (
        str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_aurora_app.png"),
        "microlive/data/icons",
    ),
    (
        str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_gui.png"),
        "microlive/data/icons",
    ),
    (
        str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_micro.png"),
        "microlive/data/icons",
    ),
    (str(REPO_ROOT / "LICENSE"), "."),
]

# Entry-point & version metadata required at runtime (especially bioio plugins)
for dist_name in (
    "microlive",
    "bioio",
    "bioio-base",
    "bioio-lif",
    "bioio-czi",
    "aicspylibczi",
    "cellpose",
    "big-fish",
    "trackpy",
    "tifffile",
    "imagecodecs",
    "scikit-image",
    "torch",
    "truststore",
    "PyQt5",
    "pystackreg",
    "ome-types",
    "xsdata",
    "pydantic",
):
    try:
        datas.extend(copy_metadata(dist_name))
    except Exception:
        pass

for pkg_with_data in ("bioio", "bioio_lif", "bioio_czi", "cellpose", "bigfish", "matplotlib", "tzdata"):
    try:
        datas.extend(collect_data_files(pkg_with_data))
    except Exception:
        pass

hiddenimports = [
    "microlive.gui.app",
    "microlive.gui.plots",
    "microlive.gui.metadata",
    "microlive.gui.styles",
    "microlive.gui.ui_smoke",
    "microlive.utils.runtime",
    "microlive.utils.resources",
    "microlive.utils.device",
    "microlive.utils.frame_range",
    "microlive.utils.model_downloader",
    "bioio_lif",
    "bioio_czi",
    "aicspylibczi",
    "readlif",
    "roifile",
    "pystackreg",
    "truststore",
    "matplotlib.backends.backend_qt5agg",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._typedefs",
    "sklearn.neighbors._partition_nodes",
    "scipy.special.cython_special",
    "scipy.spatial.transform._rotation_groups",
]
for dyn_pkg in ("imagecodecs", "bioio_lif", "bioio_czi", "xsdata_pydantic_basemodel", "ome_types"):
    try:
        hiddenimports.extend(collect_submodules(dyn_pkg))
    except Exception:
        pass

excludes = [
    "microlive.gui.security_app",
    "tkinter",
    "_tkinter",
    "PySide6",
    "PyQt6",
    "shiboken6",
    "vispy",
    "pytest",
    "_pytest",
    "IPython",
    "jupyter",
    "ipywidgets",
    "notebook",
    "statsmodels",
    "Bio",
    "dna_features_viewer",
    "snapgene_reader",
    "openpyxl",
    "brokenaxes",
    "joypy",
    "tasep_models",
    "distributed",
    "fpdf",
    "torch.utils.tensorboard",
    "tensorboard",
]

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Guard against any private/repo-only files slipping into datas
forbidden_substrs = (
    "security_app.py",
    "micro_mac.command",
    "micro_windows.bat",
    ".DS_Store",
)
a.datas = [
    entry for entry in a.datas
    if not any(bad in str(entry[0]) or bad in str(entry[1]) for bad in forbidden_substrs)
]

pyz = PYZ(a.pure)

if sys.platform == "darwin":
    icon_path = str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_aurora_app.icns")
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="MicroLive",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch="arm64",
        icon=icon_path,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="MicroLive",
    )
    app = BUNDLE(
        coll,
        name="MicroLive.app",
        icon=icon_path,
        bundle_identifier="io.github.ningzhaoanschutz.microlive",
        version=APP_VERSION,
        info_plist={
            "CFBundleName": "MicroLive",
            "CFBundleDisplayName": "MicroLive",
            "CFBundleIdentifier": "io.github.ningzhaoanschutz.microlive",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": NUMERIC_VERSION,
            "CFBundleExecutable": "MicroLive",
            "LSMinimumSystemVersion": MACOS_MIN_VERSION,
            "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "Copyright (c) 2026 MicroLive Authors (GPL-3.0-or-later).",
        },
    )
else:
    icon_path = str(REPO_ROOT / "microlive" / "data" / "icons" / "icon_aurora_app.ico")
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="MicroLive",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_path,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="MicroLive",
    )
