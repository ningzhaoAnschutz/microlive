"""Resource file utilities for MicroLive.

Handles finding bundled data files like icons and ML models,
whether running from source, installed as a wheel, or frozen in a desktop bundle.
"""

import importlib.resources
from pathlib import Path
import sys

from .runtime import bundle_root, is_frozen_bundle


def get_package_data_dir():
    """Get the path to the package data directory.

    Returns:
        Path: Path to microlive/data directory.
    """
    if is_frozen_bundle():
        root = bundle_root()
        for candidate in (
            root / "microlive" / "data",
            Path(sys.executable).resolve().parent / "microlive" / "data",
            root / "Resources" / "microlive" / "data",
        ):
            if candidate.is_dir():
                return candidate

    try:
        # Python 3.9+ with importlib.resources.files
        return Path(importlib.resources.files("microlive.data"))
    except (TypeError, AttributeError):
        # Fallback for older Python or editable installs
        return Path(__file__).resolve().parent.parent / "data"


def get_icon_path(filename: str = "icon_micro.png"):
    """Get the path to a bundled icon file.

    Args:
        filename: Icon filename under ``microlive/data/icons``.

    Returns:
        Path or None: Path to the icon file, or None if not found.
    """
    icon_path = get_package_data_dir() / "icons" / filename
    if icon_path.exists():
        return icon_path

    return None


def get_aurora_app_icon_path():
    """Return Aurora's native Dock/window icon, with a safe PNG fallback."""
    if sys.platform == "darwin":
        native_icon = get_icon_path("icon_aurora_app.icns")
        if native_icon is not None:
            return native_icon
    if sys.platform == "win32":
        native_icon = get_icon_path("icon_aurora_app.ico")
        if native_icon is not None:
            return native_icon
    return get_icon_path("icon_aurora_app.png") or get_icon_path("icon_micro.png")


def get_model_path():
    """Get the path to the ML spot detection model.

    Returns:
        Path or None: Path to spot_detection_cnn.pth, or None if not found.
    """
    model_path = get_package_data_dir() / "models" / "spot_detection_cnn.pth"
    if model_path.exists():
        return model_path

    return None
