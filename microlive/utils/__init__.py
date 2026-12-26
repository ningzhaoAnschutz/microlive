"""Utility modules for MicroLive."""

from .resources import get_aurora_app_icon_path, get_icon_path, get_model_path
from .model_downloader import (
    get_frap_nuclei_model_path,
    cache_model,
    list_cached_models,
    MODEL_DIR,
)
from .frame_range import FrameRange, is_full_selection

_DEVICE_EXPORTS = {
    "get_device",
    "is_gpu_available",
    "is_mps_available",
    "get_device_info",
    "check_gpu_status",
}


def __getattr__(name: str):
    """Lazily import torch-backed device helpers so pure-stdlib utils stay lightweight."""
    if name in _DEVICE_EXPORTS:
        from . import device

        value = getattr(device, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "get_device",
    "is_gpu_available",
    "is_mps_available",
    "get_device_info",
    "check_gpu_status",
    "get_aurora_app_icon_path",
    "get_icon_path",
    "get_model_path",
    # Model downloader
    "get_frap_nuclei_model_path",
    "cache_model",
    "list_cached_models",
    "MODEL_DIR",
    # Frame range
    "FrameRange",
    "is_full_selection",
]
