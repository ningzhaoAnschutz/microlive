"""Session-scoped synthetic test fixtures shared across MicroLive test modules."""

from pathlib import Path

import numpy as np
import pytest
import tifffile


def write_synthetic_ome_tiff(path: Path, offset: int = 0) -> Path:
    """Write a small synthetic TCZYX OME-TIFF with µm/s calibration metadata."""
    data = np.zeros((4, 2, 2, 24, 32), dtype=np.uint16)  # TCZYX
    data[:, 0, :, 5:18, 7:23] = 100 + offset
    data[:, 1, :, 9:16, 12:20] = 500 + offset
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.1,
            "PhysicalSizeY": 0.1,
            "PhysicalSizeZ": 0.5,
            "TimeIncrement": 2.0,
            "Channel": {"Name": ["Green", "Magenta"]},
        },
    )
    return path


def write_unit_annotated_synthetic_ome_tiff(path: Path) -> Path:
    """Write a small synthetic TZYX OME-TIFF with explicit nm/ms unit annotations."""
    data = np.zeros((4, 1, 12, 16), dtype=np.uint16)  # TZYX
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TZYX",
            "PhysicalSizeX": 130.0,
            "PhysicalSizeXUnit": "nm",
            "PhysicalSizeY": 130.0,
            "PhysicalSizeYUnit": "nm",
            "PhysicalSizeZ": 500.0,
            "PhysicalSizeZUnit": "nm",
            "TimeIncrement": 500.0,
            "TimeIncrementUnit": "ms",
        },
    )
    return path


@pytest.fixture(scope="session")
def synthetic_ome_tiff_path(tmp_path_factory) -> Path:
    """Generate the shared synthetic TCZYX OME-TIFF once per pytest session."""
    return write_synthetic_ome_tiff(tmp_path_factory.mktemp("ome") / "movie.ome.tif")


@pytest.fixture(scope="session")
def synthetic_unit_ome_tiff_path(tmp_path_factory) -> Path:
    """Generate the shared synthetic nm/ms TZYX OME-TIFF once per pytest session."""
    return write_unit_annotated_synthetic_ome_tiff(
        tmp_path_factory.mktemp("ome_units") / "units.ome.tif"
    )
