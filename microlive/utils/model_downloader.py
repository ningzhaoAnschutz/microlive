"""
Model download utilities for MicroLive.

This module provides functions to download and cache pretrained models from
the MicroLive GitHub repository. It follows the same patterns used by Cellpose
for robust model provisioning.

Models are downloaded on first use and cached locally in ~/.microlive/models/
to avoid repeated downloads.
"""

import os
import ssl
import json
import shutil
import hashlib
import tempfile
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import certifi
except ImportError:
    certifi = None

try:
    import truststore
except ImportError:
    truststore = None

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

# Base URL for raw GitHub content
_GITHUB_RAW_BASE = "https://raw.githubusercontent.com/ningzhaoAnschutz/microlive/main"

# Model URLs - Add new models here
MODEL_URLS = {
    "frap_nuclei": f"{_GITHUB_RAW_BASE}/modeling/cellpose_models/cellpose_models/FRAP_nuclei_model/models/cellpose_1728581750.581418",
}

# Pinned SHA-256 checksums for integrity verification of downloaded models
MODEL_SHA256 = {
    "frap_nuclei": "f6860161fb87208c4cf684a41abddb5a17d766060a4a1c0ac0a1d2fb411db2dc",
}

# Local cache directory (similar to Cellpose's ~/.cellpose/models/)
_MODEL_DIR_ENV = os.environ.get("MICROLIVE_LOCAL_MODELS_PATH")
_MODEL_DIR_DEFAULT = Path.home() / ".microlive" / "models"
MODEL_DIR = Path(_MODEL_DIR_ENV).expanduser() if _MODEL_DIR_ENV else _MODEL_DIR_DEFAULT


# =============================================================================
# Download Utilities (adapted from Cellpose)
# =============================================================================

def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file using streaming reads."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def download_url_to_file(
    url: str, dst: str, progress: bool = True, expected_sha256: str = None
) -> None:
    """
    Download object at the given HTTPS URL to a local path with optional SHA-256 check.

    Adapted from Cellpose/torch implementation for robustness.

    Args:
        url: HTTPS URL of the object to download.
        dst: Full path where object will be saved.
        progress: Whether to display a progress bar. Default: True.
        expected_sha256: Optional expected SHA-256 hex digest.

    Raises:
        ValueError: If URL scheme is not HTTPS or SHA-256 checksum does not match.
        HTTPError: If the server returns an error status.
        URLError: If the URL cannot be reached or TLS verification fails.
    """
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing insecure model download URL (HTTPS required): {url}")

    if tqdm is None:
        progress = False

    file_size = None

    # Always verify HTTPS certificates; prefer OS native trust store when available.
    if truststore is not None:
        ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    elif certifi is not None:
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    else:
        ssl_context = ssl.create_default_context()

    u = None
    try:
        u = urlopen(url, context=ssl_context, timeout=60)
    except URLError as e:
        raise URLError(f"Failed to connect securely to {url}: {e}")

    f = None
    tmp_path = None
    hasher = hashlib.sha256()
    try:
        meta = u.info()
        if hasattr(meta, "getheaders"):
            content_length = meta.getheaders("Content-Length")
        else:
            content_length = meta.get_all("Content-Length")

        if content_length is not None and len(content_length) > 0:
            file_size = int(content_length[0])

        # Save to temp file first, verify checksum, then atomically replace dst
        dst_path = Path(dst).expanduser()
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        f = tempfile.NamedTemporaryFile(delete=False, dir=dst_path.parent)
        tmp_path = Path(f.name)
        if tqdm is not None and progress:
            with tqdm(total=file_size, disable=not progress, unit="B",
                      unit_scale=True, unit_divisor=1024,
                      desc=f"Downloading {dst_path.name}") as pbar:
                while True:
                    buffer = u.read(8192)
                    if len(buffer) == 0:
                        break
                    f.write(buffer)
                    hasher.update(buffer)
                    pbar.update(len(buffer))
        else:
            while True:
                buffer = u.read(8192)
                if len(buffer) == 0:
                    break
                f.write(buffer)
                hasher.update(buffer)

        f.close()
        actual_sha256 = hasher.hexdigest()
        if expected_sha256 is not None:
            if actual_sha256.lower() != expected_sha256.lower():
                tmp_path.unlink(missing_ok=True)
                tmp_path = None
                raise ValueError(
                    f"SHA-256 checksum mismatch for {url}: "
                    f"expected {expected_sha256}, got {actual_sha256}"
                )
        tmp_path.replace(dst_path)
        tmp_path = None
        # Write durable provenance sidecar atomically alongside verified weights
        prov_path = Path(f"{dst_path}.provenance.json")
        prov_tmp = Path(f"{prov_path}.tmp")
        prov_record = {
            "url": url,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": actual_sha256,
            "expected_sha256": expected_sha256,
        }
        try:
            prov_tmp.write_text(json.dumps(prov_record, indent=2), encoding="utf-8")
            prov_tmp.replace(prov_path)
        finally:
            if prov_tmp.exists():
                prov_tmp.unlink(missing_ok=True)
        logger.info(f"Successfully downloaded model to {dst_path}")

    except (ValueError, URLError, HTTPError):
        raise
    except Exception as e:
        raise RuntimeError(f"Download failed: {e}")
    finally:
        if f is not None and not f.closed:
            try:
                f.close()
            except Exception:
                pass
        if u is not None:
            try:
                u.close()
            except Exception:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


# =============================================================================
# Model Cache Functions
# =============================================================================

def get_cached_model_path(model_name: str) -> Path:
    """
    Get the local cache path for a model.
    
    Args:
        model_name: Name of the model (e.g., "frap_nuclei").
        
    Returns:
        Path to the cached model file.
    """
    return MODEL_DIR / model_name


def is_model_cached(model_name: str) -> bool:
    """
    Check if a model is already cached locally.
    
    Args:
        model_name: Name of the model.
        
    Returns:
        True if the model exists locally, False otherwise.
    """
    return get_cached_model_path(model_name).exists()


def cache_model(model_name: str, force_download: bool = False) -> str:
    """
    Ensure a model is cached locally, downloading if necessary.
    
    This function follows the Cellpose pattern:
    1. Check if model exists in local cache
    2. If not (or force_download=True), download from GitHub
    3. Return the local path
    
    Args:
        model_name: Name of the model (must be in MODEL_URLS).
        force_download: If True, re-download even if cached.
        
    Returns:
        String path to the cached model file.
        
    Raises:
        ValueError: If model_name is not recognized.
        RuntimeError: If download fails.
    """
    if model_name not in MODEL_URLS:
        available = ", ".join(MODEL_URLS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cached_file = get_cached_model_path(model_name)
    
    expected_hash = MODEL_SHA256.get(model_name)
    if not expected_hash:
        raise ValueError(f"Missing pinned SHA-256 digest for model '{model_name}'.")

    if (
        not cached_file.exists()
        or force_download
        or not verify_model_integrity(model_name)
    ):
        url = MODEL_URLS[model_name]
        logger.info(f"Downloading model '{model_name}' from {url}")
        print(f"Downloading MicroLive model '{model_name}' (first time only)...")

        try:
            download_url_to_file(
                url,
                str(cached_file),
                progress=True,
                expected_sha256=expected_hash,
            )
        except (HTTPError, URLError) as e:
            raise RuntimeError(
                f"Failed to download model '{model_name}' from GitHub. "
                f"Error: {e}\n\n"
                f"If this persists, you can manually download from:\n"
                f"  {url}\n"
                f"And place it at:\n"
                f"  {cached_file}"
            )
    else:
        logger.debug(f"Model '{model_name}' already cached at {cached_file}")
    
    return str(cached_file)


# =============================================================================
# Convenience Functions for Specific Models
# =============================================================================

def get_frap_nuclei_model_path() -> str:
    """
    Get the path to the FRAP nuclei segmentation model.
    
    Downloads the model from GitHub if not already cached locally.
    The model is stored in ~/.microlive/models/frap_nuclei
    
    Returns:
        String path to the FRAP nuclei model file.
        
    Example:
        >>> from microlive.utils.model_downloader import get_frap_nuclei_model_path
        >>> model_path = get_frap_nuclei_model_path()
        >>> # Use with Cellpose
        >>> from cellpose import models
        >>> model = models.CellposeModel(pretrained_model=model_path)
    """
    return cache_model("frap_nuclei")


# =============================================================================
# Verification and Diagnostics
# =============================================================================

def verify_model_integrity(model_name: str) -> bool:
    """
    Verify that a cached model file exists, has valid size, and matches pinned SHA-256.

    Args:
        model_name: Name of the model to verify.

    Returns:
        True if the model file exists and passes size/checksum checks.
    """
    model_path = get_cached_model_path(model_name)
    if not model_path.exists():
        return False

    # Check file size (should be > 1MB for a real model)
    size_bytes = model_path.stat().st_size
    if size_bytes < 1_000_000:
        logger.warning(f"Model file seems too small ({size_bytes} bytes): {model_path}")
        return False

    expected = MODEL_SHA256.get(model_name)
    if expected is not None:
        actual = _compute_sha256(model_path)
        if actual.lower() != expected.lower():
            logger.warning(
                f"Model SHA-256 mismatch for '{model_name}': expected {expected}, got {actual}"
            )
            return False

    return True


def list_cached_models() -> dict:
    """
    List all cached models and their status.
    
    Returns:
        Dictionary mapping model names to their cache status and size.
    """
    result = {}
    for name in MODEL_URLS:
        path = get_cached_model_path(name)
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            result[name] = {"cached": True, "size_mb": round(size_mb, 2), "path": str(path)}
        else:
            result[name] = {"cached": False, "size_mb": 0, "path": str(path)}
    return result


def clear_model_cache(model_name: str = None) -> None:
    """
    Clear cached models.
    
    Args:
        model_name: Specific model to clear, or None to clear all.
    """
    if model_name:
        path = get_cached_model_path(model_name)
        if path.exists():
            path.unlink()
            logger.info(f"Cleared cached model: {model_name}")
        prov_path = Path(f"{path}.provenance.json")
        if prov_path.exists():
            prov_path.unlink()
    else:
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR)
            logger.info(f"Cleared all cached models from {MODEL_DIR}")
