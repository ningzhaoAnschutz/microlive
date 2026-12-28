"""Console and desktop entry point for the MicroLive Aurora application."""

import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys

from microlive import __version__
from microlive.utils.runtime import (
    configure_frozen_qt_plugins,
    configure_safe_stdio,
    is_frozen_bundle,
)


_REQUIRED_ICONS = (
    "icon_aurora_app.icns",
    "icon_aurora_app.ico",
    "icon_aurora_app.png",
    "icon_gui.png",
    "icon_micro.png",
)


def _run_runtime_verification(report_path: str | None = None) -> int:
    """Verify bundled runtime imports, bioio entry points, Qt plugins, and assets."""
    plugin_dir = configure_frozen_qt_plugins()
    errors: list[str] = []

    if sys.platform == "win32":
        try:
            import PyQt5  # noqa: F401
        except Exception as exc:
            errors.append(f"PyQt5 import failed: {exc}")

    device_type = "unknown"
    try:
        import torch  # noqa: F401
        from microlive.utils.device import get_device_info

        device_type = str(get_device_info().get("type", "unknown"))
    except Exception as exc:
        errors.append(f"torch/device check failed: {exc}")

    for mod_name in ("cellpose", "bigfish", "trackpy", "cv2", "pystackreg", "tifffile", "imagecodecs"):
        try:
            __import__(mod_name)
        except Exception as exc:
            errors.append(f"Module {mod_name!r} import failed: {exc}")

    bioio_readers: list[str] = []
    ome_types_lif_ready = False
    try:
        import bioio  # noqa: F401
        import bioio_czi
        import bioio_lif  # noqa: F401
        import ome_types.model.ome  # noqa: F401

        eps = importlib.metadata.entry_points()
        if hasattr(eps, "select"):
            selected = list(eps.select(group="bioio.readers"))
        else:
            selected = list(eps.get("bioio.readers", ()))
        bioio_readers = sorted({ep.name for ep in selected})
        for required_reader in ("bioio-lif", "bioio-czi"):
            if required_reader not in bioio_readers:
                errors.append(f"Missing bioio entry point {required_reader!r} (found: {bioio_readers})")
        czi_xslt = Path(bioio_czi.__file__).parent / "czi-to-ome-xslt" / "xslt" / "czi-to-ome.xsl"
        if not czi_xslt.is_file():
            errors.append(f"Missing bioio-czi XSLT stylesheet: {czi_xslt}")
        else:
            ome_types_lif_ready = True
    except Exception as exc:
        errors.append(f"bioio/ome_types check failed: {exc}")

    truststore_ok = False
    try:
        import truststore

        truststore_ok = hasattr(truststore, "SSLContext")
        if not truststore_ok:
            errors.append("truststore.SSLContext is unavailable")
    except Exception as exc:
        errors.append(f"truststore import failed: {exc}")

    qt_platforms_present = bool(plugin_dir is not None and (plugin_dir / "platforms").is_dir())
    if not qt_platforms_present:
        errors.append(f"Qt platforms plugin directory missing (plugin_dir={plugin_dir})")

    from microlive.utils.resources import get_icon_path, get_model_path

    model_path = get_model_path()
    cnn_model_exists = bool(model_path is not None and model_path.is_file() and model_path.stat().st_size > 100_000)
    if not cnn_model_exists:
        errors.append(f"Bundled CNN model missing or too small: {model_path}")

    missing_icons = [
        name for name in _REQUIRED_ICONS
        if (icon := get_icon_path(name)) is None or not icon.is_file()
    ]
    if missing_icons:
        errors.append(f"Missing bundled icon files: {missing_icons}")

    gui_import_ok = False
    try:
        from microlive.gui.app import GUI  # noqa: F401

        gui_import_ok = True
    except Exception as exc:
        errors.append(f"GUI import failed: {exc}")

    payload = {
        "ok": len(errors) == 0,
        "version": __version__,
        "frozen": is_frozen_bundle(),
        "platform": sys.platform,
        "device_type": device_type,
        "bioio_readers": bioio_readers,
        "ome_types_lif_ready": ome_types_lif_ready,
        "truststore": truststore_ok,
        "qt_plugins_dir": str(plugin_dir) if plugin_dir is not None else "",
        "qt_platforms_present": qt_platforms_present,
        "cnn_model_exists": cnn_model_exists,
        "icons_present": len(missing_icons) == 0,
        "gui_import_ok": gui_import_ok,
        "errors": errors,
    }
    encoded = json.dumps(payload, indent=2)
    if report_path:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded, encoding="utf-8")
    print(encoded, flush=True)
    return 0 if payload["ok"] else 1


def main() -> int:
    """Launch MicroLive Aurora or execute built-in diagnostic commands."""
    if "--multiprocessing-fork" in sys.argv:
        os.environ["MPLBACKEND"] = "Agg"
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    multiprocessing.freeze_support()
    configure_safe_stdio()

    args = sys.argv[1:]
    if args == ["--version"]:
        print(f"microlive {__version__}", flush=True)
        return 0

    if len(args) in (1, 2) and args[0] == "--verify-runtime":
        return _run_runtime_verification(args[1] if len(args) == 2 else None)

    if len(args) in (1, 2, 3) and args[0] == "--verify-ui":
        configure_frozen_qt_plugins()
        from microlive.gui.ui_smoke import run_ui_smoke_verification

        shots_dir = Path(args[1]) if len(args) >= 2 and args[1] else None
        report_path = Path(args[2]) if len(args) == 3 and args[2] else None
        return run_ui_smoke_verification(shots_dir, report_path)

    if len(args) >= 1 and args[0] == "--verify-e2e":
        configure_frozen_qt_plugins()
        from microlive.gui.e2e_verify import main_from_cli

        return main_from_cli(args[1:])

    configure_frozen_qt_plugins()
    from microlive.gui.app import main as launch_aurora

    return int(launch_aurora() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
