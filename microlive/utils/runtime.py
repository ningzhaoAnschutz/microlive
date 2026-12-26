"""Runtime environment helpers shared across frozen desktop bundles and source checkouts."""

import os
from pathlib import Path
import sys


def is_frozen_bundle() -> bool:
    """Return True when running inside a PyInstaller or Nuitka frozen bundle."""
    return bool(getattr(sys, "frozen", False)) or "__compiled__" in globals()


def bundle_root() -> Path:
    """Return the root directory containing bundled data and runtime packages."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    if is_frozen_bundle():
        executable = Path(sys.executable).resolve()
        if sys.platform == "darwin":
            return executable.parents[1]
        return executable.parent
    return Path(__file__).resolve().parents[2]


def configure_safe_stdio() -> None:
    """Ensure stdout/stderr exist and tolerate Unicode on windowed/frozen builds."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
            except OSError:
                pass
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, OSError, ValueError):
                pass


def configure_frozen_qt_plugins() -> Path | None:
    """Point Qt at the bundled PyQt5 plugin tree before Qt/cv2 initialize."""
    candidates = []
    if is_frozen_bundle():
        root = bundle_root()
        candidates.extend([
            root / "PyQt5" / "Qt5" / "plugins",
            root / "PyQt5" / "Qt" / "plugins",
            Path(sys.executable).resolve().parent / "PyQt5" / "Qt5" / "plugins",
        ])
    else:
        try:
            import PyQt5
        except ImportError:
            return None
        pyqt_dir = Path(PyQt5.__file__).resolve().parent
        candidates.extend([
            pyqt_dir / "Qt5" / "plugins",
            pyqt_dir / "Qt" / "plugins",
        ])

    plugin_dir = next((p for p in candidates if p.is_dir()), None)
    if plugin_dir is None:
        return None

    if is_frozen_bundle():
        os.environ["QT_PLUGIN_PATH"] = str(plugin_dir)
    elif not os.environ.get("QT_PLUGIN_PATH") and not os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        os.environ["QT_PLUGIN_PATH"] = str(plugin_dir)
    return plugin_dir
