"""Aurora theme palette, QSS stylesheet, and DPI/metric helpers."""

import os
import sys
import tempfile
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPalette


def _aurora_font_size(size):
    """Return a consistent logical pixel font size across macOS, Windows, and Linux.

    Using ``pt`` on Windows inflates fonts by 96/72 (+33%) relative to macOS ``px``
    sizing. Device-independent ``px`` keeps cross-platform proportions aligned while
    Qt scales the whole UI smoothly for 125%, 150%, and 200% displays.
    """
    if sys.platform == "win32" and size <= 12:
        return f"{size + 1}px"
    return f"{size}px"


def _aurora_metric(default, windows):
    """Use roomier logical geometry for Aurora's Windows-only compact UI."""
    return windows if sys.platform == "win32" else default


_AURORA_QSS_ICON_CACHE = {}


def _ensure_aurora_qss_icons(dark: bool) -> dict:
    """Create tiny cached SVG icons for Qt QSS combo/spinbox/checkbox indicators."""
    key = "dark" if dark else "light"
    cached = _AURORA_QSS_ICON_CACHE.get(key)
    if cached and all(Path(p).exists() for p in cached.values()):
        return cached
    stroke = "#c8ccd6" if dark else "#4a4f5c"
    dir_name = f"microlive_aurora_icons_{os.getuid()}" if hasattr(os, "getuid") else "microlive_aurora_icons"
    icon_dir = Path(tempfile.gettempdir()) / dir_name
    if icon_dir.is_symlink():
        icon_dir = Path(tempfile.mkdtemp(prefix="microlive_aurora_icons_"))
    icon_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "chmod") and hasattr(os, "getuid"):
        try:
            os.chmod(icon_dir, 0o700)
        except OSError:
            pass
    specs = {
        "chevron_down": (
            f"chevron_down_{key}.svg",
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12">'
            f'<path d="M2.5 4.25L6 7.75L9.5 4.25" fill="none" stroke="{stroke}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        "spin_up": (
            f"spin_up_{key}.svg",
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 6">'
            f'<path d="M1.8 4.8L5 1.6L8.2 4.8" fill="none" stroke="{stroke}" '
            f'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        "spin_down": (
            f"spin_down_{key}.svg",
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 6">'
            f'<path d="M1.8 1.2L5 4.4L8.2 1.2" fill="none" stroke="{stroke}" '
            f'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
        "check_white": (
            "check_white.svg",
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12">'
            '<path d="M2.3 6.2L4.9 8.8L9.7 3.2" fill="none" stroke="#ffffff" '
            'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        ),
    }
    paths = {}
    for name, (filename, svg) in specs.items():
        path = icon_dir / filename
        if path.is_symlink():
            icon_dir = Path(tempfile.mkdtemp(prefix="microlive_aurora_icons_"))
            path = icon_dir / filename
        if not path.exists() or path.read_text(encoding="utf-8") != svg:
            path.write_text(svg, encoding="utf-8")
        paths[name] = path.as_posix()
    _AURORA_QSS_ICON_CACHE[key] = paths
    return paths


def build_aurora_palette(use_dark_theme: bool) -> QPalette:
    """Build Aurora's dark or light QPalette."""
    palette = QPalette()
    if use_dark_theme:
        palette.setColor(QPalette.Window, QColor("#15161b"))
        palette.setColor(QPalette.WindowText, QColor("#f3f4f7"))
        palette.setColor(QPalette.Base, QColor("#191b21"))
        palette.setColor(QPalette.AlternateBase, QColor("#1c1d24"))
        palette.setColor(QPalette.Text, QColor("#f3f4f7"))
        palette.setColor(QPalette.Button, QColor("#24262f"))
        palette.setColor(QPalette.ButtonText, QColor("#f3f4f7"))
        palette.setColor(QPalette.Highlight, QColor("#9b8cff"))
        palette.setColor(QPalette.HighlightedText, Qt.white)
    else:
        palette.setColor(QPalette.Window, QColor("#f2f2f5"))
        palette.setColor(QPalette.WindowText, QColor("#22242b"))
        palette.setColor(QPalette.Base, QColor("#ffffff"))
        palette.setColor(QPalette.AlternateBase, QColor("#fbfbfd"))
        palette.setColor(QPalette.Text, QColor("#22242b"))
        palette.setColor(QPalette.Button, QColor("#ffffff"))
        palette.setColor(QPalette.ButtonText, QColor("#22242b"))
        palette.setColor(QPalette.Highlight, QColor("#7162db"))
        palette.setColor(QPalette.HighlightedText, Qt.white)
    return palette


def build_aurora_stylesheet(dark: bool) -> str:
    """Return Aurora's base neutral graphite and violet QSS stylesheet."""
    base_font = _aurora_font_size(11)
    small_font = _aurora_font_size(10)
    tiny_font = _aurora_font_size(9)
    icons = _ensure_aurora_qss_icons(dark)
    if dark:
        c = {
            "base": "#15161b", "surface": "#1c1d24", "raised": "#24262f",
            "field": "#191b21", "border": "#343741", "border_hi": "#505461",
            "text": "#f3f4f7", "muted": "#a9adb8", "faint": "#777c89",
            "accent": "#9b8cff", "accent_hover": "#b3a8ff", "accent_soft": "#302c50",
            "blue": "#7188ff", "blue_hover": "#8fa1ff", "selection": "#2b3040",
            "danger": "#aeb9d8", "danger_soft": "#292d3b", "disabled": "#686d78",
            "ws_green": "#39ff88", "ws_border": "#00aa55", "teal": "#00d4aa",
        }
    else:
        c = {
            "base": "#f2f2f5", "surface": "#fbfbfd", "raised": "#ffffff",
            "field": "#ffffff", "border": "#d8d9e0", "border_hi": "#b8bac6",
            "text": "#22242b", "muted": "#626775", "faint": "#9296a3",
            "accent": "#7162db", "accent_hover": "#5e50c7", "accent_soft": "#ebe9ff",
            "blue": "#4c69df", "blue_hover": "#3d58c1", "selection": "#edeef6",
            "danger": "#6478a7", "danger_soft": "#edf0f7", "disabled": "#a7aab5",
            "ws_green": "#157347", "ws_border": "#198754", "teal": "#00796b",
        }
    return f"""
        QMainWindow, QWidget {{ background: {c['base']}; color: {c['text']}; font-size: {base_font}; }}
        QLabel, QCheckBox, QRadioButton, QWidget#transparentContainer {{ background: transparent; }}
        QListWidget#trackedChannelsList {{ background: {c['field']}; color: {c['teal']}; border: 1px solid {c['border']}; border-radius: 5px; font-size: {small_font}; }}
        QLabel#watershedInstructions {{ background: {c['raised']}; color: {c['muted']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 6px 8px; font-size: {small_font}; }}
        QFrame#regInstructionsFrame, QFrame#manualInstructionsFrame {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 6px 8px; }}
        QLabel#regWorkflowLabel, QLabel#manualInstructionsLabel {{ color: {c['muted']}; font-size: {small_font}; }}
        QLabel#trajectoryStatsLabel {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 6px; font-family: monospace; font-size: {small_font}; }}
        QGroupBox#watershedThresholdGroup {{ background: {c['surface']}; color: {c['ws_green']}; border: 2px solid {c['ws_border']}; border-radius: 6px; margin-top: 8px; padding-top: 8px; font-weight: bold; font-size: {base_font}; }}
        QGroupBox#watershedThresholdGroup::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; color: {c['ws_green']}; }}
        QSlider#watershedThresholdSlider::groove:horizontal {{ border: 1px solid {c['border_hi']}; height: 8px; background: {c['raised']}; border-radius: 4px; }}
        QSlider#watershedThresholdSlider::handle:horizontal {{ background: {c['ws_green']}; border: 2px solid {c['ws_border']}; width: 18px; height: 18px; margin: -6px 0; border-radius: 9px; }}
        QSlider#watershedThresholdSlider::sub-page:horizontal {{ background: {c['ws_border']}; border-radius: 4px; }}
        QSlider#trackingThresholdSlider::groove:horizontal {{ border: 1px solid {c['border_hi']}; height: 6px; background: {c['raised']}; border-radius: 3px; }}
        QSlider#trackingThresholdSlider::handle:horizontal {{ background: {c['teal']}; border: 2px solid {c['teal']}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
        QSlider#trackingThresholdSlider::sub-page:horizontal {{ background: {c['teal']}; border-radius: 3px; }}
        QFrame#auroraHeader {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
        QLabel#auroraLogo {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 6px; }}
        QFrame#auroraDivider {{ color: {c['border_hi']}; }}
        QWidget#auroraNavigation {{ background: transparent; }}
        QToolButton#auroraTab {{ background: transparent; color: {c['muted']}; border: none; border-bottom: 3px solid transparent; border-radius: 5px; padding: 8px 4px 6px; font-size: {small_font}; font-weight: 600; }}
        QToolButton#auroraTab:hover:!checked {{ background: {c['raised']}; color: {c['text']}; }}
        QToolButton#auroraTab:checked {{ color: {c['accent']}; border-bottom-color: {c['accent']}; background: {c['accent_soft']}; }}
        QCheckBox#themeToggle {{ color: {c['muted']}; spacing: 5px; padding-right: 6px; min-width: 68px; font-size: {small_font}; font-weight: 600; }}
        QCheckBox#themeToggle::indicator {{ width: 28px; height: 16px; border: 1px solid {c['border_hi']}; border-radius: 8px; background: {c['raised']}; image: none; }}
        QCheckBox#themeToggle::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: none; }}
        QLabel#trackingModeLabel {{ color: {c['muted']}; font-size: {small_font}; font-weight: 600; }}
        QCheckBox#trackingModeToggle {{ color: {c['text']}; spacing: 6px; min-width: 68px; font-size: {small_font}; font-weight: 700; }}
        QCheckBox#trackingModeToggle::indicator {{ width: 44px; height: 22px; border: 1px solid {c['border_hi']}; border-radius: 11px; background: {c['raised']}; image: none; }}
        QCheckBox#trackingModeToggle::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: none; }}
        QGroupBox#trackingSourceGroup,
        QGroupBox#trackingThresholdGroup,
        QGroupBox#trackingActionGroup,
        QGroupBox#trackingParametersGroup {{ margin-top: 4px; padding: 4px 8px 6px; }}

        QTabWidget::pane {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 8px; top: -1px; }}
        QTabBar::tab {{ background: transparent; color: {c['muted']}; border: none; border-bottom: 2px solid transparent; padding: 8px 11px 7px; font-weight: 600; }}
        QTabBar::tab:selected {{ color: {c['accent']}; border-bottom-color: {c['accent']}; }}
        QTabBar::tab:hover:!selected {{ color: {c['text']}; background: {c['raised']}; }}

        QGroupBox {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 8px; margin-top: 12px; padding: 10px 8px 8px; font-weight: 700; }}
        QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 5px; color: {c['muted']}; }}
        QGroupBox#frameRangeGroup {{ margin-top: 8px; padding: 5px 6px 4px; }}
        QGroupBox#frameRangeGroup::title {{ left: 8px; color: {c['faint']}; }}
        QLabel#frameRangeMeta, QLabel#frameRangeSummary {{ color: {c['muted']}; font-size: {small_font}; }}
        QLabel#frameRangeStatus {{ color: {c['faint']}; font-size: {tiny_font}; }}

        QPushButton {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border_hi']}; border-radius: 6px; padding: 6px 11px; min-height: 18px; font-weight: 600; }}
        QPushButton:hover {{ background: {c['selection']}; border-color: {c['accent']}; }}
        QPushButton:pressed {{ padding-top: 7px; padding-bottom: 5px; }}
        QPushButton:checked {{ background: {c['accent_soft']}; color: {c['accent']}; border-color: {c['accent']}; }}
        QPushButton[buttonRole="primary"] {{ background: {c['accent']}; color: #ffffff; border-color: {c['accent']}; }}
        QPushButton[buttonRole="primary"]:hover {{ background: {c['accent_hover']}; border-color: {c['accent_hover']}; }}
        QPushButton[buttonRole="export"] {{ background: transparent; color: {c['blue']}; border-color: {c['blue']}; }}
        QPushButton[buttonRole="export"]:hover {{ color: {c['blue_hover']}; border-color: {c['blue_hover']}; background: {c['selection']}; }}
        QPushButton[buttonRole="danger"] {{ background: {c['danger_soft']}; color: {c['danger']}; border-color: {c['danger']}; }}
        QPushButton:disabled {{ background: {c['raised']}; color: {c['disabled']}; border-color: {c['border']}; }}

        QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QAbstractSpinBox {{ background: {c['field']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: 5px; padding: 5px 7px; selection-background-color: {c['selection']}; }}
        QComboBox, QAbstractSpinBox {{ padding-right: 20px; }}
        QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: {c['border_hi']}; }}
        QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{ border-color: {c['accent']}; }}
        QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{ color: {c['disabled']}; background: {c['surface']}; border-color: {c['border']}; }}
        QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; border: none; width: 20px; }}
        QComboBox::down-arrow {{ image: url("{icons['chevron_down']}"); width: 10px; height: 10px; }}
        QAbstractSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 18px; border: none; border-left: 1px solid {c['border']}; border-top-right-radius: 4px; background: transparent; }}
        QAbstractSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 18px; border: none; border-left: 1px solid {c['border']}; border-bottom-right-radius: 4px; background: transparent; }}
        QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {c['selection']}; }}
        QAbstractSpinBox::up-arrow {{ image: url("{icons['spin_up']}"); width: 8px; height: 5px; }}
        QAbstractSpinBox::down-arrow {{ image: url("{icons['spin_down']}"); width: 8px; height: 5px; }}

        QTreeWidget, QListWidget, QTableWidget {{ background: {c['field']}; alternate-background-color: {c['surface']}; border: 1px solid {c['border']}; border-radius: 6px; gridline-color: {c['border']}; outline: none; }}
        QTreeWidget::item, QListWidget::item, QTableWidget::item {{ padding: 5px; }}
        QTreeWidget::item:hover, QListWidget::item:hover {{ background: {c['raised']}; }}
        QTreeWidget::item:selected, QListWidget::item:selected, QTableWidget::item:selected {{ background: {c['selection']}; color: {c['text']}; }}
        QHeaderView::section {{ background: {c['raised']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']}; padding: 6px; font-weight: 700; }}

        QSlider::groove:horizontal {{ height: 4px; background: {c['border']}; border-radius: 2px; }}
        QSlider::sub-page:horizontal {{ background: {c['accent']}; border-radius: 2px; }}
        QSlider::handle:horizontal {{ background: {c['raised']}; border: 2px solid {c['accent']}; width: 13px; margin: -6px 0; border-radius: 7px; }}
        QSlider::groove:horizontal:disabled {{ background: {c['border']}; }}
        QSlider::sub-page:horizontal:disabled {{ background: {c['disabled']}; }}
        QSlider::handle:horizontal:disabled {{ background: {c['surface']}; border: 2px solid {c['disabled']}; }}
        QSlider::groove:vertical {{ width: 4px; background: {c['border']}; border-radius: 2px; }}
        QSlider::handle:vertical {{ background: {c['raised']}; border: 2px solid {c['accent']}; height: 13px; margin: 0 -6px; border-radius: 7px; }}
        QLabel:disabled {{ color: {c['disabled']}; }}

        QCheckBox, QRadioButton {{ color: {c['muted']}; spacing: 6px; }}
        QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid {c['border_hi']}; background: {c['field']}; }}
        QCheckBox::indicator {{ border-radius: 4px; }}
        QRadioButton::indicator {{ border-radius: 8px; }}
        QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: url("{icons['check_white']}"); }}
        QRadioButton::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}

        QScrollArea {{ background: transparent; border: none; }}
        QScrollBar:vertical {{ background: transparent; width: 9px; margin: 1px; }}
        QScrollBar::handle:vertical {{ background: {c['border_hi']}; min-height: 28px; border-radius: 4px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 1px; }}
        QScrollBar::handle:horizontal {{ background: {c['border_hi']}; min-width: 28px; border-radius: 4px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QToolTip {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border_hi']}; border-radius: 5px; padding: 6px; }}
        QStatusBar {{ background: {c['surface']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
    """


def build_export_workspace_stylesheet(dark: bool) -> str:
    """Return the Export workspace and compact toolbar QSS extension."""
    regular_font = _aurora_font_size(12)
    small_font = _aurora_font_size(10)
    tiny_font = _aurora_font_size(9)
    icons = _ensure_aurora_qss_icons(dark)
    if dark:
        surface, raised, border, text, muted, accent, accent_soft = (
            "#1c1d24", "#24262f", "#343741", "#f3f4f7", "#a9adb8", "#9b8cff", "#302c50"
        )
    else:
        surface, raised, border, text, muted, accent, accent_soft = (
            "#fbfbfd", "#ffffff", "#d8d9e0", "#22242b", "#626775", "#7162db", "#ebe9ff"
        )
    return f"""
        QFrame#importSourceCard, QFrame#importControlsCard, QFrame#importDetailsCard {{
            background-color: {surface}; border: 1px solid {border}; border-radius: 8px;
        }}
        QFrame#importCanvasFooter {{ background: transparent; border: none; }}
        QFrame#importCompactRange, QFrame#importExportCard {{
            background-color: {surface}; border: 1px solid {border}; border-radius: 7px;
        }}
        QLabel#importFileStatus {{
            color: {accent}; background-color: {accent_soft}; border-radius: 8px;
            padding: 3px 7px; font-size: {tiny_font}; font-weight: 700;
        }}
        QTreeWidget#importImageTree {{
            background-color: {raised}; border: 1px solid {border}; border-radius: 5px;
        }}
        QTreeWidget#importImageTree::item {{ padding: 3px 6px; }}
        QTreeWidget#importImageTree::item:selected {{
            background-color: {accent_soft}; color: {text};
        }}
        QTabWidget#importChannelControls::pane {{
            border: 1px solid {border}; border-radius: 5px; background-color: {raised};
        }}
        QTabWidget#importChannelControls QTabBar::tab {{ padding: 5px 9px 4px; min-width: 38px; }}
        QScrollArea#importMetadataScroll {{
            background-color: {raised}; border: 1px solid {border}; border-radius: 5px;
        }}
        QScrollArea#importSidebarScroll {{ background: transparent; border: none; }}
        QWidget#importSidebarContent {{ background: transparent; }}
        QFrame#exportHeader, QFrame#exportNotesCard, QFrame#exportSelectionCard,
        QFrame#exportActionBar {{
            background-color: {surface};
            border: 1px solid {border};
            border-radius: 8px;
        }}
        QLabel#exportTitle {{ color: {text}; font-size: {_aurora_font_size(14)}; font-weight: 750; }}
        QLabel#exportSubtitle, QLabel#exportHint {{ color: {muted}; font-size: {small_font}; }}
        QLabel#exportCardTitle {{ color: {text}; font-size: {regular_font}; font-weight: 750; }}
        QLabel#exportFieldLabel {{ color: {muted}; font-size: {small_font}; font-weight: 700; }}
        QLabel#exportSelectionSummary {{
            color: {accent}; background-color: {accent_soft}; border-radius: 9px;
            padding: 3px 8px; font-size: {small_font}; font-weight: 700;
        }}
        QLabel#exportActionSummary {{ color: {muted}; font-size: {small_font}; font-weight: 700; }}
        QTableWidget#exportTable {{
            background-color: {raised}; border: 1px solid {border}; border-radius: 6px;
            alternate-background-color: {surface};
        }}
        QTableWidget#exportTable::item {{ padding: 5px 8px; }}
        QTableWidget#exportTable::item:selected {{ background-color: {accent_soft}; color: {text}; }}
        QTableWidget#exportTable QWidget#exportCheckboxHolder {{ background: transparent; }}
        QTableWidget#exportTable QCheckBox {{ padding: 0; spacing: 0; }}
        QTableWidget#exportTable QCheckBox::indicator {{ width: 16px; height: 16px; }}
        QPushButton#exportPrimaryButton {{
            background-color: {accent}; color: white; border-color: {accent}; min-width: 158px;
        }}
        QFrame#compactCanvasToolbar {{
            background-color: {surface}; border: 1px solid {border}; border-radius: 6px;
        }}
        QToolButton#compactCanvasTool {{
            background-color: {raised}; color: {muted}; border: 1px solid {border};
            border-radius: 5px; padding: 4px 8px; font-size: {small_font}; font-weight: 650;
        }}
        QToolButton#compactCanvasTool:hover {{
            color: {text}; background-color: {accent_soft}; border-color: {accent};
        }}
        QToolButton#compactCanvasTool:checked {{
            color: {accent}; background-color: {accent_soft}; border-color: {accent};
        }}
        QToolButton#compactCanvasTool[popupButton="true"] {{
            padding: 4px 22px 4px 10px;
        }}
        QToolButton#compactCanvasTool[popupButton="true"]::menu-indicator {{
            image: url("{icons['chevron_down']}");
            subcontrol-origin: border;
            subcontrol-position: center right;
            right: 7px;
            width: 10px;
            height: 10px;
        }}
        QMenu#trackingLabelsMenu {{
            background-color: {surface}; color: {text}; border: 1px solid {border};
            border-radius: 7px; padding: 6px;
        }}
        QMenu {{ background-color: {surface}; color: {text}; border: 1px solid {border}; padding: 4px; }}
        QMenu::item {{ padding: 6px 22px 6px 10px; border-radius: 4px; }}
        QMenu::item:selected {{ background-color: {accent_soft}; color: {accent}; }}
    """
