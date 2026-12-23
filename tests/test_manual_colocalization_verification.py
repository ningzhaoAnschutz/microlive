"""Unit tests for MicroLiveGUI._apply_manual_verification_to_tracking."""

import os
import types

import numpy as np
import pandas as pd

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from microlive.gui.app import MicroLiveGUI

_apply_manual_verification_to_tracking = (
    MicroLiveGUI._apply_manual_verification_to_tracking
)


class FakeCheckbox:
    """Lightweight QCheckBox stub for unit testing."""

    def __init__(self, checked):
        self._checked = checked

    def isChecked(self):
        return self._checked


def make_gui():
    """Create a bare namespace acting as a lightweight GUI instance."""
    return types.SimpleNamespace()


def test_pooled_mode_sort_unsort():
    gui = make_gui()
    gui.df_tracking = pd.DataFrame({
        'unique_particle': ['0_0_0', '0_0_0', '0_0_1', '0_0_2', '0_0_2', '0_0_3', '0_0_4'],
        'frame':           [0,       1,       0,       0,       1,       0,       0],
        'y':               [10, 11, 20, 30, 31, 40, 50],
        'x':               [10, 11, 20, 30, 31, 40, 50],
    })

    auto_flags = np.array([True, False, True, False, True])
    particle_ids = ['0_0_0', '0_0_1', '0_0_2', '0_0_3', '0_0_4']
    gui.df_tracking['is_colocalized'] = gui.df_tracking['unique_particle'].map(
        dict(zip(particle_ids, auto_flags))
    )
    gui.colocalization_results = {
        'per_cell_results': {
            0: {'particle_ids': particle_ids, 'flag_vector': auto_flags}
        },
        'cell_selection': -1,
    }

    # Sorted by pred_values: [0.8, 0.2, 0.6, 0.1, 0.9] -> sorted_indices = [3, 1, 2, 0, 4]
    pred_values = np.array([0.8, 0.2, 0.6, 0.1, 0.9])
    gui._verify_visual_sort_indices = np.argsort(pred_values)

    # User toggles display pos 0 (particle 3) from False -> True
    gui.verify_visual_checkboxes = [
        FakeCheckbox(True),   # display 0 -> orig 3: TOGGLED False->True
        FakeCheckbox(False),  # display 1 -> orig 1: unchanged
        FakeCheckbox(True),   # display 2 -> orig 2: unchanged
        FakeCheckbox(True),   # display 3 -> orig 0: unchanged
        FakeCheckbox(True),   # display 4 -> orig 4: unchanged
    ]

    _apply_manual_verification_to_tracking(gui)

    result = gui.df_tracking.groupby('unique_particle')['is_colocalized'].first()
    expected = {'0_0_0': True, '0_0_1': False, '0_0_2': True, '0_0_3': True, '0_0_4': True}
    assert dict(result) == expected


def test_no_manual_verification_preserves_auto_flags():
    gui = make_gui()
    gui.df_tracking = pd.DataFrame({
        'unique_particle': ['0_0_0', '0_0_1', '0_0_2'],
        'frame': [0, 0, 0],
        'y': [10, 20, 30],
        'x': [10, 20, 30],
    })

    particle_ids = ['0_0_0', '0_0_1', '0_0_2']
    auto_flags = [True, False, True]
    gui.df_tracking['is_colocalized'] = gui.df_tracking['unique_particle'].map(
        dict(zip(particle_ids, auto_flags))
    )
    gui.colocalization_results = {
        'per_cell_results': {0: {'particle_ids': particle_ids, 'flag_vector': np.array(auto_flags)}},
        'cell_selection': -1,
    }
    gui.verify_visual_checkboxes = []

    _apply_manual_verification_to_tracking(gui)

    result = dict(zip(gui.df_tracking['unique_particle'], gui.df_tracking['is_colocalized']))
    assert result == {'0_0_0': True, '0_0_1': False, '0_0_2': True}


def test_single_cell_mode_selective_update():
    gui = make_gui()
    gui.df_tracking = pd.DataFrame({
        'unique_particle': ['0_0_0', '0_0_0', '0_0_1', '1_0_0'],
        'frame':           [0,       1,       0,       0],
        'cell_id':         [0,       0,       0,       1],
        'y': [10, 11, 20, 30],
        'x': [10, 11, 20, 30],
    })

    auto_map = {'0_0_0': True, '0_0_1': False, '1_0_0': True}
    gui.df_tracking['is_colocalized'] = gui.df_tracking['unique_particle'].map(auto_map)
    gui.colocalization_results = {
        'per_cell_results': {
            0: {'particle_ids': ['0_0_0', '0_0_1'], 'flag_vector': np.array([True, False])},
            1: {'particle_ids': ['1_0_0'], 'flag_vector': np.array([True])},
        },
        'cell_selection': 0,  # Single-cell mode: only cell 0 displayed
    }
    gui._verify_visual_sort_indices = None

    # User toggles particle 0_0_1 from False -> True
    gui.verify_visual_checkboxes = [
        FakeCheckbox(True),   # 0_0_0: unchanged
        FakeCheckbox(True),   # 0_0_1: TOGGLED False->True
    ]

    _apply_manual_verification_to_tracking(gui)

    result = gui.df_tracking.groupby('unique_particle')['is_colocalized'].first()
    expected = {
        '0_0_0': True,   # unchanged
        '0_0_1': True,   # manually toggled
        '1_0_0': True,   # OTHER CELL: must retain auto-flag, NOT become NaN
    }
    for pid, exp in expected.items():
        assert not pd.isna(result[pid]) and bool(result[pid]) == exp


def test_multicell_pooled_cross_cell_sorting():
    gui = make_gui()
    gui.df_tracking = pd.DataFrame({
        'unique_particle': ['0_0_0', '0_0_1', '1_0_0'],
        'frame':           [0,       0,       0],
        'cell_id':         [0,       0,       1],
        'y': [10, 20, 30],
        'x': [10, 20, 30],
    })

    auto_map = {'0_0_0': True, '0_0_1': True, '1_0_0': True}
    gui.df_tracking['is_colocalized'] = gui.df_tracking['unique_particle'].map(auto_map)
    gui.colocalization_results = {
        'per_cell_results': {
            0: {'particle_ids': ['0_0_0', '0_0_1'], 'flag_vector': np.array([True, True])},
            1: {'particle_ids': ['1_0_0'], 'flag_vector': np.array([True])},
        },
        'cell_selection': -1,
    }

    # Combined pred_values: [0.9, 0.3, 0.6] -> sorted_indices = [1, 2, 0]
    gui._verify_visual_sort_indices = np.argsort(np.array([0.9, 0.3, 0.6]))

    # User UN-checks display pos 1 -> orig index 2 -> particle "1_0_0"
    gui.verify_visual_checkboxes = [
        FakeCheckbox(True),    # display 0 -> orig 1 -> 0_0_1: unchanged
        FakeCheckbox(False),   # display 1 -> orig 2 -> 1_0_0: TOGGLED True->False
        FakeCheckbox(True),    # display 2 -> orig 0 -> 0_0_0: unchanged
    ]

    _apply_manual_verification_to_tracking(gui)

    result = dict(zip(gui.df_tracking['unique_particle'], gui.df_tracking['is_colocalized']))
    assert result == {'0_0_0': True, '0_0_1': True, '1_0_0': False}


def test_non_analyzed_channel_retains_nan():
    gui = make_gui()
    gui.df_tracking = pd.DataFrame({
        'unique_particle': ['0_0_0', '0_0_1', '1_0_0'],
        'frame':           [0,       0,       0],
        'spot_type':       [0,       0,       1],
        'y': [10, 20, 30],
        'x': [10, 20, 30],
    })

    # Auto flags set only ch0; ch1 gets NaN
    auto_map = {'0_0_0': True, '0_0_1': False}
    gui.df_tracking['is_colocalized'] = gui.df_tracking['unique_particle'].map(auto_map)
    gui.colocalization_results = {
        'per_cell_results': {
            0: {'particle_ids': ['0_0_0', '0_0_1'], 'flag_vector': np.array([True, False])},
        },
        'cell_selection': -1,
    }
    gui._verify_visual_sort_indices = None

    # User toggles 0_0_1 from False -> True
    gui.verify_visual_checkboxes = [
        FakeCheckbox(True),   # 0_0_0: unchanged
        FakeCheckbox(True),   # 0_0_1: TOGGLED False->True
    ]

    _apply_manual_verification_to_tracking(gui)

    result = dict(zip(gui.df_tracking['unique_particle'], gui.df_tracking['is_colocalized']))
    assert bool(result['0_0_0']) is True
    assert bool(result['0_0_1']) is True
    assert pd.isna(result['1_0_0'])
