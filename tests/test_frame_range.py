"""Unit tests for the Qt-free FrameRange model (Import-tab crop feature)."""

import numpy as np
import pytest

from microlive.utils.frame_range import FrameRange, is_full_selection


def test_full_range_and_inclusive_slice():
    full = FrameRange.full_range(100)
    assert full.start == 0
    assert full.end == 99
    assert full.count == 100
    assert full.stop == 100
    assert full.is_full is True
    assert full.signature() == (100, 0, 99)

    cropped = FrameRange(100, 3, 30)
    assert cropped.count == 28  # inclusive
    assert cropped.stop == 31
    assert cropped.is_full is False
    assert cropped.slice_for_source_stack() == slice(3, 31)


@pytest.mark.parametrize(
    ("total", "start", "end", "expected_full"),
    [
        (1, 0, 0, True),
        (10, 4, 4, False),
        (10, 0, 0, False),
        (10, 9, 9, False),
    ],
)
def test_singleton_ranges(total, start, end, expected_full):
    fr = FrameRange(total, start, end)
    assert fr.start == start
    assert fr.end == end
    assert fr.count == 1
    assert fr.slice_for_source_stack() == slice(start, end + 1)
    assert fr.is_full is expected_full


@pytest.mark.parametrize(
    ("total", "start", "end"),
    [
        (10, 6, 3),    # reversed
        (10, 0, 10),   # end == source_total_frames (off by one)
        (10, -1, 5),   # negative start
        (0, 0, 0),     # zero total
    ],
)
def test_rejects_invalid_bounds(total, start, end):
    with pytest.raises(ValueError):
        FrameRange(total, start, end)
    if total == 0:
        with pytest.raises(ValueError):
            FrameRange.full_range(0)


@pytest.mark.parametrize(
    ("total", "start", "end"),
    [
        (10, 1.5, 5),
        (10, True, 5),
        (10, 0, "5"),
    ],
)
def test_rejects_non_integral_types(total, start, end):
    with pytest.raises(TypeError):
        FrameRange(total, start, end)


def test_accepts_numpy_and_integral_floats():
    fr = FrameRange(np.int64(100), np.int32(3), 30.0)
    assert fr.signature() == (100, 3, 30)
    assert isinstance(fr.start, int)
    assert isinstance(fr.source_total_frames, int)


def test_slice_applies_to_stack_time_axis():
    stack = np.arange(100).reshape(100, 1, 1, 1, 1)  # frame-coded T=100
    fr = FrameRange(100, 3, 6)
    active = stack[fr.slice_for_source_stack()]
    assert active.shape[0] == fr.count == 4
    assert list(active.ravel()) == [3, 4, 5, 6]  # exposes exactly source frames 3..6


def test_is_full_selection_none_is_not_cropped():
    assert is_full_selection(None) is False
    assert is_full_selection(FrameRange.full_range(50)) is True
    assert is_full_selection(FrameRange(50, 2, 40)) is False
