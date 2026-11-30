"""Unit tests for robojudo.utils.interp easing functions."""

import numpy as np

from robojudo.utils.interp import EASINGS, ease


def test_endpoints():
    for name, fn in EASINGS.items():
        assert fn(0.0) == 0.0, name
        assert abs(fn(1.0) - 1.0) < 1e-12, name


def test_monotonic_non_decreasing():
    t = np.linspace(0.0, 1.0, 1001)
    for name in EASINGS:
        y = np.array([ease(v, name) for v in t])
        assert np.all(np.diff(y) >= -1e-9), name


def test_midpoint_and_symmetry():
    for name in EASINGS:
        assert abs(ease(0.5, name) - 0.5) < 1e-9, name
        for t in np.linspace(0.05, 0.95, 19):
            assert abs(ease(t, name) + ease(1.0 - t, name) - 1.0) < 1e-9, name


def test_clamps_out_of_range():
    for name in EASINGS:
        assert ease(-0.5, name) == 0.0
        assert ease(1.5, name) == 1.0


def test_unknown_method_raises():
    try:
        ease(0.5, "nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_endpoints()
    test_monotonic_non_decreasing()
    test_midpoint_and_symmetry()
    test_clamps_out_of_range()
    test_unknown_method_raises()
    print("ok")
