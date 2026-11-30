"""Easing functions for joint-space interpolation.

Each function maps a normalized time t in [0, 1] to an eased alpha in [0, 1].
All easings are monotonic non-decreasing and pin the endpoints (f(0)=0, f(1)=1).
"""

from __future__ import annotations

import numpy as np


def linear(t: float) -> float:
    return t


def smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def cubic(t: float) -> float:
    """Ease-in-out cubic (zero endpoint velocity, continuous acceleration)."""
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0


def quintic(t: float) -> float:
    """Ease-in-out quintic / minimum-jerk profile (zero endpoint velocity and acceleration)."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


EASINGS = {
    "linear": linear,
    "smoothstep": smoothstep,
    "cubic": cubic,
    "quintic": quintic,
}


def available_easings() -> list[str]:
    return list(EASINGS)


def ease(t: float, method: str = "quintic") -> float:
    """Ease normalized time t in [0, 1] using the named method."""
    try:
        fn = EASINGS[method]
    except KeyError:
        raise ValueError(f"Unknown easing method {method!r}. Available: {list(EASINGS)}") from None
    return float(fn(float(np.clip(t, 0.0, 1.0))))
