"""Single-view metrology: vanishing points, the horizon and height from a reference."""

from __future__ import annotations

import numpy as np


def line_through(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Homogeneous line through two homogeneous points."""
    return np.cross(p, q)


def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    """Homogeneous intersection point of two lines, scaled to w = 1."""
    p = np.cross(l1, l2)
    return p / p[2]


def vanishing_point(segments: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Least-squares vanishing point of image segments that are parallel in the scene.

    With noisy annotations the lines do not meet in a single point, so we take the
    point v minimising sum (l_i . v)^2 with |v| = 1: the right singular vector of the
    stacked (normalised) lines with the smallest singular value.
    """
    lines = np.array([line_through(p, q) for p, q in segments], dtype=float)
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)  # weight lines equally
    _, _, Vt = np.linalg.svd(lines)
    v = Vt[-1]
    return v / v[2]


def horizon(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Vanishing line of the ground plane through two of its vanishing points."""
    return line_through(v1, v2)


def height_from_reference(
    ref_foot: np.ndarray,
    ref_head: np.ndarray,
    target_foot: np.ndarray,
    target_head: np.ndarray,
    v_vertical: np.ndarray,
    horizon_line: np.ndarray,
    ref_height: float,
) -> tuple[float, dict[str, np.ndarray]]:
    """Height of a target standing on the same plane as a reference of known height.

    1. u = intersection of the line through both feet with the horizon.
    2. The line from u through the reference's head transfers the reference height onto
       the target's vertical line at h_tilde (lines meeting on the horizon are parallel
       in the scene).
    3. On the target's vertical line the points foot, h_tilde, head and the vertical
       vanishing point are collinear, so their cross-ratio gives the true height ratio.

    Returns the estimated height (same unit as ref_height) and the intermediate points.
    """
    u = intersect(line_through(target_foot, ref_foot), horizon_line)
    target_vertical = line_through(target_foot, v_vertical)
    h_tilde = intersect(line_through(ref_head, u), target_vertical)

    d_ref = np.linalg.norm(h_tilde[:2] - target_foot[:2])
    d_target = np.linalg.norm(target_head[:2] - target_foot[:2])
    d_inf = np.linalg.norm(v_vertical[:2] - target_foot[:2])

    ratio = d_target * (d_inf - d_ref) / (d_ref * (d_inf - d_target))
    return ref_height * ratio, {"u": u, "h_tilde": h_tilde}
