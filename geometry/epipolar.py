"""Two-view geometry: the normalised eight-point algorithm and the Sampson error."""

from __future__ import annotations

import numpy as np


def to_homogeneous(points: np.ndarray) -> np.ndarray:
    """(N, 2) pixel coordinates -> (N, 3) homogeneous coordinates."""
    return np.hstack([points, np.ones((points.shape[0], 1))])


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre the points and scale them to mean distance sqrt(2).

    Returns the normalised (N, 2) points and the 3x3 similarity T such that
    x_normalised = T @ x.
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    avg_dist = np.mean(np.linalg.norm(centered, axis=1))
    scale = np.sqrt(2) / avg_dist if avg_dist > 0 else 1.0

    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ])
    normalized = (T @ to_homogeneous(points).T).T
    return normalized[:, :2] / normalized[:, 2:], T


def eight_point(points1: np.ndarray, points2: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Estimate the fundamental matrix F with x2^T F x1 = 0 from N >= 8 correspondences.

    Args:
        points1: (N, 2) points in the first image.
        points2: (N, 2) corresponding points in the second image.
        normalize: apply Hartley normalisation (strongly recommended).

    Returns:
        Rank-2 fundamental matrix scaled to unit Frobenius norm.
    """
    if points1.shape != points2.shape or points1.shape[0] < 8:
        raise ValueError("Need at least 8 correspondences with matching shapes")

    if normalize:
        p1, T1 = normalize_points(points1)
        p2, T2 = normalize_points(points2)
    else:
        p1, p2, T1, T2 = points1, points2, np.eye(3), np.eye(3)

    x1, x2 = to_homogeneous(p1), to_homogeneous(p2)
    # Each correspondence gives one linear equation kron(x2, x1) . vec(F) = 0
    A = np.einsum("ni,nj->nij", x2, x1).reshape(-1, 9)

    # Least-squares solution: right singular vector of the smallest singular value
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # Enforce rank 2 (all epipolar lines meet in the epipole)
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0.0
    F = U @ np.diag(S) @ Vt

    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def epipolar_lines(F: np.ndarray, points: np.ndarray, image: int = 2) -> np.ndarray:
    """Epipolar lines (a, b, c), with ax + by + c = 0, of `points`.

    image=2: lines in the second image for points of the first (F x1).
    image=1: lines in the first image for points of the second (F^T x2).
    """
    M = F if image == 2 else F.T
    return (M @ to_homogeneous(points).T).T


def sampson_distance(F: np.ndarray, points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    """First-order geometric error of each correspondence w.r.t. F, in squared pixels."""
    x1, x2 = to_homogeneous(points1), to_homogeneous(points2)
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / den
